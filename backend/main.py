from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from pydantic import BaseModel, Field

from rag_pipeline import (
    load_document,
    split_documents,
    create_vector_store,
    answer_question,
)


app = FastAPI(
    title="RAG Document Chat API",
    description="Multi-document RAG backend using TF-IDF retrieval and Groq",
    version="1.1.0",
)

# Session-scoped, temporary stores. A process restart clears these stores.
knowledge_bases = {}
knowledge_bases_lock = RLock()

MAX_FILES_PER_UPLOAD = 5
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def get_session_id(x_session_id: str | None) -> str:
    """Validate and canonicalize the UUID supplied by the Streamlit session."""
    if not x_session_id:
        raise HTTPException(
            status_code=400,
            detail="A valid X-Session-ID UUID header is required.",
        )

    try:
        return str(UUID(x_session_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="X-Session-ID must be a valid UUID.",
        ) from exc


def get_knowledge_base(session_id: str):
    with knowledge_bases_lock:
        return knowledge_bases.get(session_id)


@app.get("/")
def home():
    with knowledge_bases_lock:
        active_sessions = len(knowledge_bases)

    return {
        "message": "RAG Document Chat API is running.",
        "active_sessions": active_sessions,
    }


@app.get("/status")
def status(x_session_id: str | None = Header(default=None)):
    session_id = get_session_id(x_session_id)
    kb = get_knowledge_base(session_id)

    if kb is None:
        return {
            "ready": False,
            "documents": [],
            "document_count": 0,
            "chunk_count": 0,
        }

    return {
        "ready": kb["vector_store"] is not None,
        "documents": kb["documents"],
        "document_count": len(kb["documents"]),
        "chunk_count": len(kb["chunks"]),
        "document_stats": kb.get("document_stats", []),
    }


@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    x_session_id: str | None = Header(default=None),
):
    session_id = get_session_id(x_session_id)
    allowed_extensions = {".pdf", ".docx", ".txt"}

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one document.",
        )

    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=413,
            detail=f"Upload up to {MAX_FILES_PER_UPLOAD} files at a time.",
        )

    # The validated UUID prevents path traversal and separates temporary files.
    upload_folder = Path("uploads") / session_id
    upload_folder.mkdir(parents=True, exist_ok=True)

    new_chunks = []
    new_document_names = []
    new_document_stats = []
    saved_paths = []

    try:
        for file in files:
            if not file.filename:
                raise HTTPException(
                    status_code=400,
                    detail="A file is missing its filename.",
                )

            # Treat both slash styles as path separators before keeping the basename.
            filename = Path(file.filename.replace("\\", "/")).name
            extension = Path(filename).suffix.lower()

            if extension not in allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename}. Use PDF, DOCX, or TXT.",
                )

            contents = await file.read(MAX_FILE_SIZE_BYTES + 1)
            if not contents:
                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} is empty.",
                )

            if len(contents) > MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{filename} exceeds the 10 MB per-file limit.",
                )

            file_path = upload_folder / f"{uuid4().hex}_{filename}"
            file_path.write_bytes(contents)
            saved_paths.append(file_path)

            documents = load_document(file_path)
            chunks = split_documents(documents)

            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail=f"No chunks created for {filename}.",
                )

            for chunk in chunks:
                chunk["source"] = filename

            pages_total = documents[0].get("page_count") if extension == ".pdf" else None
            pages_with_text = len(documents) if extension == ".pdf" else None
            extracted_characters = sum(len(document["text"]) for document in documents)

            new_chunks.extend(chunks)
            new_document_names.append(filename)
            new_document_stats.append({
                "filename": filename,
                "pages_total": pages_total,
                "pages_with_text": pages_with_text,
                "pages_without_text": (
                    max(pages_total - pages_with_text, 0)
                    if pages_total is not None else None
                ),
                "extracted_characters": extracted_characters,
                "chunks_created": len(chunks),
            })

        # Build a replacement index before updating the current session's store.
        # If indexing fails, the session's previous knowledge base remains intact.
        with knowledge_bases_lock:
            existing = knowledge_bases.get(
                session_id,
                {"vector_store": None, "chunks": [], "documents": [], "document_stats": []},
            )
            combined_chunks = existing["chunks"] + new_chunks
            combined_documents = list(existing["documents"])

            for filename in new_document_names:
                if filename not in combined_documents:
                    combined_documents.append(filename)

            combined_stats = existing.get("document_stats", []) + new_document_stats
            new_vector_store = create_vector_store(combined_chunks)
            knowledge_bases[session_id] = {
                "vector_store": new_vector_store,
                "chunks": combined_chunks,
                "documents": combined_documents,
                "document_stats": combined_stats,
            }

        return {
            "message": "Documents indexed successfully.",
            "documents_uploaded": new_document_names,
            "chunks_created": len(new_chunks),
            "total_documents": len(combined_documents),
            "total_chunks": len(combined_chunks),
            "document_stats": new_document_stats,
        }

    except HTTPException:
        for path in saved_paths:
            path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        for path in saved_paths:
            path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing documents: {exc}",
        ) from exc
    finally:
        for file in files:
            await file.close()


@app.post("/query")
def query_document(
    request: QueryRequest,
    x_session_id: str | None = Header(default=None),
):
    session_id = get_session_id(x_session_id)

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    kb = get_knowledge_base(session_id)
    if kb is None or kb["vector_store"] is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one document first.",
        )

    try:
        answer, sources, results = answer_question(
            kb["vector_store"],
            request.question,
        )

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": len(results),
            "retrieval_fallback_used": any(
                result.get("retrieval_fallback", False)
                for result in results
            ),
            "retrieval_debug": [
                {
                    "source": result["source"],
                    "page": (
                        result["page"] + 1
                        if result["page"] is not None else None
                    ),
                    "score": round(float(result["score"]), 4),
                    "retrieval_fallback": result.get("retrieval_fallback", False),
                }
                for result in results
            ],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error answering question: {exc}",
        ) from exc


@app.post("/reset")
def reset(x_session_id: str | None = Header(default=None)):
    session_id = get_session_id(x_session_id)

    with knowledge_bases_lock:
        knowledge_bases.pop(session_id, None)

    upload_folder = Path("uploads") / session_id
    if upload_folder.exists():
        for file_path in upload_folder.iterdir():
            if file_path.is_file():
                file_path.unlink(missing_ok=True)

        try:
            upload_folder.rmdir()
        except OSError:
            pass

    return {"message": "Knowledge base reset successfully."}
