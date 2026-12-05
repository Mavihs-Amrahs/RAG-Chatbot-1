from pathlib import Path
from threading import RLock
from uuid import uuid4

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
    description="Multi-document RAG backend using FAISS and Groq",
    version="1.1.0",
)

# Temporary per-session stores. Data is lost when this process restarts.
# For durable multi-instance production use, move session metadata and files
# to shared storage and persist/rebuild the vector indexes.
knowledge_bases = {}
knowledge_bases_lock = RLock()


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def get_session_id(x_session_id: str | None) -> str:
    if not x_session_id or len(x_session_id) > 128:
        raise HTTPException(
            status_code=400,
            detail="A valid X-Session-ID header is required.",
        )
    return x_session_id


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
    }


@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    x_session_id: str | None = Header(default=None),
):
    session_id = get_session_id(x_session_id)
    allowed_extensions = {".pdf", ".docx", ".txt"}

    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one document.")

    # Keep each session's temporary files in its own directory.
    upload_folder = Path("uploads") / session_id
    upload_folder.mkdir(parents=True, exist_ok=True)

    new_chunks = []
    new_document_names = []
    saved_paths = []

    try:
        for file in files:
            if not file.filename:
                raise HTTPException(status_code=400, detail="A file is missing its filename.")

            filename = Path(file.filename).name
            extension = Path(filename).suffix.lower()
            if extension not in allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename}. Use PDF, DOCX, or TXT.",
                )

            contents = await file.read()
            if not contents:
                raise HTTPException(status_code=400, detail=f"{filename} is empty.")

            file_path = upload_folder / f"{uuid4().hex}_{filename}"
            file_path.write_bytes(contents)
            saved_paths.append(file_path)

            documents = load_document(file_path)
            chunks = split_documents(documents)
            if not chunks:
                raise HTTPException(status_code=400, detail=f"No chunks created for {filename}.")

            # Use the original display filename for citations and UI.
            for chunk in chunks:
                chunk["source"] = filename

            new_chunks.extend(chunks)
            new_document_names.append(filename)

        with knowledge_bases_lock:
            existing = knowledge_bases.get(
                session_id,
                {"vector_store": None, "chunks": [], "documents": []},
            )
            combined_chunks = existing["chunks"] + new_chunks
            combined_documents = list(existing["documents"])
            for filename in new_document_names:
                if filename not in combined_documents:
                    combined_documents.append(filename)

            # Build before mutating the stored KB so a failure leaves the old KB intact.
            new_vector_store = create_vector_store(combined_chunks)
            knowledge_bases[session_id] = {
                "vector_store": new_vector_store,
                "chunks": combined_chunks,
                "documents": combined_documents,
            }

        return {
            "message": "Documents indexed successfully.",
            "documents_uploaded": new_document_names,
            "chunks_created": len(new_chunks),
            "total_documents": len(combined_documents),
            "total_chunks": len(combined_chunks),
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
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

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

    # Remove only this session's temporary upload files.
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
