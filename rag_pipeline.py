from pathlib import Path
import os

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as DocxDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI


# ============================================================
# Environment
# ============================================================

load_dotenv()


# ============================================================
# Configuration
# ============================================================

GROQ_MODEL_NAME = "openai/gpt-oss-20b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 8
COMPARISON_CHUNKS_PER_DOCUMENT = 6
MAX_TFIDF_FEATURES = 20000


# ============================================================
# Document Loading
# ============================================================

def load_document(file_path):
    """
    Load PDF, DOCX, or TXT.

    Returns dictionaries containing text, source, and page.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()
    documents = []

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        total_pdf_pages = len(reader.pages)

        for page_number, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()

            if text:
                documents.append({
                    "text": text,
                    "source": str(file_path),
                    "page": page_number,
                    "page_count": total_pdf_pages,
                })

    elif extension == ".docx":
        document = DocxDocument(str(file_path))
        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        full_text = "\n".join(paragraphs)

        if full_text:
            documents.append({
                "text": full_text,
                "source": str(file_path),
                "page": None,
            })

    elif extension == ".txt":
        text = file_path.read_text(encoding="utf-8").strip()

        if text:
            documents.append({
                "text": text,
                "source": str(file_path),
                "page": None,
            })

    else:
        raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")

    if not documents:
        raise ValueError(f"No readable text found in {file_path.name}")

    return documents


# ============================================================
# Chunking
# ============================================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
):
    """Split text into overlapping chunks."""

    text = text.strip()

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - chunk_overlap

    return chunks


def split_documents(documents):
    """Create chunks while preserving source metadata."""

    chunks = []

    for document in documents:
        text_chunks = split_text(document["text"])

        for text_chunk in text_chunks:
            chunks.append({
                "text": text_chunk,
                "source": document["source"],
                "page": document["page"],
            })

    if not chunks:
        raise ValueError("No chunks were created.")

    return chunks


# ============================================================
# TF-IDF Retrieval Store
# ============================================================

def create_vector_store(chunks):
    """
    Build a lightweight TF-IDF vector space.

    TF-IDF is a sparse lexical retrieval method. It avoids the large
    PyTorch/Sentence Transformers runtime and is suitable for small
    free-tier deployments, but it is less effective than semantic
    embeddings when a query uses different wording from the document.
    """

    if not chunks:
        raise ValueError("Cannot create a retrieval store without chunks.")

    texts = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=MAX_TFIDF_FEATURES,
        sublinear_tf=True,
    )

    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        raise ValueError(
            "The uploaded documents do not contain enough searchable text."
        ) from exc

    return {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunks": chunks,
    }


def _score_chunks(vector_store, question):
    query_vector = vector_store["vectorizer"].transform([question])

    if query_vector.nnz == 0:
        return np.zeros(len(vector_store["chunks"]), dtype="float32")

    scores = cosine_similarity(
        query_vector,
        vector_store["matrix"],
    )[0]

    return np.asarray(scores, dtype="float32")


# ============================================================
# Detect Comparison Questions
# ============================================================

def is_comparison_question(question):
    """Detect whether the user asks for similarities or differences."""

    comparison_terms = {
        "common",
        "both",
        "compare",
        "comparison",
        "difference",
        "differences",
        "similar",
        "similarities",
        "same",
        "shared",
        "overlap",
        "versus",
        "vs",
        "between",
    }

    words = set(
        question.lower()
        .replace("?", " ")
        .replace(",", " ")
        .replace(".", " ")
        .replace(":", " ")
        .split()
    )

    return bool(words.intersection(comparison_terms))


# ============================================================
# Normal Retrieval
# ============================================================

def normal_search(vector_store, question, k=TOP_K):
    """Return the highest-scoring chunks across all uploaded documents."""

    if not question.strip():
        return []

    chunks = vector_store["chunks"]

    if not chunks:
        return []

    scores = _score_chunks(vector_store, question)
    ranked_positions = np.argsort(scores)[::-1][: min(k, len(chunks))]

    results = []

    for position in ranked_positions:
        score = float(scores[position])

        # Do not send irrelevant zero-overlap chunks to the LLM.
        if score <= 0:
            continue

        chunk = chunks[int(position)]
        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "score": score,
        })

    return results


# ============================================================
# Document-Aware Comparison Retrieval
# ============================================================

def comparison_search(vector_store, question):
    """
    Retrieve the best matching chunks from each uploaded source document.
    This reduces the chance that a longer document dominates a comparison.
    """

    if not question.strip():
        return []

    chunks = vector_store["chunks"]

    if not chunks:
        return []

    scores = _score_chunks(vector_store, question)
    source_positions = {}

    for position, chunk in enumerate(chunks):
        source_positions.setdefault(chunk["source"], []).append(position)

    results = []

    for source, positions in source_positions.items():
        ranked_positions = sorted(
            positions,
            key=lambda position: scores[position],
            reverse=True,
        )

        # Prefer query-matching chunks. If no terms match this source,
        # sample chunks across its full length so broad prompts such as
        # "compare both documents" still provide evidence to the LLM.
        selected_positions = [
            position
            for position in ranked_positions
            if scores[position] > 0
        ][:COMPARISON_CHUNKS_PER_DOCUMENT]

        used_fallback = not selected_positions

        if used_fallback:
            sample_count = min(
                COMPARISON_CHUNKS_PER_DOCUMENT,
                len(positions),
            )
            sample_indices = np.linspace(
                0,
                len(positions) - 1,
                num=sample_count,
                dtype=int,
            )
            selected_positions = [
                positions[int(index)]
                for index in sample_indices
            ]

        for position in selected_positions:
            chunk = chunks[position]
            results.append({
                "text": chunk["text"],
                "source": source,
                "page": chunk["page"],
                "score": float(scores[position]),
                "retrieval_fallback": used_fallback,
            })

    return results


# ============================================================
# Main Retrieval Function
# ============================================================

def search_documents(
    vector_store,
    question,
    k=TOP_K,
    force_comparison=False,
):
    """Use regular top-k retrieval or source-aware comparison retrieval."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    comparison_requested = (
        force_comparison or is_comparison_question(question)
    )

    if comparison_requested:
        return comparison_search(vector_store, question)

    return normal_search(vector_store, question, k)


# ============================================================
# Source Handling
# ============================================================

def build_sources(results):
    """Deduplicate source/page combinations."""

    sources = []
    seen = set()

    for result in results:
        source = result["source"]
        page = result["page"]
        key = (source, page)

        if key in seen:
            continue

        seen.add(key)
        sources.append({
            "source": source,
            "page": page,
        })

    return sources


# ============================================================
# Groq Generation
# ============================================================

def generate_answer(question, results):
    """Generate an answer using only the retrieved document context."""

    if not results:
        return "I don't know based on the provided documents."

    comparison = is_comparison_question(question)

    unique_document_sources = {
        result["source"]
        for result in results
    }

    if comparison and len(unique_document_sources) < 2:
        return (
            "I don't have enough evidence from multiple uploaded "
            "documents to make this comparison."
        )

    context_parts = []

    for result in results:
        filename = Path(result["source"]).name
        page = result["page"]

        if page is not None:
            source_label = f"{filename}, Page {page + 1}"
        else:
            source_label = filename

        context_parts.append(
            f"[SOURCE: {source_label}]\n{result['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a document question-answering assistant.

Use ONLY the information contained in the provided document context.

Rules:
1. Never use outside knowledge.
2. Never invent facts.
3. Every factual claim must be supported by the supplied context.
4. If the answer cannot be supported, say:
   "I don't know based on the provided documents."
5. For comparison questions, explicitly compare information from the
   different source documents.
6. Do not claim something is common to both documents unless the context
   provides evidence from both.
7. Keep the answer concise and factual.

DOCUMENT CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment.")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Answer strictly from the provided document context.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        reasoning_effort="low",
        max_tokens=500,
    )

    answer = response.choices[0].message.content

    if not answer:
        return "I could not generate an answer from the provided documents."

    return answer.strip()


# ============================================================
# Full RAG Query
# ============================================================

def answer_question(
    vector_store,
    question,
    force_comparison=False,
):
    """Run retrieval, grounded generation, and source attribution."""

    results = search_documents(
        vector_store,
        question,
        force_comparison=force_comparison,
    )

    answer = generate_answer(question, results)
    sources = build_sources(results)

    return answer, sources, results


# ============================================================
# Multi-document Ingestion
# ============================================================

def build_vector_store(file_paths):
    """Load files, split text, and build one searchable TF-IDF store."""

    all_documents = []
    all_chunks = []

    for file_path in file_paths:
        documents = load_document(file_path)
        chunks = split_documents(documents)

        all_documents.extend(documents)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No content found in uploaded documents.")

    vector_store = create_vector_store(all_chunks)

    return vector_store, all_chunks, all_documents
