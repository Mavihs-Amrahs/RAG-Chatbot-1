from pathlib import Path
import os
from uuid import uuid4

import requests
import streamlit as st

st.set_page_config(
    page_title="RAG Document Chat",
    page_icon="📚",
    layout="centered",
)


# Streamlit Cloud secrets take priority; local development uses environment variables.
try:
    API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:8001"))
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

API_URL = API_URL.rstrip("/")

# Each browser session gets a separate knowledge base on the API.
if "rag_session_id" not in st.session_state:
    st.session_state.rag_session_id = str(uuid4())

SESSION_HEADERS = {"X-Session-ID": st.session_state.rag_session_id}

st.title("📚 RAG Document Chat")
st.caption("Multi-document Retrieval-Augmented Generation using TF-IDF retrieval and Groq.")


def get_status():
    try:
        response = requests.get(
            f"{API_URL}/status",
            headers=SESSION_HEADERS,
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None


def show_sources(sources):
    if not sources:
        st.caption("No source metadata available.")
        return

    seen = set()
    for source in sources:
        filename = Path(source.get("source", "Unknown source")).name
        page = source.get("page")
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)

        if page is not None:
            st.write(f"📄 **{filename}** — Page {page + 1}")
        else:
            st.write(f"📄 **{filename}**")


status_data = get_status()
if status_data and status_data.get("ready"):
    st.success(
        f"🟢 Knowledge base ready | {status_data.get('document_count', 0)} "
        f"document(s) | {status_data.get('chunk_count', 0)} chunks"
    )
elif status_data:
    st.info("🟡 No documents indexed yet.")
else:
    st.warning("🔴 FastAPI backend is not reachable. Check API_URL and backend health.")

st.subheader("Upload Documents")
uploaded_files = st.file_uploader(
    "Choose PDF, DOCX, or TXT files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    max_upload_size=10,
    help="Maximum 10 MB per file. Upload up to five files per request.",
)

if uploaded_files:
    st.write(f"**{len(uploaded_files)} document(s) selected**")
    for uploaded_file in uploaded_files:
        st.caption(f"📄 {uploaded_file.name}")

    if st.button("Index Documents", type="primary"):
        multipart_files = [
            (
                "files",
                (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                ),
            )
            for uploaded_file in uploaded_files
        ]

        try:
            with st.spinner("Extracting, chunking and indexing documents..."):
                response = requests.post(
                    f"{API_URL}/upload",
                    headers=SESSION_HEADERS,
                    files=multipart_files,
                    timeout=300,
                )

            if response.ok:
                data = response.json()
                st.success(
                    f"Indexed {len(data.get('documents_uploaded', []))} document(s) | "
                    f"{data.get('chunks_created', 0)} new chunks | "
                    f"{data.get('total_chunks', 0)} total chunks"
                )
                for stat in data.get("document_stats", []):
                    if stat.get("pages_total") is not None:
                        st.caption(
                            f"{stat['filename']}: extracted text from "
                            f"{stat['pages_with_text']} of {stat['pages_total']} PDF pages "
                            f"({stat['extracted_characters']:,} characters, "
                            f"{stat['chunks_created']} chunks)."
                        )
                        if stat.get("pages_without_text", 0) > 0:
                            st.warning(
                                f"{stat['pages_without_text']} pages in "
                                f"{stat['filename']} yielded no selectable text. "
                                "They may be scanned/image pages and need OCR."
                            )
                st.rerun()
            else:
                st.error(f"Upload failed ({response.status_code}): {response.text}")
        except requests.exceptions.Timeout:
            st.error("Document indexing timed out.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")

st.divider()
st.subheader("Ask a Question")

st.info(
    "For better answers, ask a focused question. This free-hosted version uses "
    "TF-IDF keyword retrieval, so broad prompts may not match the wording in your PDFs. "
    "Mention the document, topic, section, role, or criteria you want to find."
)

with st.expander("Examples: broad question → better question", expanded=True):
    st.markdown(
        """
        **Instead of:** “Tell me about these documents.”

        **Ask:** “In the Product Engineer Internship JD, what programming languages, "
        "frameworks, and database skills are required? Include the source page.”

        ---

        **Instead of:** “Compare both documents.”

        **Ask:** “Compare the Software Engineer and Product Engineer JDs on required "
        "technical skills, responsibilities, eligibility, and work model. List common "
        "requirements and differences, with source pages.”

        ---

        **Instead of:** “What are the requirements?”

        **Ask:** “What degree, branch, graduation year, and minimum experience are "
        "required for the Software Engineer role?”

        ---
        
        **Tips**
        - Use exact words or job titles that appear in the PDFs.
        - Ask about one topic or a small set of related criteria at a time.
        - For comparisons, name the aspects you want compared.
        - If a PDF is scanned, its pages may need OCR before text search can find them.
        """
    )

question = st.text_input("Ask something about your uploaded documents:")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching documents and generating an answer..."):
                response = requests.post(
                    f"{API_URL}/query",
                    headers=SESSION_HEADERS,
                    json={"question": question},
                    timeout=180,
                )

            if response.ok:
                data = response.json()
                st.subheader("Answer")
                st.write(data.get("answer", "No answer returned."))
                st.subheader("Sources")
                st.caption(f"Retrieved {data.get('retrieved_chunks', 0)} relevant text chunks.")
                show_sources(data.get("sources", []))

                if data.get("retrieval_fallback_used"):
                    st.info(
                        "This was a broad comparison with few or no matching keywords. "
                        "The retriever sampled representative passages across each "
                        "document. For a more precise comparison, name the aspects "
                        "you want compared."
                    )
                elif data.get("retrieved_chunks", 0) == 0:
                    st.warning(
                        "The retriever found no matching text. Try a question using "
                        "specific terms from the PDF, or check whether the PDF pages "
                        "contain selectable text rather than scanned images."
                    )
                if data.get("retrieval_debug"):
                    with st.expander("Retrieval diagnostics"):
                        for match in data["retrieval_debug"]:
                            page_label = (
                                f" — Page {match['page']}"
                                if match.get("page") is not None else ""
                            )
                            fallback_label = (
                                " — representative sample"
                                if match.get("retrieval_fallback") else ""
                            )
                            st.write(
                                f"{Path(match['source']).name}{page_label} "
                                f"— similarity {match['score']:.4f}{fallback_label}"
                            )
            else:
                st.error(f"Query failed ({response.status_code}): {response.text}")
        except requests.exceptions.Timeout:
            st.error("The backend took too long to respond.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")

st.divider()
st.subheader("Knowledge Base")
status_data = get_status()
documents = status_data.get("documents", []) if status_data else []
if documents:
    st.write("Indexed documents:")
    for document in documents:
        st.write(f"📄 {document}")
    for stat in status_data.get("document_stats", []):
        if stat.get("pages_total") is not None:
            st.caption(
                f"{stat['filename']}: {stat['pages_with_text']}/"
                f"{stat['pages_total']} pages with text; "
                f"{stat['chunks_created']} chunks."
            )
else:
    st.caption("No documents currently indexed.")

if st.button("Reset Documents"):
    try:
        response = requests.post(
            f"{API_URL}/reset",
            headers=SESSION_HEADERS,
            timeout=30,
        )
        if response.ok:
            st.success("Knowledge base reset successfully.")
            st.rerun()
        else:
            st.error(f"Reset failed ({response.status_code}): {response.text}")
    except requests.exceptions.RequestException as exc:
        st.error(f"Could not reach the backend: {exc}")
