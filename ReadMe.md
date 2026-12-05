# RAG Document Chat

A multi-document Retrieval-Augmented Generation (RAG) application. Upload PDF, DOCX, or TXT files, ask questions grounded in the uploaded content, and receive answers with source/page references.

**Live demo:** https://bestragchatbot.streamlit.app/  
**Repository:** https://github.com/Mavihs-Amrahs/RAG-Chatbot-1

## Features

- Multi-file upload for PDF, DOCX, and TXT documents
- Text extraction and overlapping chunking
- Local semantic embeddings using Sentence Transformers `all-MiniLM-L6-v2`
- FAISS similarity search using normalized embeddings and inner product
- Groq-powered answer generation through the OpenAI-compatible client
- Automatic detection of comparison questions, with retrieval across each uploaded source
- Source and page attribution in answers
- FastAPI backend and Streamlit frontend
- Per-browser-session knowledge bases, so separate app sessions do not share uploaded documents
- Docker support and pytest test suite

## Architecture

```text
Browser
  |
  v
Streamlit UI
  |  X-Session-ID header
  v
FastAPI API
  |
  +--> PDF / DOCX / TXT extraction
  +--> Chunking with overlap
  +--> Sentence Transformers embeddings
  +--> FAISS retrieval
  +--> Groq LLM answer generation
  |
  v
Answer + source/page references
```

## How it works

1. The user uploads one or more supported documents.
2. The backend extracts text and splits it into overlapping chunks while preserving source metadata.
3. Sentence Transformers converts each chunk into a normalized embedding.
4. FAISS retrieves relevant chunks. For comparison questions (for example, "compare", "common", or "differences"), the retriever selects relevant chunks from each source document.
5. The retrieved context is passed to Groq with instructions to answer only from the uploaded documents.
6. The UI displays the answer and source/page references.

## Run locally

### Requirements

- Python 3.10+
- A Groq API key

### Setup

```bash
git clone https://github.com/Mavihs-Amrahs/RAG-Chatbot-1.git
cd RAG-Chatbot-1

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

Start the API in terminal 1:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

Start Streamlit in terminal 2:

```bash
streamlit run streamlitapp.py
```

The Streamlit app uses `http://127.0.0.1:8001` by default. To use a separately hosted API, set `API_URL` to its HTTPS base URL. In Streamlit Community Cloud, add `API_URL` to App settings → Secrets.

## Run tests

```bash
pytest -q
```

The tests cover text splitting, source metadata, comparison-question detection, source deduplication, and API session isolation. They are regression tests; they do not by themselves measure answer quality or retrieval accuracy.

## API

All user knowledge-base endpoints require an `X-Session-ID` header. The Streamlit frontend creates and sends a random session ID automatically.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API health |
| GET | `/status` | Current session's indexed-document status |
| POST | `/upload` | Index uploaded files |
| POST | `/query` | Ask a question |
| POST | `/reset` | Clear only the current session's knowledge base |

Example query:

```http
POST /query
Content-Type: application/json
X-Session-ID: a-random-session-id

{
  "question": "What are the main conclusions?"
}
```

Comparison retrieval is automatic based on the wording of the question. There is no manual compare flag in the API or UI.

## Deployment notes

The Streamlit frontend and FastAPI backend are separate services:

- Deploy `streamlitapp.py` to Streamlit Community Cloud.
- Deploy the Dockerized FastAPI backend using `Dockerfile`.
- Set `GROQ_API_KEY` as a backend environment variable.
- Set `API_URL` in Streamlit secrets to the backend's public HTTPS URL.

**Important limitation:** the current vector indexes and session state are stored in backend memory, and uploaded files are temporary. A backend restart or redeploy clears all sessions. This is suitable for a demo, not persistent document storage. For a production multi-instance deployment, move session metadata and uploaded files to shared storage and use a persistent vector database or rebuild indexes from durable files.

## Configuration

| Setting | Default | Description |
|---|---:|---|
| Embedding model | `all-MiniLM-L6-v2` | Local sentence embedding model |
| Groq model | `openai/gpt-oss-20b` | Generation model |
| Chunk size | `500` characters | Maximum chunk length |
| Chunk overlap | `100` characters | Repeated context between adjacent chunks |
| Top K | `5` | Retrieved chunks for regular questions |
| Comparison chunks | `6` per document | Retrieved chunks per source for comparison |

## Security

- Do not commit `.env`, API keys, uploaded user documents, or Streamlit secrets.
- Use synthetic or public documents in screenshots and demos.
- The session ID separates browser sessions but is not a full authentication system. Do not use this demo to store sensitive documents.

## Project structure

```text
RAG-Chatbot-1/
├── backend/
│   └── main.py
├── tests/
│   ├── test_api.py
│   └── test_rag_pipeline.py
├── rag_pipeline.py
├── streamlitapp.py
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## License

Add a license file before accepting external contributions.
