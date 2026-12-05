# RAG Document Chat

A multi-document Retrieval-Augmented Generation (RAG) app. Upload PDF, DOCX, or TXT files, ask questions grounded in uploaded content, and receive answers with source/page references.

**Live frontend:** https://rag-chatbot-1.streamlit.app/  
**Repository:** https://github.com/Mavihs-Amrahs/RAG-Chatbot-1

## Features

- Multi-file PDF, DOCX, and TXT upload
- Text extraction and overlapping chunking
- Lightweight TF-IDF sparse vectorization with cosine-similarity retrieval
- Groq-powered answer generation using the OpenAI-compatible client
- Automatic comparison-question detection and source-aware retrieval
- Source and page citations
- FastAPI backend with Streamlit frontend
- Per-browser-session temporary knowledge bases
- Docker deployment and automated pytest suite

## Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S -->|HTTPS + session UUID| API[FastAPI backend]
    API --> EXT[PDF / DOCX / TXT extraction]
    EXT --> CH[Chunking + source metadata]
    CH --> TF[TF-IDF sparse vectors]
    TF --> RET[Cosine-similarity retrieval]
    RET --> CMP{Comparison question?}
    CMP -->|No| TOP[Global top-k chunks]
    CMP -->|Yes| DOC[Top chunks per source]
    TOP --> LLM[Groq LLM]
    DOC --> LLM
    LLM --> ANS[Answer + source/page citations]
    ANS --> S
```

## How it works

1. Upload one or more documents.
2. The backend extracts text and splits it into overlapping chunks while preserving source metadata.
3. A TF-IDF vectorizer converts chunks into sparse term-weighted vectors.
4. Cosine similarity ranks chunks against the user's question.
5. For comparison questions, retrieval selects relevant chunks separately from each uploaded source.
6. Groq generates an answer from the retrieved context only.
7. The UI displays the answer and its document/page references.

**Retrieval trade-off:** TF-IDF is lightweight and deploys on small free instances, but it is lexical rather than semantic. It can miss relevant passages when the question uses synonyms or wording that does not appear in the documents. The benchmark is included to measure this behavior rather than assume it works well.

## Application walkthrough

The screenshots below show the user-facing workflow, from uploading documents to checking the evidence behind a generated answer. Comparison retrieval is automatic: ask a question such as "compare both documents" or "what do they have in common?"—there is no manual Compare checkbox.

### 1. Upload and index documents

Select PDF, DOCX, or TXT files and click **Index Documents**. The FastAPI backend extracts selectable text, splits it into overlapping chunks, builds the TF-IDF index, and associates each chunk with its source document and page where available.

![Upload documents and start indexing](docs/screenshots/01-upload-and-index.webp)

*Note: this interface capture predates the free-tier optimization and still displays the earlier FAISS caption. The current free-hosted backend uses TF-IDF retrieval to reduce memory usage.*

### 2. Review the knowledge base

The Knowledge Base section lists the documents indexed in the current browser session. **Reset Documents** clears that session's temporary index.

![Documents currently indexed in the knowledge base](docs/screenshots/02-knowledge-base.webp)

### 3. Ask a cross-document question

Enter a natural-language question in the chat. When the wording signals a comparison—such as "compare", "both", "common", or "differences"—the retriever selects relevant chunks from each source document so one longer document is less likely to dominate the comparison.

### 4. Read the comparison answer

The example below shows a side-by-side comparison of two uploaded job descriptions, organized by aspects such as audience and key focus.

![Example answer comparing two uploaded documents](docs/screenshots/03-comparison-answer.webp)

### 5. Verify the sources

The answer is accompanied by source filenames and page references. These references help readers trace statements back to the uploaded PDFs.

![Source filenames and page citations for the answer](docs/screenshots/04-source-citations.webp)

*These are example screenshots from a project run using two sample PDFs. They demonstrate the UI workflow and source presentation; the comparison output was captured before the retrieval engine was changed from FAISS to TF-IDF for free-tier hosting. Page counts, chunk counts, retrieved content, and latency vary with the uploaded files and current deployment.*

## Run locally

Requirements: Python 3.10+ and a Groq API key.

```bash
git clone https://github.com/Mavihs-Amrahs/RAG-Chatbot-1.git
cd RAG-Chatbot-1

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt -r requirements-backend.txt -r requirements-dev.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

Run the backend in terminal 1:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

Run the frontend in terminal 2:

```bash
streamlit run streamlitapp.py
```

The local frontend defaults to `http://127.0.0.1:8001`. For a hosted backend, set `API_URL` in Streamlit Community Cloud secrets.

## No-card deployment

This repository is configured for Render's Free web-service tier. Render's official documentation says its free web services and Docker deployments do not require a credit card. Free services have 512 MB RAM, sleep after 15 minutes without inbound traffic, and may restart; uploaded files and in-memory indexes are not persistent.

### 1. Deploy the FastAPI backend

1. Open [Render Dashboard](https://dashboard.render.com/).
2. Choose **New → Blueprint**.
3. Connect this GitHub repository.
4. Render reads `render.yaml` and creates `rag-chatbot-api` using the free plan.
5. Add `GROQ_API_KEY` under the service's Environment settings.
6. Deploy and test the generated service URL. Open `https://YOUR-API-URL/docs` to inspect the API.

### 2. Connect the Streamlit frontend

1. Open the existing app at [Streamlit Community Cloud](https://bestragchatbot.streamlit.app/).
2. Go to **Settings → Secrets**.
3. Add:

```toml
API_URL = "https://YOUR-RENDER-SERVICE.onrender.com"
```

4. Save and restart the Streamlit app.
5. Test with two public or synthetic documents.

Keep `GROQ_API_KEY` only in the Render backend environment variables. Do not put it in the frontend secrets.

### Free-tier limitations

- Render can take around a minute to wake after the service sleeps.
- The free instance can restart at any time.
- In-memory indexes and uploaded files are cleared after restart/sleep/redeploy.
- The session ID separates browser sessions but is not authentication.
- This configuration is for a portfolio demo, not sensitive or persistent document storage.

Sources: [Render free instances](https://render.com/docs/free), [Render first deploy](https://render.com/docs/your-first-deploy).

## Tests and evaluation

Run the tests:

```bash
pytest -q
```

GitHub Actions also runs them on pushes and pull requests.

Run the retrieval benchmark:

```bash
python evaluation/run_retrieval_eval.py
```

It uses a 25-question labeled dataset and a small synthetic corpus. It reports:

- **Hit Rate@5** — whether an expected source appears in the top five results
- **MRR@5** — rank of the first relevant source
- **Comparison document coverage** — how many expected sources are retrieved for comparison questions
- **P50/P95 retrieval latency** — local TF-IDF vectorization and sparse cosine similarity, excluding Groq generation and HTTP overhead

Output is written to `evaluation/results/latest.json`. The synthetic corpus is small; do not present its metrics as production accuracy. Add manually reviewed test documents and questions before using the results as a serious resume claim.

## API

All knowledge-base endpoints require an `X-Session-ID` UUID header. The Streamlit app generates a random session ID and sends it automatically.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API health |
| GET | `/status` | Current session's index status |
| POST | `/upload` | Index uploaded files |
| POST | `/query` | Ask a question |
| POST | `/reset` | Clear only the current session |

Comparison retrieval is automatic; there is no manual compare flag or checkbox.

## Project structure

```text
RAG-Chatbot-1/
├── .github/workflows/tests.yml
├── backend/
│   └── main.py
├── docs/
│   └── screenshots/
│       ├── 01-upload-and-index.webp
│       ├── 02-knowledge-base.webp
│       ├── 03-comparison-answer.webp
│       └── 04-source-citations.webp
├── evaluation/
│   ├── dataset.json
│   └── run_retrieval_eval.py
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   └── test_rag_pipeline.py
├── rag_pipeline.py
├── streamlitapp.py
├── requirements.txt
├── requirements-backend.txt
├── requirements-dev.txt
├── Dockerfile
├── render.yaml
└── README.md
```

## Security

- Never commit `.env`, API keys, uploaded documents, or Streamlit secrets.
- Uploads are limited to five files per request and 10 MB per file.
- Use public or synthetic documents for a public demo.
