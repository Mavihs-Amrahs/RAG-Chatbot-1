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
- Automatic comparison-question detection with source-aware retrieval
- Source and page attribution in answers
- FastAPI backend and Streamlit frontend
- Per-browser-session knowledge bases, so separate app sessions do not share uploaded documents
- Docker support, pytest tests, and a retrieval evaluation script

## Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S -->|HTTPS + session UUID| API[FastAPI backend]
    API --> EXT[PDF / DOCX / TXT extraction]
    EXT --> CH[Chunking + source metadata]
    CH --> EMB[Sentence Transformers]
    EMB --> IDX[FAISS vector index]
    IDX --> RET[Normal or comparison retrieval]
    RET --> LLM[Groq LLM]
    LLM --> ANS[Answer + source/page citations]
    ANS --> S
```

## How it works

1. The user uploads one or more supported documents.
2. The backend extracts text and splits it into overlapping chunks while preserving source metadata.
3. Sentence Transformers converts each chunk into a normalized embedding.
4. FAISS retrieves relevant chunks. For comparison questions (for example, "compare", "common", or "differences"), retrieval selects relevant chunks from each source document.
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

pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt -r requirements-backend.txt -r requirements-dev.txt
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

## Tests and evaluation

Install development/test requirements and run the regression suite:

```bash
pip install -r requirements-backend.txt -r requirements-dev.txt
pytest -q
```

GitHub Actions runs these tests on pushes and pull requests to `main`.

Run the retrieval benchmark:

```bash
python evaluation/run_retrieval_eval.py
```

The benchmark uses a small synthetic corpus and the labeled cases in `evaluation/dataset.json`. It reports:

- **Hit Rate@5** for single-document queries
- **MRR@5** (Mean Reciprocal Rank) for the first relevant source in the top five chunks
- **Comparison document coverage** across multi-document queries
- **P50/P95 retrieval latency** for local query embedding plus FAISS search

The script writes detailed output to `evaluation/results/latest.json`. It does not measure Groq answer correctness or end-to-end HTTP latency. Run it locally on the machine you intend to describe in your resume, and keep the hardware, Python version, test-set size, and date next to the numbers. Do not treat the synthetic benchmark as a production-quality or general-purpose accuracy claim.

## API

All user knowledge-base endpoints require an `X-Session-ID` header. The Streamlit frontend generates a random UUID for each browser session and sends it automatically.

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
X-Session-ID: 10000000-0000-4000-8000-000000000001

{
  "question": "What are the main conclusions?"
}
```

Comparison retrieval is automatic based on the wording of the question. There is no manual compare flag in the API or UI.

## Deployment

The frontend is already configured for Streamlit Community Cloud. Keep the Streamlit UI and API as separate services.

### 1. Deploy the FastAPI backend on Render

The repository includes a `render.yaml` Blueprint and a Dockerfile. The Blueprint selects Render's Standard web-service plan (1 CPU, 2 GB RAM) because the local embedding runtime is too heavy for the 512 MB free/starter plans. Render currently lists this 2 GB plan at about **US$25/month**. See [Render compute plans](https://render.com/docs/compute-plans) and [pricing](https://render.com/pricing).

1. Open [Render](https://dashboard.render.com/) and choose **New → Blueprint**.
2. Connect the GitHub repository `Mavihs-Amrahs/RAG-Chatbot-1`.
3. Render reads `render.yaml` and creates the `rag-chatbot-api` service.
4. In the service's Environment settings, add `GROQ_API_KEY` with your Groq key.
5. Wait for the Docker deploy to finish. Test the service root URL; it should return the API health message. Open `https://YOUR-API-URL/docs` to check FastAPI's interactive docs.

### 2. Point Streamlit to the API

In Streamlit Community Cloud:

1. Open the app's **Settings → Secrets**.
2. Add the API's public HTTPS URL:

```toml
API_URL = "https://YOUR-API-URL"
```

3. Save and restart/redeploy the Streamlit app if it does not restart automatically.
4. Upload two non-sensitive sample documents, ask a question, then try a comparison query.

Keep `GROQ_API_KEY` only in the backend service's environment variables. Do not put it in the frontend's Streamlit secrets.

**Lower-cost manual alternative:** AWS Lightsail currently lists a 2 GB Linux/Unix virtual server with public IPv4 for **US$12/month**. It requires you to configure Docker, updates, firewall rules, and HTTPS yourself. [AWS Lightsail pricing](https://aws.amazon.com/lightsail/pricing/).

**Important limitation:** vector indexes and session state are stored in backend memory, and uploaded files are temporary. A backend restart or redeploy clears all sessions. The in-memory session store is suitable for a portfolio demo, not persistent document storage. For a production multi-instance deployment, move session metadata and uploaded files to shared storage and use a persistent vector database or rebuild indexes from durable files.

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
- The API validates UUID session identifiers and limits each upload to five files of up to 10 MB each.
- Session IDs separate browser sessions but are not a full authentication system. Do not use this demo to store sensitive documents.

## Project structure

```text
RAG-Chatbot-1/
├── .github/workflows/tests.yml
├── backend/
│   └── main.py
├── evaluation/
│   ├── dataset.json
│   └── run_retrieval_eval.py
├── tests/
│   ├── test_api.py
│   └── test_rag_pipeline.py
├── rag_pipeline.py
├── streamlitapp.py
├── requirements.txt
├── requirements-backend.txt
├── requirements-dev.txt
├── Dockerfile
└── .env.example
```

## License

Add a license file before accepting external contributions.
