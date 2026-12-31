# 📄 Smart Contract Summary & Q&A Assistant

A session-aware RAG (Retrieval-Augmented Generation) application for uploading PDF/DOCX contracts, generating structured summaries, and asking questions with cited, document-grounded answers.

**Tech stack:** LangChain · FastAPI · LangServe · FAISS · Gradio · Ollama · OpenAI-compatible APIs (e.g. Groq) · Docker · GitHub Actions

> ⚠️ For educational purposes only. This is not legal advice.

---

## 🚀 Features

- Upload PDF or DOCX contracts (scanned PDFs need OCR first)
- Semantic search over a FAISS index (top 4 chunks)
- Conversational Q&A with chat history
- Structured summaries: executive summary, key clauses, risks, dates and financial terms
- Source citations (file name, chunk, and page number for PDFs)
- Ollama-first backend with fallbacks:
  - **Chat:** Ollama → OpenAI-compatible API
  - **Embeddings:** Ollama → OpenAI-compatible API → local `sentence-transformers` model
- One server on port 8000 for both the UI and the API

---

## 📂 Project Structure

```
.
├── server.py              # FastAPI app: RAG pipeline, API, mounted Gradio UI
├── client_ui.py           # Gradio UI (calls the API over HTTP)
├── Dockerfile             # Python 3.11 image, dependencies installed with uv
├── docker-compose.yml     # Container orchestration
├── requirements.txt
├── .env.example           # Environment template
├── .dockerignore
├── .github/workflows/ci.yml
├── README.Docker.md
└── README.md
```

---

## ⚙️ Setup

### 1. Clone and configure

```bash
git clone https://github.com/georgesamer/smart-contract-rag-assistant.git
cd smart-contract-rag-assistant
cp .env.example .env
```

On Windows PowerShell, `cp` works as well.

In `.env`, replace the placeholder `AI_API_KEY` with your Groq key, or leave it empty to disable the cloud chat fallback. Never commit `.env`.

### 2. Prepare Ollama (primary backend)

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
ollama serve
```

For Docker to reach Ollama on the host, Ollama may need to listen on all interfaces by setting `OLLAMA_HOST=0.0.0.0:11434` and restarting it. This also exposes Ollama to your network, so keep your firewall enabled.

To keep models on another drive, set `OLLAMA_MODELS` (e.g. `D:\.ollama\models`) before starting Ollama.

---

## 🐳 Run with Docker

Before the first run, edit the cache volume in `docker-compose.yml`. It currently points to a Windows path:

```yaml
volumes:
  - D:/hf_cache/sentence_transformers:/tmp/.cache/sentence_transformers
```

Change the left side to a folder on your machine that the container can write to, or remove the `volumes` block. Without it the app still works, but a downloaded model is lost when the container is recreated.

Then start the app:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Web UI | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| LangServe playground | http://localhost:8000/chain/playground |
| Health | http://localhost:8000/health |

For the embeddings API fallback inside Docker, set `AI_EMBEDDINGS_BASE_URL_DOCKER=http://host.docker.internal:11434/v1` in `.env`. A `localhost` URL points to the container itself.

The image runs as a non-root user, with `HOME` and model caches redirected to the writable `/tmp` directory. The container runs on CPU.

---

## 🛠 Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
python server.py
```

Open http://localhost:8000. A second terminal is not needed. `python client_ui.py` is only for running a separate UI on port 7860 while the server is running.

To use an already downloaded embedding model offline (PowerShell):

```powershell
$env:SENTENCE_TRANSFORMERS_HOME="D:\hf_cache\sentence_transformers"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
python server.py
```

---

## 🔧 Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `AI_API_KEY` | empty | Enables the chat API fallback |
| `AI_BASE_URL` | `https://api.openai.com/v1` | Chat API endpoint (`.env.example` uses Groq) |
| `AI_CHAT_MODEL` | `openai/gpt-oss-120b` | Fallback chat model (`.env.example` uses `llama-3.3-70b-versatile`) |
| `AI_EMBEDDINGS_BASE_URL` | empty | Embeddings API endpoint |
| `AI_EMBEDDINGS_API_KEY` | empty | Embeddings API key |
| `AI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings API model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address (Compose uses `host.docker.internal`) |

Groq does not provide embeddings, so the embeddings fallback is configured separately.

**Local runs only** (not passed to the container by the current Compose file):

| Variable | Default |
|---|---|
| `OLLAMA_LLM_MODEL` | `llama3.1:latest` |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` |
| `OLLAMA_NUM_CTX` | `8192` |
| `OLLAMA_LLM_TIMEOUT_SECONDS` | `120` |
| `OLLAMA_EMBED_TIMEOUT_SECONDS` | `15` |
| `LOCAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `AI_EMBEDDINGS_BATCH_SIZE` | `64` |
| `SERVER_URL` | `http://localhost:8000` |
| `INGEST_TIMEOUT_SECONDS` | `600` |

---

## 🧠 Architecture

```
Browser ──► :8000  FastAPI
                    ├── /            Gradio UI
                    ├── /ingest      load → chunk (1000/200) → embed → FAISS
                    ├── /ask         retrieve top 4 → grounded prompt → answer
                    ├── /summarize   structured analysis
                    └── /chain       LangServe demo
                          │
                          ├──► Ollama (primary)
                          └──► API / local model (fallbacks)
```

## 🔎 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ingest` | POST | Upload a document and get a `session_id` |
| `/ask` | POST | Ask a question (`session_id`, `question`, optional `chat_history`) |
| `/summarize` | POST | Summarize the document (`session_id`) |
| `/health` | GET | Show the configured backends (not a live connectivity check) |
| `/chain/playground` | GET | Test a simple chain without document retrieval |
| `/docs` | GET | Swagger documentation |

---

## ✅ Continuous Integration

GitHub Actions runs on pushes and pull requests to `main`:

- Fails if `.env` is tracked by Git
- Syntax-checks `server.py` and `client_ui.py`
- Runs Ruff for critical errors (`E9,F63,F7,F82`)
- Validates `docker-compose.yml`

---

## 🩺 Troubleshooting

| Problem | Fix |
|---|---|
| `[Errno 101] Network is unreachable` in Docker | Make sure Ollama is running and reachable from the container |
| `PermissionError: '/nonexistent'` | Recreate the container: `docker compose up --build --force-recreate` |
| A file is missing from the upload dialog | Change the dialog's file type filter |
| "No extractable text found" | The PDF is likely scanned; run OCR first |

---

## 📊 Evaluation

Informal test on a sample legal contract (10–20 pages) with three questions: termination clause, payment terms, and governing law.

| Metric | Observation |
|---|---|
| Retrieval quality | Relevant clauses retrieved in most cases |
| Faithfulness | No invented external facts observed |
| Citation accuracy | Correct page references returned |
| Latency | About 2–5 seconds with the AI API backend |
| Summarization | Clear clause extraction and risk identification |

---

## ⚠️ Limitations

- Sessions are held in memory and are lost when the server restarts
- Summaries of long documents use up to 20 chunks sampled across the file, so details can be missed
- DOCX citations have no page numbers
- Large documents take longer to embed
- The Docker image includes CUDA packages from PyTorch although it runs on CPU

## 🗺️ Roadmap

- Switch to CPU-only PyTorch to shrink the image
- Add Docker build, smoke test and GHCR publishing to CI
