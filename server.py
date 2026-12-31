"""
server.py - FastAPI + LangServe Backend for Smart Contract Assistant

This module handles:
  1. Document ingestion (PDF/DOCX → text → chunks → embeddings → FAISS)
  2. RAG chain definition (retrieval + LLM answer generation with citations)
  3. Exposing the chain as a REST microservice via LangServe

LLM / Embeddings backend:
  - Ollama is tried first for chat and embeddings
  - Configured OpenAI-compatible services are fallbacks when available
"""

import logging
import os
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

# ── Environment (load .env BEFORE importing modules that may read it) ─────────
from dotenv import load_dotenv

load_dotenv()

import gradio as gr
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langserve import add_routes

# ── LangChain core ────────────────────────────────────────────────────────────
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import SecretStr

# ── LangChain community / OpenAI-compatible API ───────────────────────────────
from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import APIConnectionError, APITimeoutError, NotFoundError

from client_ui import build_ui

logger = logging.getLogger(__name__)

EMBEDDING_FAILURES = (
    APIConnectionError,
    APITimeoutError,
    NotFoundError,
    RuntimeError,
    ConnectionError,
    OSError,
)

try:
    import httpx
except ImportError:
    pass
else:
    EMBEDDING_FAILURES += (httpx.ConnectError,)

try:
    from ollama import ResponseError
except ImportError:
    pass
else:
    EMBEDDING_FAILURES += (ResponseError,)

# ─────────────────────────────────────────────────────────────────────────────
# Ollama-first backend configuration; APIs are used as fallbacks
# ─────────────────────────────────────────────────────────────────────────────
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_BASE_URL = (os.getenv("AI_BASE_URL") or "https://api.openai.com/v1").strip()
AI_CHAT_MODEL = (
    os.getenv("AI_CHAT_MODEL") or "openai/gpt-oss-120b"
).strip()
AI_EMBEDDING_MODEL = os.getenv("AI_EMBEDDING_MODEL") or "text-embedding-3-small"
AI_EMBEDDINGS_BASE_URL = os.getenv("AI_EMBEDDINGS_BASE_URL", "").strip()
AI_EMBEDDINGS_API_KEY = os.getenv("AI_EMBEDDINGS_API_KEY", "").strip()
# Some providers reject large batches, so keep this configurable
AI_EMBEDDINGS_BATCH_SIZE = int(os.getenv("AI_EMBEDDINGS_BATCH_SIZE") or 64)

# Ollama connection settings (override via env vars if needed)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:latest")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OLLAMA_LLM_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_LLM_TIMEOUT_SECONDS", "120")
)
OLLAMA_EMBED_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_EMBED_TIMEOUT_SECONDS", "15")
)
LOCAL_EMBEDDING_MODEL = (
    os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    or "sentence-transformers/all-MiniLM-L6-v2"
)

print(
    f"Using Ollama first ({OLLAMA_LLM_MODEL} for chat, "
    f"{OLLAMA_EMBED_MODEL} for embeddings) at {OLLAMA_BASE_URL}."
)
if not AI_API_KEY:
    print("No AI_API_KEY found; cloud chat fallback is disabled.")
if not (AI_EMBEDDINGS_BASE_URL and AI_EMBEDDINGS_API_KEY):
    print(
        "No configured embeddings API fallback; local embeddings will be used "
        "if Ollama embeddings are unavailable."
    )


def _build_ollama_llm(temperature: int = 0):
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=OLLAMA_NUM_CTX,
        client_kwargs={"timeout": OLLAMA_LLM_TIMEOUT_SECONDS},
        async_client_kwargs={"timeout": OLLAMA_LLM_TIMEOUT_SECONDS},
    )


def _build_api_llm(temperature: int = 0) -> Optional[ChatOpenAI]:
    if not AI_API_KEY:
        return None
    return ChatOpenAI(
        model=AI_CHAT_MODEL,
        temperature=temperature,
        api_key=SecretStr(AI_API_KEY),
        base_url=AI_BASE_URL,
        timeout=60.0,
        max_retries=1,
    )


def get_llm(temperature: int = 0):
    """Return Ollama as the primary chat model with an optional API fallback."""
    api_fallback = _build_api_llm(temperature)
    try:
        ollama_llm = _build_ollama_llm(temperature)
    except ImportError as exc:
        if api_fallback is not None:
            logger.warning(
                "langchain-ollama is unavailable; using the configured chat API."
            )
            return api_fallback
        raise RuntimeError(
            "langchain-ollama is not installed. Run: pip install langchain-ollama"
        ) from exc

    if api_fallback is None:
        return ollama_llm
    return ollama_llm.with_fallbacks([api_fallback])


def invoke_llm_chain(
    prompt: ChatPromptTemplate, inputs: dict, temperature: int = 0
) -> Tuple[str, str]:
    """Run Ollama first, then the configured API, and report the backend used."""
    primary_error = None
    try:
        ollama_llm = _build_ollama_llm(temperature)
        chain = prompt | ollama_llm | StrOutputParser()
        return chain.invoke(inputs), f"ollama/{OLLAMA_LLM_MODEL}"
    except Exception as exc:
        primary_error = exc
        logger.warning(
            "Primary Ollama LLM failed (%s: %s); trying API fallback.",
            type(exc).__name__,
            exc,
        )

    try:
        api_llm = _build_api_llm(temperature)
    except Exception as api_error:
        logger.exception("Could not configure the chat API fallback")
        raise RuntimeError(
            f"Ollama failed ({type(primary_error).__name__}: {primary_error}); "
            f"API fallback ({AI_CHAT_MODEL}) could not be configured "
            f"({type(api_error).__name__}: {api_error})."
        ) from api_error

    if api_llm is None:
        raise RuntimeError(
            f"Ollama failed ({type(primary_error).__name__}: {primary_error}); "
            "API fallback is disabled because AI_API_KEY is not configured."
        ) from primary_error

    try:
        chain = prompt | api_llm | StrOutputParser()
        return chain.invoke(inputs), f"api/{AI_CHAT_MODEL}"
    except Exception as api_error:
        logger.exception("Configured chat API fallback also failed")
        raise RuntimeError(
            f"Ollama failed ({type(primary_error).__name__}: {primary_error}); "
            f"API fallback ({AI_CHAT_MODEL}) also failed "
            f"({type(api_error).__name__}: {api_error})."
        ) from api_error


def get_embeddings():
    """
    Return Ollama embeddings as the primary embeddings model.
    """
    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "langchain-ollama is not installed. Run: pip install langchain-ollama"
        ) from exc
    return OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        client_kwargs={"timeout": OLLAMA_EMBED_TIMEOUT_SECONDS},
    )


def get_api_embeddings():
    """Return the configured embeddings API model, if credentials are available."""
    if not AI_EMBEDDINGS_BASE_URL:
        raise RuntimeError("AI_EMBEDDINGS_BASE_URL must be set for API embeddings.")
    if not AI_EMBEDDINGS_API_KEY:
        raise RuntimeError("AI_EMBEDDINGS_API_KEY must be set for API embeddings.")
    return OpenAIEmbeddings(
        model=AI_EMBEDDING_MODEL,
        api_key=SecretStr(AI_EMBEDDINGS_API_KEY),
        base_url=AI_EMBEDDINGS_BASE_URL,
        check_embedding_ctx_length=False,
        chunk_size=AI_EMBEDDINGS_BATCH_SIZE,
    )


@lru_cache(maxsize=1)
def get_local_embeddings():
    """Lazily load and cache the optional local Hugging Face embedding model."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL)


# ─────────────────────────────────────────────────────────────────────────────
# Global in-memory store: maps session_id → retriever + chunks
# In production you'd persist these, but local workshop scope keeps it simple.
# ─────────────────────────────────────────────────────────────────────────────
SESSIONS: dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Contract Assistant API",
    description="RAG pipeline for PDF/DOCX Q&A with source citations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# GET /health  –  Show which backend is active
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Report the primary backend and configured fallback availability."""
    return {
        "status": "ok",
        "backend": "ollama-first",
        "llm": OLLAMA_LLM_MODEL,
        "llm_fallback": AI_CHAT_MODEL if AI_API_KEY else None,
        "ollama_num_ctx": OLLAMA_NUM_CTX,
        "embeddings": OLLAMA_EMBED_MODEL,
        "embeddings_configured": bool(
            AI_EMBEDDINGS_BASE_URL and AI_EMBEDDINGS_API_KEY
        ),
        "ollama_url": OLLAMA_BASE_URL,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers: load, chunk, index, format
# ─────────────────────────────────────────────────────────────────────────────
def load_document(file_path: str) -> List:
    """
    Choose the correct LangChain loader based on file extension.
    - PDF  → PyMuPDFLoader  (fast, preserves page metadata)
    - DOCX → Docx2txtLoader (simple text extraction)
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


def chunk_documents(docs: List) -> List:
    """
    Split long documents into overlapping chunks.
    - chunk_size=1000   → roughly a paragraph
    - chunk_overlap=200 → preserves context across chunk boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vector_store(chunks: List) -> Tuple[FAISS, str, bool]:
    """Embed every chunk and return the index, backend name, and fallback status."""
    primary_backend = f"ollama/{OLLAMA_EMBED_MODEL}"
    try:
        vectorstore = FAISS.from_documents(chunks, get_embeddings())
    except EMBEDDING_FAILURES as primary_error:
        logger.warning(
            "Primary Ollama embeddings failed (%s: %s); trying configured "
            "embeddings API if available.",
            type(primary_error).__name__,
            primary_error,
        )
        api_error = None
        if AI_EMBEDDINGS_BASE_URL and AI_EMBEDDINGS_API_KEY:
            try:
                vectorstore = FAISS.from_documents(chunks, get_api_embeddings())
            except EMBEDDING_FAILURES as exc:
                api_error = exc
                logger.warning(
                    "Configured embeddings API fallback failed (%s: %s); "
                    "trying local embeddings.",
                    type(exc).__name__,
                    exc,
                )
            else:
                return vectorstore, "openai-compatible", True

        try:
            local_embeddings = get_local_embeddings()
        except ImportError as fallback_error:
            api_failure = (
                f" Configured embeddings API also failed: "
                f"{type(api_error).__name__}: {api_error}."
                if api_error is not None
                else ""
            )
            raise RuntimeError(
                f"Primary Ollama embeddings failed: {type(primary_error).__name__}: "
                f"{primary_error}.{api_failure} To enable local embeddings, install "
                "`langchain-huggingface` and `sentence-transformers` "
                "(pip install langchain-huggingface sentence-transformers)."
            ) from fallback_error

        vectorstore = FAISS.from_documents(chunks, local_embeddings)
        return vectorstore, f"local/{LOCAL_EMBEDDING_MODEL}", True

    return vectorstore, primary_backend, False


def format_docs(docs: List) -> str:
    """Combine retrieved chunks into one block, labeled for citations."""
    parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "uploaded document")
        page = doc.metadata.get("page")
        # PyMuPDF pages are 0-based; DOCX files have no page numbers
        label = f" | Page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[Chunk {i + 1} | {source}{label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def get_session(session_id) -> dict:
    """Return the session data or raise 404."""
    if not session_id or session_id not in SESSIONS:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a document first.",
        )
    return SESSIONS[session_id]


# ─────────────────────────────────────────────────────────────────────────────
# POST /ingest  –  Upload a file, embed it, store it in the session map
# Defined with `def` (not `async def`) so blocking work runs in a threadpool
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/ingest")
def ingest(file: UploadFile = File(...)):
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=400, detail="Only PDF and DOCX files are supported."
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(file.file.read())

        docs = load_document(tmp_path)
        for doc in docs:
            doc.metadata["source"] = filename  # cite the real name, not the temp path

        chunks = chunk_documents(docs)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found (scanned PDF?). Run OCR first.",
            )

        vectorstore, embeddings_backend, embeddings_fallback_used = (
            build_vector_store(chunks)
        )

        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = {
            "chunks": chunks,
            "retriever": vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4},
            ),
        }

        message = "Document ingested successfully."
        if embeddings_fallback_used:
            if embeddings_backend.startswith("local/"):
                message += (
                    " The primary Ollama embeddings service was unavailable; "
                    f"the local fallback model ({LOCAL_EMBEDDING_MODEL}) was used."
                )
            else:
                message += (
                    " The primary Ollama embeddings service was unavailable; "
                    "the configured embeddings API was used."
                )

        return {
            "session_id": session_id,
            "chunks_indexed": len(chunks),
            "backend": "ollama-first",
            "message": message,
            "embeddings_backend": embeddings_backend,
            "embeddings_fallback_used": embeddings_fallback_used,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document ingestion failed for %r", filename)
        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful legal/contract assistant.
Answer ONLY using the context provided below — never hallucinate.
Always end your answer with a "Sources:" section listing the page numbers
or chunk excerpts you used. If the context doesn't contain the answer, say so.

Context:
{context}
""",
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_template("""
You are a legal contract analyst.

Provide a structured summary with:

1. Executive Summary (short overview)
2. Key Clauses (bullet points)
3. Potential Risks
4. Important Dates / Financial Terms

Document:
{document_text}
""")


# ─────────────────────────────────────────────────────────────────────────────
# POST /ask  –  Answer a question given a session_id and optional chat history
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/ask")
def ask(payload: dict):
    """
    Expected JSON body:
    {
        "session_id":   "<uuid returned by /ingest>",
        "question":     "What is the termination clause?",
        "chat_history": [{"role": "human", "content": "..."}, ...]   # optional
    }
    """
    session_id = payload.get("session_id")
    session = get_session(session_id)

    question = (payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    chat_history = []
    for msg in payload.get("chat_history") or []:
        message_class = HumanMessage if msg["role"] == "human" else AIMessage
        chat_history.append(message_class(content=msg["content"]))

    try:
        docs = session["retriever"].invoke(question)
        answer, llm_backend = invoke_llm_chain(
            RAG_PROMPT,
            {
                "context": format_docs(docs),
                "question": question,
                "chat_history": chat_history,
            },
            temperature=0,
        )
    except Exception as exc:
        logger.exception("Question answering failed")
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc

    return {
        "answer": answer,
        "session_id": session_id,
        "llm_backend": llm_backend,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /summarize  –  Structured summary of the document
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/summarize")
def summarize(payload: dict):
    """Expected JSON body: {"session_id": "<uuid returned by /ingest>"}"""
    chunks = get_session(payload.get("session_id"))["chunks"]

    # For long documents, sample up to 20 chunks spread across the whole file
    max_chunks = 20
    if len(chunks) > max_chunks:
        step = (len(chunks) - 1) / (max_chunks - 1)
        chunks = [chunks[round(i * step)] for i in range(max_chunks)]

    full_text = "\n\n".join(chunk.page_content for chunk in chunks)

    try:
        summary, llm_backend = invoke_llm_chain(
            SUMMARY_PROMPT,
            {"document_text": full_text},
            temperature=0,
        )
    except Exception as exc:
        logger.exception("Summarization failed")
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc

    return {"summary": summary, "llm_backend": llm_backend}


# ─────────────────────────────────────────────────────────────────────────────
# LangServe route: simple stateless chain at /chain/playground
# For full session-aware RAG, use the /ask endpoint above.
# ─────────────────────────────────────────────────────────────────────────────
_demo_prompt = ChatPromptTemplate.from_template(
    "Answer the following contract question concisely:\n\n{question}"
)
_demo_chain = _demo_prompt | get_llm(temperature=0) | StrOutputParser()

add_routes(app, _demo_chain, path="/chain")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point (Gradio UI is mounted last so it doesn't shadow the API routes)
# ─────────────────────────────────────────────────────────────────────────────
app = gr.mount_gradio_app(app, build_ui(), path="/")

if __name__ == "__main__":
    import uvicorn

    # One server on port 8000 serves both the UI and the API
    uvicorn.run(app, host="0.0.0.0", port=8000)