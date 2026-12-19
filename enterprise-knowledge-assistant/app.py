"""Web server for the Enterprise AI Knowledge Assistant.

Run with:  python app.py         then open http://127.0.0.1:8000
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from kb_assistant import KnowledgeAssistant

log = logging.getLogger("kb_assistant.server")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_MB = 50

app = FastAPI(title="RAG CHAT")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_kb: KnowledgeAssistant | None = None
_kb_lock = threading.Lock()


def get_kb() -> KnowledgeAssistant:
    """Create the assistant on first use (loading the transformer models takes a few seconds)."""
    global _kb
    if _kb is None:
        with _kb_lock:
            if _kb is None:
                _kb = KnowledgeAssistant()
    return _kb


def set_kb(kb: KnowledgeAssistant) -> None:  # used by tests
    global _kb
    _kb = kb


def has_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


# --------------------------------------------------------------------------- errors


@app.exception_handler(genai_errors.APIError)
def gemini_error(_: Request, exc: genai_errors.APIError):
    if exc.code == 429:
        msg = "Gemini's rate limit or quota was reached. Wait a moment and try again."
    elif exc.code in (400, 401, 403) and "key" in str(exc).lower():
        msg = "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
    elif exc.code in (500, 502, 503, 504):
        msg = "Gemini is overloaded right now. Please try again in a minute."
    else:
        msg = f"Gemini API error {exc.code}: {exc.message}"
    return JSONResponse(status_code=502, content={"detail": msg})


@app.exception_handler(TimeoutError)
def timeout_error(_: Request, exc: TimeoutError):
    return JSONResponse(status_code=504, content={"detail": "Gemini took too long to respond."})


# --------------------------------------------------------------------------- pages


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    kb = get_kb()
    s = kb.settings
    return {
        "has_key": has_key(),
        "model": s.model,
        "fallback_models": [m for m in s.fallback_models if m != s.model],
        "categories": s.categories,
        "documents": len(kb.store.list_documents()),
        "chunks": len(kb.index),
    }


# --------------------------------------------------------------------------- documents


def _doc(d) -> dict:
    return asdict(d)


@app.get("/api/documents")
def list_documents():
    return [_doc(d) for d in get_kb().store.list_documents()]


@app.post("/api/documents")
def upload_document(file: UploadFile = File(...), classify: bool = True):
    name = Path(file.filename or "document.pdf").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, f"{name} is not a PDF.")
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD_MB} MB.")
    try:
        res = get_kb().ingest_pdf(name, data, classify=classify and has_key())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # unreadable / encrypted PDF etc.
        log.exception("ingest failed for %s", name)
        raise HTTPException(400, f"Couldn't read {name}: {exc}") from exc
    return {"document": _doc(res.document), "chunks": res.num_chunks,
            "duplicate": res.duplicate, "warning": res.warning}


@app.post("/api/documents/{doc_id}/classify")
def classify_document(doc_id: str):
    kb = get_kb()
    if not kb.store.get_document(doc_id):
        raise HTTPException(404, "Document not found.")
    if not has_key():
        raise HTTPException(400, "Set GEMINI_API_KEY to classify documents.")
    kb.classify_document(doc_id)
    return _doc(kb.store.get_document(doc_id))


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    get_kb().delete_document(doc_id)
    return {"ok": True}


# --------------------------------------------------------------------------- conversations


@app.get("/api/conversations")
def list_conversations():
    return get_kb().store.list_conversations()


@app.post("/api/conversations")
def create_conversation():
    store = get_kb().store
    cid = store.create_conversation()
    return next(c for c in store.list_conversations() if c["id"] == cid)


@app.delete("/api/conversations/{cid}")
def delete_conversation(cid: str):
    get_kb().store.delete_conversation(cid)
    return {"ok": True}


@app.get("/api/conversations/{cid}/messages")
def get_messages(cid: str):
    return get_kb().store.get_messages(cid)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] = []
    categories: list[str] = []
    use_reranker: bool = True
    strict: bool = False  # True = answer only from the documents


@app.post("/api/conversations/{cid}/ask")
def ask(cid: str, body: AskBody):
    kb = get_kb()
    started = time.perf_counter()
    if not any(c["id"] == cid for c in kb.store.list_conversations()):
        raise HTTPException(404, "Conversation not found.")
    if not has_key():
        raise HTTPException(400, "Set GEMINI_API_KEY in your .env file to ask questions.")
    res = kb.ask(cid, body.question.strip(), document_ids=body.document_ids or None,
                 categories=body.categories or None, use_reranker=body.use_reranker,
                 strict=body.strict)
    return {
        "answer": res.answer.text,
        "citations": [c.to_dict() for c in res.answer.citations],
        "search_query": res.search_query,
        "model": res.answer.model,
        "sources_considered": len(res.retrieved),
        "elapsed_s": round(time.perf_counter() - started, 1),
    }


# --------------------------------------------------------------------------- search inspector


@app.get("/api/search")
def search(q: str, use_reranker: bool = True, document_ids: str = "", categories: str = ""):
    hits = get_kb().search(
        q,
        document_ids=[d for d in document_ids.split(",") if d] or None,
        categories=[c for c in categories.split(",") if c] or None,
        use_reranker=use_reranker,
    )
    return [
        {
            "filename": h.chunk.filename, "page": h.chunk.page, "category": h.chunk.category,
            "text": h.chunk.text, "dense_rank": h.dense_rank, "sparse_rank": h.sparse_rank,
            "rrf_score": h.rrf_score, "rerank_score": h.rerank_score,
        }
        for h in hits
    ]


if __name__ == "__main__":
    import uvicorn
    import webbrowser

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    host, port = os.environ.get("KB_HOST", "127.0.0.1"), int(os.environ.get("KB_PORT", "8000"))
    print("Loading search models (first start can take ~20 s)…")
    get_kb()
    url = f"http://{host}:{port}"
    print(f"\n  Knowledge Assistant is running at {url}\n  Press Ctrl+C to stop.\n")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
