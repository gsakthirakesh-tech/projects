# Enterprise AI Knowledge Assistant

Upload PDFs, ask questions in natural language, and get answers grounded in your documents
with citations down to the page and quoted sentence.

## Features

| Feature | How it works |
|---|---|
| **Multi-PDF ingestion** | `pypdf` text extraction, page-aware sentence chunking (~1000 chars, 200 overlap). Chunks never cross pages, so every citation maps to one page. Duplicate uploads are detected by SHA-256. |
| **Hybrid search** | Dense retrieval with a bi-encoder (`all-MiniLM-L6-v2`, cosine) **plus** sparse BM25 keyword retrieval, fused with Reciprocal Rank Fusion. Dense catches paraphrases; BM25 catches exact terms, codes and names. |
| **Transformer reranking** | The top 20 fused candidates are re-scored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`) that reads the query and passage together; the best 6 go to the LLM. Toggleable in the UI to compare. |
| **Cited answers** | Retrieved chunks are sent to Gemini as numbered excerpts. Gemini returns structured JSON: an answer with `[n]` markers plus a supporting quote per source. Markers are renumbered in reading order, citations to non-existent excerpts are dropped, and each quote is checked word-for-word against the source chunk (falling back to the chunk text if it doesn't match). |
| **Document classification** | On upload, Gemini classifies each document into a configurable taxonomy using structured JSON output (category, confidence, summary, tags). Categories are usable as search filters. |
| **Conversation history** | Conversations and messages are persisted in SQLite. Follow-ups ("what about contractors?") are rewritten into standalone search queries using the history, and the last N turns are sent with the question. |

## Architecture

```
PDF ─► extract pages ─► chunk ─► embed (bi-encoder) ─► SQLite (docs, chunks, vectors)
                                       └─► Gemini classify ─► category / summary / tags

question + history ─► Gemini rewrite ─► search query
     ├─► dense top-30 (cosine)  ┐
     └─► BM25 top-30            ┴─► RRF fusion ─► top-20 ─► cross-encoder rerank ─► top-6
                                                                     │
                     Gemini (numbered excerpts → JSON, history) ◄────┘
                                     │
                       answer with [n] citations ─► saved to conversation
```

```
kb_assistant/
  config.py      settings (env-overridable)
  ingest.py      PDF extraction + chunking
  store.py       SQLite: documents, chunks, embeddings, conversations, messages
  retrieval.py   BM25, dense, RRF, cross-encoder reranker
  llm.py         Gemini: classification, query rewriting, cited answers
  assistant.py   orchestration
app.py           FastAPI server + JSON API (run: python app.py)
static/          web UI: index.html, styles.css, app.js (no build step)
cli.py           command-line interface
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put your key in .env
```

`.env`:

```
GEMINI_API_KEY=your-key-from-aistudio.google.com
```

The embedding and reranking models (~100 MB total) download from Hugging Face on first run.

## Usage

**Web UI**

```bash
python app.py
```

Your browser opens at http://127.0.0.1:8000 (first start takes ~20 s while the search models load).

- **Chat** (centre): ask questions; citation markers like `1` show the quote on hover and jump to the
  source card on click. Follow-ups use the conversation history. Copy any answer with one click.
- **Conversations** (left): every chat is saved; reopen or delete it. Each chat has its own URL (`/?c=<id>`).
- **Library** (right): drag and drop PDFs anywhere on the page; each is indexed and classified, with
  category, confidence, summary and tags. Re-classify or delete documents.
- **Search inspector** (right): runs retrieval only and shows dense rank, BM25 rank, RRF score and
  cross-encoder score for each passage.
- **Search scope** (top bar): limit answers to certain categories or documents, and toggle reranking.
- Light / dark theme toggle; works on phones and tablets (side panels become drawers).

Change the port with `KB_PORT=9000`.

**CLI**

```bash
python scripts/make_sample_pdfs.py          # optional: generate demo PDFs in samples/
python cli.py ingest "samples/*.pdf"
python cli.py docs
python cli.py search "meal reimbursement limit"
python cli.py chat
```

**Python**

```python
from kb_assistant import KnowledgeAssistant

kb = KnowledgeAssistant()
kb.ingest_pdf("policy.pdf", open("policy.pdf", "rb").read())
cid = kb.store.create_conversation()
result = kb.ask(cid, "How many remote days are allowed?")
print(result.answer.text)
for c in result.answer.citations:
    print(c.number, c.filename, c.page, c.cited_text)
```

## Configuration

All settings live in [kb_assistant/config.py](kb_assistant/config.py) and can be overridden by environment variables:

| Variable | Default | |
|---|---|---|
| `KB_MODEL` | `gemini-3.8-flash` | Gemini model (e.g. a Pro model for harder questions) |
| `KB_FALLBACK_MODELS` | `gemini-3.1-flash-lite,gemini-3.5-flash-lite` | backups when the main model is overloaded (503), over quota (429) or slow |
| `KB_HEDGE_AFTER_S` | `6` | if a model hasn't answered after this many seconds, the next one is asked in parallel and the first answer wins |
| `KB_REQUEST_TIMEOUT_S` | `45` | hard limit per model request |
| `KB_UTILITY_THINKING` / `KB_ANSWER_THINKING` | `LOW` / model default | Gemini thinking level (`MINIMAL`/`LOW`/`MEDIUM`/`HIGH`) for helper calls / answers |
| `KB_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | bi-encoder |
| `KB_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | cross-encoder |
| `KB_CHUNK_SIZE` / `KB_CHUNK_OVERLAP` | `1000` / `200` | characters |
| `KB_DENSE_TOP_K` / `KB_SPARSE_TOP_K` | `30` / `30` | candidates per retriever |
| `KB_RERANK_CANDIDATES` / `KB_FINAL_TOP_K` | `20` / `6` | rerank pool / chunks sent to Gemini |
| `KB_HISTORY_TURNS` | `6` | previous turns sent with each question |
| `KB_DATA_DIR` | `data` | SQLite location |

Get a Gemini API key at https://aistudio.google.com/apikey.

### Why answers can be slow, and what the app does about it

On the free Gemini tier, response time depends mostly on **how busy each model is**, not on how
much it thinks: in testing, the same request took 1.7 s on one model and 36 s on another, while
others returned "overloaded" (503) or "quota exceeded" (429). The app therefore:

1. skips models that failed recently (90 s cool-down; 5 min after a quota error),
2. asks the next model in parallel if the current one is slow (`KB_HEDGE_AFTER_S`),
3. uses a low thinking level for query rewriting and classification.

Each answer shows which model produced it and how long it took. For consistently fast answers,
set `KB_MODEL=gemini-3.1-flash-lite`; a paid Gemini tier also removes most 429/503 errors.

## Tests

```bash
pytest -q
```

Tests use a hashing embedder, a token-overlap reranker and a mocked Gemini client, so they run
offline and need no API key.

## Limitations / next steps

- Scanned PDFs need OCR first (e.g. `ocrmypdf`) — pages without a text layer are skipped.
- The vector index is in memory (numpy); for millions of chunks swap in FAISS, pgvector or a vector DB.
- No authentication / per-user document permissions; add these before multi-tenant use.
