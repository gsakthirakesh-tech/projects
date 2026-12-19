"""SQLite persistence for documents, chunks, embeddings and conversation history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL UNIQUE,
    num_pages   INTEGER NOT NULL,
    category    TEXT,
    confidence  REAL,
    summary     TEXT,
    tags        TEXT,               -- JSON list
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INTEGER NOT NULL,
    position    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB NOT NULL      -- float32, L2-normalised
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    citations       TEXT,          -- JSON list, assistant messages only
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Document:
    id: str
    filename: str
    sha256: str
    num_pages: int
    category: str | None
    confidence: float | None
    summary: str | None
    tags: list[str]
    created_at: str


@dataclass
class StoredChunk:
    id: int
    document_id: str
    filename: str
    category: str | None
    page: int
    position: int
    text: str


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------------- documents ----------------

    def find_by_hash(self, sha256: str) -> Document | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return self._doc(row) if row else None

    def add_document(
        self,
        filename: str,
        sha256: str,
        num_pages: int,
        chunks: list[tuple[int, int, str]],
        embeddings: np.ndarray,
        category: str | None = None,
        confidence: float | None = None,
        summary: str | None = None,
        tags: list[str] | None = None,
    ) -> Document:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        doc_id = uuid.uuid4().hex
        with self._conn() as c:
            c.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (doc_id, filename, sha256, num_pages, category, confidence, summary,
                 json.dumps(tags or []), _now()),
            )
            c.executemany(
                "INSERT INTO chunks (document_id, page, position, text, embedding) VALUES (?,?,?,?,?)",
                [
                    (doc_id, page, pos, text, np.asarray(emb, dtype=np.float32).tobytes())
                    for (page, pos, text), emb in zip(chunks, embeddings)
                ],
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def update_classification(self, doc_id: str, category: str, confidence: float,
                              summary: str, tags: list[str]) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE documents SET category=?, confidence=?, summary=?, tags=? WHERE id=?",
                (category, confidence, summary, json.dumps(tags), doc_id),
            )

    def get_document(self, doc_id: str) -> Document | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._doc(row) if row else None

    def list_documents(self) -> list[Document]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [self._doc(r) for r in rows]

    def delete_document(self, doc_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def first_chunks_text(self, doc_id: str, max_chars: int = 6000) -> str:
        with self._conn() as c:
            rows = c.execute(
                "SELECT text FROM chunks WHERE document_id=? ORDER BY position", (doc_id,)
            ).fetchall()
        out, total = [], 0
        for r in rows:
            out.append(r["text"])
            total += len(r["text"])
            if total >= max_chars:
                break
        return "\n".join(out)[:max_chars]

    def load_chunks(self) -> tuple[list[StoredChunk], np.ndarray]:
        with self._conn() as c:
            rows = c.execute(
                """SELECT ch.id, ch.document_id, d.filename, d.category, ch.page, ch.position,
                          ch.text, ch.embedding
                   FROM chunks ch JOIN documents d ON d.id = ch.document_id
                   ORDER BY ch.id"""
            ).fetchall()
        chunks = [
            StoredChunk(r["id"], r["document_id"], r["filename"], r["category"],
                        r["page"], r["position"], r["text"])
            for r in rows
        ]
        if rows:
            matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        else:
            matrix = np.zeros((0, 0), dtype=np.float32)
        return chunks, matrix

    @staticmethod
    def _doc(row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"], filename=row["filename"], sha256=row["sha256"],
            num_pages=row["num_pages"], category=row["category"],
            confidence=row["confidence"], summary=row["summary"],
            tags=json.loads(row["tags"] or "[]"), created_at=row["created_at"],
        )

    # ---------------- conversations ----------------

    def create_conversation(self, title: str = "New conversation") -> str:
        cid = uuid.uuid4().hex
        now = _now()
        with self._conn() as c:
            c.execute("INSERT INTO conversations VALUES (?,?,?,?)", (cid, title, now, now))
        return cid

    def list_conversations(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def rename_conversation(self, cid: str, title: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE conversations SET title=? WHERE id=?", (title, cid))

    def delete_conversation(self, cid: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM conversations WHERE id=?", (cid,))

    def add_message(self, cid: str, role: str, content: str,
                    citations: list[dict] | None = None) -> None:
        now = _now()
        with self._conn() as c:
            c.execute(
                "INSERT INTO messages (conversation_id, role, content, citations, created_at) "
                "VALUES (?,?,?,?,?)",
                (cid, role, content, json.dumps(citations) if citations is not None else None, now),
            )
            c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, cid))

    def get_messages(self, cid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT role, content, citations, created_at FROM messages "
                "WHERE conversation_id=? ORDER BY id", (cid,)
            ).fetchall()
        return [
            {"role": r["role"], "content": r["content"],
             "citations": json.loads(r["citations"]) if r["citations"] else [],
             "created_at": r["created_at"]}
            for r in rows
        ]
