from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import app as server
from kb_assistant.assistant import KnowledgeAssistant
from kb_assistant.config import Settings
from kb_assistant.llm import Citation, GeminiClient


@pytest.fixture
def client(tmp_path, embedder, reranker, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm = MagicMock(spec=GeminiClient)
    llm.classify.return_value = NS(category="Finance & Accounting", confidence=0.9,
                                   summary="Expense rules.", tags=["expenses"])
    llm.rewrite_query.side_effect = lambda q, h: q
    settings = replace(Settings(), data_dir=tmp_path, chunk_size=400, chunk_overlap=100)
    kb = KnowledgeAssistant(settings, embedder=embedder, reranker=reranker, llm=llm)
    server.set_kb(kb)
    yield TestClient(server.app), kb
    server.set_kb(None)


def test_index_and_status(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "Knowledge Assistant" in r.text
    s = c.get("/api/status").json()
    assert s["has_key"] is True and s["documents"] == 0


def test_upload_list_classify_delete(client, sample_pdfs):
    c, _ = client
    r = c.post("/api/documents", files={"file": ("expense_reimbursement.pdf",
                                                  sample_pdfs["expense_reimbursement.pdf"],
                                                  "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["document"]["category"] == "Finance & Accounting" and body["chunks"] > 0

    dup = c.post("/api/documents", files={"file": ("copy.pdf",
                                                    sample_pdfs["expense_reimbursement.pdf"])})
    assert dup.json()["duplicate"] is True

    bad = c.post("/api/documents", files={"file": ("notes.txt", b"hello")})
    assert bad.status_code == 400

    docs = c.get("/api/documents").json()
    assert len(docs) == 1
    doc_id = docs[0]["id"]
    assert c.post(f"/api/documents/{doc_id}/classify").status_code == 200

    hits = c.get("/api/search", params={"q": "meal reimbursement"}).json()
    assert hits and hits[0]["filename"] == "expense_reimbursement.pdf"

    assert c.delete(f"/api/documents/{doc_id}").json() == {"ok": True}
    assert c.get("/api/documents").json() == []


def test_conversation_flow(client, sample_pdfs):
    c, kb = client
    c.post("/api/documents", files={"file": ("expense_reimbursement.pdf",
                                              sample_pdfs["expense_reimbursement.pdf"])})
    kb._llm.answer.return_value = NS(
        text="Up to 75 USD per day [1].", model="gemini-test",
        citations=[Citation(1, "d", "expense_reimbursement.pdf", 1, "up to 75 USD per day", 1)],
    )
    conv = c.post("/api/conversations").json()
    r = c.post(f"/api/conversations/{conv['id']}/ask", json={"question": "Meal limit?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Up to 75 USD per day [1]." and body["citations"][0]["page"] == 1

    msgs = c.get(f"/api/conversations/{conv['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert c.get("/api/conversations").json()[0]["title"] == "Meal limit?"

    assert c.post("/api/conversations/nope/ask", json={"question": "x"}).status_code == 404
    assert c.post(f"/api/conversations/{conv['id']}/ask", json={"question": ""}).status_code == 422
    assert c.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}


def test_gemini_errors_become_friendly_messages(client):
    from google.genai import errors

    c, kb = client
    kb._llm.answer.side_effect = errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
    conv = c.post("/api/conversations").json()
    r = c.post(f"/api/conversations/{conv['id']}/ask", json={"question": "hi"})
    assert r.status_code == 502 and "overloaded" in r.json()["detail"]


def test_ask_without_key(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    conv = c.post("/api/conversations").json()
    r = c.post(f"/api/conversations/{conv['id']}/ask", json={"question": "hi"})
    assert r.status_code == 400 and "GEMINI_API_KEY" in r.json()["detail"]
