from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from kb_assistant.assistant import KnowledgeAssistant
from kb_assistant.config import Settings
from kb_assistant.ingest import Page, chunk_pages, extract_pages
from kb_assistant.llm import GeminiClient
from kb_assistant.retrieval import reciprocal_rank_fusion

# --------------------------------------------------------------------------- ingest


def test_chunking_respects_size_overlap_and_pages():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = chunk_pages([Page(1, text), Page(2, "Short page two.")], chunk_size=300, overlap=80)
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[-1].page == 2 and chunks[-1].text == "Short page two."
    p1 = [c for c in chunks if c.page == 1]
    # consecutive chunks overlap: the next one starts with a sentence from the previous one
    first_sentence_of_second = p1[1].text.split(". ")[0]
    assert first_sentence_of_second in p1[0].text
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_chunking_hard_wraps_long_unbroken_text():
    chunks = chunk_pages([Page(1, "word " * 500)], chunk_size=200, overlap=50)
    assert all(len(c.text) <= 200 for c in chunks)


def test_extract_pages(sample_pdfs):
    pages, total = extract_pages(sample_pdfs["remote_work_policy.pdf"])
    assert total == 2 and len(pages) == 2
    assert "three days per week" in pages[0].text
    assert "VPN" in pages[1].text


# --------------------------------------------------------------------------- retrieval


def test_rrf_prefers_items_ranked_by_both_lists():
    scores = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert max(scores, key=scores.get) == 1
    assert scores[3] > scores[2] and scores[3] > scores[4]


@pytest.fixture
def kb(tmp_path, embedder, reranker, sample_pdfs):
    settings = replace(Settings(), data_dir=tmp_path, chunk_size=400, chunk_overlap=100)
    llm = MagicMock(spec=GeminiClient)
    llm.classify.side_effect = lambda filename, excerpt, cats: NS(
        category="Human Resources" if "remote" in filename else "Finance & Accounting"
        if "expense" in filename else "Technical & Engineering",
        confidence=0.9, summary=f"Summary of {filename}", tags=["t"],
    )
    a = KnowledgeAssistant(settings, embedder=embedder, reranker=reranker, llm=llm)
    for name, data in sample_pdfs.items():
        a.ingest_pdf(name, data)
    return a


def test_ingest_classifies_and_dedupes(kb, sample_pdfs):
    docs = {d.filename: d for d in kb.store.list_documents()}
    assert len(docs) == 3
    assert docs["remote_work_policy.pdf"].category == "Human Resources"
    again = kb.ingest_pdf("copy.pdf", sample_pdfs["remote_work_policy.pdf"])
    assert again.duplicate and len(kb.store.list_documents()) == 3


def test_hybrid_search_finds_keyword_and_respects_filters(kb):
    hits = kb.search("meal reimbursement limit per day")
    assert hits[0].chunk.filename == "expense_reimbursement.pdf"
    assert hits[0].rerank_score is not None

    hits = kb.search("VPN", categories=["Technical & Engineering"])
    assert all(h.chunk.category == "Technical & Engineering" for h in hits)

    ids = {d.id for d in kb.store.list_documents() if d.filename.startswith("api")}
    assert all(h.chunk.document_id in ids for h in kb.search("approval", document_ids=ids))


def test_delete_document_removes_chunks(kb):
    doc = next(d for d in kb.store.list_documents() if d.filename.startswith("api"))
    kb.delete_document(doc.id)
    assert all(h.chunk.document_id != doc.id for h in kb.search("severity incident"))


# --------------------------------------------------------------------------- Gemini layer


def _fake_response(text, finish="STOP"):
    return NS(text=text, candidates=[NS(finish_reason=NS(name=finish))])


def test_answer_renumbers_markers_and_verifies_quotes(kb):
    hits = kb.search("meal reimbursement limit")
    src = hits[0].chunk.text
    api = MagicMock()
    api.models.generate_content.return_value = _fake_response(json.dumps({
        "answer": "Meals are capped at 75 USD per day [1]. Flights must be economy [1, 9] "
                  "and claims are due in 30 days [2].",
        "citations": [
            {"source": 1, "quote": "up to 75 USD per day"},
            {"source": 2, "quote": "this quote is not in the excerpt"},
        ],
    }))
    ans = GeminiClient("gemini-test", client=api).answer("Meal limit?", hits, history=[
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
    ])

    # [9] doesn't exist and is dropped; [1],[2] keep order of first appearance
    assert ans.text == ("Meals are capped at 75 USD per day [1]. Flights must be economy [1] "
                        "and claims are due in 30 days [2].")
    assert [c.number for c in ans.citations] == [1, 2]
    assert ans.citations[0].cited_text == "up to 75 USD per day" and "75 USD" in src
    # unverifiable quote falls back to the chunk's own text
    assert hits[1].chunk.text.startswith(ans.citations[1].cited_text.rstrip("…"))

    kwargs = api.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-test"
    assert [c["role"] for c in kwargs["contents"]] == ["user", "model", "user"]
    assert kwargs["contents"][-1]["parts"][0]["text"].count("<excerpt number=") == len(hits)
    assert kwargs["config"].response_mime_type == "application/json"


def test_answer_handles_blocked_response(kb):
    api = MagicMock()
    api.models.generate_content.return_value = _fake_response(None, finish="SAFETY")
    ans = GeminiClient("g", client=api).answer("q", kb.search("expenses"), history=[])
    assert ans.stop_reason == "SAFETY" and not ans.citations


def test_classify_parses_structured_output():
    api = MagicMock()
    api.models.generate_content.return_value = _fake_response(json.dumps(
        {"category": "Legal & Contracts", "confidence": 1.4, "summary": " An NDA. ",
         "tags": list("abcdefg")}))
    cats = Settings().categories
    r = GeminiClient("g", client=api).classify("nda.pdf", "text", cats)
    assert (r.category, r.confidence, r.summary, len(r.tags)) == ("Legal & Contracts", 1.0,
                                                                   "An NDA.", 5)
    cfg = api.models.generate_content.call_args.kwargs["config"]
    assert cfg.response_json_schema["properties"]["category"]["enum"] == cats


def test_rewrite_skips_llm_without_history():
    api = MagicMock()
    assert GeminiClient("g", client=api).rewrite_query("hi", []) == "hi"
    api.models.generate_content.assert_not_called()


def test_ask_persists_history_and_uses_rewritten_query(kb):
    kb._llm.rewrite_query.side_effect = lambda q, h: "expense approval limit" if h else q
    kb._llm.answer.return_value = NS(text="Managers approve up to 1,000 USD.[1]", citations=[])
    cid = kb.store.create_conversation()

    kb.ask(cid, "Who approves expenses?")
    res = kb.ask(cid, "And above that?")

    assert res.search_query == "expense approval limit"
    history_sent = kb._llm.answer.call_args.args[2]
    assert [m["role"] for m in history_sent] == ["user", "assistant"]
    msgs = kb.store.get_messages(cid)
    assert [m["role"] for m in msgs] == ["user", "assistant"] * 2
    assert kb.store.list_conversations()[0]["title"] == "Who approves expenses?"


def test_falls_back_to_next_model_when_overloaded():
    from google.genai import errors

    api = MagicMock()
    overloaded = errors.ServerError(503, {"error": {"code": 503, "message": "high demand",
                                                    "status": "UNAVAILABLE"}})
    api.models.generate_content.side_effect = [overloaded, _fake_response("rewritten query")]
    c = GeminiClient("main", client=api, fallback_models=["backup"])
    assert c.rewrite_query("and that?", [{"role": "user", "content": "x"}]) == "rewritten query"
    assert [k.kwargs["model"] for k in api.models.generate_content.call_args_list] == ["main", "backup"]
    assert c.last_model_used == "backup"


def test_non_retryable_error_is_raised_without_fallback():
    from google.genai import errors

    api = MagicMock()
    api.models.generate_content.side_effect = errors.ClientError(
        400, {"error": {"code": 400, "message": "bad key", "status": "INVALID_ARGUMENT"}})
    c = GeminiClient("main", client=api, fallback_models=["backup"])
    with pytest.raises(errors.ClientError):
        c.rewrite_query("q", [{"role": "user", "content": "x"}])
    assert api.models.generate_content.call_count == 1


def test_falls_back_on_timeout():
    import httpx2

    api = MagicMock()
    api.models.generate_content.side_effect = [httpx2.ReadTimeout("slow"), _fake_response("ok")]
    c = GeminiClient("main", client=api, fallback_models=["lite"])
    assert c.rewrite_query("q", [{"role": "user", "content": "x"}]) == "ok"
    assert c.last_model_used == "lite"


def test_default_mode_answers_without_excerpts_and_strict_mode_refuses():
    from kb_assistant import llm as llm_mod

    api = MagicMock()
    api.models.generate_content.return_value = _fake_response(json.dumps(
        {"answer": "The documents don't cover this; in general, Python is a language.",
         "citations": []}))
    c = GeminiClient("g", client=api)

    ans = c.answer("What is Python?", [], history=[])
    assert "in general" in ans.text and not ans.citations
    cfg = api.models.generate_content.call_args.kwargs["config"]
    assert cfg.system_instruction == llm_mod.ANSWER_SYSTEM
    assert "No relevant excerpts" in api.models.generate_content.call_args.kwargs["contents"][-1]["parts"][0]["text"]

    api.reset_mock()
    strict = c.answer("What is Python?", [], history=[], strict=True)
    assert "couldn't find anything" in strict.text
    api.models.generate_content.assert_not_called()


def test_strict_mode_uses_strict_prompt(kb):
    from kb_assistant import llm as llm_mod

    api = MagicMock()
    api.models.generate_content.return_value = _fake_response(json.dumps({"answer": "x", "citations": []}))
    GeminiClient("g", client=api).answer("q", kb.search("expenses"), history=[], strict=True)
    assert api.models.generate_content.call_args.kwargs["config"].system_instruction == llm_mod.ANSWER_SYSTEM_STRICT


def test_identical_sources_share_one_number(kb):
    hits = kb.search("meal reimbursement limit")
    dup = replace(hits[0])  # same chunk retrieved twice (e.g. overlapping chunks)
    chunks = [hits[0], dup]
    quote = hits[0].chunk.text.split(".")[0]
    ans = GeminiClient._render({"answer": "Claim A [1][2]. Claim B [2].",
                                "citations": [{"source": 1, "quote": quote},
                                              {"source": 2, "quote": quote}]}, chunks)
    assert ans.text == "Claim A [1]. Claim B [1]."
    assert len(ans.citations) == 1


def test_hedges_to_next_model_when_first_is_slow():
    import threading
    import time as _t

    release = threading.Event()

    def fake(model, contents, config):
        if model == "slow":
            release.wait(2)
            return _fake_response("from slow")
        return _fake_response("from fast")

    api = MagicMock()
    api.models.generate_content.side_effect = fake
    c = GeminiClient("slow", client=api, fallback_models=["fast"], hedge_after=0.05)
    t0 = _t.perf_counter()
    assert c.rewrite_query("q", [{"role": "user", "content": "x"}]) == "from fast"
    assert _t.perf_counter() - t0 < 1.0 and c.last_model_used == "fast"
    release.set()


def test_failed_model_is_skipped_during_cooldown():
    from google.genai import errors

    calls = []

    def fake(model, contents, config):
        calls.append(model)
        if model == "main":
            raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
        return _fake_response("ok")

    api = MagicMock()
    api.models.generate_content.side_effect = fake
    c = GeminiClient("main", client=api, fallback_models=["backup"])
    hist = [{"role": "user", "content": "x"}]
    c.rewrite_query("q1", hist)
    c.rewrite_query("q2", hist)
    assert calls == ["main", "backup", "backup"]  # second request goes straight to backup


def test_thinking_level_dropped_for_models_that_reject_it():
    from google.genai import errors

    seen = []

    def fake(model, contents, config):
        seen.append(config.thinking_config)
        if config.thinking_config is not None:
            raise errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                                     "message": "Thinking level not supported"}})
        return _fake_response("ok")

    api = MagicMock()
    api.models.generate_content.side_effect = fake
    c = GeminiClient("m", client=api, utility_thinking="MINIMAL")
    hist = [{"role": "user", "content": "x"}]
    assert c.rewrite_query("q", hist) == "ok"
    assert c.rewrite_query("q", hist) == "ok"
    assert seen[0] is not None and seen[1] is None and seen[2] is None  # remembered
