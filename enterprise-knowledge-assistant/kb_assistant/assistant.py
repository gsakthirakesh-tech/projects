"""High-level orchestration: ingest PDFs and answer questions over them."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .config import Settings, get_settings
from .ingest import chunk_pages, extract_pages, file_hash
from .llm import Answer, GeminiClient
from .retrieval import (
    CrossEncoderReranker,
    Embedder,
    HybridIndex,
    Reranker,
    RetrievedChunk,
    SentenceTransformerEmbedder,
)
from .store import Document, Store

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    document: Document
    num_chunks: int
    duplicate: bool = False
    warning: str | None = None


@dataclass
class ChatResult:
    answer: Answer
    search_query: str
    retrieved: list[RetrievedChunk]


class KnowledgeAssistant:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: GeminiClient | None = None,
    ):
        self.settings = settings or get_settings()
        self.store = Store(self.settings.db_path)
        self.embedder = embedder or SentenceTransformerEmbedder(self.settings.embedding_model)
        self.reranker = reranker or CrossEncoderReranker(self.settings.reranker_model)
        self._llm = llm
        self.index = HybridIndex(self.embedder, self.reranker)
        self.refresh_index()

    @property
    def llm(self) -> GeminiClient:
        if self._llm is None:  # lazy, so retrieval works without credentials
            s = self.settings
            self._llm = GeminiClient(
                s.model, fallback_models=s.fallback_models, hedge_after=s.hedge_after_s,
                timeout_s=s.request_timeout_s, utility_thinking=s.utility_thinking or None,
                answer_thinking=s.answer_thinking or None,
            )
        return self._llm

    def refresh_index(self) -> None:
        chunks, matrix = self.store.load_chunks()
        self.index.build(chunks, matrix)

    # ------------------------------------------------------------------ ingestion

    def ingest_pdf(self, filename: str, data: bytes, classify: bool = True) -> IngestResult:
        sha = file_hash(data)
        existing = self.store.find_by_hash(sha)
        if existing:
            return IngestResult(existing, 0, duplicate=True)

        pages, num_pages = extract_pages(data)
        if not pages:
            raise ValueError(
                f"No extractable text in {filename}. It may be a scanned PDF that needs OCR."
            )
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        embeddings = self.embedder.encode([c.text for c in chunks])
        doc = self.store.add_document(
            filename, sha, num_pages, [(c.page, c.position, c.text) for c in chunks], embeddings
        )

        warning = None
        if classify:
            try:
                self.classify_document(doc.id)
                doc = self.store.get_document(doc.id)  # type: ignore[assignment]
            except Exception as exc:  # keep the document even if classification fails
                log.exception("classification failed for %s", filename)
                warning = f"Indexed, but classification failed: {exc}"

        self.refresh_index()
        return IngestResult(doc, len(chunks), warning=warning)

    def classify_document(self, doc_id: str) -> None:
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise KeyError(doc_id)
        excerpt = self.store.first_chunks_text(doc_id)
        result = self.llm.classify(doc.filename, excerpt, self.settings.categories)
        self.store.update_classification(
            doc_id, result.category, result.confidence, result.summary, result.tags
        )
        self.refresh_index()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
        self.refresh_index()

    # ------------------------------------------------------------------ retrieval + chat

    def search(self, query: str, *, document_ids=None, categories=None,
               use_reranker: bool = True) -> list[RetrievedChunk]:
        s = self.settings
        return self.index.search(
            query,
            dense_top_k=s.dense_top_k,
            sparse_top_k=s.sparse_top_k,
            rrf_k=s.rrf_k,
            rerank_candidates=s.rerank_candidates,
            top_k=s.final_top_k,
            document_ids=set(document_ids) if document_ids else None,
            categories=set(categories) if categories else None,
            use_reranker=use_reranker,
        )

    def ask(self, conversation_id: str, question: str, *, document_ids=None,
            categories=None, use_reranker: bool = True, strict: bool = False) -> ChatResult:
        all_history = self.store.get_messages(conversation_id)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in all_history[-2 * self.settings.history_turns:]
        ]
        # Drop a dangling user turn (e.g. from a previously failed request) so roles alternate.
        while history and history[-1]["role"] == "user":
            history.pop()
        while history and history[0]["role"] == "assistant":
            history.pop(0)

        search_query = self.llm.rewrite_query(question, history)
        retrieved = self.search(search_query, document_ids=document_ids,
                                categories=categories, use_reranker=use_reranker)
        answer = self.llm.answer(question, retrieved, history, strict=strict)

        if not all_history:
            self.store.rename_conversation(conversation_id, question[:60])
        self.store.add_message(conversation_id, "user", question)
        self.store.add_message(conversation_id, "assistant", answer.text,
                               [c.to_dict() for c in answer.citations])
        return ChatResult(answer, search_query, retrieved)
