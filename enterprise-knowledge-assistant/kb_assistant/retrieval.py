"""Hybrid retrieval: BM25 (sparse) + bi-encoder (dense), fused with RRF, then cross-encoder reranking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .store import StoredChunk

# --------------------------------------------------------------------------- encoders


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...  # (n, d), L2-normalised


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> np.ndarray: ...  # (n,)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        vecs = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self.model.predict([(query, p) for p in passages],
                                             show_progress_bar=False), dtype=np.float32)


# --------------------------------------------------------------------------- helpers

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were will with what which who how when where why do does did can could should would".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Fuse ranked lists of item ids. score(d) = sum over lists of 1 / (k + rank(d))."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class RetrievedChunk:
    chunk: StoredChunk
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- index


class HybridIndex:
    def __init__(self, embedder: Embedder, reranker: Reranker | None = None):
        self.embedder = embedder
        self.reranker = reranker
        self.chunks: list[StoredChunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: list[StoredChunk], matrix: np.ndarray) -> None:
        self.chunks = chunks
        self.matrix = matrix
        corpus = [tokenize(c.text) or ["_empty_"] for c in chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def __len__(self) -> int:
        return len(self.chunks)

    def _allowed(self, document_ids: set[str] | None, categories: set[str] | None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if document_ids:
            mask &= np.array([c.document_id in document_ids for c in self.chunks])
        if categories:
            mask &= np.array([(c.category or "Other") in categories for c in self.chunks])
        return mask

    def search(
        self,
        query: str,
        *,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        rrf_k: int = 60,
        rerank_candidates: int = 20,
        top_k: int = 6,
        document_ids: set[str] | None = None,
        categories: set[str] | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []
        mask = self._allowed(document_ids, categories)
        if not mask.any():
            return []

        # Dense: cosine similarity on normalised vectors.
        qvec = self.embedder.encode([query])[0]
        dense_scores = self.matrix @ qvec
        dense_scores = np.where(mask, dense_scores, -np.inf)
        dense_rank = [int(i) for i in np.argsort(-dense_scores)[:dense_top_k] if mask[i]]

        # Sparse: BM25 over keyword tokens.
        sparse_rank: list[int] = []
        q_tokens = tokenize(query)
        if self.bm25 is not None and q_tokens:
            bm = np.asarray(self.bm25.get_scores(q_tokens))
            bm = np.where(mask, bm, -np.inf)
            sparse_rank = [int(i) for i in np.argsort(-bm)[:sparse_top_k] if mask[i] and bm[i] > 0]

        fused = reciprocal_rank_fusion([dense_rank, sparse_rank], k=rrf_k)
        d_pos = {idx: r for r, idx in enumerate(dense_rank, start=1)}
        s_pos = {idx: r for r, idx in enumerate(sparse_rank, start=1)}
        ordered = sorted(fused, key=fused.get, reverse=True)[:rerank_candidates]
        candidates = [
            RetrievedChunk(self.chunks[i], d_pos.get(i), s_pos.get(i), fused[i]) for i in ordered
        ]

        # Transformer reranking with a cross-encoder that reads query and passage jointly.
        if use_reranker and self.reranker is not None and candidates:
            scores = self.reranker.score(query, [c.chunk.text for c in candidates])
            for c, s in zip(candidates, scores):
                c.rerank_score = float(s)
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)

        return candidates[:top_k]
