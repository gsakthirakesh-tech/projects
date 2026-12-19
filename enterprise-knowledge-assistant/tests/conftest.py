from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kb_assistant.retrieval import tokenize  # noqa: E402


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder: no model download needed."""

    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class OverlapReranker:
    """Scores by query-token overlap ratio."""

    def score(self, query, passages):
        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(p))) / (len(q) or 1) for p in passages],
                        dtype=np.float32)


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def reranker():
    return OverlapReranker()


@pytest.fixture(scope="session")
def sample_pdfs(tmp_path_factory):
    import make_sample_pdfs

    out = tmp_path_factory.mktemp("samples")
    make_sample_pdfs.build(out)
    return {p.name: p.read_bytes() for p in out.glob("*.pdf")}
