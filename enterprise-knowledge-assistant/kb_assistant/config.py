"""Central configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CATEGORIES = [
    "Policy & Compliance",
    "Human Resources",
    "Finance & Accounting",
    "Legal & Contracts",
    "Technical & Engineering",
    "Product & Sales",
    "Operations",
    "Research & Reports",
    "Other",
]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(_env("KB_DATA_DIR", "data"))

    # Gemini (API key is read from GEMINI_API_KEY)
    model: str = _env("KB_MODEL", "gemini-3.8-flash")
    # Tried in order when the main model is overloaded (503), rate limited (429) or times out
    fallback_models: list[str] = field(default_factory=lambda: [
        m.strip() for m in _env("KB_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash-lite").split(",")
    ])

    # Speed: ask the next model in parallel if one hasn't answered within this many seconds
    hedge_after_s: float = float(_env("KB_HEDGE_AFTER_S", "6"))
    request_timeout_s: float = float(_env("KB_REQUEST_TIMEOUT_S", "45"))
    # Gemini thinking level for quick helper calls (query rewrite, classification) and answers:
    # MINIMAL / LOW / MEDIUM / HIGH, or empty for the model's default
    utility_thinking: str = _env("KB_UTILITY_THINKING", "LOW")
    answer_thinking: str = _env("KB_ANSWER_THINKING", "")

    # Local transformer models (downloaded from Hugging Face on first use)
    embedding_model: str = _env("KB_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = _env("KB_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Chunking
    chunk_size: int = int(_env("KB_CHUNK_SIZE", "1000"))  # characters
    chunk_overlap: int = int(_env("KB_CHUNK_OVERLAP", "200"))

    # Retrieval
    dense_top_k: int = int(_env("KB_DENSE_TOP_K", "30"))
    sparse_top_k: int = int(_env("KB_SPARSE_TOP_K", "30"))
    rrf_k: int = int(_env("KB_RRF_K", "60"))
    rerank_candidates: int = int(_env("KB_RERANK_CANDIDATES", "20"))
    final_top_k: int = int(_env("KB_FINAL_TOP_K", "6"))

    # Conversation memory: how many previous turns are sent to the model
    history_turns: int = int(_env("KB_HISTORY_TURNS", "6"))

    categories: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORIES))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "knowledge.db"


def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
