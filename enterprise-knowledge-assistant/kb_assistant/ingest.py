"""PDF text extraction and page-aware chunking."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Page:
    number: int  # 1-indexed
    text: str


@dataclass
class Chunk:
    page: int
    position: int  # order of the chunk within the document
    text: str


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(data: bytes) -> tuple[list[Page], int]:
    """Return the non-empty pages and the total page count (including blank pages)."""
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # a single malformed page should not sink the whole file
            text = ""
        text = _clean(text)
        if text:
            pages.append(Page(number=i, text=text))
    return pages, len(reader.pages)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _split_units(text: str, max_len: int) -> list[str]:
    """Split text into sentence-like units, hard-wrapping any unit longer than max_len."""
    units = []
    for part in _SENTENCE_SPLIT.split(text):
        part = part.strip()
        if not part:
            continue
        while len(part) > max_len:
            cut = part.rfind(" ", 0, max_len)
            cut = cut if cut > max_len // 2 else max_len
            units.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            units.append(part)
    return units


def chunk_pages(pages: list[Page], chunk_size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Pack sentences into ~chunk_size character chunks with ~overlap characters of overlap.

    Chunks never span pages, so every chunk maps to exactly one page for citations.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for page in pages:
        units = _split_units(page.text, chunk_size)
        current: list[str] = []
        length = 0
        for unit in units:
            if current and length + len(unit) + 1 > chunk_size:
                chunks.append(Chunk(page.number, len(chunks), " ".join(current)))
                # keep trailing units as overlap for the next chunk
                tail: list[str] = []
                tail_len = 0
                for u in reversed(current):
                    if tail_len + len(u) + 1 > overlap:
                        break
                    tail.insert(0, u)
                    tail_len += len(u) + 1
                current, length = tail, tail_len
            current.append(unit)
            length += len(unit) + 1
        if current:
            chunks.append(Chunk(page.number, len(chunks), " ".join(current)))
    return chunks
