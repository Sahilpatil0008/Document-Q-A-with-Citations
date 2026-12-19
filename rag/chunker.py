"""Step 2: split pages into overlapping chunks, keeping metadata.

Chunks never cross page boundaries, so every chunk cites exactly one page.
Token counts are approximated from words (1 token ~ 0.75 words) to avoid a
tokenizer download; that is accurate enough for choosing chunk sizes.
"""
import hashlib
import re
from dataclasses import dataclass

from .pdf_loader import Page

WORDS_PER_TOKEN = 0.75


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int
    chunk_index: int


def approx_tokens(text: str) -> int:
    return round(len(text.split()) / WORDS_PER_TOKEN)


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    if not words or words == [""]:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = max(1, size - overlap)
    pieces = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        pieces.append(" ".join(piece))
        if start + size >= len(words):
            break
    return pieces


def chunk_pages(pages: list[Page], chunk_tokens: int = 500, overlap_tokens: int = 75) -> list[Chunk]:
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap must be smaller than chunk size")
    size_words = max(1, int(chunk_tokens * WORDS_PER_TOKEN))
    overlap_words = int(overlap_tokens * WORDS_PER_TOKEN)
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(_split_words(page.text, size_words, overlap_words)):
            digest = hashlib.sha1(f"{page.source}|{page.page}|{i}|{text}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=text, source=page.source, page=page.page, chunk_index=i))
    return chunks
