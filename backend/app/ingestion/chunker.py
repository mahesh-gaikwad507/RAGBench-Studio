"""Overlapping sliding-window chunking. Chunks never cross page boundaries so page citations stay exact.

Window size is counted in words (a tokenizer-free proxy). The default (300) keeps chunks under the
512 word-piece limit of the embedding model; 500 words would be silently truncated.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int
    text: str


def chunk_pages(document_id: str, pages, chunk_size: int = 300, overlap: int = 60) -> list[Chunk]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split()
        start = 0
        while words and start < len(words):
            window = words[start:start + chunk_size]
            idx = len(chunks)
            chunks.append(Chunk(f"{document_id}_c{idx:04d}", document_id, idx, page.page_number, " ".join(window)))
            if start + chunk_size >= len(words):
                break
            start += step
    return chunks
