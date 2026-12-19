"""One-time indexing of a processed document: chunk -> embed -> store. Timed per step."""
from __future__ import annotations

import time

from backend.app.ingestion.chunker import chunk_pages
from backend.app.ingestion.metadata import utc_now_iso


def index_document(document_id: str, *, repo, embedder, store, chunk_size: int, chunk_overlap: int,
                   embedding_model: str) -> dict:
    pages = repo.get_pages(document_id)
    t0 = time.perf_counter()
    chunks = chunk_pages(document_id, pages, chunk_size, chunk_overlap)
    chunking_ms = (time.perf_counter() - t0) * 1000
    if not chunks:
        raise ValueError("This document has no text to index.")

    t1 = time.perf_counter()
    vectors = embedder.encode([c.text for c in chunks])
    embedding_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    store.delete_document(document_id)  # makes re-indexing idempotent
    store.add_documents(chunks, vectors)
    repo.replace_chunks(document_id, chunks)
    storing_ms = (time.perf_counter() - t2) * 1000

    info = {
        "document_id": document_id, "chunk_count": len(chunks), "embedding_model": embedding_model,
        "embedding_dim": int(vectors.shape[1]), "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
        "chunking_ms": round(chunking_ms, 2), "embedding_ms": round(embedding_ms, 2),
        "indexing_ms": round(chunking_ms + embedding_ms + storing_ms, 2), "indexed_at": utc_now_iso(),
    }
    repo.set_index_info(info)
    return info
