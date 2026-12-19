"""Fast, LLM-free passage retrieval preview (Vector, Keyword BM25, or Hybrid RRF)."""
from __future__ import annotations

import time

from backend.app.rag.resources import RAGResources
from backend.app.retrieval.fusion import reciprocal_rank_fusion


def retrieve_passages(
    query: str,
    res: RAGResources,
    *,
    mode: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
) -> dict:
    """Retrieve matching passages without calling an LLM, returning ranked chunks and timings."""
    started = time.perf_counter()
    mode = mode.lower()
    vector_hits: list[tuple[str, float]] = []
    keyword_hits: list[tuple[str, float]] = []

    if mode in ("vector", "hybrid"):
        vector_hits = res.vector(query, candidate_k if mode == "hybrid" else top_k)
    if mode in ("keyword", "hybrid"):
        keyword_hits = res.keyword(query, candidate_k if mode == "hybrid" else top_k)

    if mode == "vector":
        pairs = vector_hits[:top_k]
    elif mode == "keyword":
        pairs = keyword_hits[:top_k]
    else:
        pairs = reciprocal_rank_fusion(
            [[cid for cid, _ in vector_hits], [cid for cid, _ in keyword_hits]],
            [1.0, 1.0],
            rrf_k,
        )[:top_k]

    chunks = res.to_retrieved(pairs)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "query": query,
        "mode": mode,
        "top_k": top_k,
        "retrieval_time_ms": elapsed_ms,
        "vector_candidates": len(vector_hits),
        "keyword_candidates": len(keyword_hits),
        "chunks": [c.to_dict() for c in chunks],
    }
