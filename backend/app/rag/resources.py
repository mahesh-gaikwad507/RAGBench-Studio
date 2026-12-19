"""Shared, read-only resources handed to every pipeline (models are loaded once, state is not shared)."""
from __future__ import annotations

import time

from backend.app.cache.joblib_store import pdf_fingerprint
from backend.app.retrieval.bm25_search import BM25Index

from .types import RetrievedChunk


class RAGResources:
    def __init__(self, repo, embedder, store, llm, reranker, document_ids: list[str], notify=None, compute_cache=None):
        self.repo, self.embedder, self.store, self.llm, self.reranker = repo, embedder, store, llm, reranker
        self.document_ids = list(document_ids)
        self.compute_cache = compute_cache
        self.chunks = {c.chunk_id: c for c in repo.get_chunks(self.document_ids)}

        docs_by_id = {d: repo.get(d) for d in self.document_ids}
        self.doc_names = {d: (docs_by_id[d].filename if docs_by_id[d] else d) for d in self.document_ids}
        doc_hashes = [docs_by_id[d].file_hash if docs_by_id[d] else d for d in self.document_ids]
        self.fingerprint = pdf_fingerprint(doc_hashes)
        self._notify = notify

        t = time.perf_counter()  # keyword index is one-time indexing cost, built up front or loaded via joblib
        ordered = list(self.chunks.values())
        chunk_ids = [c.chunk_id for c in ordered]
        if compute_cache is not None:
            self._bm25 = compute_cache.get_or_build_bm25(
                self.fingerprint,
                chunk_ids,
                lambda: BM25Index(chunk_ids, [c.text for c in ordered]),
            )
        else:
            self._bm25 = BM25Index(chunk_ids, [c.text for c in ordered])
        self.bm25_build_ms = (time.perf_counter() - t) * 1000

    def notify(self, message: str) -> None:
        if self._notify:
            self._notify(message)

    def vector(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.compute_cache is not None:
            model_name = getattr(self.embedder, "model_name", "embedder")
            qvec = self.compute_cache.get_or_compute_query_vec(
                model_name, query, lambda: self.embedder.encode_query(query)
            )
        else:
            qvec = self.embedder.encode_query(query)
        return self.store.search(qvec, k, self.document_ids)

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if self.compute_cache is not None:
            model_name = getattr(self.reranker, "model_name", "reranker")
            return self.compute_cache.get_or_rerank(
                model_name, query, passages, lambda: self.reranker.rerank(query, passages)
            )
        return self.reranker.rerank(query, passages)

    def keyword(self, query: str, k: int) -> list[tuple[str, float]]:
        return self._bm25.search(query, k)

    def to_retrieved(self, pairs: list[tuple[str, float]]) -> list[RetrievedChunk]:
        out = []
        for rank, (cid, score) in enumerate(pairs, start=1):
            c = self.chunks.get(cid)
            if c is None:
                continue
            out.append(RetrievedChunk(cid, c.document_id, self.doc_names.get(c.document_id, c.document_id),
                                      c.page_number, c.text, float(score), rank))
        return out
