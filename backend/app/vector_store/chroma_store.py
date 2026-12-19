"""Persistent ChromaDB store (cosine space)."""
from __future__ import annotations

from .base import BaseVectorStore


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, path: str, collection: str = "ragbench_chunks"):
        import chromadb
        self._client = chromadb.PersistentClient(path=path)
        self._name = collection
        self._col = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def add_documents(self, chunks, embeddings) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=[list(map(float, e)) for e in embeddings],
            documents=[c.text for c in chunks],
            metadatas=[{"document_id": c.document_id, "page_number": c.page_number} for c in chunks],
        )

    def search(self, query_vector, top_k: int = 5, document_ids=None):
        if top_k <= 0 or (document_ids is not None and len(document_ids) == 0):
            return []
        n = self._col.count()
        if n == 0:
            return []
        where = {"document_id": {"$in": list(document_ids)}} if document_ids else None
        res = self._col.query(query_embeddings=[list(map(float, query_vector))], n_results=min(top_k, n), where=where)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def delete_document(self, document_id: str) -> None:
        self._col.delete(where={"document_id": document_id})

    def delete_collection(self) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(self._name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self._col.count()
