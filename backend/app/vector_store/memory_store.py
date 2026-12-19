"""In-memory store with the same interface (used by tests and as a reference implementation)."""
from __future__ import annotations

import numpy as np

from .base import BaseVectorStore


class MemoryVectorStore(BaseVectorStore):
    def __init__(self):
        self._items: dict[str, tuple[str, np.ndarray]] = {}

    def add_documents(self, chunks, embeddings) -> None:
        for c, e in zip(chunks, embeddings):
            self._items[c.chunk_id] = (c.document_id, np.asarray(e, dtype=np.float32))

    def search(self, query_vector, top_k: int = 5, document_ids=None):
        if top_k <= 0 or (document_ids is not None and len(document_ids) == 0):
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        scored = [(cid, float(vec @ q)) for cid, (doc, vec) in self._items.items()
                  if not document_ids or doc in document_ids]
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k]

    def delete_document(self, document_id: str) -> None:
        self._items = {k: v for k, v in self._items.items() if v[0] != document_id}

    def delete_collection(self) -> None:
        self._items = {}

    def count(self) -> int:
        return len(self._items)
