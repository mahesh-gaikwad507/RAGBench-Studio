"""Cross-encoder reranker (loaded lazily, reused)."""
from __future__ import annotations


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 256):
        self.model_name = model_name
        self.max_length = max_length
        self._model = None

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return [
            float(s)
            for s in self._model.predict(
                [(query, p) for p in passages],
                batch_size=16,
                show_progress_bar=False,
            )
        ]
