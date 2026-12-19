class BaseVectorStore:
    def add_documents(self, chunks, embeddings) -> None:
        raise NotImplementedError

    def search(self, query_vector, top_k: int = 5, document_ids=None) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity)] best first."""
        raise NotImplementedError

    def delete_document(self, document_id: str) -> None:
        raise NotImplementedError

    def delete_collection(self) -> None:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError
