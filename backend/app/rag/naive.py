from .base import BaseRAG, Trace


class NaiveRAG(BaseRAG):
    key, name = "naive", "Naive RAG"
    description = "Finds the passages most similar to your question and answers from them."

    def retrieve(self, query: str, trace: Trace):
        with trace.step("retrieval"):
            pairs = self.res.vector(query, self.cfg.top_k)
            trace.retrieval_calls += 1
        trace.decide(f"Vector search returned {len(pairs)} passages.")
        return self.res.to_retrieved(pairs)
