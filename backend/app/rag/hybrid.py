from backend.app.retrieval.fusion import reciprocal_rank_fusion

from .base import BaseRAG, Trace


def hybrid_retrieve(res, query: str, cfg, trace: Trace, k: int):
    """Dense + BM25 candidates fused with Reciprocal Rank Fusion. Each component is timed separately."""
    with trace.step("retrieval_vector"):
        dense = res.vector(query, cfg.candidate_k)
    with trace.step("retrieval_keyword"):
        keyword = res.keyword(query, cfg.candidate_k)
    trace.retrieval_calls += 2
    with trace.step("retrieval_fusion"):
        fused = reciprocal_rank_fusion([[c for c, _ in dense], [c for c, _ in keyword]],
                                       [cfg.dense_weight, cfg.keyword_weight], cfg.rrf_k)[:k]
    return res.to_retrieved(fused), len(dense), len(keyword)


class HybridRAG(BaseRAG):
    key, name = "hybrid", "Hybrid RAG"
    description = "Combines meaning-based search with exact-keyword search and merges both rankings."

    def retrieve(self, query: str, trace: Trace):
        chunks, nd, nk = hybrid_retrieve(self.res, query, self.cfg, trace, self.cfg.top_k)
        trace.decide(f"Vector search found {nd} candidates, keyword search {nk}; merged with Reciprocal Rank Fusion "
                     f"(k={self.cfg.rrf_k}, weights {self.cfg.dense_weight}/{self.cfg.keyword_weight}).")
        trace.extra["keyword_index_build_ms_one_time"] = round(self.res.bm25_build_ms, 1)
        return chunks

    def _config(self):
        return {"rrf_k": self.cfg.rrf_k, "dense_weight": self.cfg.dense_weight,
                "keyword_weight": self.cfg.keyword_weight, "candidate_k": self.cfg.candidate_k}
