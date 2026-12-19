from . import prompts
from .base import BaseRAG, Trace


class AdvancedRAG(BaseRAG):
    key, name = "advanced", "Advanced RAG"
    description = "Rewrites your question, searches wider, re-ranks the passages and keeps the best ones."

    def retrieve(self, query: str, trace: Trace):
        rewritten = trace.ask(prompts.REWRITE.format(question=query), "query_rewrite", max_tokens=60).strip().splitlines()
        rewritten = (rewritten[0].strip().strip('"') if rewritten else "") or query
        trace.decide(f"Rewrote the question as: {rewritten}")

        with trace.step("retrieval"):
            merged: dict[str, float] = {}
            for q in dict.fromkeys([query, rewritten]):  # original + rewritten (query expansion)
                for cid, score in self.res.vector(q, self.cfg.candidate_k):
                    merged[cid] = max(score, merged.get(cid, float("-inf")))
                trace.retrieval_calls += 1
        trace.decide(f"Collected {len(merged)} candidate passages.")

        # Rerank only the strongest vector candidates to keep CPU latency low
        rerank_limit = max(self.cfg.top_k * 2, 6)
        ids = [
            c
            for c, _ in sorted(merged.items(), key=lambda x: (-x[1], x[0]))
            if c in self.res.chunks
        ][:rerank_limit]
        if not ids:
            return []
        with trace.step("rerank"):
            scores = self.res.rerank(query, [self.res.chunks[c].text for c in ids])
        ranked = sorted(zip(ids, scores), key=lambda x: (-x[1], x[0]))[: self.cfg.top_k]
        trace.decide(f"Re-ranked top {len(ids)} candidates and kept the best {len(ranked)}.")
        return self.res.to_retrieved(ranked)

    def _config(self):
        return {"candidate_k": self.cfg.candidate_k, "reranker": getattr(self.res.reranker, "model_name", "unknown")}
