from . import prompts
from .base import BaseRAG, Trace
from .hybrid import hybrid_retrieve


class CorrectiveRAG(BaseRAG):
    key, name = "corrective", "Corrective RAG"
    description = "Checks whether the passages are relevant, and searches again with a better query if not."

    def _run(self, query: str, trace: Trace) -> str:
        with trace.step("retrieval"):
            chunks = self.res.to_retrieved(self.res.vector(query, self.cfg.top_k))
            trace.retrieval_calls += 1
        attempts = 1
        keep = self.grade(query, chunks, trace)
        trace.decide(f"Attempt 1: {len(keep)} of {len(chunks)} passages judged relevant.")

        if keep:
            final = [chunks[i] for i in keep]
            trace.decide("Context corrected: kept only the relevant passages.")
        else:
            trace.decide("No relevant passages found; rewriting the query and searching again with a wider method.")
            rewritten = trace.ask(prompts.REWRITE.format(question=query), "query_rewrite", max_tokens=60).strip()
            rewritten = (rewritten.splitlines() or [""])[0].strip().strip('"') or query
            trace.decide(f"Rewrote the question as: {rewritten}")
            fallback, _, _ = hybrid_retrieve(self.res, rewritten, self.cfg, trace, self.cfg.top_k)
            attempts = 2
            keep2 = self.grade(query, fallback, trace, step="grading_fallback")
            trace.decide(f"Attempt 2: {len(keep2)} of {len(fallback)} passages judged relevant.")
            final = [fallback[i] for i in keep2] if keep2 else fallback
            if not keep2:
                trace.decide("Still nothing clearly relevant; answering from the best available passages.")
        trace.extra["retrieval_attempts"] = attempts
        return self.generate(query, final, trace)
