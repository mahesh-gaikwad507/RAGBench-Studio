from . import prompts
from .base import BaseRAG, Trace, format_sources, is_abstention
from .hybrid import hybrid_retrieve
from .utils import extract_json

UNSUPPORTED_REPLY = "I could not find a well-supported answer to this in the document."


class SelfRAG(BaseRAG):
    """Self-RAG-inspired: prompt-based self-checks with the same model. No trained reflection tokens."""
    key, name = "self_rag", "Self-RAG"
    description = "Checks its own evidence and answer, retries if the answer isn't supported, or declines."

    def _supported(self, query, chunks, answer, trace, step) -> str:
        prompt = prompts.SUPPORT.format(question=query, passages=format_sources(chunks, self.cfg.grade_chars), answer=answer)
        out = extract_json(trace.ask(prompt, step, max_tokens=40))
        verdict = (out or {}).get("verdict")
        return verdict if verdict in ("supported", "partial", "unsupported") else "partial"

    def _run(self, query: str, trace: Trace) -> str:
        need = extract_json(trace.ask(prompts.RETRIEVE_NEEDED.format(question=query), "decision_retrieve", max_tokens=20))
        if need is not None and need.get("retrieve") is False:
            trace.decide("Decided the document is not needed; answering directly (not grounded in the document).")
            trace.final_chunks = []
            return trace.ask(prompts.DIRECT.format(question=query), "generation").strip()
        trace.decide("Decided to look in the document.")

        with trace.step("retrieval"):
            chunks = self.res.to_retrieved(self.res.vector(query, self.cfg.top_k))
            trace.retrieval_calls += 1
        keep = self.grade(query, chunks, trace, step="evidence_check")
        evidence = [chunks[i] for i in keep] or chunks
        trace.decide(f"Evidence check: {len(keep)} of {len(chunks)} passages relevant.")

        answer = self.generate(query, evidence, trace)
        trace.extra["generation_attempts"] = 1
        if is_abstention(answer):
            trace.decide("Answered that the document lacks the information.")
            return answer
        verdict = self._supported(query, evidence, answer, trace, "support_check")
        trace.decide(f"Support check on attempt 1: {verdict}.")
        if verdict == "supported":
            return answer

        wider, _, _ = hybrid_retrieve(self.res, query, self.cfg, trace, self.cfg.top_k + 3)
        trace.decide("Retrying with broader retrieval and stricter instructions.")
        answer = self.generate(query, wider, trace, strict=True)
        if is_abstention(answer):
            return answer
        verdict = self._supported(query, wider, answer, trace, "support_check")
        trace.decide(f"Support check on attempt 2: {verdict}.")
        trace.extra["generation_attempts"] = 2
        if verdict == "supported":
            return answer
        if verdict == "partial":
            return answer + "\n\n(Note: only partly supported by the document.)"
        trace.decide("Answer unsupported after retry; declining to answer.")
        return UNSUPPORTED_REPLY
