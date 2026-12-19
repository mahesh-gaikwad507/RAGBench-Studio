"""Agentic RAG: a bounded plan -> act -> observe loop (explicit state machine, no external agent framework)."""
from __future__ import annotations

import time

from . import prompts
from .base import BaseRAG, Trace
from .types import RetrievedChunk
from .utils import extract_json

TOOLS = ("vector_search", "keyword_search", "answer")


class AgenticRAG(BaseRAG):
    key, name = "agentic", "Agentic RAG"
    description = "Plans its own searches step by step, reads the results, and stops when it has enough evidence."

    def _run(self, query: str, trace: Trace) -> str:
        cfg = self.cfg
        started = time.perf_counter()
        gathered: dict[str, RetrievedChunk] = {}
        tool_calls, idle = 0, 0

        for it in range(1, cfg.agent_max_iterations + 1):
            if time.perf_counter() - started > cfg.agent_max_seconds:
                trace.decide("Stopped: time limit reached.")
                break
            evidence = "\n".join(f"- (page {c.page_number}) {c.text[:120]}..." for c in list(gathered.values())[:8]) or "(none yet)"
            plan = extract_json(trace.ask(prompts.AGENT.format(question=query, n=len(gathered), evidence=evidence),
                                          "planning", max_tokens=100)) or {}
            action, q = plan.get("action"), (plan.get("query") or query)
            if action not in TOOLS:
                trace.decide(f"Step {it}: planner output unreadable; defaulting to {'answer' if gathered else 'vector_search'}.")
                action = "answer" if gathered else "vector_search"
            if action == "answer" and not gathered:
                trace.decide(f"Step {it}: planner tried to answer with no evidence; forcing a vector search.")
                action = "vector_search"
            if action == "answer":
                trace.decide(f"Step {it}: planner judged the evidence sufficient.")
                break
            if tool_calls >= cfg.agent_max_tool_calls:
                trace.decide("Stopped: tool-call limit reached.")
                break

            tool_calls += 1
            with trace.step("retrieval"):
                pairs = (self.res.vector(q, cfg.top_k) if action == "vector_search" else self.res.keyword(q, cfg.top_k))
                trace.retrieval_calls += 1
            new = [c for c in self.res.to_retrieved(pairs) if c.chunk_id not in gathered]
            for c in new:
                gathered[c.chunk_id] = c
            trace.decide(f"Step {it}: {action}('{q}') returned {len(pairs)} passages, {len(new)} new.")
            idle = idle + 1 if not new else 0
            if idle >= 2:
                trace.decide("Stopped: searches stopped finding new evidence.")
                break
        else:
            trace.decide("Stopped: iteration limit reached.")

        if not gathered:  # never answer without having looked
            with trace.step("retrieval"):
                for c in self.res.to_retrieved(self.res.vector(query, cfg.top_k)):
                    gathered[c.chunk_id] = c
                trace.retrieval_calls += 1
            trace.decide("Agent gathered nothing; ran a default vector search.")
        trace.extra["agent_tool_calls"] = tool_calls
        final = sorted(gathered.values(), key=lambda c: -c.score)[: cfg.agent_max_context_chunks]
        return self.generate(query, final, trace)

    def _config(self):
        c = self.cfg
        return {"max_iterations": c.agent_max_iterations, "max_tool_calls": c.agent_max_tool_calls,
                "max_seconds": c.agent_max_seconds, "max_context_chunks": c.agent_max_context_chunks}
