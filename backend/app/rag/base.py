"""Shared pipeline scaffolding: tracing, timing, prompting, citations, standard result schema."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager

from backend.app.ingestion.metadata import utc_now_iso
from backend.app.llm.token_tracker import TokenTracker

from . import prompts
from .resources import RAGResources
from .types import RAGConfig, RAGResult, RetrievedChunk


class Trace:
    """Per-run state: step timings, token usage, decisions. Never shared between runs."""

    def __init__(self, llm):
        self.llm = llm
        self.timings: dict[str, float] = {}
        self.tracker = TokenTracker()
        self.decisions: list[str] = []
        self.retrieval_calls = 0
        self.final_chunks: list[RetrievedChunk] = []
        self.extra: dict = {}

    def _add(self, name: str, started: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + (time.perf_counter() - started) * 1000

    @contextmanager
    def step(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self._add(name, t)

    def ask(self, prompt: str, step: str, **kwargs) -> str:
        t = time.perf_counter()
        try:
            resp = self.llm.generate(prompt, **kwargs)
        finally:
            self._add(step, t)
        self.tracker.add(resp)
        return resp.text

    def decide(self, message: str) -> None:
        self.decisions.append(message)


def format_sources(chunks: list[RetrievedChunk], max_chars: int | None = None) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        text = c.text if max_chars is None else c.text[:max_chars]
        lines.append(f"[{i}] ({c.filename}, page {c.page_number})\n{text}")
    return "\n\n".join(lines) if lines else "(no sources found)"


def extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    seen: list[int] = []
    for m in re.finditer(r"\[(\d+)\]", answer):
        n = int(m.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)
    return [{"ref": n, "filename": chunks[n - 1].filename, "page": chunks[n - 1].page_number,
             "chunk_id": chunks[n - 1].chunk_id} for n in seen]


def is_abstention(answer: str) -> bool:
    return "does not contain enough information" in answer.lower()


class BaseRAG:
    key = "base"
    name = "Base"
    description = ""

    def __init__(self, res: RAGResources, cfg: RAGConfig | None = None):
        self.res, self.cfg = res, cfg or RAGConfig()

    # ---- pieces subclasses use ----
    def retrieve(self, query: str, trace: Trace) -> list[RetrievedChunk]:
        raise NotImplementedError

    def generate(self, query: str, chunks: list[RetrievedChunk], trace: Trace, extra: str = "",
                 strict: bool = False) -> str:
        prompt = prompts.ANSWER.format(no_answer=prompts.NO_ANSWER, strict=prompts.STRICT if strict else "",
                                       extra=extra, sources=format_sources(chunks), question=query)
        answer = trace.ask(prompt, "generation").strip()
        trace.final_chunks = chunks
        return answer

    def _run(self, query: str, trace: Trace) -> str:
        chunks = self.retrieve(query, trace)
        return self.generate(query, chunks, trace)

    # ---- helpers shared by several pipelines ----
    def grade(self, query: str, chunks: list[RetrievedChunk], trace: Trace, step: str = "grading") -> list[int]:
        """Ask the model which passages help; returns 0-based indices. Unparseable output keeps everything."""
        if not chunks:
            return []
        from .utils import extract_json
        passages = format_sources(chunks, self.cfg.grade_chars)
        out = extract_json(trace.ask(prompts.GRADE.format(question=query, passages=passages), step, max_tokens=60))
        if not isinstance(out, dict) or not isinstance(out.get("relevant"), list):
            trace.decide("Relevance grader gave an unreadable answer; kept all passages.")
            return list(range(len(chunks)))
        return [n - 1 for n in out["relevant"] if isinstance(n, int) and 1 <= n <= len(chunks)]

    # ---- public entry ----
    def run(self, query: str) -> RAGResult:
        trace = Trace(self.res.llm)
        started = time.perf_counter()
        answer, status, error = "", "completed", None
        try:
            answer = self._run(query, trace)
        except Exception as exc:  # one failing architecture must never stop the others
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        total = max(0.0, (time.perf_counter() - started) * 1000 - trace.extra.get("graph_build_ms_one_time", 0.0))

        t = trace.timings
        retrieval = sum(v for k, v in t.items() if k.startswith("retrieval"))
        generation = t.get("generation", 0.0)
        other = {k: round(v, 1) for k, v in t.items() if not k.startswith("retrieval") and k != "generation"}
        metrics = {
            "total_time_ms": round(total, 1), "retrieval_time_ms": round(retrieval, 1),
            "generation_time_ms": round(generation, 1), "other_steps_ms": other,
            "retrieval_steps_ms": {k: round(v, 1) for k, v in t.items() if k.startswith("retrieval")},
            "input_tokens": trace.tracker.input_tokens, "output_tokens": trace.tracker.output_tokens,
            "llm_calls": trace.tracker.llm_calls, "retrieval_calls": trace.retrieval_calls,
            "model_load_ms": round(trace.tracker.load_ms, 1), **trace.extra,
        }
        chunks = trace.final_chunks
        info = self.res.llm.get_model_info()
        return RAGResult(
            architecture=self.key, name=self.name, model=info.get("model", "unknown"), answer=answer,
            citations=extract_citations(answer, chunks), retrieved_chunks=[c.to_dict() for c in chunks],
            metrics=metrics, decisions=trace.decisions,
            config={"pipeline": self.key, "top_k": self.cfg.top_k, "model": info, **self._config()},
            status=status, error=error, timestamp=utc_now_iso(),
            cache_state="cold" if trace.tracker.load_ms > 1000 else "warm",
            abstained=is_abstention(answer),
        )

    def _config(self) -> dict:
        return {}
