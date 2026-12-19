"""Graph RAG with LLM-extracted, validated triples stored in SQLite (no graph server needed)."""
from __future__ import annotations

import re
import time
from collections import Counter

from backend.app.ingestion.metadata import utc_now_iso
from backend.app.llm.base import LLMError

from . import prompts
from .base import BaseRAG, Trace
from .utils import extract_json


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip(" .,;:\"'()[]"))


def validate_triples(raw, chunk_text: str) -> tuple[list[tuple[str, str, str]], int]:
    """Keep only well-formed triples whose subject and object literally appear in the source chunk."""
    haystack = re.sub(r"\s+", " ", chunk_text.lower())
    kept, rejected, seen = [], 0, set()
    for t in raw if isinstance(raw, list) else []:
        if not (isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(x, str) for x in t)):
            rejected += 1
            continue
        s, r, o = _norm(t[0]), _norm(t[1]), _norm(t[2])
        ok = s and r and o and s != o and len(s) <= 80 and len(o) <= 80 and len(r) <= 60 \
            and s in haystack and o in haystack
        if not ok or (s, r, o) in seen:
            rejected += 1
            continue
        seen.add((s, r, o))
        kept.append((s, r, o))
    return kept[:8], rejected


class GraphRAG(BaseRAG):
    key, name = "graph", "Graph RAG"
    description = "Maps the people, things and relationships in the document, then follows those links."

    # ---- one-time graph construction (timed separately from queries) ----
    def _build(self, doc_id: str, trace: Trace) -> dict:
        res = self.res
        chunks = sorted((c for c in res.chunks.values() if c.document_id == doc_id), key=lambda c: c.chunk_index)
        limit = max(1, self.cfg.graph_max_chunks)
        picked = chunks if len(chunks) <= limit else [chunks[int(i * len(chunks) / limit)] for i in range(limit)]
        started = time.perf_counter()
        rows, rejected, failures = [], 0, 0
        for n, c in enumerate(picked, start=1):
            res.notify(f"Building the document map ({n}/{len(picked)})...")
            try:
                resp = res.llm.generate(prompts.EXTRACT.format(text=c.text), max_tokens=160)
            except LLMError:
                if n == 1:
                    raise  # engine problem: fail fast instead of repeating it for every chunk
                failures += 1
                continue
            out = extract_json(resp.text) or {}
            kept, rej = validate_triples(out.get("triples"), c.text)
            rejected += rej
            rows.extend((c.chunk_id, s, r, o) for s, r, o in kept)
        status = {"chunks_processed": len(picked), "chunks_total": len(chunks), "triples_kept": len(rows),
                  "triples_rejected": rejected, "build_time_ms": round((time.perf_counter() - started) * 1000, 1),
                  "built_at": utc_now_iso()}
        res.repo.replace_triples(doc_id, rows, status)
        return status

    def _ensure_graph(self, trace: Trace) -> None:
        built_ms = 0.0
        for doc_id in self.res.document_ids:
            status = self.res.repo.get_graph_status(doc_id)
            if status is None:
                status = self._build(doc_id, trace)
                built_ms += status["build_time_ms"]
                trace.decide(f"Built the document map once: {status['triples_kept']} relationships kept, "
                             f"{status['triples_rejected']} rejected, from {status['chunks_processed']} of "
                             f"{status['chunks_total']} passages.")
            else:
                trace.decide(f"Reused the document map built earlier ({status['triples_kept']} relationships, "
                             f"{status['chunks_processed']} of {status['chunks_total']} passages).")
        trace.extra["graph_build_ms_one_time"] = round(built_ms, 1)

    # ---- query time ----
    def _run(self, query: str, trace: Trace) -> str:
        self._ensure_graph(trace)
        # graph construction is one-time indexing, so it is reported separately and not counted as query time

        out = extract_json(trace.ask(prompts.QUERY_ENTITIES.format(question=query), "entity_extraction", max_tokens=60)) or {}
        entities = [_norm(e) for e in out.get("entities", []) if isinstance(e, str) and _norm(e)]
        trace.decide(f"Entities found in the question: {entities or 'none'}.")

        with trace.step("retrieval_graph"):
            trace.retrieval_calls += 1
            triples = self.res.repo.get_triples(self.res.document_ids)
            adj: dict[str, list[int]] = {}
            for i, t in enumerate(triples):
                adj.setdefault(t["subject"], []).append(i)
                adj.setdefault(t["object"], []).append(i)
            linked = {n for n in adj for e in entities
                      if n == e or (len(e) >= 4 and e in n) or (len(n) >= 4 and n in e)}
            picked: list[int] = []
            seen_t, visited, frontier = set(), set(linked), set(linked)
            for _ in range(self.cfg.graph_hops):
                nxt = set()
                for node in frontier:
                    for ti in adj.get(node, []):
                        if ti not in seen_t:
                            seen_t.add(ti)
                            picked.append(ti)
                            t = triples[ti]
                            nxt.add(t["object"] if t["subject"] == node else t["subject"])
                frontier = nxt - visited
                visited |= frontier
            picked = picked[:40]
            counts = Counter(triples[i]["chunk_id"] for i in picked)
            pairs = [(cid, float(n)) for cid, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[: self.cfg.top_k]]

        chunks = self.res.to_retrieved(pairs) if pairs else []
        if not chunks:
            trace.decide("No entity could be linked to the document map; falling back to plain vector search.")
            trace.extra["fallback_used"] = True
            with trace.step("retrieval"):
                chunks = self.res.to_retrieved(self.res.vector(query, self.cfg.top_k))
                trace.retrieval_calls += 1
            return self.generate(query, chunks, trace)

        trace.decide(f"Linked {len(linked)} graph nodes, followed {len(picked)} relationships "
                     f"({self.cfg.graph_hops} hop), selected {len(chunks)} supporting passages.")
        facts = "\n".join(f"- {triples[i]['subject']} -> {triples[i]['relation']} -> {triples[i]['object']}"
                          for i in picked[:15])
        extra = "Knowledge-graph facts (auto-extracted, may contain errors; the numbered sources take priority):\n" + facts
        return self.generate(query, chunks, trace, extra=extra)

    def _config(self):
        return {"graph_hops": self.cfg.graph_hops, "graph_max_chunks": self.cfg.graph_max_chunks, "graph_store": "sqlite"}
