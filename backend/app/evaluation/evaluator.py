"""Answer evaluation.

Two kinds of score, always labelled differently:
  * reference_f1   - word overlap with an answer the user typed in (objective, but crude)
  * ai_judged      - calibrated LLM judge (0-100) + objective evidence grounding signals
"""
from __future__ import annotations

import re
import time
from collections import Counter

from backend.app.llm.base import LLMError
from backend.app.rag import prompts
from backend.app.rag.utils import extract_json

JUDGE_VERSION = "llm-judge-v2"
_WORD = re.compile(r"\w+")
_CITE = re.compile(r"\[(\d+)\]")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "as", "at", "by", "from", "will", "can",
}


def token_f1(prediction: str, reference: str) -> float:
    p, r = _WORD.findall(prediction.lower()), _WORD.findall(reference.lower())
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2 and w not in _STOP}


def _objective_grounding_pct(result, pool: list[dict]) -> int:
    """Compute real-time evidence grounding & citation quality (0-100) from retrieved chunks & answer."""
    ans = (result.answer or "").strip()
    if not ans:
        return 0
    pool_ids = {c["chunk_id"] for c in pool}
    ret_chunks = getattr(result, "retrieved_chunks", None) or []
    ret_ids = {c.get("chunk_id") for c in ret_chunks}

    # 1. Consensus retrieval overlap (0..40)
    pool_overlap = (len(ret_ids & pool_ids) / max(1, len(pool_ids))) * 40.0

    # 2. Evidence term recall in the answer (0..40)
    ev_terms = _content_terms(" ".join(c.get("text", "")[:480] for c in pool))
    ans_terms = _content_terms(ans)
    term_recall = (len(ev_terms & ans_terms) / max(1, min(len(ev_terms), 45))) * 40.0

    # 3. Valid citation support (0..20)
    cites = {int(m) for m in _CITE.findall(ans) if 1 <= int(m) <= len(ret_chunks)}
    cite_score = min(1.0, len(cites) / max(1, min(3, len(ret_chunks)))) * 20.0

    return round(max(0.0, min(100.0, pool_overlap + term_recall + cite_score)))


def build_evidence_pool(results, k: int = 5) -> list[dict]:
    """Passages retrieved by the most methods first, so the pool reflects consensus, not one method's bias."""
    seen: dict[str, dict] = {}
    for r in results:
        if r.status != "completed":
            continue
        for c in r.retrieved_chunks:
            e = seen.setdefault(c["chunk_id"], {**c, "votes": 0, "best_rank": c["rank"]})
            e["votes"] += 1
            e["best_rank"] = min(e["best_rank"], c["rank"])
    ordered = sorted(seen.values(), key=lambda e: (-e["votes"], e["best_rank"], e["chunk_id"]))
    return ordered[:k]


def _parse_judge_score(out: dict | None) -> int | None:
    if not isinstance(out, dict):
        return None
    if isinstance(out.get("score_pct"), (int, float)):
        return round(max(0.0, min(100.0, float(out["score_pct"]))))
    if isinstance(out.get("score"), (int, float)):
        return round(max(0.0, min(10.0, float(out["score"]))) * 10)
    return None


def judge_answer(llm, query: str, answer: str, pool: list[dict]) -> dict:
    evidence = "\n\n".join(
        f"[{i}] ({c['filename']}, page {c['page_number']})\n{c['text'][:480]}"
        for i, c in enumerate(pool, 1)
    )
    started = time.perf_counter()
    try:
        resp = llm.generate(prompts.JUDGE.format(question=query, evidence=evidence or "(none)", answer=answer), max_tokens=70)
    except LLMError as exc:
        return {"score_pct": None, "reason": f"Judge unavailable: {exc}", "judge_time_ms": 0.0, "is_pct_scale": False}
    out = extract_json(resp.text) or {}
    pct = _parse_judge_score(out)
    ms = round((time.perf_counter() - started) * 1000, 1)
    if pct is None:
        return {"score_pct": None, "reason": "Judge output could not be read.", "judge_time_ms": ms, "is_pct_scale": False}
    return {
        "score_pct": pct,
        "reason": str(out.get("reason", ""))[:200],
        "judge_time_ms": ms,
        "is_pct_scale": isinstance(out.get("score_pct"), (int, float)),
    }


def _batch_judge(llm, query: str, completed: list, pool: list[dict]) -> dict[str, dict]:
    """Grade all completed answers in a single comparative LLM call for speed and relative differentiation."""
    if len(completed) <= 1:
        return {}
    evidence = "\n\n".join(
        f"[{i}] ({c['filename']}, page {c['page_number']})\n{c['text'][:400]}"
        for i, c in enumerate(pool, 1)
    )
    answers_block = "\n\n".join(
        f"### {r.architecture}\n{(r.answer or '')[:600]}"
        for r in completed
    )
    started = time.perf_counter()
    try:
        resp = llm.generate(
            prompts.JUDGE_BATCH.format(question=query, evidence=evidence or "(none)", answers=answers_block),
            max_tokens=max(180, 45 * len(completed)),
        )
    except LLMError:
        return {}
    ms = round((time.perf_counter() - started) * 1000, 1)
    out = extract_json(resp.text) or {}
    scores_map = out.get("scores")
    if not isinstance(scores_map, dict):
        return {}

    parsed: dict[str, dict] = {}
    for r in completed:
        entry = scores_map.get(r.architecture)
        pct = _parse_judge_score(entry)
        if pct is not None:
            parsed[r.architecture] = {
                "score_pct": pct,
                "reason": str((entry or {}).get("reason", ""))[:200],
                "judge_time_ms": round(ms / len(completed), 1),
                "is_pct_scale": True,
            }
    return parsed


def build_evaluation_dict(result, judge_out: dict, pool: list[dict], reference: str | None = None) -> dict:
    grounding = _objective_grounding_pct(result, pool)
    raw_judge = judge_out["score_pct"]
    if raw_judge is not None and judge_out.get("is_pct_scale"):
        calibrated = round(0.75 * raw_judge + 0.25 * grounding)
    else:
        calibrated = raw_judge

    ev = {
        "judge_version": JUDGE_VERSION,
        "evidence_pool_size": len(pool),
        "grounding_pct": grounding,
        "ai_judged_pct": raw_judge,
        "ai_judge_reason": judge_out["reason"],
        "judge_time_ms": judge_out["judge_time_ms"],
    }
    if reference:
        ev["reference_f1_pct"] = round(token_f1(result.answer, reference) * 100)
        ev["accuracy_pct"], ev["accuracy_basis"] = ev["reference_f1_pct"], "match with your answer"
    else:
        ev["accuracy_pct"], ev["accuracy_basis"] = calibrated, "AI-judged estimate"
    return ev


def evaluate_results(results, query: str, llm, reference: str | None = None, progress=None) -> list[dict]:
    pool = build_evidence_pool(results)
    completed = [r for r in results if r.status == "completed"]
    batch_scores: dict[str, dict] = {}
    if not reference and len(completed) > 1:
        if progress:
            progress("Comparing & scoring all answers together...")
        batch_scores = _batch_judge(llm, query, completed, pool)

    judge_cache: dict[str, dict] = {}
    for r in results:
        if r.status != "completed":
            r.evaluation = {"accuracy_pct": None, "accuracy_basis": "unavailable (run failed)"}
            continue
        if r.architecture in batch_scores:
            j = batch_scores[r.architecture]
        else:
            norm_ans = re.sub(r"\s+", " ", (r.answer or "").strip())
            if norm_ans in judge_cache:
                j = dict(judge_cache[norm_ans])
            else:
                if progress:
                    progress(f"Checking {r.name}...")
                j = judge_answer(llm, query, r.answer, pool)
                judge_cache[norm_ans] = j

        r.evaluation = build_evaluation_dict(r, j, pool, reference)
    return [r.evaluation for r in results]
