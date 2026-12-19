"""Runs the same question through the chosen architectures, one after another, and saves the experiment."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.app.evaluation.evaluator import (
    JUDGE_VERSION,
    _batch_judge,
    build_evaluation_dict,
    build_evidence_pool,
    evaluate_results,
    judge_answer,
)
from backend.app.rag.types import RetrievedChunk
from backend.app.registry import ARCHITECTURES


def _save_experiment(exp: dict, experiments_dir: str | Path | None) -> None:
    if experiments_dir:
        out = Path(experiments_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{exp['experiment_id']}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False), encoding="utf-8")


def _warmup_llm(res) -> None:
    """Warm up embedder & local LLM once before timing so the first method doesn't absorb cold-load time."""
    try:
        if hasattr(res.embedder, "_load"):
            res.embedder._load()
    except Exception:
        pass
    try:
        info = res.llm.get_model_info()
        if info.get("provider") == "ollama":
            res.llm.generate("ok", max_tokens=1)
    except Exception:
        pass


def run_benchmark(query: str, arch_keys: list[str], res, cfg, *, settings_snapshot: dict, reference: str | None = None,
                  progress=None, experiments_dir: str | Path | None = None) -> dict:
    exp_id = f"exp_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    notify = progress or (lambda *a, **k: None)
    _warmup_llm(res)
    results = []
    for key in arch_keys:
        cls = ARCHITECTURES[key]
        notify("start", cls.name)
        r = cls(res, cfg).run(query)  # failures are captured inside run(); the loop always continues
        results.append(r)
        notify("done", cls.name, r)
    notify("evaluating")
    evaluate_results(results, query, res.llm, reference, progress=lambda m: notify("evaluating", m))

    exp = {
        "experiment_id": exp_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": query, "reference_answer": reference, "architectures": list(arch_keys),
        "documents": [{"document_id": d, "filename": res.doc_names.get(d)} for d in res.document_ids],
        "settings": settings_snapshot, "evaluator": JUDGE_VERSION,
        "run_order": "sequential", "results": [r.to_dict() for r in results],
    }
    _save_experiment(exp, experiments_dir)
    return exp


def _result_stub_for_pool(result_dict: dict):
    """Lightweight view of a saved result dict so build_evidence_pool can combine prior and new runs."""
    class _PoolView:
        def __init__(self, d: dict):
            self.status = d.get("status", "failed")
            self.retrieved_chunks = d.get("retrieved_chunks") or []
    return _PoolView(result_dict)


def run_or_merge_method(existing_exp: dict | None, query: str, arch_key: str, res, cfg, *,
                        settings_snapshot: dict, reference: str | None = None,
                        progress=None, experiments_dir: str | Path | None = None) -> dict:
    """Run one RAG method and merge it into existing_exp when query, docs, reference, and top_k match."""
    doc_ids = list(res.document_ids)
    prev_top_k = ((existing_exp or {}).get("settings") or {}).get("rag_config", {}).get("top_k")
    same_context = (
        existing_exp is not None
        and existing_exp.get("query") == query
        and (existing_exp.get("reference_answer") or None) == (reference or None)
        and [d.get("document_id") for d in existing_exp.get("documents", [])] == doc_ids
        and (prev_top_k is None or prev_top_k == cfg.top_k)
    )
    if not same_context:
        return run_benchmark(query, [arch_key], res, cfg, settings_snapshot=settings_snapshot,
                             reference=reference, progress=progress, experiments_dir=experiments_dir)

    notify = progress or (lambda *a, **k: None)
    cls = ARCHITECTURES[arch_key]
    notify("start", cls.name)
    r = cls(res, cfg).run(query)
    notify("done", cls.name, r)

    notify("evaluating", f"Checking {cls.name}...")
    prior = [d for d in existing_exp.get("results", []) if d.get("architecture") != arch_key]
    if r.status != "completed":
        r.evaluation = {"accuracy_pct": None, "accuracy_basis": "unavailable (run failed)"}
    else:
        pool_inputs = [_result_stub_for_pool(d) for d in prior] + [r]
        pool = build_evidence_pool(pool_inputs)
        j = judge_answer(res.llm, query, r.answer, pool)
        r.evaluation = build_evaluation_dict(r, j, pool, reference)

    by_key = {d["architecture"]: d for d in prior}
    by_key[arch_key] = r.to_dict()
    ordered_keys = [k for k in ARCHITECTURES if k in by_key]
    exp = {
        **existing_exp,
        "architectures": ordered_keys,
        "results": [by_key[k] for k in ordered_keys],
    }
    _save_experiment(exp, experiments_dir)
    return exp


def complete_benchmark(existing_exp: dict | None, query: str, arch_keys: list[str], res, cfg, *,
                       settings_snapshot: dict, reference: str | None = None,
                       progress=None, experiments_dir: str | Path | None = None) -> dict:
    """Run all arch_keys, reusing completed results from existing_exp when the context matches."""
    doc_ids = list(res.document_ids)
    prev_top_k = ((existing_exp or {}).get("settings") or {}).get("rag_config", {}).get("top_k")
    same_context = (
        existing_exp is not None
        and existing_exp.get("query") == query
        and (existing_exp.get("reference_answer") or None) == (reference or None)
        and [d.get("document_id") for d in existing_exp.get("documents", [])] == doc_ids
        and (prev_top_k is None or prev_top_k == cfg.top_k)
    )
    if not same_context:
        return run_benchmark(query, arch_keys, res, cfg, settings_snapshot=settings_snapshot,
                             reference=reference, progress=progress, experiments_dir=experiments_dir)

    existing_by_key = {
        d["architecture"]: d
        for d in existing_exp.get("results", [])
        if d.get("status") == "completed"
    }
    missing = [k for k in arch_keys if k not in existing_by_key]
    if not missing and len(existing_exp.get("results", [])) == len(arch_keys):
        return existing_exp

    notify = progress or (lambda *a, **k: None)
    _warmup_llm(res)
    new_results = {}
    for key in missing:
        cls = ARCHITECTURES[key]
        notify("start", cls.name)
        r = cls(res, cfg).run(query)
        new_results[key] = r
        notify("done", cls.name, r)

    # Evaluate using comparative batch judge when multiple methods completed
    notify("evaluating", "Comparing & scoring all answers together...")
    combined_views = [
        new_results[key] if key in new_results else _result_stub_for_pool(existing_by_key[key])
        for key in arch_keys
    ]
    pool = build_evidence_pool(combined_views)
    completed_new = [new_results[k] for k in arch_keys if k in new_results and new_results[k].status == "completed"]
    batch_scores = _batch_judge(res.llm, query, completed_new, pool) if (not reference and len(completed_new) > 1) else {}

    final_dicts = []
    for key in arch_keys:
        cls = ARCHITECTURES[key]
        if key in new_results:
            r = new_results[key]
            if r.status != "completed":
                r.evaluation = {"accuracy_pct": None, "accuracy_basis": "unavailable (run failed)"}
            else:
                j = batch_scores.get(key)
                if j is None:
                    notify("evaluating", f"Checking {cls.name}...")
                    j = judge_answer(res.llm, query, r.answer, pool)
                r.evaluation = build_evaluation_dict(r, j, pool, reference)
            final_dicts.append(r.to_dict())
        else:
            d = dict(existing_by_key[key])
            final_dicts.append(d)

    exp = {
        **existing_exp,
        "architectures": list(arch_keys),
        "results": final_dicts,
    }
    _save_experiment(exp, experiments_dir)
    return exp
