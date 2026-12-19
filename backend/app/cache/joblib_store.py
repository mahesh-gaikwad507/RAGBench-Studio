"""Persistent joblib-based caching for per-PDF query history, BM25 indices, query embeddings, and reranking."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import joblib

_WS = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    return _WS.sub(" ", (query or "").strip().lower())


def pdf_fingerprint(doc_hashes_or_ids: list[str]) -> str:
    """Stable hash for a set of PDFs (independent of selection order)."""
    joined = "|".join(sorted(str(x) for x in doc_hashes_or_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _query_key(query: str, model: str, top_k: int) -> str:
    raw = f"v2||{normalize_query(query)}||{model}||{top_k}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class PDFJoblibCache:
    """Saves and restores RAG results and query history per PDF set on disk using joblib."""

    def __init__(self, cache_dir: str | Path):
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _history_path(self, fingerprint: str) -> Path:
        return self.root / f"pdf_{fingerprint}.joblib"

    def _load_bundle(self, fingerprint: str) -> dict:
        path = self._history_path(fingerprint)
        if not path.exists():
            return {"queries": {}}
        try:
            data = joblib.load(path)
            if isinstance(data, dict) and isinstance(data.get("queries"), dict):
                return data
        except Exception:
            pass
        return {"queries": {}}

    def _save_bundle(self, fingerprint: str, bundle: dict) -> None:
        path = self._history_path(fingerprint)
        joblib.dump(bundle, path, compress=0)

    def save_experiment(self, fingerprint: str, exp: dict, *, model: str, top_k: int) -> None:
        if not fingerprint or not exp:
            return
        bundle = self._load_bundle(fingerprint)
        qkey = _query_key(exp.get("query", ""), model, top_k)
        existing = bundle["queries"].get(qkey, {})
        by_arch = dict(existing.get("results_by_arch") or {})
        for r in exp.get("results", []):
            if r.get("status") == "completed":
                by_arch[r["architecture"]] = r

        bundle["queries"][qkey] = {
            "query": exp.get("query", ""),
            "model": model,
            "top_k": top_k,
            "created_at": exp.get("created_at"),
            "documents": exp.get("documents", []),
            "experiment": exp,
            "results_by_arch": by_arch,
        }
        self._save_bundle(fingerprint, bundle)

    def load_cached_results(self, fingerprint: str, query: str, *, model: str, top_k: int) -> dict[str, dict]:
        """Return {arch_key: result_dict} previously saved for this PDF set, query, model, and top_k."""
        if not fingerprint or not query.strip():
            return {}
        bundle = self._load_bundle(fingerprint)
        qkey = _query_key(query, model, top_k)
        entry = bundle["queries"].get(qkey)
        if not entry:
            return {}
        return dict(entry.get("results_by_arch") or {})

    def list_history(self, fingerprint: str, limit: int = 10) -> list[dict]:
        """Return recent saved queries for this PDF set, newest first."""
        if not fingerprint:
            return []
        bundle = self._load_bundle(fingerprint)
        entries = list(bundle["queries"].values())
        entries.sort(key=lambda e: e.get("created_at") or "", reverse=True)
        return entries[:limit]

    def clear_pdf(self, fingerprint: str) -> None:
        path = self._history_path(fingerprint)
        if path.exists():
            path.unlink()


class ComputeJoblibCache:
    """Disk-backed joblib cache for query embeddings, BM25 indices, and reranker scores."""

    def __init__(self, cache_dir: str | Path):
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._mem_qvec: dict[str, object] = {}
        self._mem_bm25: dict[str, object] = {}
        self._mem_rerank: dict[str, list[float]] = {}

    def get_or_compute_query_vec(self, model_name: str, query: str, compute_fn):
        key = hashlib.sha256(f"{model_name}||{query}".encode("utf-8")).hexdigest()[:20]
        if key in self._mem_qvec:
            return self._mem_qvec[key]
        path = self.root / f"qvec_{key}.joblib"
        if path.exists():
            try:
                vec = joblib.load(path)
                self._mem_qvec[key] = vec
                return vec
            except Exception:
                pass
        vec = compute_fn()
        self._mem_qvec[key] = vec
        try:
            joblib.dump(vec, path, compress=0)
        except Exception:
            pass
        return vec

    def get_or_build_bm25(self, fingerprint: str, chunk_ids: list[str], build_fn):
        key = hashlib.sha256(f"{fingerprint}||{len(chunk_ids)}".encode("utf-8")).hexdigest()[:20]
        if key in self._mem_bm25:
            return self._mem_bm25[key]
        path = self.root / f"bm25_{key}.joblib"
        if path.exists():
            try:
                idx = joblib.load(path)
                self._mem_bm25[key] = idx
                return idx
            except Exception:
                pass
        idx = build_fn()
        self._mem_bm25[key] = idx
        try:
            joblib.dump(idx, path, compress=0)
        except Exception:
            pass
        return idx

    def get_or_rerank(self, model_name: str, query: str, passages: list[str], compute_fn) -> list[float]:
        raw = f"{model_name}||{query}||" + "||".join(hashlib.md5(p.encode("utf-8")).hexdigest() for p in passages)
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
        if key in self._mem_rerank:
            return self._mem_rerank[key]
        path = self.root / f"rerank_{key}.joblib"
        if path.exists():
            try:
                scores = joblib.load(path)
                self._mem_rerank[key] = scores
                return scores
            except Exception:
                pass
        scores = compute_fn()
        self._mem_rerank[key] = scores
        try:
            joblib.dump(scores, path, compress=0)
        except Exception:
            pass
        return scores
