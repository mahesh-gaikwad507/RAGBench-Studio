import numpy as np
import requests

from backend.app import health
from backend.app.cache.joblib_store import ComputeJoblibCache, PDFJoblibCache, pdf_fingerprint
from backend.app.config import load_settings, resolve_active_backend
from backend.app.evaluation.evaluator import evaluate_results
from backend.app.llm import hf_provider
from backend.app.llm.base import LLMError
from backend.app.llm.hf_provider import HFInferenceProvider, OpenAICompatibleProvider
from backend.app.orchestrator.benchmark_runner import complete_benchmark, run_or_merge_method
from backend.app.rag.utils import extract_json
from backend.app.registry import ARCHITECTURES
from backend.app.retrieval.preview import retrieve_passages
from tests.fakes import make_env
from ui.method_catalog import METHOD_INSIGHTS


def test_extract_json_handles_multiple_braces_and_fences():
    text = '```json\n{"action": "vector_search", "query": "cgpa"}\n```\nNote: {extra} ignored.'
    assert extract_json(text) == {"action": "vector_search", "query": "cgpa"}
    assert extract_json("no json here") is None
    assert extract_json("[1, 2, 3]") is None


def test_empty_document_ids_returns_empty(tmp_path):
    res, _, _ = make_env(tmp_path)
    assert res.repo.get_chunks([]) == []
    assert res.repo.get_triples([]) == []
    assert res.store.search(np.zeros(128, dtype=np.float32), 5, []) == []
    assert res.store.search(np.zeros(128, dtype=np.float32), 0) == []


def test_advanced_rag_ignores_stale_chunk_ids(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    # Remove one chunk from res.chunks while keeping it in the vector store
    dropped_id = next(iter(res.chunks))
    res.chunks.pop(dropped_id)
    r = ARCHITECTURES["advanced"](res, cfg).run("What is the minimum CGPA?")
    assert r.status == "completed"
    assert all(c["chunk_id"] != dropped_id for c in r.retrieved_chunks)


def test_check_ollama_matches_implicit_latest_tag(monkeypatch):
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"models": [{"name": "qwen2.5:latest"}]}

    monkeypatch.setattr(health.requests, "get", lambda *a, **k: Resp())
    assert health.check_ollama("http://x", "qwen2.5")["model_installed"] is True


def test_retrieve_passages_modes(tmp_path):
    res, _, _ = make_env(tmp_path)
    for mode in ("hybrid", "vector", "keyword"):
        out = retrieve_passages("minimum CGPA placement", res, mode=mode, top_k=2)
        assert out["mode"] == mode
        assert out["chunks"] and len(out["chunks"]) <= 2
        assert out["chunks"][0]["filename"] == "policy.pdf"


def test_run_or_merge_method_accumulates_methods(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    q = "What is the minimum CGPA?"
    exp1 = run_or_merge_method(None, q, "naive", res, cfg, settings_snapshot={}, experiments_dir=tmp_path / "exps")
    assert [r["architecture"] for r in exp1["results"]] == ["naive"]

    exp2 = run_or_merge_method(exp1, q, "hybrid", res, cfg, settings_snapshot={}, experiments_dir=tmp_path / "exps")
    assert [r["architecture"] for r in exp2["results"]] == ["naive", "hybrid"]
    assert all(r["evaluation"]["accuracy_pct"] == 80 for r in exp2["results"])

    # Different question starts a fresh experiment
    exp3 = run_or_merge_method(exp2, "What is attendance?", "naive", res, cfg, settings_snapshot={})
    assert [r["architecture"] for r in exp3["results"]] == ["naive"]


def test_method_insights_covers_all_architectures():
    assert set(METHOD_INSIGHTS) == set(ARCHITECTURES)
    for key, info in METHOD_INSIGHTS.items():
        assert info["badge"] and info["summary"] and info["steps"]
        assert info["best_for"] and info["tradeoff"], key


def test_complete_benchmark_reuses_and_finishes_all(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    q = "What is the minimum CGPA?"
    partial = run_or_merge_method(None, q, "naive", res, cfg, settings_snapshot={"rag_config": {"top_k": cfg.top_k}})
    full = complete_benchmark(partial, q, list(ARCHITECTURES), res, cfg, settings_snapshot={"rag_config": {"top_k": cfg.top_k}})
    assert [r["architecture"] for r in full["results"]] == list(ARCHITECTURES)
    assert all(r["status"] == "completed" for r in full["results"])
    assert all(r["evaluation"]["accuracy_pct"] == 80 for r in full["results"])


def test_joblib_pdf_history_and_compute_cache(tmp_path):
    cache_dir = tmp_path / "joblib_cache"
    history = PDFJoblibCache(cache_dir)
    compute = ComputeJoblibCache(cache_dir)

    res, cfg, _ = make_env(tmp_path)
    q = "What is the minimum CGPA?"
    exp = run_or_merge_method(None, q, "naive", res, cfg, settings_snapshot={"rag_config": {"top_k": cfg.top_k}})
    fp = pdf_fingerprint(["hash_pdf_1"])
    history.save_experiment(fp, exp, model="qwen2.5:7b", top_k=cfg.top_k)

    # New cache instance simulates app restart for the same PDF
    history2 = PDFJoblibCache(cache_dir)
    loaded = history2.load_cached_results(fp, "  what is the minimum cgpa? ", model="qwen2.5:7b", top_k=cfg.top_k)
    assert "naive" in loaded and loaded["naive"]["status"] == "completed"
    assert len(history2.list_history(fp)) == 1

    calls = 0

    def encode_once():
        nonlocal calls
        calls += 1
        return np.ones(8, dtype=np.float32)

    v1 = compute.get_or_compute_query_vec("m", q, encode_once)
    compute2 = ComputeJoblibCache(cache_dir)
    v2 = compute2.get_or_compute_query_vec("m", q, encode_once)
    assert calls == 1 and np.allclose(v1, v2)

    rerank_calls = 0

    def rerank_once():
        nonlocal rerank_calls
        rerank_calls += 1
        return [0.9, 0.2]

    s1 = compute.get_or_rerank("r", q, ["p1", "p2"], rerank_once)
    s2 = compute2.get_or_rerank("r", q, ["p1", "p2"], rerank_once)
    assert rerank_calls == 1 and s1 == s2 == [0.9, 0.2]


def test_hf_provider_generate_and_privacy(monkeypatch):
    seen = {}

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "choices": [{"message": {"content": "<think>internal</think>Answer is 7.0 [1]."}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 7},
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return Resp()

    monkeypatch.setattr(hf_provider.requests, "post", fake_post)
    p = HFInferenceProvider(api_token="hf_secret_abc", model="meta-llama/Llama-3.2-3B-Instruct:fastest")
    r = p.generate("hello")
    assert r.text == "Answer is 7.0 [1]."
    assert r.input_tokens == 25 and r.output_tokens == 7
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer hf_secret_abc"
    info = p.get_model_info()
    assert info["provider"] == "huggingface" and "hf_secret_abc" not in str(info)


def test_hf_provider_missing_token_and_health(monkeypatch):
    try:
        HFInferenceProvider(api_token="").generate("hi")
        assert False
    except LLMError as exc:
        assert "missing" in str(exc).lower()

    assert health.check_hf("")["token_set"] is False

    class OkResp:
        status_code = 200
        def raise_for_status(self): pass

    monkeypatch.setattr(health.requests, "get", lambda *a, **k: OkResp())
    ok = health.check_hf("hf_test")
    assert ok["reachable"] and ok["token_set"]


def test_hf_402_gives_actionable_error_and_groq_works(monkeypatch):
    class Resp402:
        status_code = 402
        text = "Payment Required"

    monkeypatch.setattr(hf_provider.requests, "post", lambda *a, **k: Resp402())
    try:
        HFInferenceProvider(api_token="hf_x").generate("hi")
        assert False
    except LLMError as exc:
        assert "402" in str(exc) and "Groq" in str(exc)

    seen = {}

    class OkGroq:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "7.0 [1]"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}

    def post_groq(url, headers=None, json=None, timeout=None):
        seen.update(url=url, body=json)
        return OkGroq()

    monkeypatch.setattr(hf_provider.requests, "post", post_groq)
    g = OpenAICompatibleProvider("gsk_x", "llama-3.1-8b-instant", "https://api.groq.com/openai/v1", provider_name="groq")
    out = g.generate("hi")
    assert out.text == "7.0 [1]" and seen["url"] == "https://api.groq.com/openai/v1/chat/completions"


def test_single_llm_api_key_auto_resolves_provider(monkeypatch, tmp_path):
    for k in ("LLM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "HF_API_TOKEN", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"

    monkeypatch.setenv("LLM_API_KEY", "gsk_demo123")
    s = load_settings(env)
    p, m, k = resolve_active_backend(s, env)
    assert (p, m, k) == ("groq", s.groq_model, "gsk_demo123")

    monkeypatch.setenv("LLM_API_KEY", "AIzaSyDemo123")
    p2, m2, k2 = resolve_active_backend(s, env)
    assert (p2, m2, k2) == ("gemini", s.gemini_model, "AIzaSyDemo123")


def test_batch_judge_and_grounding_differentiate_methods(tmp_path):
    from tests.fakes import FakeLLM

    batch_json = (
        '{"scores": {'
        '"naive": {"score_pct": 88, "reason": "Mentions FIFO, LRU, Optimal with citations."}, '
        '"hybrid": {"score_pct": 62, "reason": "Misses LRU and Optimal details."}'
        "}}"
    )
    llm = FakeLLM({"Compare and grade each RAG method": batch_json})
    res, cfg, _ = make_env(tmp_path, llm)
    r_naive = ARCHITECTURES["naive"](res, cfg).run("What is the minimum CGPA?")
    r_hybrid = ARCHITECTURES["hybrid"](res, cfg).run("What is the minimum CGPA?")
    r_hybrid.answer = "CGPA is mentioned."  # weaker answer with no citations
    evaluate_results([r_naive, r_hybrid], "What is the minimum CGPA?", llm)
    assert r_naive.evaluation["accuracy_pct"] > r_hybrid.evaluation["accuracy_pct"]
    assert r_naive.evaluation["grounding_pct"] > r_hybrid.evaluation["grounding_pct"]
