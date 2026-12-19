from backend.app.registry import ARCHITECTURES
from backend.app.rag.types import RAGConfig
from tests.fakes import FakeLLM, make_env

REQUIRED = {"architecture", "name", "model", "answer", "citations", "retrieved_chunks", "metrics", "decisions",
            "config", "status", "error", "timestamp", "cache_state", "abstained", "evaluation"}
METRICS = {"total_time_ms", "retrieval_time_ms", "generation_time_ms", "input_tokens", "output_tokens",
           "llm_calls", "retrieval_calls"}
Q = "What is the minimum CGPA for placement?"


def test_every_architecture_returns_standard_schema(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    for key, cls in ARCHITECTURES.items():
        d = cls(res, cfg).run(Q).to_dict()
        assert REQUIRED <= set(d), key
        assert METRICS <= set(d["metrics"]), key
        assert d["status"] == "completed", (key, d["error"])
        assert "7.0" in d["answer"] and d["architecture"] == key
        assert d["retrieved_chunks"] and d["citations"], key
        assert d["metrics"]["generation_time_ms"] > 0 or d["metrics"]["llm_calls"] >= 1


def test_naive_cites_page_numbers(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    r = ARCHITECTURES["naive"](res, cfg).run(Q)
    assert r.citations[0]["filename"] == "policy.pdf" and r.citations[0]["page"] in (1, 2)
    assert r.metrics["retrieval_calls"] == 1 and r.metrics["llm_calls"] == 1


def test_hybrid_reports_each_component(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    r = ARCHITECTURES["hybrid"](res, cfg).run(Q)
    assert {"retrieval_vector", "retrieval_keyword", "retrieval_fusion"} <= set(r.metrics["retrieval_steps_ms"])
    assert r.metrics["retrieval_calls"] == 2


def test_advanced_reports_rewrite_and_rerank_overhead(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    r = ARCHITECTURES["advanced"](res, cfg).run(Q)
    assert {"query_rewrite", "rerank"} <= set(r.metrics["other_steps_ms"])
    assert any("Rewrote" in d for d in r.decisions)


def test_corrective_falls_back_when_nothing_relevant(tmp_path):
    grades = iter(['{"relevant": []}', '{"relevant": [1]}'])
    llm = FakeLLM({"Which passages": lambda p: next(grades)})
    res, cfg, _ = make_env(tmp_path, llm)
    r = ARCHITECTURES["corrective"](res, cfg).run(Q)
    assert r.metrics["retrieval_attempts"] == 2 and r.status == "completed"
    assert any("rewriting" in d for d in r.decisions)


def test_corrective_single_attempt_when_relevant(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    r = ARCHITECTURES["corrective"](res, cfg).run(Q)
    assert r.metrics["retrieval_attempts"] == 1


def test_self_rag_retries_then_declines_when_unsupported(tmp_path):
    llm = FakeLLM({"supported by the passages": '{"verdict": "unsupported"}'})
    res, cfg, _ = make_env(tmp_path, llm)
    r = ARCHITECTURES["self_rag"](res, cfg).run(Q)
    assert "could not find a well-supported answer" in r.answer
    assert r.metrics["llm_calls"] >= 6 and any("declining" in d for d in r.decisions)


def test_self_rag_accepts_supported_answer(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    r = ARCHITECTURES["self_rag"](res, cfg).run(Q)
    assert "7.0" in r.answer and any("attempt 1: supported" in d for d in r.decisions)


def test_adaptive_records_route_and_shares_metrics(tmp_path):
    for category, target in [("simple", "naive"), ("keyword", "hybrid"), ("complex", "advanced"), ("multi_hop", "agentic")]:
        llm = FakeLLM({"Classify the question": f'{{"category": "{category}"}}'})
        res, cfg, _ = make_env(tmp_path / category if False else tmp_path, llm)
        r = ARCHITECTURES["adaptive"](res, cfg).run(Q)
        assert r.metrics["route"] == target and "classification" in r.metrics["other_steps_ms"]
    llm = FakeLLM({"Classify the question": "garbage"})
    res, cfg, _ = make_env(tmp_path, llm)
    assert ARCHITECTURES["adaptive"](res, cfg).run(Q).metrics["route"] == "naive"


def test_agentic_loop_is_bounded(tmp_path):
    llm = FakeLLM({"research agent": '{"action": "vector_search", "query": "cgpa", "reason": "more"}'})
    res, _, _ = make_env(tmp_path, llm)
    cfg = RAGConfig(top_k=3, agent_max_iterations=3, agent_max_tool_calls=2)
    r = ARCHITECTURES["agentic"](res, cfg).run(Q)
    assert r.metrics["agent_tool_calls"] <= 2 and r.status == "completed"
    assert any("Stopped" in d for d in r.decisions)


def test_agentic_never_answers_without_looking(tmp_path):
    llm = FakeLLM({"research agent": '{"action": "answer"}'})
    res, cfg, _ = make_env(tmp_path, llm)
    r = ARCHITECTURES["agentic"](res, cfg).run(Q)
    assert r.retrieved_chunks and r.metrics["retrieval_calls"] >= 1


def test_graph_builds_once_validates_and_separates_build_time(tmp_path):
    res, cfg, doc_id = make_env(tmp_path)
    first = ARCHITECTURES["graph"](res, cfg).run(Q)
    assert first.status == "completed" and first.metrics["graph_build_ms_one_time"] >= 0
    status = res.repo.get_graph_status(doc_id)
    assert status["triples_rejected"] > 0  # the hallucinated ("ghost","x","y") triple is rejected
    assert all(t["subject"] != "ghost" for t in res.repo.get_triples([doc_id]))
    calls_before = len(res.llm.calls)
    second = ARCHITECTURES["graph"](res, cfg).run(Q)
    extraction_calls = [c for c in res.llm.calls[calls_before:] if "Extract factual relationships" in c]
    assert extraction_calls == [] and second.metrics["graph_build_ms_one_time"] == 0
    assert any("Reused" in d for d in second.decisions)


def test_graph_falls_back_visibly_when_no_entity_links(tmp_path):
    llm = FakeLLM({"key entities": '{"entities": ["zebra crossing"]}'})
    res, cfg, _ = make_env(tmp_path, llm)
    r = ARCHITECTURES["graph"](res, cfg).run(Q)
    assert r.metrics["fallback_used"] is True and any("falling back" in d for d in r.decisions)


def test_failure_is_captured_not_raised(tmp_path):
    from backend.app.llm.base import LLMError

    def boom(p):
        raise LLMError("engine down")
    res, cfg, _ = make_env(tmp_path, FakeLLM({"Sources:": boom}))
    r = ARCHITECTURES["naive"](res, cfg).run(Q)
    assert r.status == "failed" and "engine down" in r.error and r.answer == ""
