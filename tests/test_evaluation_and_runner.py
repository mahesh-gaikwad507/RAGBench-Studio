import json

from backend.app.evaluation.evaluator import build_evidence_pool, judge_answer, token_f1
from backend.app.orchestrator.benchmark_runner import run_benchmark
from backend.app.registry import ARCHITECTURES, list_architectures
from tests.fakes import FakeLLM, make_env

Q = "What is the minimum CGPA for placement?"


def test_token_f1():
    assert token_f1("The minimum CGPA is 7.0", "minimum CGPA is 7.0") > 0.85
    assert token_f1("completely different", "minimum CGPA is 7.0") == 0.0
    assert token_f1("", "x") == 0.0


def test_judge_parsing_and_unreadable_output():
    pool = [{"filename": "a.pdf", "page_number": 1, "text": "CGPA 7.0"}]
    assert judge_answer(FakeLLM(), Q, "7.0", pool)["score_pct"] == 80
    bad = FakeLLM({"grading an answer": "no idea"})
    assert judge_answer(bad, Q, "7.0", pool)["score_pct"] is None
    high = FakeLLM({"grading an answer": '{"score": 99, "reason": "x"}'})
    assert judge_answer(high, Q, "7.0", pool)["score_pct"] == 100  # clamped


def test_runner_end_to_end_saves_reproducible_experiment(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    events = []
    exp = run_benchmark(Q, list(ARCHITECTURES), res, cfg, settings_snapshot={"model": "fake"},
                        progress=lambda *a: events.append(a), experiments_dir=tmp_path / "exps")
    assert len(exp["results"]) == 8 and all(r["status"] == "completed" for r in exp["results"])
    assert all(r["evaluation"]["accuracy_pct"] == 80 for r in exp["results"])
    assert all(r["evaluation"]["accuracy_basis"] == "AI-judged estimate" for r in exp["results"])
    saved = json.loads(next((tmp_path / "exps").glob("exp_*.json")).read_text(encoding="utf-8"))
    assert saved["query"] == Q and saved["settings"] == {"model": "fake"} and saved["run_order"] == "sequential"
    assert any(e[0] == "done" for e in events)


def test_reference_answer_drives_accuracy(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    exp = run_benchmark(Q, ["naive"], res, cfg, settings_snapshot={}, reference="The minimum CGPA is 7.0")
    ev = exp["results"][0]["evaluation"]
    assert ev["accuracy_basis"] == "match with your answer" and ev["accuracy_pct"] >= 80 and ev["ai_judged_pct"] == 80


def test_one_failing_architecture_does_not_stop_the_rest(tmp_path):
    from backend.app.llm.base import LLMError

    def boom(p):
        raise LLMError("rewrite failed")
    res, cfg, _ = make_env(tmp_path, FakeLLM({"Rewrite the question": boom}))
    exp = run_benchmark(Q, ["naive", "advanced", "hybrid"], res, cfg, settings_snapshot={})
    status = {r["architecture"]: r["status"] for r in exp["results"]}
    assert status == {"naive": "completed", "advanced": "failed", "hybrid": "completed"}
    failed = exp["results"][1]
    assert failed["evaluation"]["accuracy_pct"] is None and failed["error"]


def test_evidence_pool_prefers_consensus(tmp_path):
    res, cfg, _ = make_env(tmp_path)
    results = [ARCHITECTURES[k](res, cfg).run(Q) for k in ("naive", "hybrid")]
    pool = build_evidence_pool(results, k=2)
    assert len(pool) == 2 and pool[0]["votes"] >= pool[1]["votes"]


def test_registry_lists_eight_with_plain_descriptions():
    a = list_architectures()
    assert len(a) == 8 and all(x["description"] for x in a)
