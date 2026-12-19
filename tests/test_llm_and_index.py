import requests

from backend.app.llm import ollama_provider
from backend.app.llm.base import LLMError
from backend.app.llm.ollama_provider import OllamaProvider
from backend.app.indexing import index_document
from tests.fakes import make_env


class Resp:
    status_code = 200
    text = ""

    def json(self):
        return {"response": "hi", "prompt_eval_count": 11, "eval_count": 3, "load_duration": 2_000_000_000}


def test_ollama_provider_reports_real_token_counts_and_options(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen.update(url=url, body=json)
        return Resp()
    monkeypatch.setattr(ollama_provider.requests, "post", fake_post)
    p = OllamaProvider("http://x:11434", "qwen2.5:7b", temperature=0.0, seed=7)
    r = p.generate("hello", max_tokens=20)
    assert (r.text, r.input_tokens, r.output_tokens, r.load_ms) == ("hi", 11, 3, 2000.0)
    assert seen["url"].endswith("/api/generate") and seen["body"]["model"] == "qwen2.5:7b"
    assert seen["body"]["options"]["seed"] == 7 and seen["body"]["options"]["num_predict"] == 20


def test_ollama_errors_are_friendly(monkeypatch):
    monkeypatch.setattr(ollama_provider.time, "sleep", lambda s: None)

    def down(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(ollama_provider.requests, "post", down)
    try:
        OllamaProvider("http://x", "m").generate("hi")
        assert False
    except LLMError as e:
        assert "running" in str(e)


def test_indexing_records_timings_and_is_idempotent(tmp_path):
    res, _, doc_id = make_env(tmp_path)
    info = res.repo.get_index_info(doc_id)
    assert info["chunk_count"] == len(res.chunks) > 0 and info["embedding_dim"] == 128
    assert info["indexing_ms"] >= info["embedding_ms"]
    again = index_document(doc_id, repo=res.repo, embedder=res.embedder, store=res.store, chunk_size=40,
                           chunk_overlap=10, embedding_model="fake")
    assert res.store.count() == again["chunk_count"] == len(res.repo.get_chunks([doc_id]))
