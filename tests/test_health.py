import requests

from backend.app import health


class FakeResp:
    def raise_for_status(self): pass
    def json(self): return {"models": [{"name": "qwen2.5:7b"}]}


def test_ollama_model_found(monkeypatch):
    monkeypatch.setattr(health.requests, "get", lambda *a, **k: FakeResp())
    r = health.check_ollama("http://x", "qwen2.5:7b")
    assert r["reachable"] and r["model_installed"]


def test_ollama_model_missing(monkeypatch):
    monkeypatch.setattr(health.requests, "get", lambda *a, **k: FakeResp())
    assert not health.check_ollama("http://x", "other:1b")["model_installed"]


def test_ollama_unreachable(monkeypatch):
    def boom(*a, **k): raise requests.ConnectionError()
    monkeypatch.setattr(health.requests, "get", boom)
    r = health.check_ollama("http://x", "qwen2.5:7b")
    assert r["reachable"] is False and r["latency_ms"] is None


def test_app_health():
    assert health.app_health() == {"status": "healthy"}
