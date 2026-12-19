from backend.app.config import load_settings


def test_defaults(monkeypatch, tmp_path):
    for k in ("OLLAMA_MODEL", "OLLAMA_BASE_URL", "HF_API_TOKEN", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    s = load_settings(tmp_path / "missing.env")
    assert s.ollama_model == "qwen2.5:7b"
    assert s.llm_provider == "ollama"


def test_token_never_exposed(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_API_TOKEN", "secret123")
    s = load_settings(tmp_path / "missing.env")
    assert s.hf_token_set is True
    assert "secret123" not in str(s.public_dict())


def test_env_file_loaded(monkeypatch, tmp_path):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    f = tmp_path / ".env"
    f.write_text("OLLAMA_MODEL=custom:1b\n")
    assert load_settings(f).ollama_model == "custom:1b"
