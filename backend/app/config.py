"""Environment-based configuration. Secrets are never printed or logged."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    app_env: str = "development"
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_num_ctx: int = 2048
    hf_base_url: str = "https://router.huggingface.co/v1"
    hf_model: str = "meta-llama/Llama-3.2-3B-Instruct:fastest"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.1-8b-instant"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-2.5-flash"
    temperature: float = 0.0
    max_new_tokens: int = 160
    seed: int = 42
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_upload_mb: int = 25
    top_k: int = 3
    chunk_size: int = 300      # words per chunk (bge-small truncates at 512 word-pieces)
    chunk_overlap: int = 60
    graph_max_chunks: int = 6
    db_path: str = str(ROOT / "storage" / "ragbench.sqlite")
    upload_dir: str = str(ROOT / "storage" / "uploads")
    chroma_dir: str = str(ROOT / "storage" / "chroma")
    experiments_dir: str = str(ROOT / "experiments")
    cache_dir: str = str(ROOT / "storage" / "cache" / "joblib")
    hf_token_set: bool = field(default=False)  # only a flag, never the token itself

    def public_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if not k.endswith(("_path", "_dir"))}
        return d


def _resolve(value: str | None, default: str) -> str:
    path = Path(value or default)
    return str(path if path.is_absolute() else ROOT / path)


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or ROOT / ".env", override=False)
    g = os.getenv
    return Settings(
        app_env=g("APP_ENV", "development"),
        llm_provider=g("LLM_PROVIDER", "ollama"),
        ollama_base_url=g("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=g("OLLAMA_MODEL", "qwen2.5:7b"),
        ollama_num_ctx=int(g("OLLAMA_NUM_CTX", "2048")),
        hf_base_url=g("HF_BASE_URL", "https://router.huggingface.co/v1").rstrip("/"),
        hf_model=g("HF_MODEL", "meta-llama/Llama-3.2-3B-Instruct:fastest"),
        groq_base_url=g("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        groq_model=g("GROQ_MODEL", "llama-3.1-8b-instant"),
        gemini_base_url=g("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/"),
        gemini_model=g("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=float(g("LLM_TEMPERATURE", "0")),
        max_new_tokens=int(g("LLM_MAX_NEW_TOKENS", "160")),
        seed=int(g("LLM_SEED", "42")),
        embedding_model=g("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        reranker_model=g("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        max_upload_mb=int(g("MAX_UPLOAD_MB", "25")),
        top_k=int(g("TOP_K", "3")),
        chunk_size=int(g("CHUNK_SIZE", "300")),
        chunk_overlap=int(g("CHUNK_OVERLAP", "60")),
        graph_max_chunks=int(g("GRAPH_MAX_CHUNKS", "6")),
        db_path=_resolve(g("DB_PATH"), "storage/ragbench.sqlite"),
        upload_dir=_resolve(g("UPLOAD_DIR"), "storage/uploads"),
        chroma_dir=_resolve(g("CHROMA_DIR"), "storage/chroma"),
        experiments_dir=_resolve(g("EXPERIMENTS_DIR"), "experiments"),
        cache_dir=_resolve(g("CACHE_DIR"), "storage/cache/joblib"),
        hf_token_set=bool(g("LLM_API_KEY") or g("GROQ_API_KEY") or g("GEMINI_API_KEY") or g("HF_API_TOKEN") or g("HF_TOKEN")),
    )


def infer_provider_from_key(token: str, default_provider: str = "groq") -> str:
    """Detect provider from standard API key prefixes when using a single LLM_API_KEY."""
    t = (token or "").strip()
    if t.startswith("gsk_"):
        return "groq"
    if t.startswith("AIza"):
        return "gemini"
    if t.startswith("hf_"):
        return "huggingface"
    return default_provider


def get_api_key(provider: str | None = None, env_file: Path | None = None) -> str:
    """Read the single configured API key from environment without storing it in Settings."""
    load_dotenv(env_file or ROOT / ".env", override=False)
    unified = (os.getenv("LLM_API_KEY") or "").strip()
    if unified:
        return unified
    p = (provider or os.getenv("LLM_PROVIDER") or "groq").lower()
    if p == "groq":
        return (os.getenv("GROQ_API_KEY") or "").strip()
    if p == "gemini":
        return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if p == "huggingface":
        return (os.getenv("HF_API_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    return ""


def resolve_active_backend(settings: Settings, env_file: Path | None = None) -> tuple[str, str, str]:
    """Return (provider, model, api_key) using the single .env configuration."""
    load_dotenv(env_file or ROOT / ".env", override=False)
    unified = (os.getenv("LLM_API_KEY") or "").strip()
    provider = (settings.llm_provider or "groq").lower()
    if unified:
        fallback = provider if provider != "ollama" else "groq"
        provider = infer_provider_from_key(unified, fallback)
    key = unified or get_api_key(provider, env_file)
    if provider == "groq":
        return "groq", settings.groq_model, key
    if provider == "gemini":
        return "gemini", settings.gemini_model, key
    if provider == "huggingface":
        return "huggingface", settings.hf_model, key
    return "ollama", settings.ollama_model, ""


def get_hf_token(env_file: Path | None = None) -> str:
    """Read HF token from environment without ever attaching it to Settings."""
    return get_api_key("huggingface", env_file)


def save_env_key(env_key: str, value: str, env_file: Path | None = None) -> None:
    """Persist an API key in the local .env file and current process env."""
    clean = value.strip()
    os.environ[env_key] = clean
    path = env_file or (ROOT / ".env")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    updated = False
    out = []
    for line in lines:
        if line.startswith(f"{env_key}=") or line.startswith(f"# {env_key}="):
            out.append(f"{env_key}={clean}")
            updated = True
        else:
            out.append(line)
    if not updated:
        out.append(f"{env_key}={clean}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def save_hf_token(token: str, env_file: Path | None = None) -> None:
    save_env_key("HF_API_TOKEN", token, env_file)
