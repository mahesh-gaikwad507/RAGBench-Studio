"""Read-only health checks. Never pulls or downloads models."""
from __future__ import annotations

import time

import requests


def check_ollama(base_url: str, model: str, timeout: float = 3.0) -> dict:
    """Query Ollama's /api/tags (the API behind `ollama list`)."""
    started = time.perf_counter()
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        names = [m.get("name", "") for m in resp.json().get("models", [])]
    except requests.RequestException as exc:
        return {
            "reachable": False,
            "model_installed": False,
            "installed_models": [],
            "latency_ms": None,
            "error": type(exc).__name__,
        }
    latency = (time.perf_counter() - started) * 1000
    installed = model in names or (":" not in model and f"{model}:latest" in names)
    return {
        "reachable": True,
        "model_installed": installed,
        "installed_models": names,
        "latency_ms": round(latency, 1),
        "error": None,
    }


def check_cloud_api(api_token: str, base_url: str, timeout: float = 3.0) -> dict:
    """Verify cloud OpenAI-compatible API reachability and presence of an API key."""
    token = (api_token or "").strip()
    if not token:
        return {
            "reachable": False,
            "model_installed": False,
            "token_set": False,
            "latency_ms": None,
            "error": "MissingToken",
        }
    started = time.perf_counter()
    try:
        resp = requests.get(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )
        # 200 or 401/403 still indicates endpoint is reachable; only fail on network errors or 5xx
        if resp.status_code >= 500:
            resp.raise_for_status()
    except requests.RequestException as exc:
        return {
            "reachable": False,
            "model_installed": False,
            "token_set": True,
            "latency_ms": None,
            "error": type(exc).__name__,
        }
    latency = (time.perf_counter() - started) * 1000
    return {
        "reachable": True,
        "model_installed": True,
        "token_set": True,
        "latency_ms": round(latency, 1),
        "error": None,
    }


def check_hf(api_token: str, base_url: str = "https://router.huggingface.co/v1", timeout: float = 3.0) -> dict:
    """Verify Hugging Face Router API reachability and presence of an API token."""
    return check_cloud_api(api_token, base_url, timeout=timeout)


def app_health() -> dict:
    return {"status": "healthy"}
