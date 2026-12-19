"""Local inference through Ollama's HTTP API. Never pulls models, never uses the cloud."""
from __future__ import annotations

import time

import requests

from .base import BaseLLMProvider, LLMError, LLMResponse


class OllamaProvider(BaseLLMProvider):
    def __init__(self, base_url: str, model: str, temperature: float = 0.0, num_ctx: int = 8192,
                 max_tokens: int = 512, seed: int = 42, timeout: float = 900.0, keep_alive: str = "30m"):
        self.base_url, self.model = base_url.rstrip("/"), model
        self.temperature, self.num_ctx, self.max_tokens = temperature, num_ctx, max_tokens
        self.seed, self.timeout, self.keep_alive = seed, timeout, keep_alive

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        body = {
            "model": self.model, "prompt": prompt, "stream": False, "keep_alive": self.keep_alive,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_ctx": self.num_ctx,
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
                "seed": self.seed,
            },
        }
        started = time.perf_counter()
        resp = None
        for attempt in range(2):
            try:
                resp = requests.post(f"{self.base_url}/api/generate", json=body, timeout=self.timeout)
                break
            except requests.Timeout as exc:
                raise LLMError("The AI engine took too long to respond.") from exc
            except requests.ConnectionError as exc:
                if attempt == 1:
                    raise LLMError("Could not reach the AI engine. Please make sure it is running.") from exc
                time.sleep(0.5)
        if resp.status_code != 200:
            raise LLMError(f"The AI engine returned an error ({resp.status_code}). {resp.text[:150]}")
        data = resp.json()
        text = data.get("response", "")
        return LLMResponse(
            text=text,
            input_tokens=data.get("prompt_eval_count") or self.estimate_tokens(prompt),
            output_tokens=data.get("eval_count") or self.estimate_tokens(text),
            latency_ms=(time.perf_counter() - started) * 1000,
            load_ms=(data.get("load_duration") or 0) / 1e6,
        )

    def get_model_info(self) -> dict:
        return {"provider": "ollama", "model": self.model, "temperature": self.temperature,
                "num_ctx": self.num_ctx, "max_tokens": self.max_tokens, "seed": self.seed}

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
