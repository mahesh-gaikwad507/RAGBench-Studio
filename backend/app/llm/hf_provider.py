"""OpenAI-compatible cloud LLM providers (Groq Free API, Google Gemini Free API, Hugging Face Router). Keeps keys private."""
from __future__ import annotations

import re
import time

import requests

from .base import BaseLLMProvider, LLMError, LLMResponse

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(
        self,
        api_token: str,
        model: str,
        base_url: str,
        provider_name: str = "api",
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int = 42,
        timeout: float = 60.0,
    ):
        self._api_token = (api_token or "").strip()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        if not self._api_token:
            raise LLMError(f"{self.provider_name} API key is missing. Paste your free key in the AI Engine panel.")

        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if self.provider_name != "gemini":
            body["seed"] = self.seed

        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }

        started = time.perf_counter()
        resp = None
        for attempt in range(2):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=body,
                    timeout=self.timeout,
                )
                break
            except requests.Timeout as exc:
                raise LLMError(f"{self.provider_name} API took too long to respond.") from exc
            except requests.ConnectionError as exc:
                if attempt == 1:
                    raise LLMError(f"Could not reach {self.provider_name} API. Check your internet connection.") from exc
                time.sleep(0.5)

        if resp.status_code == 402:
            raise LLMError(
                "Hugging Face Inference credits exhausted / payment required (402). "
                "Switch AI Engine to Groq Free API (console.groq.com), Gemini Free API (aistudio.google.com), or Local Ollama."
            )
        if resp.status_code in (401, 403):
            raise LLMError(f"{self.provider_name} rejected the API key/token. Please verify it and try again.")
        if resp.status_code == 429:
            raise LLMError(f"{self.provider_name} rate limit reached. Wait a few seconds and retry.")
        if resp.status_code != 200:
            raise LLMError(f"{self.provider_name} API returned an error ({resp.status_code}).")

        data = resp.json()
        choices = data.get("choices") or []
        raw_text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        text = _THINK_RE.sub("", raw_text).strip()
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or self.estimate_tokens(prompt)),
            output_tokens=int(usage.get("completion_tokens") or self.estimate_tokens(text)),
            latency_ms=(time.perf_counter() - started) * 1000,
            load_ms=0.0,
        )

    def get_model_info(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)


class HFInferenceProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        api_token: str,
        model: str = "meta-llama/Llama-3.2-3B-Instruct:fastest",
        base_url: str = "https://router.huggingface.co/v1",
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: int = 42,
        timeout: float = 60.0,
    ):
        super().__init__(
            api_token=api_token,
            model=model,
            base_url=base_url,
            provider_name="huggingface",
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            timeout=timeout,
        )
