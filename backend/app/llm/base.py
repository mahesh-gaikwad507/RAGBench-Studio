from dataclasses import dataclass


class LLMError(Exception):
    """Raised when the model backend fails; message is safe to show to users."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    load_ms: float = 0.0  # model load time reported by the backend (cold start)


class BaseLLMProvider:
    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        raise NotImplementedError

    def get_model_info(self) -> dict:
        raise NotImplementedError

    def estimate_tokens(self, text: str) -> int:
        raise NotImplementedError
