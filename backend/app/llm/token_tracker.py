from dataclasses import dataclass

from .base import LLMResponse


@dataclass
class TokenTracker:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    load_ms: float = 0.0

    def add(self, resp: LLMResponse) -> None:
        self.llm_calls += 1
        self.input_tokens += resp.input_tokens
        self.output_tokens += resp.output_tokens
        self.load_ms += resp.load_ms
