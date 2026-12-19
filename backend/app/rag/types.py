from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RAGConfig:
    top_k: int = 3
    candidate_k: int = 10          # candidates fetched before fusion / reranking
    rrf_k: int = 60
    dense_weight: float = 1.0
    keyword_weight: float = 1.0
    graph_hops: int = 1
    graph_max_chunks: int = 6
    agent_max_iterations: int = 2
    agent_max_tool_calls: int = 2
    agent_max_seconds: float = 90.0
    agent_max_context_chunks: int = 5
    grade_chars: int = 400          # passage characters shown to the relevance grader


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    score: float
    rank: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RAGResult:
    architecture: str
    name: str
    model: str
    answer: str
    citations: list
    retrieved_chunks: list
    metrics: dict
    decisions: list
    config: dict
    status: str                    # completed | failed
    error: str | None
    timestamp: str
    cache_state: str = "unknown"
    abstained: bool = False
    evaluation: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
