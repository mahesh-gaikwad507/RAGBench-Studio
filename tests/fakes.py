"""Stand-ins for the model, embedder and reranker so pipeline logic can be tested without any model."""
import re

import numpy as np

from backend.app.database.repository import DocumentRepository
from backend.app.database.session import init_db
from backend.app.indexing import index_document
from backend.app.ingestion.service import ingest_upload
from backend.app.llm.base import BaseLLMProvider, LLMResponse
from backend.app.rag.resources import RAGResources
from backend.app.rag.types import RAGConfig
from backend.app.vector_store.memory_store import MemoryVectorStore
from tests.helpers import make_pdf

DIM = 128


class FakeEmbedder:
    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[hash(w) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, batch_size=32):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, q):
        return self._vec(q)


class FakeReranker:
    model_name = "fake-reranker"

    def rerank(self, query, passages):
        q = set(re.findall(r"\w+", query.lower()))
        return [float(len(q & set(re.findall(r"\w+", p.lower())))) for p in passages]


class FakeLLM(BaseLLMProvider):
    """Routes on distinctive phrases in each prompt. `overrides` maps a phrase to a reply or callable."""

    def __init__(self, overrides=None):
        self.overrides, self.calls, self.agent_calls = overrides or {}, [], 0

    def get_model_info(self):
        return {"provider": "fake", "model": "fake-model"}

    def estimate_tokens(self, text):
        return len(text) // 4

    def generate(self, prompt, **kw):
        self.calls.append(prompt)
        text = self._reply(prompt)
        return LLMResponse(text=text, input_tokens=len(prompt) // 4, output_tokens=max(1, len(text) // 4), latency_ms=1.0)

    def _reply(self, p):
        for phrase, reply in self.overrides.items():
            if phrase in p:
                return reply(p) if callable(reply) else reply
        if "Rewrite the question" in p:
            return "minimum cgpa eligibility placement"
        if "Which passages" in p:
            return '{"relevant": [1]}'
        if "supported by the passages" in p:
            return '{"verdict": "supported"}'
        if "require looking something up" in p:
            return '{"retrieve": true}'
        if "Classify the question" in p:
            return '{"category": "keyword"}'
        if "Extract factual relationships" in p:
            return '{"triples": [["students", "need", "minimum cgpa"], ["minimum cgpa", "is", "7.0"], ["ghost", "x", "y"]]}'
        if "key entities" in p:
            return '{"entities": ["minimum cgpa"]}'
        if "research agent" in p:
            self.agent_calls += 1
            if self.agent_calls == 1:
                return '{"action": "vector_search", "query": "minimum cgpa", "reason": "start"}'
            return '{"action": "answer", "query": "", "reason": "enough"}'
        if "grading an answer" in p:
            return '{"score": 8, "reason": "Matches the evidence."}'
        return "The minimum CGPA is 7.0 [1]."


DOC_PAGES = [
    "Placement policy. Students need a minimum CGPA of 7.0 to be eligible for campus placement.",
    "Backlogs: students with active backlogs cannot sit for placement drives. Attendance must be above 75 percent.",
]


def make_env(tmp_path, llm=None, cfg=None):
    db = str(tmp_path / "t.sqlite")
    init_db(db)
    repo, store, emb = DocumentRepository(db), MemoryVectorStore(), FakeEmbedder()
    r = ingest_upload("policy.pdf", make_pdf(DOC_PAGES), None, repo=repo, upload_dir=tmp_path / "up", max_upload_mb=5)
    index_document(r.document_id, repo=repo, embedder=emb, store=store, chunk_size=40, chunk_overlap=10,
                   embedding_model="fake")
    res = RAGResources(repo, emb, store, llm or FakeLLM(), FakeReranker(), [r.document_id])
    return res, cfg or RAGConfig(top_k=3, candidate_k=6), r.document_id
