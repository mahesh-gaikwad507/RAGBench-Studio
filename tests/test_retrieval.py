import numpy as np

from backend.app.ingestion.chunker import Chunk
from backend.app.retrieval.bm25_search import BM25Index
from backend.app.retrieval.fusion import reciprocal_rank_fusion
from backend.app.vector_store.memory_store import MemoryVectorStore


def test_bm25_ranks_exact_term_first():
    idx = BM25Index(["a", "b", "c"], ["students need cgpa 7.0", "library opens at nine", "cgpa cgpa cgpa policy"])
    top = idx.search("cgpa", 3)
    assert top[0][0] == "c" and "b" not in [i for i, _ in top]
    assert idx.search("zzzz", 3) == []


def test_rrf_rewards_agreement_and_weights():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]])
    assert [i for i, _ in fused][:2] == ["b", "c"] or [i for i, _ in fused][0] in ("b", "c")
    assert fused[0][0] in ("b", "c")  # appear in both lists
    heavy = reciprocal_rank_fusion([["a"], ["z"]], weights=[1.0, 5.0])
    assert heavy[0][0] == "z"


def test_memory_store_search_filter_delete():
    s = MemoryVectorStore()
    chunks = [Chunk("c1", "d1", 0, 1, "x"), Chunk("c2", "d2", 0, 1, "y")]
    s.add_documents(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert s.search(np.array([1.0, 0.0]), 1)[0][0] == "c1"
    assert [c for c, _ in s.search(np.array([1.0, 0.0]), 5, ["d2"])] == ["c2"]
    s.delete_document("d1")
    assert s.count() == 1
