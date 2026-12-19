from backend.app.registry import ARCHITECTURES


def test_eight_architectures_registered():
    assert list(ARCHITECTURES) == ["naive", "advanced", "hybrid", "graph", "corrective", "self_rag", "adaptive", "agentic"]
