"""Architecture registry: key -> implementation class (insertion order is the display order)."""
from backend.app.rag.adaptive import AdaptiveRAG
from backend.app.rag.advanced import AdvancedRAG
from backend.app.rag.agentic import AgenticRAG
from backend.app.rag.corrective import CorrectiveRAG
from backend.app.rag.graph import GraphRAG
from backend.app.rag.hybrid import HybridRAG
from backend.app.rag.naive import NaiveRAG
from backend.app.rag.self_rag import SelfRAG

ARCHITECTURES = {cls.key: cls for cls in
                 (NaiveRAG, AdvancedRAG, HybridRAG, GraphRAG, CorrectiveRAG, SelfRAG, AdaptiveRAG, AgenticRAG)}


def list_architectures() -> list[dict]:
    return [{"key": k, "name": c.name, "description": c.description} for k, c in ARCHITECTURES.items()]
