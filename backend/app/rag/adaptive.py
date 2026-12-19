from . import prompts
from .advanced import AdvancedRAG
from .agentic import AgenticRAG
from .base import BaseRAG, Trace
from .hybrid import HybridRAG
from .naive import NaiveRAG
from .utils import extract_json

ROUTES = {"simple": NaiveRAG, "keyword": HybridRAG, "complex": AdvancedRAG, "multi_hop": AgenticRAG}


class AdaptiveRAG(BaseRAG):
    key, name = "adaptive", "Adaptive RAG"
    description = "Looks at the type of question and picks the most suitable method to answer it."

    def _run(self, query: str, trace: Trace) -> str:
        out = extract_json(trace.ask(prompts.CLASSIFY.format(question=query), "classification", max_tokens=30)) or {}
        category = out.get("category")
        if category not in ROUTES:
            trace.decide(f"Classifier output unreadable ({category!r}); defaulting to 'simple'.")
            category = "simple"
        target = ROUTES[category](self.res, self.cfg)
        trace.decide(f"Question classified as '{category}'; routed to {target.name}.")
        trace.extra["route"] = target.key
        trace.extra["classification"] = category
        return target._run(query, trace)  # shares this run's trace so timings and tokens add up
