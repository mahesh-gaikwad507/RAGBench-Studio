"""Okapi BM25 keyword index (no external dependency)."""
from __future__ import annotations

import math
import re
from collections import Counter

_STOP = set("a an the and or of to in on for with is are was were be been it its this that as at by from".split())
_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids, self.k1, self.b = ids, k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1) for t, f in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        terms = tokenize(query)
        scored = []
        for i, doc in enumerate(self.docs):
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / denom
            if s > 0:
                scored.append((self.ids[i], s))
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k]
