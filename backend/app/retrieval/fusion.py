"""Reciprocal Rank Fusion: score(d) = sum_i weight_i / (k + rank_i(d))."""


def reciprocal_rank_fusion(rank_lists: list[list[str]], weights: list[float] | None = None, k: int = 60) -> list[tuple[str, float]]:
    weights = weights or [1.0] * len(rank_lists)
    scores: dict[str, float] = {}
    for ranks, w in zip(rank_lists, weights):
        for pos, cid in enumerate(ranks, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + pos)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
