"""Weighted reciprocal rank fusion, the reference implementation.

The SQL function does the same math in the database. This copy exists to
test it, and to fuse rankings that come from outside Postgres.

    score(d) = sum over signals s of  w_s / (k + rank_s(d))

rank is 1-based. A document missing from a signal's list gets nothing from
that signal. Ties break on the key, ascending, as in SQL.
"""
from typing import Dict, Hashable, List, Mapping, Sequence, Tuple

DEFAULT_K = 60


def rrf(
    rankings: Mapping[str, Sequence[Hashable]],
    weights: Mapping[str, float] = None,
    k: int = DEFAULT_K,
) -> List[Tuple[Hashable, float]]:
    """Fuse ranked lists. rankings: signal -> keys, best first.

    Returns (key, score) pairs, best first.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    weights = weights or {}
    scores: Dict[Hashable, float] = {}
    for signal, keys in rankings.items():
        w = float(weights.get(signal, 1.0))
        if w <= 0:
            continue
        for rank, key in enumerate(keys, start=1):
            scores[key] = scores.get(key, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def max_score(weights: Mapping[str, float], k: int = DEFAULT_K) -> float:
    """The best score possible: rank 1 in every weighted signal."""
    return sum(w for w in weights.values() if w > 0) / (k + 1)
