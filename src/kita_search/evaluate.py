"""Pick weights with evidence: score a labeled set, try a grid.

A labeled set is a list of (query, relevant_ids). Twenty honest pairs from
your own data beat any default. Metrics:

  MRR       mean over relevant items of 1 / rank (0 when not returned)
  recall@n  share of relevant items that appear in the top n
"""
import itertools
from typing import Callable, Dict, Hashable, Iterable, List, Sequence, Tuple

Labeled = Sequence[Tuple[str, Iterable[Hashable]]]


def score_run(ranked: Dict[str, List[Hashable]], labeled: Labeled, n: int = 3) -> Dict[str, float]:
    rr, hits, total = 0.0, 0, 0
    for query, relevant in labeled:
        got = ranked.get(query, [])
        for rel in relevant:
            total += 1
            if rel in got:
                pos = got.index(rel) + 1
                rr += 1.0 / pos
                hits += pos <= n
    return {"mrr": rr / total if total else 0.0, f"recall@{n}": hits / total if total else 0.0}


def grid(
    run: Callable[[str, dict], List[Hashable]],
    labeled: Labeled,
    space: Dict[str, Sequence],
    n: int = 3,
) -> List[Tuple[dict, Dict[str, float]]]:
    """Try every combination in space (e.g. {"fts": [0, 1], "sem": [1, 2], "k": [10, 60]}).

    run(query, params) returns ranked ids. Best first by MRR, then recall.
    """
    keys = list(space)
    results = []
    for combo in itertools.product(*(space[k] for k in keys)):
        params = dict(zip(keys, combo))
        ranked = {q: run(q, params) for q, _ in labeled}
        results.append((params, score_run(ranked, labeled, n)))
    return sorted(results, key=lambda r: (-r[1]["mrr"], -r[1][f"recall@{n}"]))
