"""Hybrid search from Python: embed the query, call the SQL function.

The fusion itself runs in Postgres ({name}_hybrid_search), so any language
can call it. This module adds the one step SQL cannot do: turning the query
into a vector. If that step fails, the search still runs on keyword and
trigram, and the result says semantic was skipped and why.
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional

from psycopg import sql

from .embed import EmbeddingUnavailable, to_pgvector
from .surface import Surface


@dataclass(frozen=True)
class Weights:
    """RRF weights per signal (0 turns one off) and the damping constant k."""
    fts: float = 1.0
    trgm: float = 1.0
    sem: float = 1.0
    k: int = 60


@dataclass
class Hit:
    id: Any
    score: float
    fts_rank: Optional[int]
    fts_score: Optional[float]
    trgm_rank: Optional[int]
    trgm_score: Optional[float]
    sem_rank: Optional[int]
    sem_score: Optional[float]


@dataclass
class SearchResult:
    hits: List[Hit] = field(default_factory=list)
    mode: str = "phrase"            # phrase | document
    semantic: str = "used"          # used | skipped | off
    semantic_reason: Optional[str] = None

    @property
    def degraded(self) -> bool:
        return self.semantic == "skipped"


_COLS = "id, score, fts_rank, fts_score, trgm_rank, trgm_score, sem_rank, sem_score, mode, semantic_used"


def pick_mode(q: str, mode: str = "auto", phrase_max_chars: int = 80) -> str:
    """Same rule as the SQL function's auto mode."""
    if mode in ("phrase", "document"):
        return mode
    if mode != "auto":
        raise ValueError("mode must be auto, phrase or document")
    return "phrase" if len(q.strip()) < phrase_max_chars else "document"


def _fn(qualified: str) -> sql.Composed:
    schema, name = qualified.split(".", 1)
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(name))


def _result(rows, mode: str, semantic: str, reason: Optional[str]) -> SearchResult:
    hits = [Hit(*r[:8]) for r in rows]
    if rows:
        mode = rows[0][8]
    return SearchResult(hits=hits, mode=mode, semantic=semantic, semantic_reason=reason)


def search(
    conn,
    surface: Surface,
    q: str,
    *,
    embedder=None,
    weights: Weights = Weights(),
    limit: int = 10,
    mode: str = "auto",
    pool: int = 50,
    trgm_min: float = 0.3,
    sem_min: float = 0.0,
    exclude_id: Any = None,
) -> SearchResult:
    """Search one surface. embedder=None (or w_sem=0) runs without semantic."""
    mode = pick_mode(q, mode, surface.phrase_max_chars)
    vector, semantic, reason = None, "off", None
    if weights.sem > 0 and embedder is not None:
        try:
            vector = to_pgvector(embedder.embed_query(q, mode))
            semantic = "used"
        except EmbeddingUnavailable as e:
            semantic, reason = "skipped", str(e)
    elif weights.sem > 0:
        semantic, reason = "skipped", "no embedder configured"
    query = sql.SQL(
        "SELECT " + _COLS + " FROM {}(q => %s, q_embedding => %s::vector, match_limit => %s,"
        " w_fts => %s, w_trgm => %s, w_sem => %s, rrf_k => %s, query_mode => %s, pool => %s,"
        " trgm_min => %s, sem_min => %s, exclude_id => %s)"
    ).format(_fn(surface.search_fn))
    rows = conn.execute(query, (q, vector, limit, weights.fts, weights.trgm, weights.sem, weights.k,
                                mode, pool, trgm_min, sem_min, exclude_id)).fetchall()
    return _result(rows, mode, semantic, reason)


def similar(
    conn,
    surface: Surface,
    target_id: Any,
    *,
    weights: Weights = Weights(),
    limit: int = 10,
    pool: int = 50,
    trgm_min: float = 0.3,
    sem_min: float = 0.0,
    ignore_stale: bool = False,
) -> SearchResult:
    """Rows most like an existing row. Uses its stored embedding: no model call."""
    query = sql.SQL(
        "SELECT " + _COLS + " FROM {}(target => %s, match_limit => %s, w_fts => %s, w_trgm => %s,"
        " w_sem => %s, rrf_k => %s, pool => %s, trgm_min => %s, sem_min => %s, ignore_stale => %s)"
    ).format(_fn(surface.similar_fn))
    rows = conn.execute(query, (target_id, limit, weights.fts, weights.trgm, weights.sem, weights.k,
                                pool, trgm_min, sem_min, ignore_stale)).fetchall()
    if weights.sem <= 0:
        return _result(rows, "document", "off", None)
    if rows and not rows[0][9]:
        return _result(rows, "document", "skipped", "target row has no current embedding yet")
    return _result(rows, "document", "used", None)
