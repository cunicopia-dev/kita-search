"""kita-search: triple hybrid search in Postgres.

Keyword full-text (tsvector) + trigram (pg_trgm) + semantic (pgvector,
embeddings from a small local model via Ollama), fused with weighted
reciprocal rank fusion. The fusion runs in SQL; this package renders the
migration, embeds text, and keeps embeddings current.
"""
from .config import SearchConfig
from .embed import EmbeddingUnavailable, OllamaEmbedder, profile_for, to_pgvector
from .evaluate import grid, score_run
from .fusion import max_score, rrf
from .search import Hit, SearchResult, Weights, pick_mode, search, similar
from .surface import Surface, render
from .worker import PassReport, queue_depth, run_pass, run_worker

__all__ = [
    "SearchConfig", "EmbeddingUnavailable", "OllamaEmbedder", "profile_for", "to_pgvector",
    "grid", "score_run", "max_score", "rrf", "Hit", "SearchResult", "Weights", "pick_mode",
    "search", "similar", "Surface", "render", "PassReport", "queue_depth", "run_pass", "run_worker",
]
