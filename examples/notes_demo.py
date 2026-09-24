"""End-to-end demo: a notes table gets hybrid search.

    DATABASE_URL=postgresql://... python examples/notes_demo.py

Creates schema kita_search_demo (dropped and recreated each run), applies the
migration, embeds the rows through Ollama on CPU, then runs three searches:
a phrase, a typo, and a whole document. Stop Ollama and run it again to see
degraded mode: keyword + trigram still answer, and semantic says "skipped".
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import psycopg  # noqa: E402

from kita_search import OllamaEmbedder, SearchConfig, Surface, render, run_pass, search, similar  # noqa: E402
from kita_search.embed import EmbeddingUnavailable  # noqa: E402
from kita_search.surface import EXTENSIONS  # noqa: E402

NOTES = [
    ("OAuth token expiry monitor", "Watches OAuth tokens for rot and expiry; alerts before integrations break."),
    ("Re-consent campaigns", "Finds customer OAuth connections about to break and runs the re-consent emails."),
    ("Webhook replay", "One inbound webhook endpoint with retries, replay and a dead-letter queue."),
    ("Webhook tunnel", "Local webhook tunneling and inspection with delivery history and replay."),
    ("Recipe box", "Family recipes, searchable by ingredient."),
    ("API drift radar", "Nightly schema diffs against third-party APIs; alerts on breaking changes."),
]


def show(label, res):
    print(f"\n{label}  [mode={res.mode}, semantic={res.semantic}"
          + (f": {res.semantic_reason}" if res.semantic_reason else "") + "]")
    for h in res.hits[:4]:
        sig = "  ".join(f"{name} #{rank} {score:.2f}" for name, rank, score in (
            ("kw", h.fts_rank, h.fts_score), ("trgm", h.trgm_rank, h.trgm_score), ("sem", h.sem_rank, h.sem_score))
            if rank)
        print(f"  {h.score:.4f}  {titles[h.id]:<28} {sig}")


cfg = SearchConfig()
if not cfg.database_url:
    sys.exit("set DATABASE_URL")
surface = Surface(schema="kita_search_demo", table="notes", id_col="id", id_type="bigint",
                  doc_expr="title || ' ' || coalesce(body, '')", dim=cfg.dim)

with psycopg.connect(cfg.database_url, autocommit=True) as conn:
    conn.execute(EXTENSIONS.read_text())  # needs a superuser once; a no-op after
    conn.execute("DROP SCHEMA IF EXISTS kita_search_demo CASCADE; CREATE SCHEMA kita_search_demo")
    conn.execute("CREATE TABLE kita_search_demo.notes (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
                 " title text NOT NULL, body text)")
    for title, body in NOTES:
        conn.execute("INSERT INTO kita_search_demo.notes (title, body) VALUES (%s, %s)", (title, body))
    conn.execute(render(surface))
    titles = dict(conn.execute("SELECT id, title FROM kita_search_demo.notes").fetchall())

    embedder = OllamaEmbedder(cfg)
    try:
        print("backfill:", run_pass(conn, surface, embedder))
    except EmbeddingUnavailable as e:
        print("backfill skipped, model unavailable:", e)

    show('phrase "oauth tokens about to expire"', search(conn, surface, "oauth tokens about to expire", embedder=embedder))
    show('typo "webhok replay"', search(conn, surface, "webhok replay", embedder=embedder))
    show("more like 'Webhook replay'", similar(conn, surface, 3))
