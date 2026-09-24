"""kita-search command line.

  python -m kita_search render   --schema app --table notes --doc-expr "title || ' ' || body" > 20_notes_search.sql
  python -m kita_search apply    --schema app --table notes --doc-expr "..." [--extensions]
  python -m kita_search backfill --schema app --table notes
  python -m kita_search worker   --schema app --table notes
  python -m kita_search search   --schema app --table notes "oauth token expiry"

Connection and model come from the environment (.env.example).
"""
import argparse
import json
import logging
import sys

from .config import SearchConfig
from .embed import OllamaEmbedder
from .search import Weights, search
from .surface import EXTENSIONS, Surface, render
from .worker import queue_depth, run_pass, run_worker


def _surface(a) -> Surface:
    return Surface(schema=a.schema, table=a.table, doc_expr=a.doc_expr or "", id_col=a.id_col,
                   id_type=a.id_type, doc_col=a.doc_col, ts_config=a.ts_config, dim=a.dim,
                   name=a.name or "", phrase_max_chars=a.phrase_max_chars)


def _connect(cfg: SearchConfig):
    import psycopg
    if not cfg.database_url:
        sys.exit("DATABASE_URL must be set")
    return psycopg.connect(cfg.database_url, autocommit=True)


def main(argv=None) -> int:
    cfg = SearchConfig()
    p = argparse.ArgumentParser(prog="kita_search", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("render", "apply", "backfill", "worker", "search"):
        sp = sub.add_parser(name)
        sp.add_argument("--schema", required=True)
        sp.add_argument("--table", required=True)
        sp.add_argument("--doc-expr", default="", help="SQL expression building the document (render/apply)")
        sp.add_argument("--id-col", default="id")
        sp.add_argument("--id-type", default="bigint")
        sp.add_argument("--doc-col", default="search_doc")
        sp.add_argument("--ts-config", default="english")
        sp.add_argument("--dim", type=int, default=cfg.dim)
        sp.add_argument("--name", default="", help="surface name; defaults to the table name")
        sp.add_argument("--phrase-max-chars", type=int, default=cfg.phrase_max_chars)
        if name == "apply":
            sp.add_argument("--extensions", action="store_true", help="also run 00_extensions.sql (superuser)")
        if name == "search":
            sp.add_argument("query")
            sp.add_argument("--limit", type=int, default=10)
            sp.add_argument("--mode", default="auto", choices=["auto", "phrase", "document"])
            sp.add_argument("--w-fts", type=float, default=1.0)
            sp.add_argument("--w-trgm", type=float, default=1.0)
            sp.add_argument("--w-sem", type=float, default=1.0)
            sp.add_argument("--k", type=int, default=60)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = _surface(a)

    if a.cmd == "render":
        sys.stdout.write(render(s))
        return 0
    if a.cmd == "apply":
        migration = render(s)
        with _connect(cfg) as conn:
            if a.extensions:
                conn.execute(EXTENSIONS.read_text())
            conn.execute(migration)
            print(f"applied to {s.qualified_table}; queue depth {queue_depth(conn, s)}")
        return 0
    embedder = OllamaEmbedder(cfg)
    if a.cmd == "backfill":
        with _connect(cfg) as conn:
            rep = run_pass(conn, s, embedder, cfg.batch_size)
            print(json.dumps(rep.__dict__))
        return 0
    if a.cmd == "worker":
        run_worker(cfg.database_url, s, embedder, cfg)
        return 0
    if a.cmd == "search":
        with _connect(cfg) as conn:
            res = search(conn, s, a.query, embedder=embedder, limit=a.limit, mode=a.mode,
                         weights=Weights(a.w_fts, a.w_trgm, a.w_sem, a.k))
        print(json.dumps({"mode": res.mode, "semantic": res.semantic, "semantic_reason": res.semantic_reason,
                          "hits": [h.__dict__ for h in res.hits]}, default=str, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
