"""Keeps embeddings current: backfill once, then follow writes.

The queue is the table. A row needs an embedding when
search_embedding_md5 IS DISTINCT FROM md5(<doc_col>), and a partial index
holds exactly those rows. Triggers NOTIFY kita_search_<name> on insert and
on document change; that only wakes the worker early. A slow poll covers
anything a notification missed (worker down, connection dropped).

Safe to repeat, safe to run twice at once: no row locks are held while the
model runs, and each write is a compare-and-set on the text that was
embedded. If a row changed meanwhile, the write is a no-op and the row stays
queued for the next pass. This is the kita-batch contract: fetch is safe to
repeat, process tolerates re-delivery.
"""
import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

import psycopg
from psycopg import sql

from .config import SearchConfig
from .embed import EmbeddingUnavailable, to_pgvector
from .surface import Surface

log = logging.getLogger("kita_search.worker")


@dataclass
class PassReport:
    embedded: int = 0
    skipped_changed: int = 0   # row changed while embedding; stays queued
    empty: int = 0             # blank document; marked done, no vector
    remaining: int = 0


def _queue_sql(s: Surface) -> sql.Composed:
    t = sql.SQL("{}.{}").format(sql.Identifier(s.schema), sql.Identifier(s.table))
    return sql.SQL(
        "SELECT {id}, {doc}, md5({doc}) FROM {t}"
        " WHERE search_embedding_md5 IS DISTINCT FROM md5({doc})"
        " ORDER BY {id} LIMIT %s"
    ).format(id=sql.Identifier(s.id_col), doc=sql.Identifier(s.doc_col), t=t)


def _update_sql(s: Surface) -> sql.Composed:
    # Compare-and-set: only write if the row still holds the text we embedded.
    t = sql.SQL("{}.{}").format(sql.Identifier(s.schema), sql.Identifier(s.table))
    return sql.SQL(
        "UPDATE {t} SET search_embedding = %s::vector, search_embedding_md5 = %s,"
        " search_embedded_at = now() WHERE {id} = %s AND md5({doc}) = %s"
    ).format(id=sql.Identifier(s.id_col), doc=sql.Identifier(s.doc_col), t=t)


def queue_depth(conn, surface: Surface) -> int:
    t = sql.SQL("{}.{}").format(sql.Identifier(surface.schema), sql.Identifier(surface.table))
    q = sql.SQL("SELECT count(*) FROM {t} WHERE search_embedding_md5 IS DISTINCT FROM md5({doc})").format(
        t=t, doc=sql.Identifier(surface.doc_col))
    return conn.execute(q).fetchone()[0]


def run_pass(conn, surface: Surface, embedder, batch_size: int = 32, max_rows: Optional[int] = None) -> PassReport:
    """Embed queued rows until the queue is empty (or max_rows). Commits per batch.

    Raises EmbeddingUnavailable if the model is down; rows already written stay
    written, the rest stay queued.
    """
    report = PassReport()
    while max_rows is None or report.embedded < max_rows:
        rows = conn.execute(_queue_sql(surface), (batch_size,)).fetchall()
        if not rows:
            break
        todo = [r for r in rows if (r[1] or "").strip()]
        vectors = embedder.embed_documents([r[1] for r in todo]) if todo else []
        params = [(to_pgvector(v), r[2], r[0], r[2]) for r, v in zip(todo, vectors)]
        # A blank document has nothing to embed: record it as done, no vector.
        blank = [(None, r[2], r[0], r[2]) for r in rows if not (r[1] or "").strip()]
        written = 0
        with conn.transaction():
            cur = conn.cursor()
            for p in params + blank:
                cur.execute(_update_sql(surface), p)
                if cur.rowcount == 1:
                    written += 1
                    if p[0] is None:
                        report.empty += 1
                    else:
                        report.embedded += 1
                else:
                    report.skipped_changed += 1
        if not conn.autocommit:
            conn.commit()
        if written == 0:
            break  # every row changed under us; the next pass picks them up
    report.remaining = queue_depth(conn, surface)
    return report


def run_worker(
    dsn: str,
    surface: Surface,
    embedder,
    config: Optional[SearchConfig] = None,
    stop: Callable[[], bool] = lambda: False,
) -> None:
    """Long-running loop: drain the queue, then sleep until NOTIFY or poll.

    If the model is down, back off (up to 5 minutes) and try again. Nothing
    is lost meanwhile: the rows stay queued in the index.
    """
    config = config or SearchConfig()
    backoff = config.poll_seconds
    while not stop():
        try:
            with psycopg.connect(dsn, autocommit=True) as conn:
                conn.execute(sql.SQL("LISTEN {}").format(sql.Identifier(surface.channel)))
                log.info("listening on %s, queue depth %d", surface.channel, queue_depth(conn, surface))
                while not stop():
                    try:
                        rep = run_pass(conn, surface, embedder, config.batch_size)
                        if rep.embedded or rep.skipped_changed:
                            log.info("embedded %d, changed-during-embed %d, left %d",
                                     rep.embedded, rep.skipped_changed, rep.remaining)
                        backoff = config.poll_seconds
                        wait = config.poll_seconds
                    except EmbeddingUnavailable as e:
                        log.warning("model unavailable, retrying in %.0fs: %s", backoff, e)
                        wait, backoff = backoff, min(backoff * 2, 300)
                    # Sleep until a NOTIFY arrives or the poll interval passes.
                    for _ in conn.notifies(timeout=wait, stop_after=1):
                        pass
        except psycopg.OperationalError as e:
            log.warning("database connection lost, reconnecting in 5s: %s", e)
            time.sleep(5)
