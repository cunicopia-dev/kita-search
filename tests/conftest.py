"""Shared fixtures. DB tests need KITA_SEARCH_TEST_DSN (a scratch Postgres
with pgvector); without it they skip. Each test gets its own schema."""
import hashlib
import math
import os
import re
import uuid

import pytest

from kita_search import EmbeddingUnavailable, Surface, render
from kita_search.surface import EXTENSIONS

DIM = 32


class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts sharing words point the same
    way. Good enough to test plumbing without a model."""

    def __init__(self, down: bool = False):
        self.down = down
        self.calls = []

    def _vec(self, text):
        v = [0.0] * DIM
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v] if any(v) else [1.0 / math.sqrt(DIM)] * DIM

    def embed_documents(self, texts):
        self.calls.append(("docs", list(texts)))
        if self.down:
            raise EmbeddingUnavailable("fake model is down")
        return [self._vec(t) for t in texts]

    def embed_query(self, text, mode="phrase"):
        self.calls.append(("query", text, mode))
        if self.down:
            raise EmbeddingUnavailable("fake model is down")
        return self._vec(text)


NOTES = [
    (1, "OAuth token expiry monitor", "Watches OAuth tokens for rot and expiry and alerts before integrations break."),
    (2, "Re-consent campaigns", "Detects customer OAuth connections about to break and runs the re-consent emails."),
    (3, "Webhook replay", "One inbound webhook endpoint with retries, replay and a dead-letter queue."),
    (4, "Webhook tunnel", "Local webhook tunneling and inspection with delivery history and replay."),
    (5, "Recipe box", "Family recipes, searchable by ingredient."),
    (6, "API drift radar", "Nightly schema diffs against third-party APIs; alerts on breaking changes."),
    (7, "API double", "Records real API traffic, serves a local double in CI, flags drift nightly."),
]


@pytest.fixture(scope="session")
def dsn():
    value = os.environ.get("KITA_SEARCH_TEST_DSN")
    if not value:
        pytest.skip("KITA_SEARCH_TEST_DSN not set")
    import psycopg
    with psycopg.connect(value, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
            pytest.skip("pgvector not installed on the test server")
        conn.execute(EXTENSIONS.read_text())
    return value


@pytest.fixture
def db(dsn):
    import psycopg
    schema = "kst_" + uuid.uuid4().hex[:10]
    conn = psycopg.connect(dsn, autocommit=True)
    conn.execute(f"CREATE SCHEMA {schema}")
    conn.execute(f"CREATE TABLE {schema}.notes (id bigint PRIMARY KEY, title text NOT NULL, body text)")
    for row in NOTES:
        conn.execute(f"INSERT INTO {schema}.notes VALUES (%s, %s, %s)", row)
    surface = Surface(schema=schema, table="notes", doc_expr="title || ' ' || coalesce(body, '')", dim=DIM)
    try:
        yield conn, surface
    finally:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")
        conn.close()


@pytest.fixture
def migrated(db):
    conn, surface = db
    conn.execute(render(surface))
    return conn, surface
