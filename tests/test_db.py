"""Against a real Postgres with pgvector (KITA_SEARCH_TEST_DSN): the
migration is idempotent, the SQL fusion matches the reference math, the
embed queue and triggers behave, and search degrades instead of failing."""
import os
import threading

import psycopg
import pytest

from kita_search import Surface, Weights, queue_depth, render, rrf, run_pass, search, similar
from kita_search.embed import OllamaEmbedder, SearchConfig
from conftest import DIM, NOTES, FakeEmbedder

CATALOG = """
SELECT 'col', attname || ':' || format_type(atttypid, atttypmod) || ':' || attgenerated::text
  FROM pg_attribute WHERE attrelid = '{t}'::regclass AND attnum > 0 AND NOT attisdropped
UNION ALL
SELECT 'idx', indexdef FROM pg_indexes WHERE schemaname = '{s}' AND tablename = 'notes'
UNION ALL
SELECT 'trg', pg_get_triggerdef(oid) FROM pg_trigger WHERE tgrelid = '{t}'::regclass AND NOT tgisinternal
UNION ALL
SELECT 'fn', p.proname || md5(pg_get_functiondef(p.oid))
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = '{s}'
ORDER BY 1, 2
"""


def catalog(conn, surface):
    return conn.execute(CATALOG.format(t=surface.qualified_table, s=surface.schema)).fetchall()


# Migration -------------------------------------------------------------------

def test_migration_is_idempotent(db):
    conn, surface = db
    sql = render(surface)
    conn.execute(sql)
    first = catalog(conn, surface)
    run_pass(conn, surface, FakeEmbedder())
    before = conn.execute(f"SELECT id, search_embedding::text, search_embedding_md5 FROM {surface.qualified_table} ORDER BY id").fetchall()
    conn.execute(sql)
    conn.execute(sql)
    assert catalog(conn, surface) == first
    after = conn.execute(f"SELECT id, search_embedding::text, search_embedding_md5 FROM {surface.qualified_table} ORDER BY id").fetchall()
    assert after == before, "re-running the migration must not touch data or embeddings"
    assert queue_depth(conn, surface) == 0


def test_migration_keeps_an_existing_doc_column(db):
    conn, surface = db
    t = surface.qualified_table
    conn.execute(f"ALTER TABLE {t} ADD COLUMN search_doc text GENERATED ALWAYS AS (lower(title)) STORED")
    conn.execute(render(surface))
    assert conn.execute(f"SELECT search_doc FROM {t} WHERE id = 1").fetchone()[0] == "oauth token expiry monitor"
    kinds = {r[0] for r in catalog(conn, surface)}
    assert kinds == {"col", "idx", "trg", "fn"}


def test_expected_objects_exist(migrated):
    conn, surface = migrated
    idx = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = %s", (surface.schema,))}
    assert {"notes_search_tsv_gin", "notes_search_doc_trgm", "notes_search_embedding_hnsw",
            "notes_search_embed_queue"} <= idx


# Embed queue -------------------------------------------------------------------

def test_backfill_then_follow_changes(migrated):
    conn, surface = migrated
    t = surface.qualified_table
    assert queue_depth(conn, surface) == len(NOTES)
    rep = run_pass(conn, surface, FakeEmbedder(), batch_size=3)
    assert (rep.embedded, rep.remaining) == (len(NOTES), 0)
    assert run_pass(conn, surface, FakeEmbedder()).embedded == 0, "second pass is a no-op"
    conn.execute(f"UPDATE {t} SET body = 'now about gardening' WHERE id = 5")
    conn.execute(f"INSERT INTO {t} VALUES (99, 'New note', 'fresh text')")
    assert queue_depth(conn, surface) == 2
    assert run_pass(conn, surface, FakeEmbedder()).embedded == 2
    # A title-only change that does not alter the document? Not possible here;
    # an update that leaves the doc alone must not requeue.
    conn.execute(f"UPDATE {t} SET title = title WHERE id = 1")
    assert queue_depth(conn, surface) == 0


def test_blank_document_is_marked_done_without_a_vector(migrated):
    conn, surface = migrated
    t = surface.qualified_table
    conn.execute(f"INSERT INTO {t} VALUES (50, ' ', NULL)")
    rep = run_pass(conn, surface, FakeEmbedder())
    assert rep.empty == 1 and rep.remaining == 0
    assert conn.execute(f"SELECT search_embedding FROM {t} WHERE id = 50").fetchone()[0] is None


def test_write_is_compare_and_set(migrated, dsn):
    conn, surface = migrated
    t = surface.qualified_table

    class EditsWhileEmbedding(FakeEmbedder):
        def embed_documents(self, texts):
            with psycopg.connect(dsn, autocommit=True) as other:
                other.execute(f"UPDATE {t} SET body = 'edited mid-embed' WHERE id = 3")
            return super().embed_documents(texts)

    rep = run_pass(conn, surface, EditsWhileEmbedding(), batch_size=100)
    # Row 3 changed after it was read: its stale vector must not land. The
    # pass then re-reads it and embeds the text it holds now.
    assert rep.skipped_changed == 1
    assert rep.remaining == 0
    doc, emb, md5_ok = conn.execute(
        f"SELECT search_doc, search_embedding::text, search_embedding_md5 = md5(search_doc) FROM {t} WHERE id = 3"
    ).fetchone()
    assert "edited mid-embed" in doc and md5_ok
    expected = FakeEmbedder()._vec(doc)
    got = [float(x) for x in emb.strip("[]").split(",")]
    assert got == pytest.approx(expected, abs=1e-6)


def test_model_down_leaves_rows_queued(migrated):
    conn, surface = migrated
    with pytest.raises(Exception, match="down"):
        run_pass(conn, surface, FakeEmbedder(down=True))
    assert queue_depth(conn, surface) == len(NOTES)


def test_notify_on_insert_and_doc_change_only(migrated, dsn):
    conn, surface = migrated
    t = surface.qualified_table
    run_pass(conn, surface, FakeEmbedder())
    with psycopg.connect(dsn, autocommit=True) as listener:
        listener.execute(f"LISTEN {surface.channel}")

        def drain():
            return [n.payload for n in listener.notifies(timeout=0.3)]

        drain()
        conn.execute(f"INSERT INTO {t} VALUES (60, 'a', 'b'), (61, 'c', 'd')")
        assert drain() == [t], "one notification per transaction"
        conn.execute(f"UPDATE {t} SET search_embedded_at = now()")
        assert drain() == [], "embedding writes must not ring the bell"
        conn.execute(f"UPDATE {t} SET body = 'changed' WHERE id = 1")
        assert drain() == [t]


# Search ------------------------------------------------------------------------

@pytest.fixture
def embedded(migrated):
    conn, surface = migrated
    run_pass(conn, surface, FakeEmbedder())
    return conn, surface


@pytest.mark.parametrize("weights", [Weights(), Weights(1, 0.5, 2, 10), Weights(0, 1, 1, 0), Weights(2, 1, 0, 60)])
@pytest.mark.parametrize("q", ["oauth token", "webhook replay and retries",
                               "Watches OAuth tokens for rot and expiry and alerts before any of the integrations break."])
def test_sql_fusion_matches_reference(embedded, weights, q):
    conn, surface = embedded
    res = search(conn, surface, q, embedder=FakeEmbedder(), weights=weights, limit=100, trgm_min=0.05)
    assert res.hits
    rankings = {}
    for sig in ("fts", "trgm", "sem"):
        ranked = sorted((getattr(h, sig + "_rank"), h.id) for h in res.hits if getattr(h, sig + "_rank"))
        assert [r for r, _ in ranked] == list(range(1, len(ranked) + 1)), f"{sig} ranks must be 1..n"
        rankings[sig] = [key for _, key in ranked]
    expected = rrf(rankings, {"fts": weights.fts, "trgm": weights.trgm, "sem": weights.sem}, weights.k)
    assert [h.id for h in res.hits] == [key for key, _ in expected]
    for h, (_, score) in zip(res.hits, expected):
        assert h.score == pytest.approx(score, rel=1e-9)


def test_signal_ranks_follow_their_scores(embedded):
    conn, surface = embedded
    res = search(conn, surface, "webhook", embedder=FakeEmbedder(), limit=100, trgm_min=0.05)
    for sig in ("fts", "trgm", "sem"):
        pairs = sorted((getattr(h, sig + "_rank"), getattr(h, sig + "_score")) for h in res.hits if getattr(h, sig + "_rank"))
        scores = [s for _, s in pairs]
        assert scores == sorted(scores, reverse=True)
        assert all(0 <= s <= 1.0000001 for s in scores)


def test_degraded_mode_still_answers(embedded):
    conn, surface = embedded
    res = search(conn, surface, "webhook replay", embedder=FakeEmbedder(down=True))
    assert res.semantic == "skipped" and res.degraded
    assert "down" in res.semantic_reason
    assert res.hits and {h.id for h in res.hits[:2]} == {3, 4}
    assert all(h.sem_rank is None for h in res.hits)


def test_degraded_mode_with_real_client_and_dead_ollama(embedded):
    conn, surface = embedded
    dead = OllamaEmbedder(SearchConfig(ollama_url="http://127.0.0.1:1", dim=DIM))
    res = search(conn, surface, "webhok replay", embedder=dead)
    assert res.semantic == "skipped" and "unreachable" in res.semantic_reason
    assert res.hits[0].id in (3, 4), "a typo still finds it through trigram"


def test_no_embedder_and_zero_weight(embedded):
    conn, surface = embedded
    assert search(conn, surface, "webhook").semantic == "skipped"
    res = search(conn, surface, "webhook", embedder=FakeEmbedder(), weights=Weights(sem=0))
    assert res.semantic == "off" and all(h.sem_rank is None for h in res.hits)


def test_semantic_used(embedded):
    conn, surface = embedded
    res = search(conn, surface, "recipes by ingredient", embedder=FakeEmbedder())
    assert res.semantic == "used" and res.hits[0].id == 5 and res.hits[0].sem_rank == 1


def test_phrase_and_document_modes(embedded):
    conn, surface = embedded
    short = search(conn, surface, "oauth expiry", embedder=FakeEmbedder())
    assert short.mode == "phrase" and short.hits[0].id == 1
    # A paraphrased pitch: AND would match nothing; document mode ORs lexemes.
    pitch = ("Dunning for OAuth: detect which customer connections are about to break, "
             "then run the re-consent emails for you.")
    long = search(conn, surface, pitch, embedder=FakeEmbedder())
    assert long.mode == "document"
    assert long.hits[0].id == 2 and long.hits[0].fts_rank == 1
    phrase_forced = search(conn, surface, pitch, embedder=FakeEmbedder(), mode="phrase")
    assert all(h.fts_rank is None for h in phrase_forced.hits)


def test_similar_uses_stored_embedding_and_excludes_target(embedded):
    conn, surface = embedded
    res = similar(conn, surface, 3)
    assert res.semantic == "used"
    assert 3 not in [h.id for h in res.hits]
    assert res.hits[0].id == 4
    assert similar(conn, surface, 12345).hits == []


def test_similar_without_embedding_is_skipped(migrated):
    conn, surface = migrated
    res = similar(conn, surface, 3)
    assert res.semantic == "skipped" and res.hits[0].id == 4


def test_similar_ignore_stale(embedded):
    conn, surface = embedded
    conn.execute(f"UPDATE {surface.qualified_table} SET body = 'totally different now' WHERE id = 3")
    assert similar(conn, surface, 3, ignore_stale=True).semantic == "skipped"
    assert similar(conn, surface, 3).semantic == "used"


def test_awkward_queries_do_not_error(embedded):
    conn, surface = embedded
    fe = FakeEmbedder()
    assert search(conn, surface, "the and of", embedder=fe).hits is not None  # stopwords only
    assert search(conn, surface, "", embedder=None, weights=Weights(sem=0)).hits == []
    weird = "O'Reilly's \\ back\\slash 'quoted' & | ! ( ) :* <-> " * 3
    search(conn, surface, weird, embedder=fe, mode="document")
    search(conn, surface, weird, embedder=fe, mode="phrase")


def test_caller_settings_survive_the_call(embedded):
    conn, surface = embedded
    with conn.transaction():
        conn.execute("SET LOCAL pg_trgm.similarity_threshold = 0.77")
        conn.execute("SET LOCAL hnsw.ef_search = 55")
        search(conn, surface, "webhook", embedder=FakeEmbedder(), trgm_min=0.05, pool=200)
        assert conn.execute("SHOW pg_trgm.similarity_threshold").fetchone()[0] == "0.77"
        assert conn.execute("SHOW hnsw.ef_search").fetchone()[0] == "55"


def test_concurrent_passes_do_not_double_write(migrated, dsn):
    conn, surface = migrated
    reports = []

    def worker():
        with psycopg.connect(dsn, autocommit=True) as c:
            reports.append(run_pass(c, surface, FakeEmbedder(), batch_size=2))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert queue_depth(conn, surface) == 0
    assert sum(r.embedded for r in reports) >= len(NOTES)


@pytest.mark.skipif(not os.environ.get("KITA_SEARCH_TEST_OLLAMA"), reason="set KITA_SEARCH_TEST_OLLAMA=1 to use a live Ollama")
def test_live_ollama_end_to_end(dsn):
    cfg = SearchConfig()
    with psycopg.connect(dsn, autocommit=True) as conn:
        schema = "kst_live"
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE; CREATE SCHEMA {schema}")
        try:
            conn.execute(f"CREATE TABLE {schema}.notes (id bigint PRIMARY KEY, title text NOT NULL, body text)")
            for row in NOTES:
                conn.execute(f"INSERT INTO {schema}.notes VALUES (%s, %s, %s)", row)
            s = Surface(schema=schema, table="notes", doc_expr="title || ' ' || coalesce(body, '')", dim=cfg.dim)
            conn.execute(render(s))
            e = OllamaEmbedder(cfg)
            assert run_pass(conn, s, e).remaining == 0
            res = search(conn, s, "tokens that are about to expire", embedder=e)
            assert res.semantic == "used" and res.hits[0].id in (1, 2)
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def test_multiline_doc_expr_applies(db):
    conn, surface = db
    s = Surface(schema=surface.schema, table="notes", dim=DIM,
                doc_expr="lower(\n    title || ' ' ||\n    coalesce(body, '')\n  )")
    conn.execute(render(s))
    conn.execute(render(s))
    assert conn.execute(f"SELECT search_doc FROM {s.qualified_table} WHERE id = 5").fetchone()[0] == \
        "recipe box family recipes, searchable by ingredient."


def test_app_role_can_apply_and_search(db, dsn):
    """An ordinary role that owns the table can run the migration (twice, in
    fresh sessions) and search. pgvector itself was created by a superuser."""
    conn, surface = db
    if not conn.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()[0]:
        pytest.skip("needs a superuser DSN to create the test role")
    role = surface.schema + "_app"
    conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD 'kst'")
    try:
        conn.execute(f"ALTER SCHEMA {surface.schema} OWNER TO {role}")
        conn.execute(f"ALTER TABLE {surface.qualified_table} OWNER TO {role}")
        app_dsn = psycopg.conninfo.make_conninfo(dsn, user=role, password="kst")
        for _ in range(2):
            with psycopg.connect(app_dsn, autocommit=True) as app:
                app.execute(render(surface))
        with psycopg.connect(app_dsn, autocommit=True) as app:
            run_pass(app, surface, FakeEmbedder())
            res = search(app, surface, "webhook replay", embedder=FakeEmbedder())
            assert res.semantic == "used" and res.hits[0].id in (3, 4)
    finally:
        conn.execute(f"REASSIGN OWNED BY {role} TO current_user")
        conn.execute(f"DROP OWNED BY {role}")
        conn.execute(f"DROP ROLE {role}")
