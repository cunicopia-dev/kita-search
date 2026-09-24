-- kita-search: hybrid_search.template.sql
-- Part of Keith's Information Technology Architecture (kita).
--
-- Adds triple hybrid search to one table: keyword full-text (tsvector),
-- trigram (pg_trgm) and semantic (pgvector), fused with weighted reciprocal
-- rank fusion (RRF).
--
-- Render it, do not edit it:  python -m kita_search render --help
-- The renderer fills these double-brace placeholders (named here without
-- braces, so that comments never receive a multi-line value):
--   SCHEMA, TABLE        the table that gets search
--   ID_COL, ID_TYPE      its primary key column and type (text, uuid, bigint, ...)
--   DOC_COL              the text column search reads; created as a generated
--                        column from DOC_EXPR if it does not exist yet
--   DOC_EXPR             SQL expression over the row that builds the document
--   TS_CONFIG            text search configuration (english, simple, ...)
--   DIM                  embedding dimensions (768 for nomic-embed-text)
--   NAME                 short name for this search surface; prefixes every
--                        object this file creates, and names the NOTIFY
--                        channel kita_search_NAME
--   PHRASE_MAX_CHARS     auto mode: a query shorter than this is a phrase
--
-- Idempotent: safe to re-run (IF NOT EXISTS / CREATE OR REPLACE).
-- Requires sql/00_extensions.sql (pg_trgm, vector) to have run once.
--
-- Lock note: adding a STORED generated column rewrites the table under an
-- ACCESS EXCLUSIVE lock. That is instant for thousands of rows and a
-- maintenance window for tens of millions. Re-runs do not rewrite.

BEGIN;

-- 1. The document and its full-text vector ---------------------------------
-- Generated columns cannot read other generated columns, so both are built
-- from the document expression. If {{DOC_COL}} already exists, it is kept
-- as it is.
ALTER TABLE {{SCHEMA}}.{{TABLE}}
  ADD COLUMN IF NOT EXISTS {{DOC_COL}} text
    GENERATED ALWAYS AS ({{DOC_EXPR}}) STORED;

ALTER TABLE {{SCHEMA}}.{{TABLE}}
  ADD COLUMN IF NOT EXISTS search_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('{{TS_CONFIG}}'::regconfig, coalesce({{DOC_EXPR}}, ''))) STORED;

-- 2. The embedding, and the fingerprint of the text it was made from ------
-- search_embedding_md5 = md5 of the {{DOC_COL}} value that was embedded.
-- A row whose fingerprint differs from md5({{DOC_COL}}) needs a (re)embed.
ALTER TABLE {{SCHEMA}}.{{TABLE}}
  ADD COLUMN IF NOT EXISTS search_embedding vector({{DIM}}),
  ADD COLUMN IF NOT EXISTS search_embedding_md5 text,
  ADD COLUMN IF NOT EXISTS search_embedded_at timestamptz;

-- 3. Indexes ----------------------------------------------------------------
CREATE INDEX IF NOT EXISTS {{NAME}}_search_tsv_gin
  ON {{SCHEMA}}.{{TABLE}} USING gin (search_tsv);

CREATE INDEX IF NOT EXISTS {{NAME}}_search_doc_trgm
  ON {{SCHEMA}}.{{TABLE}} USING gin ({{DOC_COL}} gin_trgm_ops);

CREATE INDEX IF NOT EXISTS {{NAME}}_search_embedding_hnsw
  ON {{SCHEMA}}.{{TABLE}} USING hnsw (search_embedding vector_cosine_ops);

-- The embed queue is the table itself: this partial index holds exactly the
-- rows whose embedding is missing or stale. Postgres maintains it on every
-- write, so no event can be lost and no queue table can drift.
CREATE INDEX IF NOT EXISTS {{NAME}}_search_embed_queue
  ON {{SCHEMA}}.{{TABLE}} ({{ID_COL}})
  WHERE search_embedding_md5 IS DISTINCT FROM md5({{DOC_COL}});

-- 4. Wake-up signal for the embed worker -----------------------------------
-- NOTIFY is only a doorbell; the queue index above is the truth. The payload
-- is constant, so a bulk insert delivers one notification per transaction.
CREATE OR REPLACE FUNCTION {{SCHEMA}}.{{NAME}}_search_notify()
RETURNS trigger LANGUAGE plpgsql AS $fn$
BEGIN
  PERFORM pg_notify('kita_search_{{NAME}}', '{{SCHEMA}}.{{TABLE}}');
  RETURN NULL;
END
$fn$;

CREATE OR REPLACE TRIGGER {{NAME}}_search_notify_insert
  AFTER INSERT ON {{SCHEMA}}.{{TABLE}}
  FOR EACH ROW EXECUTE FUNCTION {{SCHEMA}}.{{NAME}}_search_notify();

-- Fires only when the document changed, so the worker's own embedding
-- writes never ring the bell again.
CREATE OR REPLACE TRIGGER {{NAME}}_search_notify_update
  AFTER UPDATE ON {{SCHEMA}}.{{TABLE}}
  FOR EACH ROW
  WHEN (OLD.{{DOC_COL}} IS DISTINCT FROM NEW.{{DOC_COL}})
  EXECUTE FUNCTION {{SCHEMA}}.{{NAME}}_search_notify();

-- 5. Hybrid search -----------------------------------------------------------
-- Load pg_trgm and pgvector into this session first. Their settings
-- (pg_trgm.*, hnsw.*) only exist once the library is loaded; until then they
-- are placeholders, and Postgres lets only a superuser name a placeholder in
-- a function's SET clause. Calling one function from each loads it, so an
-- ordinary app role can run this migration too.
SELECT similarity('', '') AS load_pg_trgm, '[0]'::vector AS load_pgvector;


-- One call, three rankings, one fused list.
--
--   q            the query text. A phrase ("oauth token expiry") or a whole
--                document (a full pitch, an existing row's text).
--   q_embedding  the query's embedding, or NULL. NULL skips the semantic
--                signal; keyword and trigram still answer (degraded mode).
--   query_mode   'phrase' | 'document' | 'auto' (auto: a query shorter
--                than {{PHRASE_MAX_CHARS}} characters is a phrase).
--                phrase:   websearch_to_tsquery (AND, quotes, -not) and
--                          word_similarity (is the phrase inside the doc?)
--                document: OR of the query's lexemes and similarity (how
--                          alike are the two texts as wholes?)
--   w_fts, w_trgm, w_sem   RRF weights; 0 turns a signal off.
--   rrf_k        RRF damping constant. 60 is the literature default; a
--                smaller k makes the top of each list count for more.
--   pool         candidates each signal contributes before fusion.
--   trgm_min     trigram floor (similarity or word_similarity, 0-1).
--   sem_min      cosine-similarity floor for semantic candidates (0-1).
--   exclude_id   a row to leave out (the row you compare against).
--
-- score = sum over signals of weight / (rrf_k + rank). Each *_rank is the
-- row's 1-based rank in that signal (NULL: not a candidate there); each
-- *_score is that signal's own 0-1 measure: ts_rank_cd normalized,
-- trigram similarity, and cosine similarity.
CREATE OR REPLACE FUNCTION {{SCHEMA}}.{{NAME}}_hybrid_search(
  q           text,
  q_embedding vector      DEFAULT NULL,
  match_limit int         DEFAULT 10,
  w_fts       float8      DEFAULT 1.0,
  w_trgm      float8      DEFAULT 1.0,
  w_sem       float8      DEFAULT 1.0,
  rrf_k       int         DEFAULT 60,
  query_mode  text        DEFAULT 'auto',
  pool        int         DEFAULT 50,
  trgm_min    float8      DEFAULT 0.3,
  sem_min     float8      DEFAULT 0.0,
  exclude_id  {{ID_TYPE}} DEFAULT NULL
)
RETURNS TABLE (
  id            {{ID_TYPE}},
  score         float8,
  fts_rank      int,
  fts_score     float8,
  trgm_rank     int,
  trgm_score    float8,
  sem_rank      int,
  sem_score     float8,
  mode          text,
  semantic_used boolean
)
LANGUAGE plpgsql
-- These SET clauses scope the set_config() calls below to this function:
-- the caller's settings come back on exit.
SET pg_trgm.similarity_threshold = 0.3
SET pg_trgm.word_similarity_threshold = 0.6
SET hnsw.ef_search = 40
AS $fn$
DECLARE
  -- Parameters are copied into v_ locals so that no table column can
  -- shadow them inside the query.
  v_q      text    := btrim(coalesce(q, ''));
  v_emb    vector  := q_embedding;
  v_limit  int     := greatest(coalesce(match_limit, 10), 1);
  v_pool   int     := least(greatest(coalesce(pool, 50), 1), 1000);
  v_k      int     := greatest(coalesce(rrf_k, 60), 0);
  v_wf     float8  := greatest(coalesce(w_fts, 0), 0);
  v_wt     float8  := greatest(coalesce(w_trgm, 0), 0);
  v_ws     float8  := greatest(coalesce(w_sem, 0), 0);
  v_tmin   float8  := coalesce(trgm_min, 0.3);
  v_smin   float8  := coalesce(sem_min, 0);
  v_excl   {{ID_TYPE}} := exclude_id;
  v_phrase boolean;
  v_tsq    tsquery;
  v_trgm   text;
BEGIN
  IF coalesce(query_mode, 'auto') NOT IN ('auto', 'phrase', 'document') THEN
    RAISE EXCEPTION 'query_mode must be auto, phrase or document, not %', query_mode;
  END IF;
  IF v_q = '' AND v_emb IS NULL THEN
    RETURN;
  END IF;

  v_phrase := CASE coalesce(query_mode, 'auto')
                WHEN 'phrase'   THEN true
                WHEN 'document' THEN false
                ELSE length(v_q) < {{PHRASE_MAX_CHARS}}
              END;

  -- Keyword query. A phrase is typed by a person: AND semantics, with
  -- websearch syntax. A document would AND every word and match nothing, so
  -- it becomes an OR of its lexemes and ts_rank_cd rewards overlap.
  IF v_q <> '' THEN
    IF v_phrase THEN
      v_tsq := websearch_to_tsquery('{{TS_CONFIG}}'::regconfig, v_q);
    ELSE
      SELECT string_agg(
               '''' || replace(replace(l, '\', '\\'), '''', '''''') || '''', ' | '
             )::tsquery
        INTO v_tsq
        FROM unnest(tsvector_to_array(to_tsvector('{{TS_CONFIG}}'::regconfig, v_q))) AS l;
    END IF;
    IF v_tsq IS NOT NULL AND numnode(v_tsq) = 0 THEN
      v_tsq := NULL;  -- only stopwords: no keyword signal
    END IF;
  END IF;

  -- Trigram: the operator form (<% or %) rides the GIN index; the threshold
  -- the operator uses is the floor.
  PERFORM set_config('pg_trgm.similarity_threshold', v_tmin::text, true);
  PERFORM set_config('pg_trgm.word_similarity_threshold', v_tmin::text, true);
  PERFORM set_config('hnsw.ef_search', greatest(40, v_pool)::text, true);
  v_trgm := CASE WHEN v_phrase
    THEN 'word_similarity($1, t.{{DOC_COL}}) AS s FROM {{SCHEMA}}.{{TABLE}} t WHERE $1 <% t.{{DOC_COL}}'
    ELSE 'similarity(t.{{DOC_COL}}, $1) AS s FROM {{SCHEMA}}.{{TABLE}} t WHERE t.{{DOC_COL}} % $1'
  END;

  -- Dynamic SQL so each call is planned with its own values: a NULL
  -- embedding or a zero weight prunes that signal's scan outright.
  RETURN QUERY EXECUTE format($q$
    WITH fts AS (
      SELECT t.{{ID_COL}} AS key, ts_rank_cd(t.search_tsv, $2, 32)::float8 AS s
      FROM {{SCHEMA}}.{{TABLE}} t
      WHERE $2 IS NOT NULL AND $5 > 0 AND t.search_tsv @@ $2
        AND t.{{ID_COL}} IS DISTINCT FROM $11
      ORDER BY 2 DESC, 1
      LIMIT $8
    ), trg AS (
      SELECT t.{{ID_COL}} AS key, %s
        AND $1 <> '' AND $6 > 0 AND t.{{ID_COL}} IS DISTINCT FROM $11
      ORDER BY 2 DESC, 1
      LIMIT $8
    ), sem AS (
      SELECT t.{{ID_COL}} AS key, (1 - (t.search_embedding <=> $3))::float8 AS s
      FROM {{SCHEMA}}.{{TABLE}} t
      WHERE $3 IS NOT NULL AND $7 > 0 AND t.search_embedding IS NOT NULL
        AND t.{{ID_COL}} IS DISTINCT FROM $11
      ORDER BY t.search_embedding <=> $3
      LIMIT $8
    ), ranked AS (
      SELECT 'fts' AS sig, f.key, f.s, row_number() OVER (ORDER BY f.s DESC, f.key) AS r FROM fts f
      UNION ALL
      SELECT 'trgm', g.key, g.s::float8, row_number() OVER (ORDER BY g.s DESC, g.key) FROM trg g
      UNION ALL
      SELECT 'sem', m.key, m.s, row_number() OVER (ORDER BY m.s DESC, m.key) FROM sem m WHERE m.s >= $10
    )
    SELECT x.key,
           sum(CASE x.sig WHEN 'fts' THEN $5 WHEN 'trgm' THEN $6 ELSE $7 END / ($9 + x.r))::float8,
           (max(x.r) FILTER (WHERE x.sig = 'fts'))::int,
           max(x.s) FILTER (WHERE x.sig = 'fts'),
           (max(x.r) FILTER (WHERE x.sig = 'trgm'))::int,
           max(x.s) FILTER (WHERE x.sig = 'trgm'),
           (max(x.r) FILTER (WHERE x.sig = 'sem'))::int,
           max(x.s) FILTER (WHERE x.sig = 'sem'),
           $12,
           $3 IS NOT NULL AND $7 > 0
    FROM ranked x
    GROUP BY x.key
    ORDER BY 2 DESC, 1
    LIMIT $4
  $q$, v_trgm)
  USING v_q, v_tsq, v_emb, v_limit, v_wf, v_wt, v_ws, v_pool, v_k, v_smin, v_excl,
        CASE WHEN v_phrase THEN 'phrase' ELSE 'document' END;
END
$fn$;

-- 6. More like this row --------------------------------------------------------
-- Compares one row against the rest as a whole document, using the row's
-- stored embedding: no embedding call needed. If the row has no embedding
-- yet (or it is stale and ignore_stale is true), semantic is skipped and
-- semantic_used is false.
CREATE OR REPLACE FUNCTION {{SCHEMA}}.{{NAME}}_hybrid_similar(
  target       {{ID_TYPE}},
  match_limit  int     DEFAULT 10,
  w_fts        float8  DEFAULT 1.0,
  w_trgm       float8  DEFAULT 1.0,
  w_sem        float8  DEFAULT 1.0,
  rrf_k        int     DEFAULT 60,
  pool         int     DEFAULT 50,
  trgm_min     float8  DEFAULT 0.3,
  sem_min      float8  DEFAULT 0.0,
  ignore_stale boolean DEFAULT false
)
RETURNS TABLE (
  id            {{ID_TYPE}},
  score         float8,
  fts_rank      int,
  fts_score     float8,
  trgm_rank     int,
  trgm_score    float8,
  sem_rank      int,
  sem_score     float8,
  mode          text,
  semantic_used boolean
)
LANGUAGE plpgsql AS $fn$
DECLARE
  v_doc text;
  v_emb vector;
  v_md5 text;
BEGIN
  SELECT t.{{DOC_COL}}, t.search_embedding, t.search_embedding_md5
    INTO v_doc, v_emb, v_md5
    FROM {{SCHEMA}}.{{TABLE}} t
   WHERE t.{{ID_COL}} = target;
  IF NOT FOUND THEN
    RETURN;
  END IF;
  IF ignore_stale AND v_md5 IS DISTINCT FROM md5(v_doc) THEN
    v_emb := NULL;
  END IF;
  RETURN QUERY
    SELECT * FROM {{SCHEMA}}.{{NAME}}_hybrid_search(
      q => v_doc, q_embedding => v_emb, match_limit => match_limit,
      w_fts => w_fts, w_trgm => w_trgm, w_sem => w_sem, rrf_k => rrf_k,
      query_mode => 'document', pool => pool, trgm_min => trgm_min,
      sem_min => sem_min, exclude_id => target);
END
$fn$;

COMMIT;
