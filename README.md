# kita-search

Triple hybrid search in Postgres: **keyword** full-text (tsvector),
**trigram** (pg_trgm) and **semantic** (pgvector, with embeddings from a small
local model served by Ollama on CPU), fused into one ranking with weighted
reciprocal rank fusion (RRF).

Part of [KITA](https://github.com/cunicopia-dev/kita) (Keith's Information
Technology Architecture), a micro-SaaS framework of small, composable,
production-proven parts. Each kita repo does one job and does it without
dragging in a product.

The fusion runs in SQL, so any language can call it. The Python package
renders the migration, turns text into vectors, and keeps the vectors current.

## What's inside

| Path | What |
|---|---|
| `sql/00_extensions.sql` | `pg_trgm` + `vector`. Run once per database as a superuser (pgvector is not a trusted extension). |
| `sql/hybrid_search.template.sql` | The migration, with `{{PLACEHOLDERS}}`. Adds to one table: a tsvector column + GIN, a trigram GIN, `search_embedding vector(N)` + HNSW, the embed queue index, the NOTIFY triggers, and two functions: `<name>_hybrid_search()` and `<name>_hybrid_similar()`. Idempotent. |
| `src/kita_search/` | Python core (~700 lines, one dependency: psycopg 3). `surface.py` renders the template; `embed.py` is the Ollama client; `search.py` embeds the query and calls SQL; `worker.py` backfills and follows writes; `fusion.py` is the reference RRF; `evaluate.py` scores a labeled set and grid-searches weights. |
| `python -m kita_search` | CLI: `render`, `apply`, `backfill`, `worker`, `search`. |
| `examples/notes_demo.py` | End to end on a demo table: migrate, embed, three searches. Stop Ollama and run it again to see degraded mode. |
| `tests/` | Fusion math, the Ollama client's failure modes, template rendering (no DB needed). With `KITA_SEARCH_TEST_DSN`: migration idempotency, SQL fusion equals the reference math, queue and triggers, degraded mode, a non-superuser apply. |
| `.env.example` | Every env var, as shapes. No secrets. |

## How a query runs

```
query text ──► embed (Ollama, CPU, 2 s timeout) ──► vector, or NULL if the model is down
                                                          │
<name>_hybrid_search(q, q_embedding, weights, k, mode)    ▼
  keyword   search_tsv @@ tsquery            → ranked by ts_rank_cd
  trigram   doc <% q  (phrase)  / doc % q (document) → ranked by word_similarity / similarity
  semantic  ORDER BY embedding <=> q_embedding (HNSW) → ranked by cosine   [skipped if NULL]
  fuse      score = Σ weight_s / (k + rank_s)    one row per id, with every rank and score
```

- **Phrase vs document.** A short query (under 80 characters, tunable) is a
  phrase someone typed: `websearch_to_tsquery` (AND, quotes, `-not`) and
  `word_similarity` (is this phrase inside the document?). A long query, or a
  row compared with other rows, is a document: an OR of its lexemes and
  `similarity` (how alike are the two texts as wholes?). Pass
  `query_mode => 'phrase' | 'document'` to override.
- **Every signal is visible.** Each row carries `fts_rank/fts_score`,
  `trgm_rank/trgm_score`, `sem_rank/sem_score` (NULL where it was not a
  candidate), so a caller can explain a result or apply its own floor.
- **Degraded mode.** No vector means no semantic signal. Keyword and trigram
  still answer. `search()` returns `semantic="skipped"` with the reason;
  SQL returns `semantic_used = false`. Nothing throws.

## Adopt it

```bash
# 1. once per database, as a superuser
psql "$SUPERUSER_URL" -f sql/00_extensions.sql

# 2. render the migration for your table and commit it to your repo
pip install "git+https://github.com/cunicopia-dev/kita-search"
python -m kita_search render --schema app --table notes --id-type bigint \
  --doc-expr "title || ' ' || coalesce(body, '')" > migrations/20_notes_search.sql
psql "$DATABASE_URL" -f migrations/20_notes_search.sql     # the app role is enough

# 3. embed the existing rows, then keep them current
ollama pull nomic-embed-text
python -m kita_search backfill --schema app --table notes
python -m kita_search worker   --schema app --table notes  # systemd / supervisor

# 4. search
python -m kita_search search --schema app --table notes "oauth tokens about to expire"
```

From Python:

```python
from kita_search import OllamaEmbedder, Surface, Weights, search, similar

notes = Surface(schema="app", table="notes", id_type="bigint", doc_expr="")
res = search(conn, notes, "webhok replay", embedder=OllamaEmbedder(), weights=Weights(1, 0.5, 2, 20))
res.semantic        # "used" | "skipped" | "off"
res.hits[0].id, res.hits[0].sem_score
similar(conn, notes, 42)   # rows like row 42; uses its stored vector, no model call
```

From any language, call SQL directly. Pass the query's embedding as
pgvector text (`'[0.1,0.2,…]'::vector`) or NULL:

```sql
SELECT * FROM app.notes_hybrid_search(q => 'oauth expiry', q_embedding => $1::vector,
                                      w_sem => 2, rrf_k => 20, match_limit => 10);
SELECT * FROM app.notes_hybrid_similar(target => 42);
```

Placeholders: `SCHEMA`, `TABLE`, `ID_COL`/`ID_TYPE` (the primary key),
`DOC_COL` (default `search_doc`; created as a generated column from
`DOC_EXPR` if it does not exist, kept as-is if it does), `DOC_EXPR` (SQL over
the row that builds the document), `TS_CONFIG` (`english`, `simple`, …), `DIM`
(768), `NAME` (object prefix and NOTIFY channel; default the table name),
`PHRASE_MAX_CHARS` (80). One search surface per table.

## Keeping embeddings current: the queue is the table

`search_embedding_md5` records the md5 of the text that was embedded. A row
needs work when `search_embedding_md5 IS DISTINCT FROM md5(search_doc)`, and a
partial index (`<name>_search_embed_queue`) holds exactly those rows.
Postgres maintains it on every insert and update, so no event can be lost and
no queue table can drift from the data.

- **Triggers** `NOTIFY kita_search_<name>` on insert and when the document
  changes. The notification only wakes the worker early. The worker's own
  embedding writes do not fire it.
- **The worker** (`run_worker`) drains the queue, then waits for a NOTIFY or
  the poll interval (30 s), whichever comes first. The poll covers missed
  notifications, such as a worker restart.
- **Compare-and-set writes.** No row lock is held while the model runs. Each
  write says `WHERE md5(doc) = <md5 of the text embedded>`. A row edited
  mid-embed keeps its new text queued, never a stale vector. Two workers at
  once are safe. This is the kita-batch contract: fetch is safe to repeat,
  process tolerates re-delivery.
- **Model down.** The worker backs off (up to 5 minutes) and retries. Rows
  wait in the index meanwhile.

Why not embed inside Postgres? Calling HTTP from a trigger (pg_net, pgai)
puts model latency and failures inside the writer's transaction. Why not a
queue table? It can drift from the rows it describes. The md5 index is exact
and costs one small index.

**Small table, rare writes?** Skip the worker: before each search, embed
whatever the queue index holds (a handful of rows) and write it back with the
same compare-and-set. C4's factory does this. Its similar-ideas search embeds
a just-created idea before comparing it.

## The model: nomic-embed-text, on CPU

CPU is the default (`KITA_SEARCH_NUM_GPU=0`, sent as Ollama's `num_gpu: 0`).
Small embedding models are fast on CPU, and they never compete with other
work for a GPU. To offload to a GPU instead, set `KITA_SEARCH_NUM_GPU`
empty (Ollama decides) or to a layer count.

Candidates were measured on real data: 36 product pitches with known
near-duplicate pairs, plus 6 short phrase queries, on a desktop CPU (Ollama,
`num_gpu: 0`):

| Model | Dims | Size | Doc-to-doc MRR | Pairs in top 3 | Phrase MRR | CPU per doc | CPU per query |
|---|---|---|---|---|---|---|---|
| **nomic-embed-text** | 768 | 274 MB | 0.75 | 9/10 | 0.72 | 141 ms | 20 ms |
| embeddinggemma | 768 | 622 MB | 0.73 | 9/10 | 0.71 | 166 ms | 46 ms |
| all-minilm | 384 | 46 MB | 0.76 | 9/10 | 0.71 | 72 ms | 10 ms |
| mxbai-embed-large | 1024 | 670 MB | 0.74 | 9/10 | 0.72 | 967 ms | 69 ms |
| qwen3-embedding:0.6b | 1024 | 639 MB | 0.77 | 8/10 | 0.73 | 1034 ms | 343 ms |

Quality is a tie within noise. nomic-embed-text wins on the rest: fast on CPU,
768 dimensions (a 3 KB vector per row, a small HNSW index), an 8k-token
context (all-minilm truncates at 256 tokens, too short for general
documents), and known task prefixes (`search_query:` / `search_document:`,
applied by `embed.py`). Switching models means a new `DIM`, a profile in
`embed.py`, and a re-embed: `UPDATE t SET search_embedding_md5 = NULL`
requeues every row. If the dimensions change, alter the column first.

## Picking weights

Start at `w_fts=1, w_trgm=1, w_sem=1, k=60` (the RRF paper's k), then measure.
Twenty labeled pairs from your own data beat any default:

```python
from kita_search import grid
labeled = [("oauth token expiry", ["oauthpulse", "reauth-radar"]), ...]
best = grid(lambda q, p: [h.id for h in search(conn, s, q, embedder=e,
            weights=Weights(p["fts"], p["trgm"], p["sem"], p["k"])).hits],
            labeled, {"fts": [0, .5, 1], "trgm": [0, .5, 1], "sem": [1, 2], "k": [5, 20, 60]})
```

What usually holds:

- **Near-duplicate detection (document vs document):** raise semantic. Trigram
  on whole documents rewards shared boilerplate. In C4's factory ideas,
  trigram alone found 7 of 10 known duplicate pairs in the top 3, and
  `fts 1, trgm 0.5, sem 2, k 20` found 9 of 10.
- **Search boxes (short phrases):** keep trigram for typos and keyword for
  exact names and codes. Semantic alone misses a product name it has never
  seen.
- **k:** it controls how much the top of each list counts. 60 suits large
  corpora. For a few hundred rows, 10 to 20 lets a clear first place win.
- **A weight of 0** turns a signal off and skips its scan.

`score` is a rank fusion. It orders results but is not a similarity. To
show people a number, use a signal's own score (`sem_score` is cosine
similarity). Raw cosine bunches up: unrelated texts often score 0.5 to 0.7.
Calibrate it on your data (map the unrelated mean to 0 and a known
duplicate to 1), and filter on that.

## Ops notes

- **pgvector must be on the server.** On a Docker Postgres, build `FROM` the
  exact image you run (pin the digest) and compile pgvector from a pinned tag
  in a builder stage. Copy only its files into the final stage. Never switch
  to an image with a different libc (Alpine musl ↔ Debian glibc): collation
  changes can silently corrupt text indexes.
- **Superuser once, app role after.** `CREATE EXTENSION vector` needs a
  superuser. The migration itself runs as the table owner. It loads both
  libraries before creating the functions, because Postgres refuses a
  non-superuser a function `SET` clause on a setting whose library is not
  loaded yet.
- **Locks.** The first apply adds STORED generated columns, which rewrites
  the table under an ACCESS EXCLUSIVE lock. That is instant for thousands of
  rows and needs a window for millions. Re-runs change nothing.
- **Cold start.** Ollama unloads an idle model. The first embed after that
  takes about 3 s on CPU, longer than the 2 s query timeout, so that one
  query runs degraded. `KITA_SEARCH_KEEP_ALIVE` (default 30m) sets how long
  the model stays loaded. It costs about 0.6 GB of RAM.
- **HNSW recall.** The function raises `hnsw.ef_search` to the candidate pool
  (default 50) for the call and restores it after, so the semantic signal
  sees the whole pool.
- **Stale vectors** are used until the worker catches up (seconds).
  `<name>_hybrid_similar(..., ignore_stale => true)` skips a target whose
  text changed since it was embedded.
- **Stopword-only queries** get no keyword signal. Trigram and semantic
  still answer.

## Environment

| Var | Default | Notes |
|---|---|---|
| `DATABASE_URL` | none | required by the CLI and the worker |
| `KITA_SEARCH_OLLAMA_URL` | `http://127.0.0.1:11434` | |
| `KITA_SEARCH_MODEL` | `nomic-embed-text` | add a profile in `embed.py` for other models |
| `KITA_SEARCH_DIM` | `768` | must match `vector(N)` in the migration |
| `KITA_SEARCH_NUM_GPU` | `0` | `0` = CPU. Empty = Ollama decides. N = offload N layers |
| `KITA_SEARCH_KEEP_ALIVE` | `30m` | how long Ollama keeps the model loaded |
| `KITA_SEARCH_QUERY_TIMEOUT` | `2.0` | seconds; past it, the query runs degraded |
| `KITA_SEARCH_BATCH_TIMEOUT` | `120` | seconds per worker batch |
| `KITA_SEARCH_BATCH_SIZE` | `32` | |
| `KITA_SEARCH_POLL_SECONDS` | `30` | worker safety-net poll |
| `KITA_SEARCH_PHRASE_MAX_CHARS` | `80` | must match the rendered template |
| `KITA_SEARCH_TEST_DSN` | none | tests only: a scratch Postgres with pgvector |

Secrets are never committed. `.env` is gitignored. Only shapes live in
`.env.example`.

## Tests

```bash
pip install -e ".[test]"
pytest                                               # pure tests; DB tests skip
KITA_SEARCH_TEST_DSN=postgresql://... pytest         # + Postgres with pgvector
KITA_SEARCH_TEST_OLLAMA=1 KITA_SEARCH_TEST_DSN=... pytest   # + live Ollama
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
If you build on kita-search, keep the NOTICE with your copy.

kita-search is part of [kita](https://github.com/cunicopia-dev/kita), a kit of small parts for building micro-SaaS.
