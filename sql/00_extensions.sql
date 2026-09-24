-- kita-search: 00_extensions.sql
-- Part of Keith's Information Technology Architecture (kita).
-- Idempotent: safe to re-run.
--
-- Run once per database, as a superuser (or the database owner on a managed
-- service that allow-lists these extensions). pg_trgm is a trusted extension,
-- so an app role can create it. pgvector is not trusted by default, so
-- CREATE EXTENSION vector needs a superuser. After that, the app role only
-- needs ordinary table privileges.
--
-- The server must have pgvector installed (the vector.so library and its
-- control file). Check with:
--   SELECT * FROM pg_available_extensions WHERE name = 'vector';

CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;
