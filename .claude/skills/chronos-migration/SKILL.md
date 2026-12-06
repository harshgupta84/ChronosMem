---
name: chronos-migration
description: Add or change the ChronosMem PostgreSQL schema via an Alembic migration. Use for any new table, column, index, constraint or extension.
---

# Schema changes = Alembic migrations

Never edit `0001_initial_schema.py` once applied; add a new revision.

1. Create `alembic/versions/NNNN_short_name.py` (next number, `down_revision` = previous id), following `0001_initial_schema.py`.
2. Write raw SQL with `op.execute(...)` (pgvector HNSW, generated tsvector columns and partial indexes are not reliably expressible in SQLAlchemy helpers).
3. Always implement `downgrade()`.
4. Apply: `docker compose up --build -d migrate` (or `docker compose run --rm migrate`), then verify with `\d <table>` in psql.

## Rules from Plan.md
- Trust tiers are exactly 10/20/30/40/50 (CHECK constraint); do not add others.
- Bi-temporal columns on `facts`: `valid_from`, `valid_to`, `ingested_at`, `superseded_at`, `superseded_by_id`. Never drop or repurpose them.
- Embedding columns are `vector(768)` (migration 0002, gemini-embedding-001); changing the dimension needs a migration plus re-embedding plan and `EMBEDDING_DIMENSIONS` update.
- Keep `fact_provenance` FKs `ON DELETE CASCADE`; cascading unlearning depends on it.
- `memory_audit_log.action` CHECK list must include any new audit action you introduce.
