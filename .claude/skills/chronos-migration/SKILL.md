---
name: chronos-migration
description: Add or change the ChronosMem PostgreSQL schema via an Alembic migration. Use for any new table, column, index, constraint or extension.
---

# Schema changes = SQL migrations (Go service)

Never edit an applied file in `migrations/`; add a new one. (Alembic under `alembic/` is
legacy: `chronosctl migrate` adopts a database Alembic already migrated, up to 0004.)

1. Create `migrations/NNNN_short_name.sql` (next number). Plain SQL, embedded at build time.
2. Each file runs in one transaction; it is recorded in `schema_migrations`.
3. Apply: `go run ./cmd/chronosctl migrate` (or `docker compose run --rm migrate`), then verify with `\d <table>` in psql.

## Rules from Plan.md
- Trust tiers are exactly 10/20/30/40/50 (CHECK constraint); do not add others.
- Bi-temporal columns on `facts`: `valid_from`, `valid_to`, `ingested_at`, `superseded_at`, `superseded_by_id`. Never drop or repurpose them.
- Embedding columns are `vector(1024)` (migration 0004); changing the dimension needs a migration plus re-embedding plan and `EMBEDDING_DIMENSIONS` update.
- Keep `fact_provenance` FKs `ON DELETE CASCADE`; cascading unlearning depends on it.
- `memory_audit_log.action` CHECK list must include any new audit action you introduce.
