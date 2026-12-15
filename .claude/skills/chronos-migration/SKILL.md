---
name: chronos-migration
description: Add or change the ChronosMem PostgreSQL schema via a goose SQL migration. Use for any new table, column, index, constraint or extension.
---

# Schema changes = goose SQL migrations

Migrations live in `migrations/` and are embedded into the Go binaries. They run with goose
(github.com/pressly/goose/v3) from `chronosctl migrate`; applied versions are in
`goose_db_version`. Never edit an applied file; add a new one.

1. Create `migrations/NNNN_short_name.sql` (next number) with both sections:

   ```sql
   -- +goose Up
   CREATE TABLE ...;

   -- +goose Down
   DROP TABLE ...;
   ```

   Each file runs in one transaction. Wrap functions or `DO $$` blocks in
   `-- +goose StatementBegin` / `-- +goose StatementEnd`. For `CREATE INDEX CONCURRENTLY`
   add `-- +goose NO TRANSACTION` at the top.
2. Apply: `go run ./cmd/chronosctl migrate` (or `docker compose run --rm migrate`).
   Check: `chronosctl migrate status`. Undo: `chronosctl migrate down` (one step) or
   `chronosctl migrate down --to N`.
3. Verify the round trip on a scratch database: `migrate`, `migrate down`, `migrate`, then
   `\d <table>` in psql.

Old databases: the first `migrate` adopts versions recorded in `alembic_version` (Python
Alembic, up to 0004) or `schema_migrations` (earlier Go migrator) without re-running them.

## Rules from Plan.md
- Trust tiers are exactly 10/20/30/40/50 (CHECK constraint); do not add others.
- Bi-temporal columns on `facts`: `valid_from`, `valid_to`, `ingested_at`, `superseded_at`, `superseded_by_id`. Never drop or repurpose them.
- Embedding columns are `vector(1024)` (migration 0004); changing the dimension needs a migration plus re-embedding plan and `EMBEDDING_DIMENSIONS` update.
- Keep `fact_provenance` FKs `ON DELETE CASCADE`; cascading unlearning depends on it.
- `memory_audit_log.action` CHECK list must include any new audit action you introduce.
