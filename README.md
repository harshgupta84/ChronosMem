# ChronosMem

Bi-temporal, trust-aware agent memory engine on a single PostgreSQL database. See [docs/Plan.md](docs/Plan.md).

The service is written in Go (this branch); the original Python implementation under `src/`
is kept as the reference while the port is verified. See [docs/GoMigration.md](docs/GoMigration.md).

## Quick start

```bash
cp .env.example .env            # set GEMINI_API_KEY, or LLM_PROVIDER=bedrock + AWS creds
docker compose up --build -d    # Postgres 16 + pgvector, migrations, API (:8000), worker
curl localhost:8000/v1/health

# Every /v1 call needs an API key. The key decides tenant, agent and trust ceiling.
docker compose run --rm ctl apikey create --tenant acme --agent support-bot --max-tier 40 --scopes read,write,delete
curl -H "Authorization: Bearer cmk_..." localhost:8000/v1/memories/ingest \
  -d '{"user_id":"harsh","content":"I moved to Bangalore","source_type":"user_chat","occurred_at":"2025-01-20T12:00:00Z"}'
```

Migrations run with goose: `docker compose run --rm ctl migrate status`, `... migrate down [--to N]`.

## Layout

| Path | What |
| --- | --- |
| `cmd/chronosmem-api` | REST API |
| `cmd/chronosmem-worker` | cold-path job worker (goroutine pool on a SKIP LOCKED queue) |
| `cmd/chronosctl` | migrations, API keys, bulk loader, embedding repair, queue stats |
| `internal/` | trust gate, temporal, predicates, ingest, retrieval, unlearn, llm, jobs, auth, profile |
| `migrations/` | goose SQL migrations with up and down sections (adopts a database already migrated by Alembic) |
| `testdata/parity.json` | differential fixtures generated from the Python implementation |

## Tests

```bash
go test ./...                                                    # unit + parity tests
CHRONOS_TEST_DATABASE_URL=postgresql://chronos:chronos@localhost:5432/chronosmem \
  go test -race ./internal/integration/                          # real Postgres + pgvector
```
