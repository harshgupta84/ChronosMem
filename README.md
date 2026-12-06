# ChronosMem

Bi-temporal, trust-aware agent memory engine on a single PostgreSQL database. See [Plan.md](Plan.md).

## Quick start

```bash
cp .env.example .env
docker compose up --build
curl localhost:8000/v1/health
```

`docker compose up` starts Postgres 16 + pgvector, runs Alembic migrations, then starts the API and worker.
