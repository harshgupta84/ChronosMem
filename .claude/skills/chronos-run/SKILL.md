---
name: chronos-run
description: Start, stop, rebuild, inspect or health-check the ChronosMem Docker stack (db, migrate, api, worker). Use when asked to run the app, see logs, reset the database, or confirm a change works end to end.
---

# Run ChronosMem

Stack: `db` (pgvector/pgvector:pg16) -> `migrate` (one-shot `chronosctl migrate`) -> `api` (:8000, Go) + `worker` (Go job pool). `ctl` (profile tools) runs `chronosctl`.

## Commands (from repo root)
- Start/rebuild: `docker compose up --build -d`
- Status: `docker compose ps -a`
- Logs: `docker compose logs -f api` (or `migrate`, `worker`, `db`)
- Health: `curl -s localhost:8000/v1/health` -> expect `"status":"ok"`
- API key (all /v1 calls need one): `docker compose run --rm ctl apikey create --tenant T --agent A --max-tier 40`
- Queue: `docker compose run --rm ctl jobs`
- SQL shell: `docker compose exec db psql -U chronos -d chronosmem`
- Stop: `docker compose down`
- Full reset (DELETES ALL DATA, confirm with user first): `docker compose down -v`

## Gotchas
- If pulls fail with `docker-credential-desktop not found`, prefix commands with a throwaway config:
  `mkdir -p $TMPDIR/dockercfg && echo '{}' > $TMPDIR/dockercfg/config.json && export DOCKER_CONFIG=$TMPDIR/dockercfg`
  Never edit the user's `~/.docker/config.json` without asking.
- `.env` holds secrets (gitignored). Never print API keys or commit `.env`.
- After editing code, rebuild (`--build`); the image copies `src/`, it is not bind-mounted.
