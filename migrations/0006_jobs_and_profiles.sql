-- Cold-path job queue (PostgreSQL SKIP LOCKED, Plan.md section 4: no extra infra) and the
-- pre-rendered user profile cache (Plan.md 6.2 cold path).

-- +goose Up
CREATE TABLE jobs (
    id           BIGSERIAL PRIMARY KEY,
    kind         TEXT NOT NULL,
    tenant_id    TEXT NOT NULL,
    user_id      TEXT,
    payload      JSONB NOT NULL DEFAULT '{}',
    dedupe_key   TEXT,
    status       TEXT NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'running', 'done', 'failed')),
    attempts     INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 5,
    run_after    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    locked_at    TIMESTAMPTZ,
    locked_by    TEXT,
    last_error   TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_jobs_ready ON jobs (run_after, id) WHERE status = 'pending';
CREATE INDEX idx_jobs_running ON jobs (locked_at) WHERE status = 'running';
-- At most one PENDING job per dedupe key (a running one may coexist, so a change made
-- while it runs is still picked up by the next run).
CREATE UNIQUE INDEX idx_jobs_dedupe ON jobs (dedupe_key) WHERE status = 'pending';

CREATE TABLE user_profiles (
    tenant_id    TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    profile_text TEXT NOT NULL,
    fact_ids     UUID[] NOT NULL DEFAULT '{}',
    token_est    INT NOT NULL,
    built_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, user_id)
);

-- +goose Down
DROP TABLE IF EXISTS user_profiles;
DROP TABLE IF EXISTS jobs;
