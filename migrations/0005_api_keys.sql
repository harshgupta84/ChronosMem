-- API keys: the authenticated caller decides tenant, agent and trust ceiling (Plan.md 6.1:
-- trust comes from the gateway, never from the request body). Only a SHA-256 of the key is
-- stored; the plaintext is shown once at creation (chronosctl apikey create).

-- +goose Up
CREATE TABLE api_keys (
    id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    key_prefix     TEXT NOT NULL UNIQUE,         -- first characters, to identify a key in logs
    key_hash       BYTEA NOT NULL UNIQUE,        -- sha256(full key)
    name           TEXT NOT NULL,
    tenant_id      TEXT NOT NULL,
    agent_id       TEXT NOT NULL,
    user_id        TEXT,                         -- NULL: any end user of the tenant; else pinned
    max_trust_tier SMALLINT NOT NULL CHECK (max_trust_tier IN (10, 20, 30, 40, 50)),
    scopes         TEXT[] NOT NULL DEFAULT '{read,write}'
                   CHECK (scopes <@ ARRAY['read', 'write', 'delete', 'admin']::TEXT[]),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at   TIMESTAMPTZ,
    revoked_at     TIMESTAMPTZ
);

CREATE INDEX idx_api_keys_tenant ON api_keys (tenant_id) WHERE revoked_at IS NULL;

-- +goose Down
DROP TABLE IF EXISTS api_keys;
