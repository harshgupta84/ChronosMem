"""initial schema: episodes, entities, facts, fact_provenance, memory_audit_log

Revision ID: 0001
Revises:
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Trust tiers: 10 UNTRUSTED_EXTERNAL, 20 AGENT_INFERRED, 30 VERIFIED_SYSTEM,
#              40 VERIFIED_USER, 50 SYSTEM_POLICY
STATEMENTS = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    'CREATE EXTENSION IF NOT EXISTS "uuid-ossp"',
    """
    CREATE TABLE episodes (
        id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        tenant_id   TEXT NOT NULL,
        user_id     TEXT NOT NULL,
        agent_id    TEXT NOT NULL,
        visibility  TEXT NOT NULL DEFAULT 'shared_user'
                    CHECK (visibility IN ('private_agent', 'shared_user', 'shared_org')),
        source_type TEXT NOT NULL,
        source_uri  TEXT,
        trust_tier  SMALLINT NOT NULL CHECK (trust_tier IN (10, 20, 30, 40, 50)),
        raw_content TEXT NOT NULL,
        embedding   vector(1536),
        content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', raw_content)) STORED,
        occurred_at TIMESTAMPTZ NOT NULL,
        ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        deleted_at  TIMESTAMPTZ
    )
    """,
    "CREATE INDEX idx_episodes_tenant_user ON episodes (tenant_id, user_id) WHERE deleted_at IS NULL",
    "CREATE INDEX idx_episodes_source_uri ON episodes (tenant_id, source_uri) WHERE deleted_at IS NULL",
    "CREATE INDEX idx_episodes_tsv ON episodes USING GIN (content_tsv)",
    "CREATE INDEX idx_episodes_vec ON episodes USING hnsw (embedding vector_cosine_ops)",
    """
    CREATE TABLE entities (
        id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        tenant_id      TEXT NOT NULL,
        user_id        TEXT NOT NULL,
        canonical_name TEXT NOT NULL,
        entity_type    TEXT NOT NULL,
        aliases        TEXT[] NOT NULL DEFAULT '{}',
        embedding      vector(1536),
        created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (tenant_id, user_id, canonical_name, entity_type)
    )
    """,
    "CREATE INDEX idx_entities_trgm ON entities USING GIN (canonical_name gin_trgm_ops)",
    "CREATE INDEX idx_entities_vec ON entities USING hnsw (embedding vector_cosine_ops)",
    """
    CREATE TABLE facts (
        id                UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        tenant_id         TEXT NOT NULL,
        user_id           TEXT NOT NULL,
        agent_id          TEXT NOT NULL,
        visibility        TEXT NOT NULL DEFAULT 'shared_user'
                          CHECK (visibility IN ('private_agent', 'shared_user', 'shared_org')),
        subject_entity_id UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
        predicate         TEXT NOT NULL,
        object_entity_id  UUID REFERENCES entities(id) ON DELETE SET NULL,
        object_literal    TEXT,
        fact_text         TEXT NOT NULL,
        fact_category     TEXT NOT NULL DEFAULT 'factual'
                          CHECK (fact_category IN ('factual', 'preference', 'event', 'behavioral_rule')),
        cardinality       TEXT NOT NULL DEFAULT 'single' CHECK (cardinality IN ('single', 'multi')),
        trust_tier        SMALLINT NOT NULL CHECK (trust_tier IN (10, 20, 30, 40, 50)),
        confidence        REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0 AND confidence <= 1),
        embedding         vector(1536),
        fact_tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', fact_text)) STORED,
        valid_from        TIMESTAMPTZ NOT NULL,
        valid_to          TIMESTAMPTZ,
        ingested_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        superseded_at     TIMESTAMPTZ,
        superseded_by_id  UUID REFERENCES facts(id) ON DELETE SET NULL,
        CHECK (object_entity_id IS NOT NULL OR object_literal IS NOT NULL)
    )
    """,
    """CREATE INDEX idx_facts_active ON facts (tenant_id, user_id, subject_entity_id, predicate)
       WHERE superseded_at IS NULL AND valid_to IS NULL""",
    "CREATE INDEX idx_facts_bitemporal ON facts (tenant_id, user_id, valid_from, valid_to, ingested_at, superseded_at)",
    "CREATE INDEX idx_facts_superseded_by ON facts (superseded_by_id) WHERE superseded_by_id IS NOT NULL",
    "CREATE INDEX idx_facts_tsv ON facts USING GIN (fact_tsv)",
    "CREATE INDEX idx_facts_vec ON facts USING hnsw (embedding vector_cosine_ops)",
    """
    CREATE TABLE fact_provenance (
        fact_id       UUID NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
        episode_id    UUID NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
        char_start    INT,
        char_end      INT,
        quote_snippet TEXT,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (fact_id, episode_id)
    )
    """,
    "CREATE INDEX idx_provenance_episode ON fact_provenance (episode_id)",
    """
    CREATE TABLE memory_audit_log (
        id         BIGSERIAL PRIMARY KEY,
        tenant_id  TEXT NOT NULL,
        user_id    TEXT NOT NULL,
        agent_id   TEXT NOT NULL,
        action     TEXT NOT NULL CHECK (action IN (
            'ADD', 'SUPERSEDE', 'CORROBORATE', 'BLOCKED_TRUST', 'BLOCKED_INJECTION',
            'UNLEARN', 'ROLLBACK_REACTIVATE')),
        fact_id    UUID,
        episode_id UUID,
        reason     TEXT NOT NULL,
        metadata   JSONB NOT NULL DEFAULT '{}',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX idx_audit_tenant_user ON memory_audit_log (tenant_id, user_id, created_at DESC)",
]


def upgrade() -> None:
    for stmt in STATEMENTS:
        op.execute(stmt)


def downgrade() -> None:
    for table in ("memory_audit_log", "fact_provenance", "facts", "entities", "episodes"):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
