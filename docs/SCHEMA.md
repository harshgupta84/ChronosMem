# ChronosMem Database Schema

Source of truth: `migrations/*.sql` (goose; `0001_initial_schema.sql` onward). PostgreSQL 16 with `vector` (pgvector), `pg_trgm` and `uuid-ossp`.

## How the tables fit together

```text
episodes ──< fact_provenance >── facts ──> entities
 (raw text)   (which episode      (bi-temporal   (graph nodes:
              backs which fact)    statements)    people, places...)

memory_audit_log  (append-only record of everything that happened)
```

- An **episode** is raw input (a chat message, email, web page). It is never thrown away.
- An **entity** is a node: "Harsh", "Bangalore", "Project X".
- A **fact** is an edge between entities (or an entity and a literal value): `Harsh --LIVES_IN--> Bangalore`, with validity times.
- **fact_provenance** says which episode(s) each fact was learned from. It powers corroboration and cascading unlearning.
- **memory_audit_log** records adds, supersessions, blocked attacks and deletions.

## Shared concepts

**Trust tiers** (`trust_tier`, allowed values only 10/20/30/40/50). Higher means more authority.

| Value | Name | Typical source |
|---|---|---|
| 10 | UNTRUSTED_EXTERNAL | scraped web, inbound email, third-party tools |
| 20 | AGENT_INFERRED | summaries or guesses made by an agent |
| 30 | VERIFIED_SYSTEM | internal APIs, CRM, billing DB |
| 40 | VERIFIED_USER | stated by the authenticated user |
| 50 | SYSTEM_POLICY | hard org/admin rules |

**Scoping columns** (`tenant_id`, `user_id`, `agent_id`, `visibility`) appear on most tables and drive multi-tenant isolation and multi-agent ACLs.

**Visibility** (`episodes`, `facts`): `private_agent` (only the agent that wrote it), `shared_user` (any agent of that user), `shared_org` (any agent in the tenant).

**Bi-temporal model.** Two independent timelines:
- *Valid time*: when something was true in the real world (`valid_from`, `valid_to`).
- *System time*: when the agent knew it (`ingested_at`, `superseded_at`).

---

## 1. `episodes`: raw source evidence

Stores every ingested input verbatim. Enables fallback retrieval when fact extraction missed detail, and is the anchor for provenance and deletion.

| Column | Type | Use |
|---|---|---|
| `id` | UUID PK | Episode identifier; referenced by `fact_provenance` and the audit log. |
| `tenant_id` | TEXT | Organization/customer boundary; every query filters on it. |
| `user_id` | TEXT | The end user this memory belongs to. |
| `agent_id` | TEXT | The agent that submitted the episode; used for `private_agent` visibility. |
| `visibility` | TEXT | `private_agent` / `shared_user` / `shared_org` (CHECK-enforced). Controls who may read it. |
| `source_type` | TEXT | Kind of source: `user_chat`, `email`, `web`, `tool_output`, `api`. Trust tier is assigned from this by the gateway, never from the text. |
| `source_uri` | TEXT, nullable | External ID of the document/email/message. Lets you delete everything from one source (`DELETE /v1/sources`). |
| `trust_tier` | SMALLINT | Authority of the source (10-50). Inherited by facts extracted from it. |
| `raw_content` | TEXT | The original text, unmodified. Wiped on hard-purge (GDPR). |
| `embedding` | vector(768), nullable | Semantic vector for raw-episode search. Null until embedded. |
| `content_tsv` | tsvector (generated) | Auto-built full-text index of `raw_content` for BM25-style keyword search. |
| `occurred_at` | TIMESTAMPTZ | When the event actually happened. Relative dates ("last Friday") are resolved against this, not today. |
| `ingested_at` | TIMESTAMPTZ, default now | When the system stored it. |
| `deleted_at` | TIMESTAMPTZ, nullable | Tombstone for soft delete; non-null rows are excluded from search and trigger unlearning. |

Indexes: `(tenant_id, user_id)` and `(tenant_id, source_uri)` (both only for non-deleted rows), GIN on `content_tsv`, HNSW on `embedding`.

## 2. `entities`: graph nodes

Canonical things that facts talk about. Deduplicated per user so "Bangalore" is one node.

| Column | Type | Use |
|---|---|---|
| `id` | UUID PK | Node identifier; facts point to it. |
| `tenant_id`, `user_id` | TEXT | Scope; entities are per user, never shared across users. |
| `canonical_name` | TEXT | The one agreed name ("New York City"). |
| `entity_type` | TEXT | `person`, `org`, `location`, `project`, `preference`, `other`. Disambiguates same-named things. |
| `aliases` | TEXT[] | Other names ("NYC"). Filled in by the cold-path alias-merge job. |
| `embedding` | vector(768), nullable | For semantic entity matching and alias merging. |
| `created_at` | TIMESTAMPTZ | When the node was first created. |

Constraint: `UNIQUE (tenant_id, user_id, canonical_name, entity_type)`. Indexes: trigram GIN on `canonical_name` (fuzzy mention lookup at write time), HNSW on `embedding`.

## 3. `facts`: bi-temporal graph edges

The distilled, searchable memory. Each row is one statement with a validity window and a trust level.

| Column | Type | Use |
|---|---|---|
| `id` | UUID PK | Fact identifier. |
| `tenant_id`, `user_id`, `agent_id` | TEXT | Scope and owning agent. |
| `visibility` | TEXT | Same three values as episodes; applied in every read query. |
| `subject_entity_id` | UUID FK → entities | Who/what the fact is about. Deleting the entity cascades to its facts. |
| `predicate` | TEXT | Normalized relation: `LIVES_IN`, `WORKS_AT`, `PREFERS`. |
| `object_entity_id` | UUID FK → entities, nullable | The other node, when the object is an entity. Set to NULL if that entity is deleted. |
| `object_literal` | TEXT, nullable | The object when it is a plain value (a date, a preference text). |
| `fact_text` | TEXT | Human-readable sentence ("Harsh lives in Bangalore"); what gets searched and injected into prompts. |
| `fact_category` | TEXT | `factual`, `preference`, `event`, `behavioral_rule` (CHECK-enforced). `behavioral_rule` from tiers below 40 is always rejected. |
| `cardinality` | TEXT | `single` (only one can be true, e.g. `LIVES_IN`, so a new one supersedes) or `multi` (many can coexist, e.g. `VISITED`). |
| `trust_tier` | SMALLINT | Authority of this fact; the gate blocks lower tiers from overwriting higher ones. |
| `confidence` | REAL 0-1 | Extractor's confidence; used in ranking. |
| `embedding` | vector(768), nullable | For semantic fact search and conflict pre-filtering. |
| `fact_tsv` | tsvector (generated) | Full-text index of `fact_text`. |
| `valid_from` | TIMESTAMPTZ | When it became true in the real world. |
| `valid_to` | TIMESTAMPTZ, nullable | When it stopped being true. NULL = still true. |
| `ingested_at` | TIMESTAMPTZ | When the agent learned it. |
| `superseded_at` | TIMESTAMPTZ, nullable | When the agent replaced it with a newer fact. NULL = still believed. |
| `superseded_by_id` | UUID FK → facts, nullable | Which fact replaced this one. Used to roll back (re-activate) when the replacing fact is unlearned. |

Constraint: `object_entity_id` or `object_literal` must be present.

Query patterns:
- Current truth: `valid_to IS NULL AND superseded_at IS NULL`
- World state at date D: `valid_from <= D AND (valid_to IS NULL OR valid_to > D)`
- Agent belief at date D: `ingested_at <= D AND (superseded_at IS NULL OR superseded_at > D)`

Indexes: partial index for active facts `(tenant_id, user_id, subject_entity_id, predicate)`, a bi-temporal index, an index on `superseded_by_id` (rollback lookups), GIN on `fact_tsv`, HNSW on `embedding`.

## 4. `fact_provenance`: fact ↔ episode links

Many-to-many. A fact can be backed by several episodes (corroboration), and an episode can yield several facts.

| Column | Type | Use |
|---|---|---|
| `fact_id` | UUID FK → facts | The fact. Cascade-deleted with it. |
| `episode_id` | UUID FK → episodes | The supporting episode. Cascade-deleted with it. |
| `char_start`, `char_end` | INT, nullable | Exact span in `raw_content` that supports the fact. |
| `quote_snippet` | TEXT, nullable | The supporting quote, returned as a citation with search results. |
| `created_at` | TIMESTAMPTZ | When the link was made. |

Primary key `(fact_id, episode_id)`; index on `episode_id` so deleting an episode finds its dependent facts fast.

Role in unlearning: when an episode is deleted, its links go away. A fact left with no live links is an orphan. It is removed, and the fact it superseded (via `superseded_by_id`) is re-activated. A fact with links remaining from other episodes survives.

## 5. `memory_audit_log`: append-only history

Records what the system did and what it refused to do. For inspection (`GET /v1/audit`) and for measuring block rates in the poisoning benchmark.

| Column | Type | Use |
|---|---|---|
| `id` | BIGSERIAL PK | Ordered log position. |
| `tenant_id`, `user_id`, `agent_id` | TEXT | Whose memory and which agent. |
| `action` | TEXT | One of: `ADD`, `SUPERSEDE`, `CORROBORATE`, `BLOCKED_TRUST` (lower tier tried to overwrite higher), `BLOCKED_INJECTION` (injection or untrusted behavioral rule), `UNLEARN` (fact deleted via cascade), `ROLLBACK_REACTIVATE` (older fact restored), `TRUST_DOWNGRADE` (fact tier lowered after its higher-tier source was unlearned; migration 0003). CHECK-enforced. |
| `fact_id` | UUID, nullable | Fact involved. Deliberately not a foreign key, so the record survives after the fact is deleted. |
| `episode_id` | UUID, nullable | Episode involved (same reasoning). |
| `reason` | TEXT | Human-readable explanation of the decision. |
| `metadata` | JSONB | Extra details (old/new tiers, matched injection pattern, and so on). |
| `created_at` | TIMESTAMPTZ | When it happened. |

Index: `(tenant_id, user_id, created_at DESC)` for recent-activity queries.

## 6. `goose_db_version`: managed by goose (replaces `alembic_version`)

One row per applied migration version (goose's bookkeeping). Databases first migrated by Alembic (`alembic_version`) or by the earlier built-in Go migrator (`schema_migrations`) are adopted on the first `chronosctl migrate`: their versions are recorded as applied without re-running. Not part of the application data model.

## Differences from Plan.md

The migration adds a few safeguards beyond the plan's SQL: CHECK constraints on `visibility`, `fact_category`, `cardinality` and `memory_audit_log.action`, plus the indexes `idx_facts_superseded_by` and `idx_audit_tenant_user`. If a new value is needed, add a migration that updates the CHECK.
