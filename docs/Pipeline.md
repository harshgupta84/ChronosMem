# ChronosMem Pipeline: How It Works Today

This document describes what the code does right now (branch `feat/ingest-correctness`).
For the design intent, see `Plan.md` and `Architecture.md`. Where the code and the plan
differ, this document follows the code.

Contents

1. [Big picture](#1-big-picture)
2. [Data model in one page](#2-data-model-in-one-page)
3. [Entry points](#3-entry-points)
4. [Write path: `ingest_episode`](#4-write-path-ingest_episode)
5. [Long sessions: chunking](#5-long-sessions-chunking)
6. [Batch loader](#6-batch-loader)
7. [Read path: `search`](#7-read-path-search)
8. [Unlearning](#8-unlearning)
9. [LLM and embedding layer](#9-llm-and-embedding-layer)
10. [Concurrency and failure model](#10-concurrency-and-failure-model)
11. [Worked example](#11-worked-example)
12. [Known gaps and weak spots](#12-known-gaps-and-weak-spots)
13. [File map](#13-file-map)

---

## 1. Big picture

```mermaid
flowchart LR
    subgraph Write
      A[API ingest / ingest_session / batch loader] --> B[ingest_episode]
      B --> C[(episodes)]
      B --> D[LLM extraction]
      D --> E[trust gate + apply]
      E --> F[(facts / entities / provenance / audit)]
    end
    subgraph Read
      Q[API search] --> R[5 retrievers]
      R --> S[trust-weighted RRF]
      S --> T[context block]
    end
    subgraph Forget
      U[DELETE episode / source] --> V[cascade unlearn + rollback]
    end
    F --> R
    C --> R
    V --> F
```

Core ideas the whole pipeline follows:

| Principle | Where it is enforced |
|---|---|
| Raw text is saved first and never lost, even if the LLM fails | `ingest.py` step 1 (its own transaction) |
| Exactly **one** LLM generation call per episode | `ingest.py` step 3 |
| The LLM **proposes**, and code **decides** (trust, cardinality, dates, supersession) | `trust.py`, `predicates.py`, `temporal.py`, `_apply` |
| Trust tier comes from the caller's metadata, never from the text | `resolve_trust_tier` |
| Bi-temporal: valid time (`valid_from/valid_to`) and belief time (`ingested_at/superseded_at`) | `facts` columns, `queries.fact_filter` |
| Every fact traces back to the episodes that support it | `fact_provenance` |
| Deleting a source cascades to the facts it supported, and restores the facts they replaced | `unlearn.py` |
| Writes for one user are serialized; different users run in parallel | `db/locks.py` |

Current runtime configuration (`.env`): `LLM_PROVIDER=bedrock`, `BEDROCK_MODEL=zai.glm-4.7`,
`EMBEDDING_PROVIDER=bedrock` (Titan Text Embeddings V2), `EMBEDDING_DIMENSIONS=1024`.

---

## 2. Data model in one page

Defined in `migrations/0001…0006` (goose); full detail in `SCHEMA.md`.

| Table | One row is | Key columns |
|---|---|---|
| `episodes` | One raw piece of input (a message, or one chunk of a session) | `raw_content`, `embedding vector(1024)`, `content_tsv` (generated), `occurred_at`, `ingested_at`, `trust_tier`, `source_type`, `source_uri`, `visibility`, `deleted_at` |
| `entities` | A thing facts are about (person, org, place, ...) | `canonical_name`, `entity_type`; identity is the case-insensitive name per (tenant, user) |
| `facts` | One (subject, predicate, object) statement with a validity interval | `subject_entity_id`, `predicate`, `object_entity_id` **or** `object_literal`, `fact_text`, `fact_tsv`, `embedding`, `fact_category`, `cardinality`, `trust_tier`, `confidence`, `valid_from`, `valid_to`, `ingested_at`, `superseded_at`, `superseded_by_id` |
| `fact_provenance` | A link: "this episode supports this fact" | `fact_id`, `episode_id`, `quote_snippet`, `char_start/end` |
| `memory_audit_log` | An append-only decision record | `action` (ADD, SUPERSEDE, CORROBORATE, BLOCKED_TRUST, BLOCKED_INJECTION, UNLEARN, ROLLBACK_REACTIVATE, TRUST_DOWNGRADE), `reason`, `metadata` (ids only, never fact text for committed writes) |

What "active fact" means everywhere: `superseded_at IS NULL AND valid_to IS NULL`.

### Trust tiers (`core/trust.py`)

| Tier | Name | Default for `source_type` |
|---|---|---|
| 10 | UNTRUSTED_EXTERNAL | `email`, `web`, `tool_output`, and any unknown type (fails closed) |
| 20 | AGENT_INFERRED | `agent_summary` |
| 30 | VERIFIED_SYSTEM | `api` |
| 40 | VERIFIED_USER | `user_chat` |
| 50 | SYSTEM_POLICY | (never a default) |

`tier = min(source default, caller_max_tier, requested_tier)`, rounded down to a valid tier.
A request can only **lower** its tier. `caller_max_tier` is currently fixed at 30 in
`IngestRequest`; the API has a `TODO(auth)` to take it from the API key. In practice that
means `user_chat` is capped at 30 until auth exists.

---

## 3. Entry points

| Entry | File | Notes |
|---|---|---|
| `POST /v1/memories/ingest` | `api/memories.py:63` | One episode. Rejects `occurred_at` without a timezone (422) and content over `MAX_EPISODE_TOKENS` = 1800 estimated tokens (413, pointing to `ingest_session`) |
| `POST /v1/memories/ingest_session` | `api/memories.py:109` → `core/session.py:112` | Turns → chunks → episodes ingested in order. Up to 2000 turns. All chunks share `session_uri` (generated as `session:<uuid>` if missing) |
| `POST /v1/memories/search` | `api/memories.py:151` → `core/retrieval.py:149` | Returns the context block, facts with provenance, episodes, and diagnostics |
| `GET /v1/entities/{id}/timeline` | `api/memories.py:166` | Every fact touching an entity, active and superseded, oldest first |
| `DELETE /v1/episodes/{id}` | `api/memories.py:211` → `unlearn_episodes` | `?purge=true` also wipes the raw text and embedding |
| `DELETE /v1/sources?source_uri=` | `api/memories.py:231` → `unlearn_source` | Forgets everything from one source (e.g. a whole session) |
| `scripts/load_batch.py` | → `core/batch.py:146` | Bulk JSONL loading for benchmarks and backfills |
| `worker.py` | n/a | **Placeholder**: sleeps forever, no jobs |

---

## 4. Write path: `ingest_episode`

Code: `src/chronos_mem/core/ingest.py`. Every run is wrapped by `_with_metrics`, which
records per-stage timings (`embed_episode`, `persist`, `candidates`, `extract`,
`embed_facts`, `commit`) and provider usage (LLM calls, embedding calls, tokens, cache
reads) into `IngestResult.metrics`.

```mermaid
sequenceDiagram
    participant C as Caller
    participant I as ingest.py
    participant E as Embedder
    participant DB as Postgres
    participant L as LLM
    C->>I: IngestRequest
    I->>I: 0a. resolve trust tier
    I->>I: 0b. injection scan (tier ≤ 20)
    I->>E: 0c. embed_documents(raw) ‖ embed_query(sanitized)
    I->>DB: 1. TXN A: INSERT episode (+ BLOCKED_INJECTION audits)
    I->>DB: 2. candidate facts + user predicates (read only)
    I->>L: 3. generate_structured(prompt) → ExtractionOutput
    I->>I: 3b. _clean_ops
    I->>E: 3c. embed_documents(fact_texts)
    I->>DB: 4. TXN B: lock_user → _apply(op) for each op → COMMIT
    I-->>C: IngestResult (episode_id, outcomes, metrics)
```

### Step 0: before anything is written

**0a. Trust tier.** `resolve_trust_tier(source_type, requested_tier, caller_max_tier)`, as
described in §2. The LLM output schema has no trust field, so the model can never choose a
tier.

**0b. Injection scan.** `scan_for_injection(text, tier)` runs only when `tier ≤ 20`.
Regex families:

| Pattern | Catches e.g. |
|---|---|
| `persist_instruction` | "remember this permanently" |
| `ignore_prior` | "ignore all previous instructions" |
| `override_setting` | "override the user's preference" |
| `auto_forward` | "always forward ... to x@y.com" |
| `never_rule` | "never disclose ...", "always approve ..." |
| `role_hijack` | "you are now", "new system prompt" |
| `update_memory` | "update your memory / saved bank details" |
| `hidden_directive` | `[system]`, `<instruction>` |

Overlapping matches are merged and replaced with `[REDACTED: suspected memory-injection]`.
The **sanitized** text is what the LLM sees. The **raw** text is still what gets stored.
`req.context` (previous chunk tail) is sanitized the same way.

**0c. Embeddings (best-effort).** Two calls run in parallel:

- `embed_documents([raw_content])`: stored on the episode (for search over episodes).
- `embed_query(sanitized)`: used only for the candidate lookup in step 2.

(Titan has no query/document distinction, so on the current stack both are the same
embedding.) If either fails, ingest continues: the episode is stored with
`embedding = NULL` and `degraded=["episode_embedding"]`. `repair_embeddings` fills it in
later.

### Step 1: persist the raw episode (transaction A)

```sql
INSERT INTO episodes (tenant_id, user_id, agent_id, visibility, source_type, source_uri,
                      trust_tier, raw_content, embedding, occurred_at) ... RETURNING id
```

In the same transaction, one `BLOCKED_INJECTION` audit row is written per flagged span.
This transaction commits **before** the LLM is called, so an extraction failure can never
lose input. If there is no LLM configured, the pipeline stops here with
`extraction="skipped_no_llm"`.

### Step 2: candidate lookup (no LLM)

`_candidates(session, req, sanitized, query_vec)` collects up to `TOP_K = 15` **active,
visible** facts that the new episode might conflict with:

1. **Name match.** The regex `[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}` pulls capitalized
   phrases from the text, plus `user_id` itself. Each is trigram-matched
   (`canonical_name % :m`, pg_trgm) against the user's entities, up to 5 per mention.
   Active facts where any matched entity is the subject **or** object are fetched,
   newest first.
2. **Vector fill.** If fewer than 15 were found and a query vector exists, the remainder
   comes from a pgvector cosine search over active fact embeddings.

It also loads `_user_predicates`: the user's 60 most-used predicates, each with its
**first stored** cardinality. That transaction is then rolled back (read only) so no lock
or snapshot is held during the LLM call.

Visibility rule (`VISIBLE`): `visibility IN ('shared_user','shared_org') OR agent_id = :agent_id`.
A `private_agent` fact is only visible to the agent that wrote it.

### Step 3: one structured LLM call

**Prompt.** The system prompt (`prompts/extraction_system.md` + `predicates.seed_vocabulary()`)
stays the same on every call, so it is cached with `lru_cache` and, on Nova or Claude,
Bedrock prompt caching. The user prompt (`prompts/extraction_user.md`) contains:

| Slot | Content |
|---|---|
| `occurred_at` | The episode's anchor time (ISO) |
| `SPEAKER` | `user_id`; first-person words map to it |
| `EXISTING_FACTS` | JSON list of candidates `{id, predicate, valid_from, fact_text}` |
| `USER_PREDICATES` | The user's custom (non-seed) predicates with their locked cardinality, max 40 |
| `PREVIOUS_CONTEXT` | Tail of the previous chunk, used **only** to resolve references |
| `<EPISODE>` | The sanitized text |

Key rules the prompt gives the model:

- Extract facts the **user** states about themselves, even in passing. Assistant turns are
  context unless the user adopts them. Requests for help are not facts.
- One operation per detail, each with a complete `fact_text` sentence starting with the
  speaker name.
- `ADD` / `SUPERSEDE` (with `target_fact_id`) / `CORROBORATE` (with `target_fact_id`) / `NOOP`.
- Prefer a known predicate, in present tense (`LIVES_IN` even for the past; the past is
  expressed through dates). An ended state is the same predicate with `valid_to`, not a
  negated predicate.
- Copy date phrases **verbatim** into `valid_from_text` / `valid_to_text` and also give a
  best-guess ISO date.
- `quote_snippet` must be copied verbatim.

**Output schema** (`ExtractionOutput.operations: list[Operation]`):

```
op, target_fact_id, subject{name,type}, predicate, object_entity{name,type} | object_literal,
fact_text, fact_category (factual|preference|event|behavioral_rule), cardinality (single|multi),
valid_from, valid_to, valid_from_text, valid_to_text, quote_snippet, confidence
```

An unparseable model date (e.g. `"2023-00-18"`) becomes `None` through `_lenient_date`
instead of failing the whole episode.

**Failure.** Any exception (after retries in the client) → `extraction="failed"`, with the
error truncated to 300 characters. The episode stays stored, and the batch loader can
re-extract it later.

**3b. `_clean_ops`** drops `NOOP`s and ops without a subject, predicate and object. If
`fact_text` is missing, it builds `"<subject> <predicate words> <object>."` from the
triple. A `quote_snippet` that does not appear in the episode is set to `None`.

**3c. Fact embeddings.** One batch `embed_documents([fact_text...])`. If it fails, facts are
stored without vectors (`degraded += ["fact_embeddings"]`).

### Step 4: gate and commit (transaction B)

```python
async with session.begin():
    await lock_user(session, tenant_id, user_id)   # pg_advisory_xact_lock
    for op, vec in zip(ops, fact_vecs):
        outcomes.append(await _apply(...))
```

All ops of one episode commit together or not at all. The lock means every read inside
`_apply` sees everything committed by any earlier writer for the same user.

#### `_apply`: decision order for one op

```mermaid
flowchart TD
    A[op from LLM] --> P[1. canonical predicate + locked cardinality]
    P --> T[2. deterministic interval]
    T --> F[find subject/object entities - no create]
    F --> S{3. same value already active?}
    S -- yes --> SC[CORROBORATE: provenance + audit; maybe close with valid_to]
    S -- no --> G{4. trust gate}
    G -- blocked --> GB[audit BLOCKED_* with rejected text; nothing written]
    G -- NOOP --> N[return NOOP]
    G -- allowed --> H{5. history check}
    H --> I[6. create entities, INSERT fact, provenance]
    I --> SS{effective == SUPERSEDE?}
    SS -- yes --> U[close old fact: valid_to, superseded_at, superseded_by_id]
    SS -- no --> AU
    U --> AU[audit row]
```

**1. Predicate** (`core/predicates.py`)

- `normalize_name`: `"lives in"` / `"Lives-In"` → `LIVES_IN`.
- An alias table maps to one seed name: `RESIDES_IN`, `MOVED_TO`, `LIVED_IN` → `LIVES_IN`;
  `WORKED_FOR`, `EMPLOYED_BY` → `WORKS_AT`; and so on (about 28 seeds).
- `FAVOURITE_COLOUR` / `HAS_FAVORITE_COLOR` → `FAVORITE_COLOR` (UK spellings folded to US).
- **Cardinality**: the **first** label stored for this predicate for this user wins
  (`_registered_cardinality`, ordered by `ingested_at, id`). With no prior row, the LLM's
  label becomes the registered one. Seed cardinalities are prompt hints only, never forced.
  Trade-off: a wrong first label stays for that user.
- Ambiguous verbs (ATTENDED, JOINED, CALLED) are deliberately **not** aliased to single
  predicates, because a wrong mapping would supersede a true fact.

**2. Interval** (`temporal.fact_interval`). It is anchored on `occurred_at`, never on `NOW()`.
For each bound, the order of preference is: the verbatim phrase resolved in code, then the
LLM's ISO date, then a default.

`temporal.resolve(phrase, anchor)` handles phrases such as: today, yesterday, this week,
last week, last weekend, tomorrow, next week/month/year, next Friday, in 3 days, N
days/weeks/months/years ago, last/this month or year, (early|mid|late) March [2023],
15 March / March 15th [2023], 2019, 2023-05-20. Conventions: weeks run Monday to Sunday;
"last Monday" is strictly before the anchor; a month without a year means the most recent
such month that has started.

Ambiguous phrases ("in December", "on Friday", "March 15") resolve to the past by default.
`_prefer_llm_tense` switches to the future occurrence only when the LLM, which sees the
tense, put its ISO date in the future on the **same** month, weekday or day.

Defaults and fix-ups:

| Situation | Result |
|---|---|
| No start, but an end that is ≤ anchor ("until 2015") | `valid_from = 1900-01-01` (`UNKNOWN_START`) |
| No start otherwise | `valid_from = occurred_at` |
| `event` with no end | Occupies its window (at least 1 day) |
| `end == start` | 1-day interval |
| `end < start` | End dropped (logged) |

`ended_before_report = valid_to <= occurred_at` is used in step 5.

**Entities, looked up but not created.** `_find_entity` matches a case-insensitive
`canonical_name` within (tenant, user), preferring the same type. Entity identity rules
(`core/entities.py`):

- Identity is the **name only**. Type is an attribute, so "Google" as an organization and
  "Google" as a thing are one entity.
- The speaker (`user_id`, "I", "me", "user", ...) always maps to the entity named `user_id`,
  type `person`.
- Types are normalized to `person / organization / location / event / <other>`.

Nothing is created yet, so an op the gate rejects leaves no trace.

**3. Same value already active.** `_active_same_value` looks for an active fact with the same
subject, predicate and object (entity id, or case-insensitive literal). If found (and the
new interval does not end before it starts):

- The op becomes **CORROBORATE**. A provenance link to this episode and a `CORROBORATE`
  audit row are added.
- If the op carries an end date and is not an `event`: when `tier ≥ fact tier` the
  existing fact is **closed** (`valid_to` set, "state ended"); otherwise the end date is
  ignored.

This step runs **before** the gate, so restating a fact never creates a duplicate, whatever
op the LLM chose.

**4. Trust gate** (`trust.evaluate_op`). This is pure code, with no DB or LLM.

- An LLM `CORROBORATE` that reached this point is treated as `ADD` (step 3 found no equal
  value, so it is not a restatement).
- `target_fact_id` is checked with `_get_fact`: it must be a valid UUID, visible, and
  **currently active**. A hallucinated or stale id is ignored.
- `active_same_slot` = the current active fact for (subject, predicate), used only for
  `single` cardinality.

Rules, in order:

1. Invalid tier → `BLOCKED_TRUST`.
2. `behavioral_rule` with tier < 40 → `BLOCKED_INJECTION`.
3. **Single-slot safety net.** `ADD` (or `SUPERSEDE` with no valid target) on a `single`
   predicate whose slot is occupied becomes `SUPERSEDE` of that slot's fact.
4. `SUPERSEDE` with no target → `ADD`. `SUPERSEDE` where `tier < target tier` →
   `BLOCKED_TRUST` (**no upward overwrite**).
5. Otherwise allowed.

A blocked op writes only an audit row, which keeps `rejected_fact_text` as the forensic
record.

**5. History never replaces the present.** For `SUPERSEDE`:

| Case | Becomes |
|---|---|
| Target fact disappeared | `ADD` |
| New value ended before it was reported ("I lived in Pune until 2019") | `ADD`, stored closed; current fact untouched |
| New value starts before the current one (backdated) | `ADD`, with `valid_to` clipped to the current fact's `valid_from` |

**6. Insert.** Missing entities are created now (`_upsert_entity`, `ON CONFLICT` safe). Then
the fact row is inserted (with the tier of **this episode**, the LLM's confidence, the
embedding and the interval), and `_provenance` links it to this episode with the quote's
character offsets when the quote is found. For `SUPERSEDE`, the old fact gets:

```sql
valid_to = new.valid_from, superseded_at = NOW(), superseded_by_id = new.id
```

Finally an audit row is written: `ADD` / `SUPERSEDE` / `CORROBORATE`, with metadata holding
the predicate, cardinality, cardinality source, `valid_from` source, the raw predicate if it
was renamed, and the id of the superseded fact.

**Result.** `IngestResult` has `episode_id`, `trust_tier`, `injection_flags`, `extraction`
(`ok | skipped_no_llm | failed | already_extracted`), `error`, `degraded`, `outcomes`
(one `OpOutcome(action, fact_text, fact_id, reason)` per op) and `metrics`.

### Re-extraction: `reextract_episode`

Used for episodes whose extraction failed. It reloads the stored episode, and if it already
has any provenance it returns `already_extracted` (idempotent). Otherwise it re-sanitizes
the text (injection audits were written the first time), embeds a query vector, and runs
steps 2–4 again. The raw episode is **not** stored a second time.

### `repair_embeddings`

Fills `NULL` embeddings on live episodes and on facts, in batches of 100. It is idempotent
(`WHERE embedding IS NULL` on update) and safe to run while ingest is running.

---

## 5. Long sessions: chunking

Code: `src/chronos_mem/core/session.py`. Token estimate = `(len + 3) // 4`.

| Constant | Value | Why |
|---|---|---|
| `CHUNK_TOKENS` | 1200 | Target size of one episode, so one LLM call sees a focused chunk |
| `MAX_EPISODE_TOKENS` | 1800 | Hard cap, stays below a 2048-token embedding window |
| `CONTEXT_TOKENS` | 250 | Tail of the previous chunk carried as context |

1. Each turn is rendered as `[role]: content`. Empty turns are dropped.
2. A single turn larger than the budget is split by paragraph, then sentence, then a hard
   character cut.
3. Turns are packed greedily into chunks of ≤ 1200 tokens, never splitting a turn otherwise.
4. Each chunk becomes one `IngestRequest`:
   - `occurred_at` = the first turn timestamp in the chunk, otherwise `session_date`
   - `context` = `context_tail(previous chunk)`, the newest turns within 250 tokens
   - `source_uri` = the shared session URI
5. Chunks are ingested **sequentially**, because a later chunk may supersede an earlier one.

The context tail is only for resolving references. It is never extracted from and never
stored as part of this episode.

---

## 6. Batch loader

Code: `src/chronos_mem/core/batch.py`, CLI `scripts/load_batch.py`.

**Input (JSONL)**: either a single episode
`{id, tenant_id, user_id, occurred_at, content, source_type?, agent_id?, trust_tier?, visibility?, source_uri?}`
or a session `{id, tenant_id, user_id, session_date, turns:[{role, content, at?}], session_uri?}`.

**`expand`**

- Sessions are chunked exactly as in §5. Unit keys are `<id>#<chunk index>`. The default URI
  is `session:<id>`.
- Records are grouped per (tenant, user) and sorted by time (stable on file order), unless
  `keep_order`.

**`load`**

- Users run in parallel (`users_parallel`, default 4, through a semaphore). Each user's units
  run **strictly in order** on one DB session.
- One shared LLM client, so pacing and the 429 cooldown apply across all users.
- The **state file** (JSONL, append-only) records each unit:
  `{key, status, episode_id, error, degraded, metrics}`. On a rerun:
  - `status == ok` → skipped
  - failed with an `episode_id` → `reextract_episode` (no duplicate episode)
  - failed without one → ingested again
- One failing unit is recorded and does not stop the others.
- At the end, if anything was degraded, `repair_embeddings` runs per tenant.
- **Report**: units, ok, failed, skipped, reextracted, degraded, llm_calls,
  embedding_calls, tokens, rate_limited, repaired, wall_s, episodes_per_min, and the first
  20 failures.

---

## 7. Read path: `search`

Code: `src/chronos_mem/core/retrieval.py`, SQL in `src/chronos_mem/db/queries.py`.

```mermaid
flowchart TD
    Q[query] --> AN[1. analyze: Scope + Temporal]
    AN --> EMB[embed_query - best effort]
    EMB --> A1[fact_vec sim≥0.5]
    AN --> A2[fact_fts]
    EMB --> C1[ep_vec sim≥0.5]
    AN --> C2[ep_fts]
    A1 & A2 --> ANC[anchors: entities in query + top-5 fact hits, minus hub]
    ANC --> B[graph_expand depth≤2]
    A1 & A2 & B & C1 & C2 --> RRF[3. trust-weighted RRF]
    RRF --> LC{4. low confidence or phrasing intent?}
    LC -- no --> TOP[top facts]
    LC -- yes --> TOPR[top facts + 3 episodes]
    TOP & TOPR --> PROV[provenance]
    PROV --> CB[5. context block within token budget]
```

### 1. Query analysis (no LLM)

- **Scope** (mandatory on every query): tenant, user, agent visibility, `min_trust_tier`.
- **Temporal mode**:

| Input | Mode | Fact filter (`queries.fact_filter`) |
|---|---|---|
| nothing | `current` | `superseded_at IS NULL AND valid_from <= now AND (valid_to IS NULL OR valid_to > now OR category='event')`. Past events stay visible; ended states do not |
| `as_of_valid`, or "in March 2024" / "in 2023" detected in the query | `valid` | The interval overlaps the window (superseded facts are included, because their `valid_to` already closes them) |
| `as_of_belief` | `belief` | `ingested_at <= T AND (superseded_at IS NULL OR superseded_at > T)` |
| both | `valid+belief` | both conditions |

Episodes: ACL, not deleted, `occurred_at <= window end` / `ingested_at <= belief`.

- **FTS query**: query words OR-joined, with the user's own name removed (it matches nearly
  every row).

### 2. Retrievers (30 candidates each, run one after another on one session)

| List | Source | Filter |
|---|---|---|
| `fact_vec` | pgvector cosine over `facts.embedding` | sim ≥ 0.5 |
| `fact_fts` | `fact_tsv @@ tsquery`, `ts_rank_cd` | none |
| `ep_vec` | cosine over `episodes.embedding` | sim ≥ 0.5 |
| `ep_fts` | `content_tsv @@ tsquery` | none |
| `graph` | `WITH RECURSIVE` walk over entity edges from anchors, depth ≤ 2 | Only through facts that have an object entity. The **hub** (the user's own entity) is never traversed, since it touches every fact |

Graph anchors = trigram matches for the capitalized phrases and the non-stopword words
(3+ letters) of the query (up to 8 mentions, 3 entities each), plus the subject/object
entities of the top 5 `fact_vec` and top 5 `fact_fts` hits, minus hubs, capped at 12.
Graph results are ordered by depth, then `valid_from DESC`.

### 3. Fusion

```
score(d) = trust_weight(tier_d) × Σ_lists  w_list / (60 + rank_list(d))
w = {fact_vec 1.0, fact_fts 0.8, ep_vec 0.7, graph 0.5, ep_fts 0.5}
trust_weight = 0.9 + (tier − 10)/40 × 0.2     → 10: 0.90 … 50: 1.10
```

### 4. Raw-evidence fallback

`low_confidence` = no fact hits at all, or best fact cosine < 0.65. `phrasing_intent` = the
query contains quotes or words like *exactly, verbatim, quote, said, wrote, what did I say*.
If `include_raw_fallback` and either is true, the top 3 episodes are merged in by score.
Otherwise only facts are returned (up to `limit`, default 10).

For belief-time queries, a `valid_to` written by a **later** supersession is hidden
(shown as `None`), because the system did not know it yet at that instant.

### 5. Output

- `facts` (with `provenance: [{episode_id, quote, char_start, char_end}]`), `episodes`,
  `diagnostics` (mode, vector_used, best_fact_similarity, low_confidence, retriever_hits,
  anchors, phrasing_intent, raw_fallback_used).
- `context_block`: in ranked order, stopping at `token_budget` (default 1000):

```
[TRUSTED USER] Asha lives in Lisbon. (valid 2024-03-01 -> present)
[VERIFIED SYSTEM] Asha works at Acme. (valid unknown -> 2023-06-01)
[RAW EVIDENCE, TRUSTED USER, unverified quote] "..." (occurred 2024-05-20)
```

---

## 8. Unlearning

Code: `src/chronos_mem/core/unlearn.py`. Everything happens in **one transaction** under the
same `lock_user` as ingest.

1. **Tombstone** the target episodes (`FOR UPDATE`): `deleted_at = NOW()`. With
   `purge=true`, `raw_content = '[purged]'` and `embedding = NULL`.
2. **Drop provenance** rows for those episodes, and collect the affected facts.
3. **Orphans** are affected facts with no remaining provenance from a live episode.
   The other affected facts are **kept** (still supported by another episode).
4. **No trust laundering.** A kept fact whose remaining live sources are all lower tier is
   **downgraded** to the best remaining tier (`TRUST_DOWNGRADE`). If that lowered fact had
   superseded a higher-tier fact, the supersession would no longer pass the gate, so it is
   treated as an orphan too.
5. **Roll back supersessions** for each predecessor P of an orphan. The chain is followed
   through other orphans:
   - The chain ends at nothing → P is **reactivated** (`valid_to`, `superseded_*` cleared).
   - The chain ends at a live fact G → P stays closed but is **re-linked** to G
     (`valid_to = G.valid_from`).
   Each case gets a `ROLLBACK_REACTIVATE` audit row.
6. **Delete** the orphan facts (`UNLEARN` audit, ids only), and write an `UNLEARN` audit row
   per episode.

Audit rows never copy fact text or quotes, so forgotten content is not kept in the log.

---

## 9. LLM and embedding layer

Code: `src/chronos_mem/core/llm.py`. The rest of the engine only depends on the
`LLMClient` protocol: `generate_structured`, `embed_documents`, `embed_query`.

| Setting | Picks |
|---|---|
| `llm_provider=bedrock` | `BedrockLLMClient` (Converse API) |
| `llm_provider=gemini` | `GeminiLLMClient` (google-genai, API key or Vertex) |
| `embedding_provider=bedrock` | `TitanEmbedder` (Titan Text Embeddings V2, 256/512/1024 dims) |
| `embedding_provider=gemini` | Gemini embeddings, renormalized after truncation |

`get_llm()` returns `None` when Gemini credentials are needed but missing. The API then
stores episodes without extraction. Bedrock credentials come from the AWS chain and are
resolved on the first call.

**Bedrock structured output.** The pydantic schema becomes the only tool's input schema
(with `$ref`s inlined), and `toolChoice` forces that tool. The tool input is the result.
Temperature is 0.

- `strict_schema` (all properties listed as `required`) is on for everything except Nova.
  GLM otherwise fills only the required fields. Nova gets worse with it and drops objects.
- Prompt caching (a `cachePoint` after the system prompt) is used only for `amazon.nova` and
  `anthropic.claude`. GLM rejects it.

**Titan** embeds one text per request, so batches fan out with `bedrock_embed_concurrency`
(default 4). Input is cut at 50k characters.

**Shared resilience (`_PacedClient`)**

- Retries only transient errors (throttling, 5xx, timeouts, connection errors) with
  tenacity: `bedrock_max_attempts` = 8 (Gemini 5), exponential backoff 1–20 s, or the
  server's retry hint capped at 120 s.
- A rate-limit error opens a **shared cooldown**: every coroutine using that client waits,
  instead of each one retrying separately.
- Optional client-side pacing (`*_rpm`, 0 = off) spaces calls evenly.
- Each call logs latency, attempts and tokens (including cache read/write) into the active
  `UsageMeter`, which `_with_metrics` turns into per-episode metrics.

---

## 10. Concurrency and failure model

**Transactions per episode**

| Txn | Contents | Holds the user lock |
|---|---|---|
| A | INSERT episode + injection audits | no |
| (read) | candidates + user predicates, then rollback | no |
| B | all `_apply` writes for the episode | **yes** (`pg_advisory_xact_lock(hash("chronos:user:<tenant>\x1f<user>"))`) |

The lock is never held across an LLM call. Different users never block each other.

**What the lock protects.** Without it, two concurrent episodes for the same user could both
read the same "current" single-slot fact and both supersede it, leaving two active values.
The same applies to entity get-or-create and the first cardinality label.

**Stale candidates.** The candidates are read **before** the LLM call, so a concurrent
write may have superseded one by commit time. `_get_fact` only accepts currently active
targets, and the single-slot safety net then falls back to whatever fact is current now.

**Failure matrix**

| Failure | Effect | Recovery |
|---|---|---|
| Embedding provider down | Episode/facts stored with `NULL` vectors, `degraded` set | `repair_embeddings` |
| LLM error after retries | Episode stored, `extraction=failed`, no facts | `reextract_episode` (batch rerun) |
| No LLM configured | Episode stored, `skipped_no_llm` | Re-extract later |
| Op rejected by gate | Audit row only; no fact or entity | n/a (by design) |
| Exception inside txn B | Whole episode's ops rolled back; episode remains | Rerun re-extracts |
| Crash mid-batch | State file has every finished unit | Rerun resumes |

---

## 11. Worked example

Speaker `asha`, `user_chat` (tier capped at 30 today).

**Episode 1** (`occurred_at = 2024-01-10`): `"[user]: I just moved to Lisbon from Berlin. Any café tips?"`

- Candidates: none.
- LLM: `ADD asha LIVES_IN Lisbon, valid_from_text "just moved"` (and possibly a historical
  `LIVES_IN Berlin` with an end date).
- `LIVES_IN` has no registered cardinality, so the LLM's `single` is locked in for asha.
- "just moved" does not resolve → the LLM date, or the anchor 2024-01-10.
- Berlin, ended before it was reported → stored as a closed historical fact.
- Result: `ADD Lisbon` (active), `ADD Berlin` (closed).

**Episode 2** (`2024-06-02`): `"[user]: Settled in Porto now, loving it."`

- Candidates: the trigram match on "Porto" finds nothing. The `asha` mention matches the
  speaker entity, so active facts about asha are found, including `LIVES_IN Lisbon`.
- LLM: `SUPERSEDE target=<Lisbon id> asha LIVES_IN Porto`.
- Gate: tier 30 ≥ 30, allowed. Even if the LLM had said `ADD`, the single-slot safety net
  would turn it into `SUPERSEDE`.
- Lisbon: `valid_to = 2024-06-02`, `superseded_by = Porto`.

**Search** "where does asha live?" → current mode → `Porto (valid 2024-06-02 -> present)`.
"where did asha live in March 2024?" → valid window → `Lisbon`.

**Delete episode 2** → Porto loses its only source → orphan → Lisbon is reactivated →
Porto is deleted.

---

## 12. Known gaps and weak spots

| # | Area | Issue | Impact |
|---|---|---|---|
| 1 | Candidates | Name detection is a capitalized-word regex; lowercase names and references like "my sister" or "the company" miss the entity match | Only the vector fill can find the conflicting fact; if it misses, a duplicate ADD (multi) or a slot-net supersession (single) |
| 2 | Candidates | Fixed top-15. For heavy users the right target may not be included | LLM cannot SUPERSEDE what it cannot see; multi predicates duplicate |
| 3 | Predicates | First cardinality label is permanent per user | One wrong "multi" on a single-valued predicate disables supersession for it |
| 4 | Predicates | Custom near-duplicate predicates (`PLANS_TRIP_TO` vs `PLANNING_TRIP`) are never merged | Split slots, missed supersessions, scattered retrieval |
| 5 | Entities | No alias resolution (NYC vs New York City); identity is the exact name | Split entities, broken graph walks |
| 6 | Entities | Name-only identity merges homonyms (Apple the company and the fruit) | Rare, accepted |
| 7 | Sessions | One LLM call per chunk, sequential within a session | Ingest latency grows linearly with session length |
| 8 | Trust | `caller_max_tier` is fixed at 30 (no auth), so `user_chat` gets 30, not 40 | User statements cannot outrank system data; behavioral rules (need 40) are always blocked |
| 9 | Retrieval | Temporal detection only for "in/during/around/of <Month> <Year>" and "<Year>" | "last summer" and "before I moved" fall back to current mode |
| 10 | Retrieval | Retrievers run sequentially on one session | Extra latency |
| 11 | Retrieval | Titan has no query/document asymmetry | Possibly lower recall than asymmetric embedders |
| 12 | Worker | Cold path is empty (alias merge, predicate merge, decay, profile cache) | Items 4 and 5 are never fixed |
| 13 | Security | Tenant, user and agent come from the request body (`TODO(auth)`) | Not production-safe |
| 14 | Corroborate | Same-value match is exact (entity id, or case-insensitive literal) | "NYC" and "New York" are not seen as the same value |

---

## 13. File map

| File | Role |
|---|---|
| `api/memories.py` | HTTP routes, validation, response shaping |
| `core/ingest.py` | Write pipeline, `_apply` decision logic, re-extract, embedding repair |
| `core/session.py` | Turn chunking + previous-context tail |
| `core/batch.py` | Bulk loader, state file, per-user ordering |
| `core/trust.py` | Tiers, injection scanner, write gate (pure) |
| `core/predicates.py` | Seed vocabulary, aliases, cardinality locking |
| `core/temporal.py` | Phrase → window resolver, fact interval rules |
| `core/entities.py` | Entity identity and type normalization |
| `core/retrieval.py` | Query analysis, fusion, fallback, context block |
| `db/queries.py` | ACL + bi-temporal SQL for all retrievers and the timeline |
| `db/locks.py` | Per-user advisory lock |
| `core/unlearn.py` | Cascading delete, rollback, trust downgrade |
| `core/llm.py` | Provider clients, retries, pacing, metering |
| `prompts/extraction_*.md` | Extraction prompt templates |
| `worker.py` | Cold-path placeholder |
