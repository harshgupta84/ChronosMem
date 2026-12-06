Here are the four matching architecture diagrams for **ChronosMem**, laid out in the same structure as the Zep diagrams so you can directly compare how they differ.

---

### 1. High-Level System Architecture (Single-DB PostgreSQL Core)

Everything—raw episodes, entities, bi-temporal graph edges, provenance links, vectors, BM25 indexes, and audit logs—lives inside **one ACID PostgreSQL 16 instance**, with no separate Neo4j/graph DB to operate:

```mermaid
flowchart TB
    CLIENTS["Clients: LangGraph / OpenAI / Claude / Custom Agents"]

    subgraph API["FastAPI Service + MCP Server"]
        GW["Auth, Tenant/User Scoping & Multi-Agent ACLs<br/>(private_agent | shared_user | shared_org)"]
        W["Hot-Path Write Pipeline<br/>(1 Structured LLM Call)"]
        R["Hybrid Read Pipeline<br/>(Bi-Temporal + Raw Fallback)"]
        U["Cascading Unlearn Pipeline<br/>(Delete + Rollback)"]
        GW --> W & R & U
    end

    subgraph PG["Single PostgreSQL 16 + pgvector + pg_trgm (ACID)"]
        T_EP[("episodes<br/>Raw Text + occurred_at + trust_tier<br/>pgvector + tsvector")]
        T_ENT[("entities<br/>Canonical Nodes + Aliases<br/>pg_trgm + pgvector")]
        T_FACTS[("facts<br/>Bi-Temporal Edges + trust_tier<br/>pgvector + tsvector")]
        T_PROV[("fact_provenance<br/>Many-to-Many: fact_id <-> episode_id")]
        T_AUD[("memory_audit_log<br/>ADD / SUPERSEDE / BLOCKED / UNLEARN")]
    end

    subgraph COLD["Async Cold-Path Worker (PG SKIP LOCKED / Redis)"]
        C1["Entity Alias Merging<br/>(Batch Dedup)"]
        C2["Stale Inferred Fact Decay"]
        C3["Cached High-Trust User Profile<br/>(&lt;300 tokens)"]
    end

    CLIENTS -- "REST API / SDK / MCP" --> GW
    W & R & U --> PG
    PG -. "Async Jobs" .-> COLD
    COLD -. "Background Updates" .-> PG
```

---

### 2. Hot-Path Write Pipeline & Deterministic Trust Gate (1 LLM Call vs. Zep's 6+)

Instead of running separate LLM calls for entity extraction, entity resolution, fact extraction, fact dedup, temporal extraction, and contradiction checks, ChronosMem uses **fast PostgreSQL pre-filtering + 1 structured LLM call + deterministic code validation**:

```mermaid
flowchart TD
    IN["Incoming Episode<br/>content + occurred_at + source_type + agent_id + visibility"]

    ASSIGN["Assign Trust Tier from Auth/Gateway Metadata (Never from Text)<br/>50: SYSTEM_POLICY | 40: VERIFIED_USER | 30: VERIFIED_SYSTEM<br/>20: AGENT_INFERRED | 10: UNTRUSTED_EXTERNAL"]

    SCAN{"Pre-Write Injection Scanner<br/>(Only if trust_tier <= 20)"}
    BLOCK_INJ["Quarantine / Strip Imperative Payload<br/>Log BLOCKED_INJECTION"]

    SAVE_EP["1. Persist Raw Episode + Embedding in PostgreSQL Immediately<br/>(Non-lossy Guarantee)"]

    PRE["2. Fast Candidate Conflict Lookup (Zero LLM Calls)<br/>pg_trgm Entity Match + pgvector Top-15 Active Facts"]

    LLM["3. Single Structured LLM Call (JSON Schema)<br/>Inputs: Raw Episode + occurred_at + Top-15 Existing Facts<br/>Outputs: ADD / SUPERSEDE / CORROBORATE + ISO Dates + Quote Span"]

    GATE{"4. Deterministic Trust Gate (Pure Python Code)<br/>Check A: new.trust_tier >= old.trust_tier?<br/>Check B: behavioral_rule requires trust_tier >= 40?"}

    BLOCK_T["Reject Unsafe Mutation<br/>Keep Higher-Trust Fact Active<br/>Log BLOCKED_TRUST / BLOCKED_INJECTION"]

    COMMIT["5. Single Atomic PostgreSQL Transaction<br/>• ADD: Insert fact + fact_provenance<br/>• SUPERSEDE: Set old valid_to = new.valid_from, superseded_at = NOW()<br/>• CORROBORATE: Link new episode_id to existing fact<br/>• Write memory_audit_log"]

    IN --> ASSIGN --> SCAN
    SCAN -- "Injection Detected" --> BLOCK_INJ --> SAVE_EP
    SCAN -- "Clean / High Trust" --> SAVE_EP
    SAVE_EP --> PRE --> LLM --> GATE
    GATE -- "Violation" --> BLOCK_T
    GATE -- "Allowed" --> COMMIT
```

---

### 3. Hybrid Retrieval Pipeline with Raw-Evidence Fallback

Fixes the **extraction-loss problem** (where pure graph engines answer *"not mentioned"* when extraction missed a subtle detail) while keeping multi-hop graph reasoning and bi-temporal filtering:

```mermaid
flowchart LR
    Q["Query + Optional Time Window<br/>(as_of_valid / as_of_belief) + requesting_agent_id + token_budget"]

    PARSE["Parse Temporal Window &<br/>Enforce Mandatory SQL ACL Filter"]

    subgraph PARALLEL["Parallel Retrievers Inside PostgreSQL"]
        R1["Retriever A: Fact Hybrid Search<br/>pgvector + tsvector BM25<br/>Filtered by Bi-Temporal Window & ACL"]
        R2["Retriever B: 1–2 Hop Graph Expansion<br/>PostgreSQL WITH RECURSIVE CTE<br/>Over Active Facts from Anchor Entities"]
        R3["Retriever C: Raw Episode Search<br/>pgvector + tsvector BM25<br/>Over Non-Deleted Episodes"]
    end

    RRF["Trust-Weighted Reciprocal Rank Fusion (RRF)<br/>Higher Trust Tiers Get Deterministic Boost"]

    CHECK{"Low Graph Confidence?<br/>(max_fact_score < threshold<br/>or Detail Query)"}

    FALLBACK["Include Top-K Raw Episode Spans<br/>(Prevents Extraction Loss)"]

    PACK["Token-Budgeted Context Builder<br/>• Active/Historical Facts + Valid Dates<br/>• Explicit Source Tags: [VERIFIED USER] vs [UNTRUSTED EXTERNAL]<br/>• Provenance Episode IDs & Quotes"]

    Q --> PARALLEL
    Q --> PARSE --> R1 & R2 & R3
    R1 & R2 & R3 --> RRF --> CHECK
    CHECK -- "Yes" --> FALLBACK --> PACK
    CHECK -- "No (Facts Sufficient)" --> PACK
```

---

### 4. Provenance-Tracked Cascading Unlearning & Supersession Rollback

When a user deletes a message or revokes access to a document (`source_uri`), ChronosMem guarantees **0% ghost facts** and automatically restores any prior truth that the deleted source had overwritten:

```mermaid
flowchart TD
    DEL["DELETE /v1/episodes/{id} or /v1/sources?source_uri=..."]
    TX["Begin Single Atomic PostgreSQL Transaction"]
    TOMB["1. Tombstone / Purge Target Episode(s)<br/>SET deleted_at = NOW()"]
    FIND["2. Delete Matching Rows in fact_provenance<br/>Collect All Affected fact_ids"]

    CHECK{"3. For Each Affected Fact F:<br/>Any Other Non-Deleted<br/>Corroborating Episodes Left?"}

    KEEP["Keep Fact F Active<br/>(Still Supported by Another Valid Source)"]

    ORPHAN["Fact F Is Orphaned"]
    SUP{"4. Did Fact F Supersede an<br/>Older Fact F_old?<br/>(superseded_by_id = F.id)"}

    RESTORE["Re-Activate F_old:<br/>SET valid_to = NULL, superseded_at = NULL,<br/>superseded_by_id = NULL<br/>Log ROLLBACK_REACTIVATE"]

    RM["5. Delete Orphan Fact F<br/>Log UNLEARN"]
    ENDTX["Commit Transaction (ACID Guaranteed)"]

    DEL --> TX --> TOMB --> FIND --> CHECK
    CHECK -- "Yes" --> KEEP --> ENDTX
    CHECK -- "No" --> ORPHAN --> SUP
    SUP -- "Yes" --> RESTORE --> RM --> ENDTX
    SUP -- "No" --> RM --> ENDTX
```

---

### Quick Side-by-Side Summary
- **Zep's core strength we kept:** Bi-temporal 4-timestamp edges + non-lossy episode storage.
- **What our architecture adds/improves:** Single PostgreSQL DB, **1-call write path**, **deterministic Trust Gate**, **raw-evidence fallback** on retrieval, **multi-agent ACLs**, and **atomic cascading unlearning with rollback**.