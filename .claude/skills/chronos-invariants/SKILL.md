---
name: chronos-invariants
description: Design rules of ChronosMem (trust gate, bi-temporal writes, provenance, unlearning, ACLs). Use before writing or reviewing code in core/ingest, core/trust, core/retrieval, core/unlearn, or any SQL touching facts/episodes.
---

# ChronosMem invariants (from Plan.md)

Enforce these in application/SQL code, never by LLM prompt.

1. **Trust tier comes from the authenticated caller** (`source_type`/gateway metadata), never from text content.
2. **No upward overwrite:** a SUPERSEDE where `new.trust_tier < existing.trust_tier` is rejected and logged `BLOCKED_TRUST`.
3. **No untrusted behavioral rules:** `fact_category='behavioral_rule'` with `trust_tier < 40` is rejected entirely, logged `BLOCKED_INJECTION`.
4. **Injection scan** applies to `trust_tier <= 20` before extraction; flagged spans are logged and stripped.
5. **Date anchoring:** relative times resolve against `episode.occurred_at`, never `NOW()`.
6. **Raw episode is stored first**, before any LLM call, so failures lose no data.
7. **One structured LLM call per episode** on the hot path; candidates come from pg_trgm + pgvector, not the LLM.
8. **Atomic commits:** ADD/SUPERSEDE/CORROBORATE + provenance + audit rows in one transaction.
9. **Supersede** = old fact `valid_to = new.valid_from, superseded_at = NOW(), superseded_by_id = new.id`.
10. **Every fact has provenance** in `fact_provenance`; no provenance-less facts.
11. **Unlearning:** deleting an episode removes facts with no remaining live provenance and re-activates facts they superseded (`ROLLBACK_REACTIVATE`), in one transaction.
12. **ACL filter on every read:** `tenant_id`, `user_id`, and `visibility IN ('shared_user','shared_org') OR agent_id = :requesting_agent`.
13. **Audit log is append-only.**
