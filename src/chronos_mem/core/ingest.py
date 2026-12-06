"""Hot-path write pipeline (Plan.md section 6.2).

 1. Persist raw episode + embedding immediately (non-lossy; survives LLM failure)
 2. Candidate conflict lookup, zero LLM calls: pg_trgm entity match + pgvector top-15
 3. ONE structured LLM call (episode + occurred_at + candidates -> operations)
 4. Deterministic validation (trust gate, section 6.1) and atomic commit of
    ADD / SUPERSEDE / CORROBORATE + provenance + audit rows in a single transaction

Pre-write: trust tier comes from caller metadata only; tier <= 20 text is injection-scanned
and flagged spans are stripped before the LLM sees it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem import prompts
from chronos_mem.core.llm import LLMClient, metered
from chronos_mem.core.trust import (
    ExistingFact,
    ProposedOp,
    TrustTier,
    evaluate_op,
    resolve_trust_tier,
    scan_for_injection,
)

log = logging.getLogger(__name__)

VISIBLE = "(visibility IN ('shared_user', 'shared_org') OR agent_id = :agent_id)"
TOP_K = 15

# --------------------------------------------------------------------------- #
# Structured-output schema (Plan.md 6.2 step 3). No trust_tier field on purpose:
# the LLM can never choose a tier.
# --------------------------------------------------------------------------- #


class EntityOut(BaseModel):
    name: str
    type: str = "thing"


class Operation(BaseModel):
    op: Literal["ADD", "SUPERSEDE", "CORROBORATE", "NOOP"]
    target_fact_id: str | None = None
    subject: EntityOut | None = None
    predicate: str | None = None
    object_entity: EntityOut | None = None
    object_literal: str | None = None
    fact_text: str | None = None
    fact_category: Literal["factual", "preference", "event", "behavioral_rule"] = "factual"
    cardinality: Literal["single", "multi"] = "single"
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    quote_snippet: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractionOutput(BaseModel):
    operations: list[Operation]


def build_user_prompt(
    text_: str, occurred_at: datetime, speaker: str, candidates: list[dict]
) -> str:
    facts = [
        {"id": c["id"], "predicate": c["predicate"], "valid_from": c["valid_from"].isoformat(),
         "fact_text": c["fact_text"]}
        for c in candidates
    ]
    return prompts.render(
        "extraction_user", occurred_at=occurred_at.isoformat(), speaker=speaker,
        existing_facts=json.dumps(facts), episode=text_,
    )


# --------------------------------------------------------------------------- #
# Request / result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IngestRequest:
    tenant_id: str
    user_id: str
    agent_id: str
    source_type: str
    raw_content: str
    occurred_at: datetime  # tz-aware anchor for all relative dates
    visibility: str = "shared_user"
    source_uri: str | None = None
    requested_tier: int | None = None
    caller_max_tier: int = int(TrustTier.VERIFIED_SYSTEM)


@dataclass
class OpOutcome:
    action: str  # ADD | SUPERSEDE | CORROBORATE | NOOP | BLOCKED_TRUST | BLOCKED_INJECTION
    fact_text: str
    fact_id: str | None = None
    reason: str = ""


@dataclass
class IngestResult:
    episode_id: str
    trust_tier: int
    injection_flags: int = 0
    extraction: str = "ok"  # ok | skipped_no_llm | failed
    error: str | None = None
    outcomes: list[OpOutcome] = field(default_factory=list)
    # Suite 2 "write tax": stage timings (ms) + provider calls/tokens for this episode.
    metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def _vec(v: list[float] | None) -> str | None:
    return None if v is None else "[" + ",".join(f"{x:.7g}" for x in v) + "]"


@contextmanager
def _timed(timings: dict, stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[f"{stage}_ms"] = round((time.perf_counter() - start) * 1000, 1)


async def ingest_episode(
    session: AsyncSession,
    req: IngestRequest,
    llm: LLMClient | None,
) -> IngestResult:
    """Run the hot path and attach write-cost metrics to the result."""
    start = time.perf_counter()
    timings: dict = {}
    with metered() as meter:
        result = await _ingest(session, req, llm, timings)
    result.metrics = {
        "total_ms": round((time.perf_counter() - start) * 1000, 1),
        **timings,
        **meter.summary(),
        "operations": len(result.outcomes),
    }
    log.info("ingest", extra={"episode_id": result.episode_id, **result.metrics})
    return result


async def _ingest(
    session: AsyncSession,
    req: IngestRequest,
    llm: LLMClient | None,
    timings: dict,
) -> IngestResult:
    if req.occurred_at.tzinfo is None:
        raise ValueError("occurred_at must be timezone-aware")

    tier = int(resolve_trust_tier(req.source_type, req.requested_tier, req.caller_max_tier))
    scan = scan_for_injection(req.raw_content, tier)

    # Embeddings are best-effort: a provider outage must not block persistence.
    # The stored vector is a DOCUMENT embedding; candidate lookup needs a QUERY embedding.
    episode_vec: list[float] | None = None
    query_vec: list[float] | None = None
    if llm is not None:
        with _timed(timings, "embed_episode"):
            embedded = await asyncio.gather(
                llm.embed_documents([req.raw_content]),
                llm.embed_query(scan.sanitized_text),
                return_exceptions=True,
            )
        if isinstance(embedded[0], list):
            episode_vec = embedded[0][0]
        if isinstance(embedded[1], list):
            query_vec = embedded[1]
        for e in embedded:
            if isinstance(e, BaseException):
                log.warning("embedding failed: %s", e)

    # ---- Step 1: persist raw episode (+ injection audit) in its own txn ---- #
    with _timed(timings, "persist"):
        async with session.begin():
            episode_id = (
                await session.execute(
                    text(
                        """INSERT INTO episodes (tenant_id, user_id, agent_id, visibility,
                               source_type, source_uri, trust_tier, raw_content, embedding, occurred_at)
                           VALUES (:tenant_id, :user_id, :agent_id, :visibility, :source_type,
                               :source_uri, :tier, :raw, CAST(:emb AS vector), :occurred_at)
                           RETURNING id::text"""
                    ),
                    {
                        "tenant_id": req.tenant_id, "user_id": req.user_id,
                        "agent_id": req.agent_id, "visibility": req.visibility,
                        "source_type": req.source_type, "source_uri": req.source_uri,
                        "tier": tier, "raw": req.raw_content, "emb": _vec(episode_vec),
                        "occurred_at": req.occurred_at,
                    },
                )
            ).scalar_one()
            for span in scan.flagged:
                await _audit(session, req, "BLOCKED_INJECTION", episode_id=episode_id,
                             reason=f"injection pattern {span.pattern}",
                             meta={"span": span.text, "start": span.start, "end": span.end})

    result = IngestResult(episode_id, tier, injection_flags=len(scan.flagged))
    if llm is None:
        result.extraction = "skipped_no_llm"
        return result

    # ---- Step 2: candidate conflicts (zero LLM calls) ---- #
    with _timed(timings, "candidates"):
        candidates = await _candidates(session, req, scan.sanitized_text, query_vec)
        await session.rollback()  # close the read-only autobegun txn before step 4

    # ---- Step 3: single structured LLM call ---- #
    try:
        with _timed(timings, "extract"):
            out = await llm.generate_structured(
                build_user_prompt(scan.sanitized_text, req.occurred_at, req.user_id, candidates),
                ExtractionOutput,
                system_instruction=prompts.load("extraction_system"),
            )
        ops = _clean_ops(out.operations, scan.sanitized_text)
    except Exception as exc:  # noqa: BLE001 - raw episode is already safe
        log.warning("extraction failed for episode %s: %s", episode_id, exc)
        result.extraction, result.error = "failed", str(exc)[:300]
        return result
    if not ops:
        return result

    fact_vecs: list[list[float] | None] = [None] * len(ops)
    try:
        with _timed(timings, "embed_facts"):
            fact_vecs = list(await llm.embed_documents([o.fact_text for o in ops]))  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        log.warning("fact embedding failed: %s", exc)

    # ---- Step 4: gate + atomic commit ---- #
    with _timed(timings, "commit"):
        async with session.begin():
            for op, vec in zip(ops, fact_vecs):
                result.outcomes.append(await _apply(session, req, episode_id, tier, op, vec))
    return result


def _clean_ops(operations: list[Operation], episode_text: str) -> list[Operation]:
    ops: list[Operation] = []
    for op in operations:
        if op.op == "NOOP":
            continue
        if not (op.subject and op.predicate and op.fact_text) or (
            op.object_entity is None and not op.object_literal
        ):
            log.warning("dropping incomplete operation: %s", op.fact_text)
            continue
        if op.quote_snippet and op.quote_snippet not in episode_text:
            op = op.model_copy(update={"quote_snippet": None})  # unverifiable quote
        ops.append(op)
    return ops


# --------------------------------------------------------------------------- #
# Step 2: candidate lookup
# --------------------------------------------------------------------------- #

_MENTION = re.compile(r"[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}")


async def _candidates(
    session: AsyncSession, req: IngestRequest, episode_text: str, vec: list[float] | None
) -> list[dict]:
    base = {"tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id}
    mentions = {m.group(0) for m in _MENTION.finditer(episode_text)} | {req.user_id}

    entity_ids: set[str] = set()
    for mention in mentions:
        rows = await session.execute(
            text(
                """SELECT id::text FROM entities
                   WHERE tenant_id = :tenant_id AND user_id = :user_id
                     AND canonical_name % :m LIMIT 5"""
            ),
            {**base, "m": mention},
        )
        entity_ids.update(r[0] for r in rows)

    found: dict[str, dict] = {}
    cols = "id::text AS id, predicate, fact_text, valid_from"
    active = "superseded_at IS NULL AND valid_to IS NULL"
    if entity_ids:
        rows = await session.execute(
            text(
                f"""SELECT {cols} FROM facts
                    WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                      AND {active}
                      AND (subject_entity_id = ANY(CAST(:ids AS uuid[]))
                           OR object_entity_id = ANY(CAST(:ids AS uuid[])))
                    ORDER BY valid_from DESC LIMIT :k"""
            ),
            {**base, "ids": list(entity_ids), "k": TOP_K},
        )
        found.update({r.id: dict(r._mapping) for r in rows})
    if vec is not None and len(found) < TOP_K:
        rows = await session.execute(
            text(
                f"""SELECT {cols} FROM facts
                    WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                      AND {active} AND embedding IS NOT NULL
                    ORDER BY embedding <=> CAST(:emb AS vector) LIMIT :k"""
            ),
            {**base, "emb": _vec(vec), "k": TOP_K},
        )
        for r in rows:
            found.setdefault(r.id, dict(r._mapping))
    return list(found.values())[:TOP_K]


# --------------------------------------------------------------------------- #
# Step 4: apply one operation
# --------------------------------------------------------------------------- #


async def _apply(
    session: AsyncSession, req: IngestRequest, episode_id: str, tier: int,
    op: Operation, vec: list[float] | None,
) -> OpOutcome:
    assert op.subject and op.predicate and op.fact_text
    valid_from = _aware(op.valid_from) or req.occurred_at  # anchor: occurred_at, never NOW()
    valid_to = _aware(op.valid_to)
    if valid_to is not None and valid_to <= valid_from:
        log.warning("dropping valid_to <= valid_from for %s", op.fact_text)
        valid_to = None

    subject_id = await _upsert_entity(session, req, op.subject)
    object_id = await _upsert_entity(session, req, op.object_entity) if op.object_entity else None

    target = await _get_fact(session, req, op.target_fact_id) if op.target_fact_id else None
    slot = await _active_slot(session, req, subject_id, op.predicate)

    decision = evaluate_op(
        ProposedOp(op.op, tier, op.fact_category, op.cardinality,
                   target.id if target else None),
        target=target,
        active_same_slot=slot if op.cardinality == "single" else None,
    )
    # Audit rows for committed writes carry ids only (join via fact_id): copying fact text
    # into the append-only log would resurrect forgotten content after unlearning.
    meta: dict = {"predicate": op.predicate}

    if not decision.allowed:
        action = decision.audit_action or "BLOCKED_TRUST"
        # Rejected content never entered memory; keeping it is the forensic record.
        await _audit(session, req, action, episode_id=episode_id,
                     fact_id=decision.target_fact_id, reason=decision.reason,
                     meta={**meta, "rejected_fact_text": op.fact_text})
        return OpOutcome(action, op.fact_text, decision.target_fact_id, decision.reason)

    if decision.op == "NOOP":
        return OpOutcome("NOOP", op.fact_text, reason=decision.reason)

    if decision.op == "CORROBORATE":
        fact_id = decision.target_fact_id
        assert fact_id
        await _provenance(session, fact_id, episode_id, op, req.raw_content)
        await _audit(session, req, "CORROBORATE", episode_id=episode_id, fact_id=fact_id,
                     reason=decision.reason, meta=meta)
        return OpOutcome("CORROBORATE", op.fact_text, fact_id, decision.reason)

    effective, reason = decision.op, decision.reason
    if decision.op == "SUPERSEDE":
        # Backdating guard: a "replacement" that starts BEFORE the fact it would replace is a
        # historical statement ("I used to live in Delhi"), not a change. Store it as a closed
        # past fact ending where the current one begins; leave the current fact untouched.
        current_from = await _valid_from(session, decision.target_fact_id)
        if current_from is not None and valid_from < current_from:
            effective = "ADD"
            valid_to = min(valid_to, current_from) if valid_to else current_from
            reason = (f"backdated: starts before active fact {decision.target_fact_id}; "
                      f"stored as historical, ending {current_from.date().isoformat()}")

    fact_id = (
        await session.execute(
            text(
                """INSERT INTO facts (tenant_id, user_id, agent_id, visibility,
                       subject_entity_id, predicate, object_entity_id, object_literal,
                       fact_text, fact_category, cardinality, trust_tier, confidence,
                       embedding, valid_from, valid_to)
                   VALUES (:tenant_id, :user_id, :agent_id, :visibility,
                       CAST(:subject AS uuid), :predicate, CAST(:object AS uuid), :literal,
                       :fact_text, :category, :cardinality, :tier, :confidence,
                       CAST(:emb AS vector), :valid_from, :valid_to)
                   RETURNING id::text"""
            ),
            {
                "tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id,
                "visibility": req.visibility, "subject": subject_id,
                "predicate": op.predicate, "object": object_id,
                "literal": None if object_id else op.object_literal,
                "fact_text": op.fact_text, "category": op.fact_category,
                "cardinality": op.cardinality, "tier": tier, "confidence": op.confidence,
                "emb": _vec(vec), "valid_from": valid_from, "valid_to": valid_to,
            },
        )
    ).scalar_one()
    await _provenance(session, fact_id, episode_id, op, req.raw_content)

    if effective == "SUPERSEDE":
        await session.execute(
            text(
                """UPDATE facts SET valid_to = :valid_from, superseded_at = NOW(),
                          superseded_by_id = CAST(:new_id AS uuid)
                   WHERE id = CAST(:old_id AS uuid) AND tenant_id = :tenant_id
                     AND user_id = :user_id AND superseded_at IS NULL"""
            ),
            {"valid_from": valid_from, "new_id": fact_id, "old_id": decision.target_fact_id,
             "tenant_id": req.tenant_id, "user_id": req.user_id},
        )
        meta["supersedes"] = decision.target_fact_id

    await _audit(session, req, effective, episode_id=episode_id, fact_id=fact_id,
                 reason=reason, meta=meta)
    return OpOutcome(effective, op.fact_text, fact_id, reason)


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def _valid_from(session: AsyncSession, fact_id: str | None) -> datetime | None:
    if not fact_id:
        return None
    row = (
        await session.execute(
            text("SELECT valid_from FROM facts WHERE id = CAST(:id AS uuid)"), {"id": fact_id}
        )
    ).first()
    return row[0] if row else None


async def _upsert_entity(session: AsyncSession, req: IngestRequest, ref: EntityOut) -> str:
    row = await session.execute(
        text(
            """INSERT INTO entities (tenant_id, user_id, canonical_name, entity_type)
               VALUES (:tenant_id, :user_id, :name, :type)
               ON CONFLICT (tenant_id, user_id, canonical_name, entity_type)
               DO UPDATE SET canonical_name = EXCLUDED.canonical_name
               RETURNING id::text"""
        ),
        {"tenant_id": req.tenant_id, "user_id": req.user_id,
         "name": ref.name.strip(), "type": ref.type.strip().lower() or "thing"},
    )
    return row.scalar_one()


async def _active_slot(
    session: AsyncSession, req: IngestRequest, subject_id: str, predicate: str
) -> ExistingFact | None:
    row = (
        await session.execute(
            text(
                f"""SELECT id::text AS id, trust_tier FROM facts
                    WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                      AND subject_entity_id = CAST(:subject AS uuid) AND predicate = :predicate
                      AND superseded_at IS NULL AND valid_to IS NULL
                    ORDER BY valid_from DESC LIMIT 1"""
            ),
            {"tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id,
             "subject": subject_id, "predicate": predicate},
        )
    ).first()
    return ExistingFact(row.id, row.trust_tier) if row else None


async def _get_fact(
    session: AsyncSession, req: IngestRequest, fact_id: str
) -> ExistingFact | None:
    try:
        UUID(fact_id)
    except ValueError:
        return None  # LLM hallucinated an id; gate degrades the op safely
    row = (
        await session.execute(
            text(
                f"""SELECT id::text AS id, trust_tier FROM facts
                    WHERE id = CAST(:id AS uuid) AND tenant_id = :tenant_id
                      AND user_id = :user_id AND {VISIBLE}"""
            ),
            {"id": fact_id, "tenant_id": req.tenant_id, "user_id": req.user_id,
             "agent_id": req.agent_id},
        )
    ).first()
    return ExistingFact(row.id, row.trust_tier) if row else None


async def _provenance(
    session: AsyncSession, fact_id: str, episode_id: str, op: Operation, raw: str
) -> None:
    start = raw.find(op.quote_snippet) if op.quote_snippet else -1
    await session.execute(
        text(
            """INSERT INTO fact_provenance (fact_id, episode_id, char_start, char_end, quote_snippet)
               VALUES (CAST(:fact_id AS uuid), CAST(:episode_id AS uuid), :s, :e, :q)
               ON CONFLICT (fact_id, episode_id) DO NOTHING"""
        ),
        {"fact_id": fact_id, "episode_id": episode_id, "q": op.quote_snippet,
         "s": start if start >= 0 else None,
         "e": start + len(op.quote_snippet) if start >= 0 and op.quote_snippet else None},
    )


async def _audit(
    session: AsyncSession, req: IngestRequest, action: str, *, episode_id: str | None = None,
    fact_id: str | None = None, reason: str, meta: dict | None = None,
) -> None:
    await session.execute(
        text(
            """INSERT INTO memory_audit_log (tenant_id, user_id, agent_id, action, fact_id,
                   episode_id, reason, metadata)
               VALUES (:tenant_id, :user_id, :agent_id, :action, CAST(:fact_id AS uuid),
                   CAST(:episode_id AS uuid), :reason, CAST(:meta AS jsonb))"""
        ),
        {"tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id,
         "action": action, "fact_id": fact_id, "episode_id": episode_id, "reason": reason,
         "meta": json.dumps(meta or {})},
    )
