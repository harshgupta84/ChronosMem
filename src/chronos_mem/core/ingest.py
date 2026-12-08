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
from functools import lru_cache
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, field_validator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem import prompts
from chronos_mem.core import entities, predicates, temporal
from chronos_mem.core.llm import LLMClient, metered
from chronos_mem.db.locks import lock_user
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


_DATETIME = TypeAdapter(datetime)


class Operation(BaseModel):
    op: Literal["ADD", "SUPERSEDE", "CORROBORATE", "NOOP"]
    target_fact_id: str | None = None
    subject: EntityOut | None = None
    predicate: str | None = None
    object_entity: EntityOut | None = None
    object_literal: str | None = None
    fact_text: str | None = Field(
        default=None,
        description="Required for ADD and SUPERSEDE: the fact as one short, self-contained "
        "sentence naming the subject, e.g. 'Harsh lives in Bangalore.'",
    )
    fact_category: Literal["factual", "preference", "event", "behavioral_rule"] = "factual"
    cardinality: Literal["single", "multi"] = "single"
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    # Verbatim time phrases from the episode ("last weekend", "until 2015"); resolved in code.
    valid_from_text: str | None = None
    valid_to_text: str | None = None
    quote_snippet: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("valid_from", "valid_to", mode="before")
    @classmethod
    def _lenient_date(cls, v: object) -> object:
        """An unparseable model date ("2023-00-18") becomes None instead of failing the whole
        episode's extraction; temporal resolution then falls back to the verbatim
        valid_from_text / valid_to_text, anchored on occurred_at."""
        if v is None or isinstance(v, datetime):
            return v
        try:
            return _DATETIME.validate_python(v)
        except ValidationError:
            log.info("discarding unparseable model date %r", v)
            return None


class ExtractionOutput(BaseModel):
    operations: list[Operation]


@lru_cache(maxsize=1)
def system_prompt() -> str:
    """Extraction rules + the static seed predicate vocabulary."""
    return prompts.load("extraction_system") + predicates.seed_vocabulary() + "\n"


def build_user_prompt(
    text_: str, occurred_at: datetime, speaker: str, candidates: list[dict],
    user_predicates: list[tuple[str, str]] | None = None, context: str | None = None,
) -> str:
    facts = [
        {"id": c["id"], "predicate": c["predicate"], "valid_from": c["valid_from"].isoformat(),
         "fact_text": c["fact_text"]}
        for c in candidates
    ]
    return prompts.render(
        "extraction_user", occurred_at=occurred_at.isoformat(), speaker=speaker,
        existing_facts=json.dumps(facts), episode=text_,
        user_predicates=predicates.user_vocabulary(user_predicates or []),
        previous_context=context.strip() if context and context.strip() else "(none)",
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
    # Text shown to the extractor for resolving references only (e.g. the tail of the
    # previous chunk of a long session). Never extracted from; never stored as this episode.
    context: str | None = None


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
    extraction: str = "ok"  # ok | skipped_no_llm | failed | already_extracted
    error: str | None = None
    # Best-effort steps that failed (e.g. "episode_embedding", "fact_embeddings"): the data is
    # stored but not vector-searchable until repair_embeddings() fills the gaps.
    degraded: list[str] = field(default_factory=list)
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
    return await _with_metrics(_ingest, session, req, llm)


async def reextract_episode(
    session: AsyncSession, tenant_id: str, user_id: str, episode_id: str, llm: LLMClient,
) -> IngestResult:
    """Re-run extraction (steps 2-4) for a stored episode whose extraction failed, e.g. after
    rate limits outlasted the retries. The raw episode is NOT stored again. Idempotent: an
    episode that already backs any fact is left alone."""
    row = (await session.execute(text(
        """SELECT e.agent_id, e.visibility, e.source_type, e.source_uri, e.trust_tier,
                  e.raw_content, e.occurred_at,
                  EXISTS (SELECT 1 FROM fact_provenance p WHERE p.episode_id = e.id) AS done
           FROM episodes e
           WHERE e.id = CAST(:id AS uuid) AND e.tenant_id = :t AND e.user_id = :u
             AND e.deleted_at IS NULL"""),
        {"id": episode_id, "t": tenant_id, "u": user_id})).first()
    await session.rollback()
    if row is None:
        raise LookupError(f"episode {episode_id} not found")
    req = IngestRequest(
        tenant_id=tenant_id, user_id=user_id, agent_id=row.agent_id,
        source_type=row.source_type, raw_content=row.raw_content, occurred_at=row.occurred_at,
        visibility=row.visibility, source_uri=row.source_uri, requested_tier=row.trust_tier,
    )
    if row.done:
        return IngestResult(episode_id, row.trust_tier, extraction="already_extracted")

    async def run(session, req, llm, timings):
        result = IngestResult(episode_id, row.trust_tier)
        # Injection spans were audited when the episode was stored; only re-sanitize here.
        sanitized = scan_for_injection(req.raw_content, row.trust_tier).sanitized_text
        query_vec = None
        try:
            query_vec = await llm.embed_query(sanitized)
        except Exception as exc:  # noqa: BLE001
            log.warning("query embedding failed: %s", exc)
        return await _extract_and_commit(session, req, result, sanitized, query_vec, None, llm,
                                         timings)

    return await _with_metrics(run, session, req, llm)


async def _with_metrics(fn, session, req, llm) -> IngestResult:
    start = time.perf_counter()
    timings: dict = {}
    with metered() as meter:
        result = await fn(session, req, llm, timings)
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
    context = scan_for_injection(req.context, tier).sanitized_text if req.context else None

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
    degraded = [] if llm is None or episode_vec is not None else ["episode_embedding"]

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

    result = IngestResult(episode_id, tier, injection_flags=len(scan.flagged), degraded=degraded)
    if llm is None:
        result.extraction = "skipped_no_llm"
        return result
    return await _extract_and_commit(session, req, result, scan.sanitized_text, query_vec,
                                     context, llm, timings)


async def _extract_and_commit(
    session: AsyncSession, req: IngestRequest, result: IngestResult, sanitized: str,
    query_vec: list[float] | None, context: str | None, llm: LLMClient, timings: dict,
) -> IngestResult:
    """Steps 2-4 for an episode that is already persisted (result.episode_id)."""
    episode_id, tier = result.episode_id, result.trust_tier

    # ---- Step 2: candidate conflicts (zero LLM calls) ---- #
    with _timed(timings, "candidates"):
        candidates = await _candidates(session, req, sanitized, query_vec)
        user_preds = await _user_predicates(session, req)
        await session.rollback()  # close the read-only autobegun txn before step 4

    # ---- Step 3: single structured LLM call ---- #
    try:
        with _timed(timings, "extract"):
            out = await llm.generate_structured(
                build_user_prompt(sanitized, req.occurred_at, req.user_id, candidates,
                                  user_preds, context),
                ExtractionOutput,
                system_instruction=system_prompt(),
            )
        ops = _clean_ops(out.operations, sanitized)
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
        result.degraded.append("fact_embeddings")

    # ---- Step 4: gate + atomic commit ---- #
    with _timed(timings, "commit"):
        async with session.begin():
            # Serialize write decisions per user (db/locks.py); all reads below see the
            # state committed by any concurrent ingest/unlearn for this user.
            await lock_user(session, req.tenant_id, req.user_id)
            for op, vec in zip(ops, fact_vecs):
                result.outcomes.append(await _apply(session, req, episode_id, tier, op, vec))
    return result


def _clean_ops(operations: list[Operation], episode_text: str) -> list[Operation]:
    ops: list[Operation] = []
    for op in operations:
        if op.op == "NOOP":
            continue
        if not (op.subject and op.predicate) or (
            op.object_entity is None and not op.object_literal
        ):
            log.warning("dropping incomplete operation: %s", op.fact_text)
            continue
        if not (op.fact_text and op.fact_text.strip()):
            # Some models omit the sentence but give the full triple: render it
            # deterministically rather than lose the fact.
            obj = op.object_entity.name if op.object_entity else op.object_literal
            verb = op.predicate.replace("_", " ").lower()
            op = op.model_copy(update={"fact_text": f"{op.subject.name} {verb} {obj}."})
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
    """Validate and commit one proposed operation (caller holds the per-user lock).
    Decision order:

    1. canonical predicate name; cardinality = first stored label (core/predicates.py)
    2. deterministic validity interval                       (core/temporal.py)
    3. same value already active -> CORROBORATE, or close it when an end date is reported
       (closing changes a fact, so it needs tier >= the fact's tier)
    4. trust gate                                            (core/trust.py)
    5. a value that ended before it was reported, or that starts before the current one,
       is history: stored closed, never supersedes the current fact
    6. insert (+ supersede the current fact when still justified)
    """
    assert op.subject and op.predicate and op.fact_text

    # 1. predicate: canonical name in code; cardinality = first label stored for this user
    name, _ = predicates.canonical_name(op.predicate)
    registered = await _registered_cardinality(session, req, name)
    resolved = predicates.resolve(op.predicate, op.cardinality, registered)
    if (resolved.name, resolved.cardinality) != (op.predicate, op.cardinality):
        log.info("predicate %s/%s -> %s/%s (%s)", op.predicate, op.cardinality,
                 resolved.name, resolved.cardinality, resolved.source)
        op = op.model_copy(update={"predicate": resolved.name,
                                   "cardinality": resolved.cardinality})

    # 2. interval (anchored on occurred_at, never NOW())
    iv = temporal.fact_interval(
        occurred_at=req.occurred_at, llm_valid_from=op.valid_from, llm_valid_to=op.valid_to,
        from_text=op.valid_from_text, to_text=op.valid_to_text, category=op.fact_category,
    )
    if iv.note:
        log.warning("%s: %s", op.fact_text, iv.note)
    valid_from, valid_to = iv.valid_from, iv.valid_to
    ended_before_report = valid_to is not None and valid_to <= req.occurred_at

    # Audit rows for committed writes carry ids only (join via fact_id): copying fact text
    # into the append-only log would resurrect forgotten content after unlearning.
    meta: dict = {"predicate": op.predicate, "cardinality": op.cardinality,
                  "cardinality_source": resolved.source, "valid_from_source": iv.source}
    if resolved.raw != op.predicate:
        meta["predicate_raw"] = resolved.raw

    # Look entities up WITHOUT creating them: a write the gate rejects must leave no trace
    # (not even an entity row). They are created only at commit (step 6).
    subject_id = await _find_entity(session, req, op.subject)
    object_id = await _find_entity(session, req, op.object_entity) if op.object_entity else None
    literal = None if op.object_entity else op.object_literal

    # 3. same value already active (impossible if subject/object entities don't exist yet)
    same = None
    if subject_id and (object_id or literal):
        same = await _active_same_value(session, req, subject_id, op.predicate, object_id,
                                        literal)
    if same is not None and not (valid_to is not None and valid_to <= same["valid_from"]):
        reason = "same value already active"
        if valid_to is not None and op.fact_category != "event":
            if tier >= same["trust_tier"]:
                await session.execute(
                    text("UPDATE facts SET valid_to = :vt WHERE id = CAST(:id AS uuid)"),
                    {"vt": valid_to, "id": same["id"]},
                )
                reason = f"state ended: valid_to set to {valid_to.date().isoformat()}"
                meta["closed"] = True
            else:
                reason = (f"same value restated; end date ignored (tier {tier} < "
                          f"{same['trust_tier']})")
        await _provenance(session, same["id"], episode_id, op, req.raw_content)
        await _audit(session, req, "CORROBORATE", episode_id=episode_id, fact_id=same["id"],
                     reason=reason, meta=meta)
        return OpOutcome("CORROBORATE", op.fact_text, same["id"], reason)

    # 4. trust gate. A CORROBORATE whose target holds a DIFFERENT value is not a restatement
    #    (step 3 found none), so it is evaluated as an ADD.
    proposed = "ADD" if op.op == "CORROBORATE" else op.op
    target = await _get_fact(session, req, op.target_fact_id) if op.target_fact_id else None
    if op.target_fact_id and target is None:
        # Hallucinated, or no longer current (a concurrent write superseded it after the
        # candidates were read): never act on a stale target. Single slots fall back to the
        # fact that is current now (gate safety net).
        log.info("target %s is not a current fact; ignored", op.target_fact_id)
    slot = await _active_slot(session, req, subject_id, op.predicate) if subject_id else None
    decision = evaluate_op(
        ProposedOp(proposed, tier, op.fact_category, op.cardinality,
                   target.id if target else None),
        target=target,
        active_same_slot=slot if op.cardinality == "single" else None,
    )
    if not decision.allowed:
        action = decision.audit_action or "BLOCKED_TRUST"
        # Rejected content never entered memory; keeping it is the forensic record.
        await _audit(session, req, action, episode_id=episode_id,
                     fact_id=decision.target_fact_id, reason=decision.reason,
                     meta={**meta, "rejected_fact_text": op.fact_text})
        return OpOutcome(action, op.fact_text, decision.target_fact_id, decision.reason)
    if decision.op == "NOOP":
        return OpOutcome("NOOP", op.fact_text, reason=decision.reason)

    # 5. history never replaces the present
    effective, reason = decision.op, decision.reason
    if effective in ("SUPERSEDE", "CORROBORATE"):
        current = await _fact_row(session, decision.target_fact_id)
        if current is None:
            effective, reason = "ADD", "target vanished; treated as add"
        elif ended_before_report:
            effective = "ADD"
            reason = "historical: ended before it was reported; current fact untouched"
        elif valid_from < current["valid_from"]:
            effective = "ADD"
            valid_to = min(valid_to, current["valid_from"]) if valid_to else current["valid_from"]
            reason = (f"backdated: starts before current fact; stored as historical, ending "
                      f"{current['valid_from'].date().isoformat()}")
        elif effective == "CORROBORATE":
            effective = "ADD"  # unreachable in practice (gate only returns it for targets)

    # 6. insert (+ supersede). Entities are created only now that the write is accepted.
    subject_id = subject_id or await _upsert_entity(session, req, op.subject)
    if op.object_entity is not None and object_id is None:
        object_id = await _upsert_entity(session, req, op.object_entity)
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
                "predicate": op.predicate, "object": object_id, "literal": literal,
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


async def _active_same_value(
    session: AsyncSession, req: IngestRequest, subject_id: str, predicate: str,
    object_id: str | None, literal: str | None,
) -> dict | None:
    """The active fact with exactly this (subject, predicate, value), if any."""
    if object_id is None and not literal:
        return None
    row = (
        await session.execute(
            text(
                f"""SELECT id::text AS id, trust_tier, valid_from FROM facts
                    WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                      AND subject_entity_id = CAST(:subject AS uuid) AND predicate = :predicate
                      AND superseded_at IS NULL AND valid_to IS NULL
                      AND (object_entity_id = CAST(:object AS uuid)
                           OR (CAST(:object AS uuid) IS NULL
                               AND lower(object_literal) = lower(:literal)))
                    ORDER BY valid_from DESC LIMIT 1"""
            ),
            {"tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id,
             "subject": subject_id, "predicate": predicate, "object": object_id,
             "literal": literal},
        )
    ).first()
    return dict(row._mapping) if row else None


async def _user_predicates(session: AsyncSession, req: IngestRequest) -> list[tuple[str, str]]:
    """Predicates already used for this user (most used first) with registered cardinality."""
    rows = await session.execute(
        text(
            f"""SELECT predicate, (array_agg(cardinality ORDER BY ingested_at, id))[1]
                FROM facts
                WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                GROUP BY predicate ORDER BY count(*) DESC, predicate LIMIT 60"""
        ),
        {"tenant_id": req.tenant_id, "user_id": req.user_id, "agent_id": req.agent_id},
    )
    return [(r[0], r[1]) for r in rows]


async def _registered_cardinality(
    session: AsyncSession, req: IngestRequest, predicate: str
) -> str | None:
    row = (
        await session.execute(
            text(
                """SELECT cardinality FROM facts
                   WHERE tenant_id = :tenant_id AND user_id = :user_id AND predicate = :p
                   ORDER BY ingested_at, id LIMIT 1"""
            ),
            {"tenant_id": req.tenant_id, "user_id": req.user_id, "p": predicate},
        )
    ).first()
    return row[0] if row else None


async def _fact_row(session: AsyncSession, fact_id: str | None) -> dict | None:
    if not fact_id:
        return None
    row = (
        await session.execute(
            text("SELECT id::text AS id, trust_tier, valid_from, valid_to FROM facts "
                 "WHERE id = CAST(:id AS uuid)"),
            {"id": fact_id},
        )
    ).first()
    return dict(row._mapping) if row else None


def _entity_key(req: IngestRequest, ref: EntityOut) -> tuple[str, str]:
    """(canonical name, normalized type); the speaker is pinned to user_id / person."""
    if entities.is_speaker(ref.name, req.user_id):
        return req.user_id, "person"
    return ref.name.strip(), entities.normalize_type(ref.type)


async def _find_entity(session: AsyncSession, req: IngestRequest, ref: EntityOut) -> str | None:
    """Existing entity with this name (case-insensitive), any type; prefer the same type."""
    name, etype = _entity_key(req, ref)
    row = (
        await session.execute(
            text(
                """SELECT id::text FROM entities
                   WHERE tenant_id = :tenant_id AND user_id = :user_id
                     AND lower(canonical_name) = lower(:name)
                   ORDER BY (entity_type = :type) DESC, created_at, id LIMIT 1"""
            ),
            {"tenant_id": req.tenant_id, "user_id": req.user_id, "name": name, "type": etype},
        )
    ).first()
    return row[0] if row else None


async def _upsert_entity(session: AsyncSession, req: IngestRequest, ref: EntityOut) -> str:
    found = await _find_entity(session, req, ref)
    if found:
        return found
    name, etype = _entity_key(req, ref)
    row = await session.execute(
        text(
            """INSERT INTO entities (tenant_id, user_id, canonical_name, entity_type)
               VALUES (:tenant_id, :user_id, :name, :type)
               ON CONFLICT (tenant_id, user_id, canonical_name, entity_type)
               DO UPDATE SET canonical_name = EXCLUDED.canonical_name
               RETURNING id::text"""
        ),
        {"tenant_id": req.tenant_id, "user_id": req.user_id, "name": name, "type": etype},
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
                      AND user_id = :user_id AND {VISIBLE}
                      AND superseded_at IS NULL AND valid_to IS NULL"""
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


async def repair_embeddings(
    session: AsyncSession, llm: LLMClient, tenant_id: str, batch: int = 100,
) -> dict:
    """Fill NULL embeddings left by best-effort failures (episodes and live facts).
    Idempotent; safe to run while ingest is running."""
    done = {"episodes": 0, "facts": 0}
    for table, col, kind, cond in (
        ("episodes", "raw_content", "episodes", "deleted_at IS NULL"),
        ("facts", "fact_text", "facts", "TRUE"),
    ):
        while True:
            rows = (await session.execute(text(
                f"""SELECT id::text, {col} FROM {table}
                    WHERE tenant_id = :t AND embedding IS NULL AND {cond}
                    ORDER BY id LIMIT :n"""), {"t": tenant_id, "n": batch})).all()
            await session.rollback()
            if not rows:
                break
            vecs = await llm.embed_documents([r[1] for r in rows])
            async with session.begin():
                for (rid, _), v in zip(rows, vecs):
                    await session.execute(text(
                        f"UPDATE {table} SET embedding = CAST(:e AS vector) "
                        f"WHERE id = CAST(:id AS uuid) AND embedding IS NULL"),
                        {"e": _vec(v), "id": rid})
            done[kind] += len(rows)
    return done
