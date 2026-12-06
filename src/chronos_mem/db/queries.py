"""Parameterized read SQL for retrieval (Plan.md 6.3, section 9).

Every query is built from `Scope` (mandatory ACL, invariant 12) and `Temporal`
(bi-temporal window, section 5 examples). Nothing here is reachable without both.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Scope:
    tenant_id: str
    user_id: str
    agent_id: str
    min_trust_tier: int = 0


@dataclass(frozen=True)
class Temporal:
    """now: wall-clock of the query (retrieval time, not an anchor for stored dates).
    valid: (start, end) window in world time, or None.
    belief: transaction-time instant ("what did the system believe then"), or None.
    Neither set -> current truth."""

    now: datetime
    valid: tuple[datetime, datetime] | None = None
    belief: datetime | None = None


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def ts_or_query(query: str, max_terms: int = 20, exclude: frozenset[str] = frozenset()) -> str:
    """Natural-language question -> OR-joined tsquery string (empty if no usable terms).
    `exclude` drops terms that match nearly every row (e.g. the speaker's own name)."""
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query)
             if len(t) > 1 and t.lower() not in exclude]
    return " | ".join(dict.fromkeys(terms[:max_terms]))


def _acl(alias: str) -> str:
    return (
        f"{alias}.tenant_id = :tenant_id AND {alias}.user_id = :user_id "
        f"AND ({alias}.visibility IN ('shared_user', 'shared_org') "
        f"OR {alias}.agent_id = :agent_id) AND {alias}.trust_tier >= :min_tier"
    )


def _params(scope: Scope, t: Temporal) -> dict:
    p: dict = {
        "tenant_id": scope.tenant_id, "user_id": scope.user_id, "agent_id": scope.agent_id,
        "min_tier": scope.min_trust_tier, "now": t.now,
    }
    if t.valid:
        p["valid_start"], p["valid_end"] = t.valid
    if t.belief:
        p["belief"] = t.belief
    return p


def fact_filter(alias: str, t: Temporal) -> str:
    """ACL + bi-temporal predicate for facts.

    current:     superseded_at IS NULL AND valid now
    valid-time:  valid interval overlaps the window (superseded facts stay visible: their
                 valid_to already closes them)
    belief-time: what was recorded and not yet superseded at that instant
    """
    parts = [_acl(alias)]
    if t.valid is None and t.belief is None:
        # Current truth. Past EVENTS stay true ("attended a concert") even though their
        # interval has closed, so they are included; ended states are not.
        parts.append(
            f"{alias}.superseded_at IS NULL AND {alias}.valid_from <= :now "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to > :now "
            f"OR {alias}.fact_category = 'event')"
        )
    if t.valid is not None:
        parts.append(
            f"{alias}.valid_from <= :valid_end "
            f"AND ({alias}.valid_to IS NULL OR {alias}.valid_to > :valid_start)"
        )
    if t.belief is not None:
        parts.append(
            f"{alias}.ingested_at <= :belief "
            f"AND ({alias}.superseded_at IS NULL OR {alias}.superseded_at > :belief)"
        )
    return " AND ".join(parts)


def episode_filter(alias: str, t: Temporal) -> str:
    parts = [_acl(alias), f"{alias}.deleted_at IS NULL"]
    if t.valid is not None:
        parts.append(f"{alias}.occurred_at <= :valid_end")
    if t.belief is not None:
        parts.append(f"{alias}.ingested_at <= :belief")
    return " AND ".join(parts)


_FACT_COLS = """f.id::text AS id, f.fact_text, f.predicate, f.fact_category, f.trust_tier,
    f.confidence, f.valid_from, f.valid_to, f.ingested_at, f.superseded_at,
    f.subject_entity_id::text AS subject_entity_id, f.object_entity_id::text AS object_entity_id,
    s.canonical_name AS subject_name, o.canonical_name AS object_name"""
_FACT_JOIN = """FROM facts f JOIN entities s ON s.id = f.subject_entity_id
    LEFT JOIN entities o ON o.id = f.object_entity_id"""
_EP_COLS = """e.id::text AS id, e.raw_content, e.trust_tier, e.source_type, e.source_uri,
    e.occurred_at, e.ingested_at"""


async def _rows(session: AsyncSession, sql: str, params: dict) -> list[dict]:
    return [dict(r._mapping) for r in await session.execute(text(sql), params)]


# ------------------------------ Retriever A: facts ------------------------------ #


async def facts_by_vector(
    session: AsyncSession, scope: Scope, t: Temporal, emb: list[float], limit: int
) -> list[dict]:
    return await _rows(
        session,
        f"""SELECT {_FACT_COLS}, 1 - (f.embedding <=> CAST(:emb AS vector)) AS sim
            {_FACT_JOIN} WHERE {fact_filter('f', t)} AND f.embedding IS NOT NULL
            ORDER BY f.embedding <=> CAST(:emb AS vector) LIMIT :n""",
        {**_params(scope, t), "emb": vec_literal(emb), "n": limit},
    )


async def facts_by_fts(
    session: AsyncSession, scope: Scope, t: Temporal, tsq: str, limit: int
) -> list[dict]:
    if not tsq:
        return []
    return await _rows(
        session,
        f"""SELECT {_FACT_COLS}, ts_rank_cd(f.fact_tsv, q) AS rank
            {_FACT_JOIN}, to_tsquery('english', :tsq) q
            WHERE {fact_filter('f', t)} AND f.fact_tsv @@ q
            ORDER BY rank DESC LIMIT :n""",
        {**_params(scope, t), "tsq": tsq, "n": limit},
    )


# --------------------------- Retriever B: graph expansion --------------------------- #


async def match_entities(
    session: AsyncSession, scope: Scope, mentions: list[str], per_mention: int = 3
) -> list[str]:
    ids: dict[str, None] = {}
    for m in mentions:
        rows = await session.execute(
            text(
                """SELECT id::text FROM entities
                   WHERE tenant_id = :tenant_id AND user_id = :user_id
                     AND canonical_name % :m ORDER BY similarity(canonical_name, :m) DESC
                   LIMIT :k"""
            ),
            {"tenant_id": scope.tenant_id, "user_id": scope.user_id, "m": m, "k": per_mention},
        )
        ids.update({r[0]: None for r in rows})
    return list(ids)


async def hub_entity_ids(session: AsyncSession, scope: Scope) -> list[str]:
    """The user's own entity: it touches every fact, so graph walks must not pass through it."""
    rows = await session.execute(
        text(
            """SELECT id::text FROM entities WHERE tenant_id = :tenant_id
               AND user_id = :user_id AND lower(canonical_name) = lower(:user_id)"""
        ),
        {"tenant_id": scope.tenant_id, "user_id": scope.user_id},
    )
    return [r[0] for r in rows]


async def graph_expand(
    session: AsyncSession, scope: Scope, t: Temporal, anchors: list[str],
    max_depth: int, limit: int, blocked: list[str] | None = None,
) -> list[dict]:
    """WITH RECURSIVE walk over entity edges (subject <-> object), bounded depth.
    Returns facts touching any reached entity, nearest first. `blocked` entities are never
    traversed into (hub avoidance)."""
    if not anchors:
        return []
    return await _rows(
        session,
        f"""WITH RECURSIVE walk(entity_id, depth) AS (
                SELECT a, 0 FROM unnest(CAST(:anchors AS uuid[])) AS a
              UNION
                SELECT CASE WHEN f.subject_entity_id = w.entity_id
                            THEN f.object_entity_id ELSE f.subject_entity_id END, w.depth + 1
                FROM walk w
                JOIN facts f ON f.subject_entity_id = w.entity_id
                             OR f.object_entity_id = w.entity_id
                WHERE w.depth < :max_depth AND {fact_filter('f', t)}
                  AND f.object_entity_id IS NOT NULL
                  AND (CASE WHEN f.subject_entity_id = w.entity_id
                            THEN f.object_entity_id ELSE f.subject_entity_id END)
                      <> ALL(CAST(:blocked AS uuid[]))
            ),
            reached AS (SELECT entity_id, MIN(depth) AS depth FROM walk GROUP BY entity_id)
            SELECT * FROM (
              SELECT DISTINCT ON (f.id) {_FACT_COLS}, r.depth
              {_FACT_JOIN}
              JOIN reached r ON r.entity_id = f.subject_entity_id
                             OR r.entity_id = f.object_entity_id
              WHERE {fact_filter('f', t)}
              ORDER BY f.id, r.depth
            ) x ORDER BY depth, valid_from DESC LIMIT :n""",
        {**_params(scope, t), "anchors": anchors, "max_depth": max_depth, "n": limit,
         "blocked": blocked or []},
    )


# ------------------------------ Retriever C: episodes ------------------------------ #


async def episodes_by_vector(
    session: AsyncSession, scope: Scope, t: Temporal, emb: list[float], limit: int
) -> list[dict]:
    return await _rows(
        session,
        f"""SELECT {_EP_COLS}, 1 - (e.embedding <=> CAST(:emb AS vector)) AS sim
            FROM episodes e WHERE {episode_filter('e', t)} AND e.embedding IS NOT NULL
            ORDER BY e.embedding <=> CAST(:emb AS vector) LIMIT :n""",
        {**_params(scope, t), "emb": vec_literal(emb), "n": limit},
    )


async def episodes_by_fts(
    session: AsyncSession, scope: Scope, t: Temporal, tsq: str, limit: int
) -> list[dict]:
    if not tsq:
        return []
    return await _rows(
        session,
        f"""SELECT {_EP_COLS}, ts_rank_cd(e.content_tsv, q) AS rank
            FROM episodes e, to_tsquery('english', :tsq) q
            WHERE {episode_filter('e', t)} AND e.content_tsv @@ q
            ORDER BY rank DESC LIMIT :n""",
        {**_params(scope, t), "tsq": tsq, "n": limit},
    )


# ------------------------------ Provenance / timeline ------------------------------ #


async def provenance_for(session: AsyncSession, fact_ids: list[str]) -> dict[str, list[dict]]:
    if not fact_ids:
        return {}
    rows = await session.execute(
        text(
            """SELECT fact_id::text, episode_id::text, quote_snippet, char_start, char_end
               FROM fact_provenance WHERE fact_id = ANY(CAST(:ids AS uuid[]))
               ORDER BY created_at"""
        ),
        {"ids": fact_ids},
    )
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r[0], []).append(
            {"episode_id": r[1], "quote": r[2], "char_start": r[3], "char_end": r[4]}
        )
    return out


async def entity_timeline(
    session: AsyncSession, scope: Scope, entity_id: str
) -> tuple[dict | None, list[dict]]:
    ent = (
        await session.execute(
            text(
                """SELECT id::text, canonical_name, entity_type FROM entities
                   WHERE id = CAST(:id AS uuid) AND tenant_id = :tenant_id
                     AND user_id = :user_id"""
            ),
            {"id": entity_id, "tenant_id": scope.tenant_id, "user_id": scope.user_id},
        )
    ).first()
    if ent is None:
        return None, []
    facts = await _rows(
        session,
        f"""SELECT {_FACT_COLS}, f.superseded_by_id::text AS superseded_by_id
            {_FACT_JOIN}
            WHERE {_acl('f')}
              AND (f.subject_entity_id = CAST(:eid AS uuid)
                   OR f.object_entity_id = CAST(:eid AS uuid))
            ORDER BY f.valid_from, f.ingested_at""",
        {"tenant_id": scope.tenant_id, "user_id": scope.user_id, "agent_id": scope.agent_id,
         "min_tier": scope.min_trust_tier, "eid": entity_id},
    )
    return dict(ent._mapping), facts
