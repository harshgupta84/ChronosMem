"""Provenance-tracked cascading unlearning & supersession rollback (Plan.md 6.4).

Everything below runs in ONE transaction (invariant 8/11):
 1. tombstone the episodes (deleted_at = NOW(); optional hard purge of content + embedding)
 2. drop their fact_provenance links
 3. facts with no remaining live provenance are orphans:
      - facts they superseded are re-activated (ROLLBACK_REACTIVATE)
      - the orphans are deleted (UNLEARN)
    facts still backed by another live episode are kept
Audit rows never carry the forgotten content (no fact_text / quotes) so unlearning does not
create ghost copies in the log.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem.db.locks import lock_user
from chronos_mem.db.queries import Scope

VISIBLE = "(visibility IN ('shared_user', 'shared_org') OR agent_id = :agent_id)"
PURGED = "[purged]"


@dataclass
class UnlearnResult:
    episodes_deleted: list[str] = field(default_factory=list)
    facts_unlearned: list[str] = field(default_factory=list)
    facts_kept: list[str] = field(default_factory=list)  # still corroborated elsewhere
    facts_reactivated: list[str] = field(default_factory=list)
    facts_relinked: list[str] = field(default_factory=list)  # re-pointed to a later live fact
    facts_downgraded: list[str] = field(default_factory=list)  # tier lowered to remaining sources


async def unlearn_episodes(
    session: AsyncSession, scope: Scope, episode_ids: list[str], purge: bool = False
) -> UnlearnResult:
    async with session.begin():
        return await _unlearn(
            session, scope, purge,
            where="id = ANY(CAST(:ids AS uuid[]))", params={"ids": episode_ids},
        )


async def unlearn_source(
    session: AsyncSession, scope: Scope, source_uri: str, purge: bool = False
) -> UnlearnResult:
    """Bulk cascading delete by source_uri (e.g. a revoked document or email thread)."""
    async with session.begin():
        return await _unlearn(
            session, scope, purge, where="source_uri = :uri", params={"uri": source_uri}
        )


async def _unlearn(
    session: AsyncSession, scope: Scope, purge: bool, where: str, params: dict
) -> UnlearnResult:
    base = {"tenant_id": scope.tenant_id, "user_id": scope.user_id, "agent_id": scope.agent_id}
    res = UnlearnResult()
    # Same per-user lock as ingest: a rollback must not interleave with a concurrent
    # supersession (it could reactivate a fact while a new one replaces it).
    await lock_user(session, scope.tenant_id, scope.user_id)

    # 1. Lock + tombstone the target episodes (scoped by tenant/user/visibility).
    rows = await session.execute(
        text(
            f"""SELECT id::text FROM episodes
                WHERE tenant_id = :tenant_id AND user_id = :user_id AND {VISIBLE}
                  AND {where} AND (deleted_at IS NULL OR :purge)
                ORDER BY id FOR UPDATE"""
        ),
        {**base, **params, "purge": purge},
    )
    ep_ids = [r[0] for r in rows]
    if not ep_ids:
        return res
    res.episodes_deleted = ep_ids

    await session.execute(
        text(
            """UPDATE episodes SET deleted_at = COALESCE(deleted_at, NOW()),
                      raw_content = CASE WHEN :purge THEN :purged ELSE raw_content END,
                      embedding   = CASE WHEN :purge THEN NULL ELSE embedding END
               WHERE id = ANY(CAST(:eps AS uuid[]))"""
        ),
        {"purge": purge, "purged": PURGED, "eps": ep_ids},
    )

    # 2. Drop provenance links; remember which facts were touched.
    affected = [
        r[0]
        for r in await session.execute(
            text(
                """DELETE FROM fact_provenance WHERE episode_id = ANY(CAST(:eps AS uuid[]))
                   RETURNING fact_id::text"""
            ),
            {"eps": ep_ids},
        )
    ]
    affected = list(dict.fromkeys(affected))

    # 3. Orphans = affected facts with no remaining LIVE provenance. Lock them.
    orphans: dict[str, str | None] = {}  # fact_id -> superseded_by_id
    if affected:
        for r in await session.execute(
            text(
                """SELECT f.id::text, f.superseded_by_id::text FROM facts f
                   WHERE f.id = ANY(CAST(:ids AS uuid[]))
                     AND NOT EXISTS (
                        SELECT 1 FROM fact_provenance p
                        JOIN episodes e ON e.id = p.episode_id
                        WHERE p.fact_id = f.id AND e.deleted_at IS NULL)
                   ORDER BY f.id FOR UPDATE"""
            ),
            {"ids": affected},
        ):
            orphans[r[0]] = r[1]
    kept = [f for f in affected if f not in orphans]
    unlearn_reason = {fid: "no remaining live provenance" for fid in orphans}

    # 3b. No trust laundering: a surviving fact cannot keep a tier higher than its remaining
    #     live sources. If the lowered fact had superseded a higher-tier fact, that supersession
    #     would have been blocked by the gate, so it is unwound (fact unlearned, older restored).
    if kept:
        await session.execute(
            text("SELECT id FROM facts WHERE id = ANY(CAST(:ids AS uuid[])) ORDER BY id FOR UPDATE"),
            {"ids": kept},
        )
        lowered = (
            await session.execute(
                text(
                    """SELECT f.id::text, f.trust_tier, MAX(e.trust_tier) AS supported,
                              f.superseded_by_id::text
                       FROM facts f
                       JOIN fact_provenance p ON p.fact_id = f.id
                       JOIN episodes e ON e.id = p.episode_id AND e.deleted_at IS NULL
                       WHERE f.id = ANY(CAST(:ids AS uuid[]))
                       GROUP BY f.id
                       HAVING MAX(e.trust_tier) < f.trust_tier"""
                ),
                {"ids": kept},
            )
        ).all()
        for fid, old_tier, new_tier, succ in lowered:
            await session.execute(
                text("UPDATE facts SET trust_tier = :t WHERE id = CAST(:id AS uuid)"),
                {"t": new_tier, "id": fid},
            )
            res.facts_downgraded.append(fid)
            await _audit(session, scope, "TRUST_DOWNGRADE", fact_id=fid,
                         reason=f"tier {old_tier} -> {new_tier}: higher-tier source unlearned",
                         meta={"episodes": ep_ids, "from": old_tier, "to": new_tier})
            outranked = (
                await session.execute(
                    text(
                        """SELECT 1 FROM facts WHERE superseded_by_id = CAST(:id AS uuid)
                             AND trust_tier > :t LIMIT 1"""
                    ),
                    {"id": fid, "t": new_tier},
                )
            ).first()
            if outranked:
                orphans[fid] = succ
                unlearn_reason[fid] = (
                    f"supersession no longer justified: tier {new_tier} cannot replace a "
                    "higher-tier fact"
                )
    res.facts_kept = [f for f in kept if f not in orphans]

    if orphans:
        await _rollback_supersessions(session, scope, base, orphans, ep_ids, res)
        for fid in orphans:
            await _audit(session, scope, "UNLEARN", fact_id=fid,
                         reason=unlearn_reason[fid], meta={"episodes": ep_ids})
        await session.execute(
            text("DELETE FROM facts WHERE id = ANY(CAST(:ids AS uuid[]))"),
            {"ids": list(orphans)},
        )
        res.facts_unlearned = list(orphans)

    for ep in ep_ids:
        await _audit(session, scope, "UNLEARN", episode_id=ep,
                     reason="episode purged" if purge else "episode deleted", meta={})
    return res


async def _rollback_supersessions(
    session: AsyncSession, scope: Scope, base: dict, orphans: dict[str, str | None],
    ep_ids: list[str], res: UnlearnResult,
) -> None:
    """Restore facts that orphaned facts had superseded.

    For a predecessor P (not itself an orphan) whose superseder chain ends:
      * at nothing  -> fully re-activate P (valid_to / superseded_* cleared)
      * at a live G -> P stays closed but is re-pointed to G (valid_to = G.valid_from), because
        P -> (orphan) -> G collapses to P -> G once the middle fact is forgotten.
    """
    preds = (
        await session.execute(
            text(
                """SELECT id::text, superseded_by_id::text FROM facts
                   WHERE superseded_by_id = ANY(CAST(:ids AS uuid[]))
                     AND id <> ALL(CAST(:ids AS uuid[]))
                     AND tenant_id = :tenant_id AND user_id = :user_id
                   ORDER BY id FOR UPDATE"""
            ),
            {"ids": list(orphans), "tenant_id": base["tenant_id"], "user_id": base["user_id"]},
        )
    ).all()

    resolved: dict[str, str | None] = {}
    for pid, succ in preds:
        s = succ
        seen: set[str] = set()
        while s in orphans and s not in seen:  # follow the chain through forgotten facts
            seen.add(s)
            s = orphans[s]
        resolved[pid] = s

    live_succ = {s for s in resolved.values() if s}
    valid_from: dict[str, object] = {}
    if live_succ:
        for r in await session.execute(
            text("SELECT id::text, valid_from FROM facts WHERE id = ANY(CAST(:ids AS uuid[]))"),
            {"ids": list(live_succ)},
        ):
            valid_from[r[0]] = r[1]

    for pid, s in resolved.items():
        if s is None or s not in valid_from:
            await session.execute(
                text(
                    """UPDATE facts SET valid_to = NULL, superseded_at = NULL,
                              superseded_by_id = NULL WHERE id = CAST(:id AS uuid)"""
                ),
                {"id": pid},
            )
            res.facts_reactivated.append(pid)
            await _audit(session, scope, "ROLLBACK_REACTIVATE", fact_id=pid,
                         reason="superseding fact unlearned", meta={"episodes": ep_ids})
        else:
            await session.execute(
                text(
                    """UPDATE facts SET valid_to = :vf, superseded_by_id = CAST(:g AS uuid)
                       WHERE id = CAST(:id AS uuid)"""
                ),
                {"vf": valid_from[s], "g": s, "id": pid},
            )
            res.facts_relinked.append(pid)
            await _audit(session, scope, "ROLLBACK_REACTIVATE", fact_id=pid,
                         reason="superseding fact unlearned; re-linked to later fact",
                         meta={"episodes": ep_ids, "relinked_to": s})


async def _audit(
    session: AsyncSession, scope: Scope, action: str, *, fact_id: str | None = None,
    episode_id: str | None = None, reason: str, meta: dict,
) -> None:
    await session.execute(
        text(
            """INSERT INTO memory_audit_log (tenant_id, user_id, agent_id, action, fact_id,
                   episode_id, reason, metadata)
               VALUES (:tenant_id, :user_id, :agent_id, :action, CAST(:fact_id AS uuid),
                   CAST(:episode_id AS uuid), :reason, CAST(:meta AS jsonb))"""
        ),
        {"tenant_id": scope.tenant_id, "user_id": scope.user_id, "agent_id": scope.agent_id,
         "action": action, "fact_id": fact_id, "episode_id": episode_id, "reason": reason,
         "meta": json.dumps(meta)},
    )
