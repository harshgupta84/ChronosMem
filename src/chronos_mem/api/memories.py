"""Memory endpoints (Plan.md section 7)."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem.core import retrieval
from chronos_mem.core.ingest import IngestRequest, ingest_episode
from chronos_mem.core.llm import LLMClient, get_llm
from chronos_mem.core.session import MAX_EPISODE_TOKENS, Turn, est_tokens, ingest_session
from chronos_mem.core.unlearn import UnlearnResult, unlearn_episodes, unlearn_source
from chronos_mem.db import queries as q
from chronos_mem.db.session import get_session

router = APIRouter(prefix="/v1")


@lru_cache(maxsize=1)
def _llm() -> LLMClient | None:
    return get_llm()


def get_llm_dep() -> LLMClient | None:
    return _llm()


# TODO(auth): tenant_id / user_id / agent_id and the caller's tier ceiling must come from
# the authenticated API key, not the request body.


class IngestIn(BaseModel):
    tenant_id: str
    user_id: str
    agent_id: str
    content: str = Field(min_length=1)
    source_type: str
    occurred_at: datetime  # must be tz-aware
    trust_tier: int | None = None  # can only LOWER the tier derived from source_type
    visibility: Literal["private_agent", "shared_user", "shared_org"] = "shared_user"
    source_uri: str | None = None


def _ingest_json(res) -> dict:
    return {
        "episode_id": res.episode_id,
        "trust_tier": res.trust_tier,
        "injection_flags": res.injection_flags,
        "extraction": res.extraction,
        "error": res.error,
        "outcomes": [o.__dict__ for o in res.outcomes],
        "metrics": res.metrics,
    }


@router.post("/memories/ingest")
async def ingest(
    body: IngestIn,
    session: AsyncSession = Depends(get_session),
    llm: LLMClient | None = Depends(get_llm_dep),
) -> dict:
    if body.occurred_at.tzinfo is None:
        raise HTTPException(422, "occurred_at must include a timezone")
    if est_tokens(body.content) > MAX_EPISODE_TOKENS:
        # Would overflow the embedding window and degrade extraction; split it instead.
        raise HTTPException(
            413,
            f"content is ~{est_tokens(body.content)} tokens (max {MAX_EPISODE_TOKENS} per "
            "episode); send long conversations to /v1/memories/ingest_session",
        )
    res = await ingest_episode(
        session,
        IngestRequest(
            tenant_id=body.tenant_id, user_id=body.user_id, agent_id=body.agent_id,
            source_type=body.source_type, raw_content=body.content,
            occurred_at=body.occurred_at, visibility=body.visibility,
            source_uri=body.source_uri, requested_tier=body.trust_tier,
        ),
        llm,
    )
    return _ingest_json(res)


class TurnIn(BaseModel):
    role: str = Field(min_length=1, max_length=40)
    content: str
    at: datetime | None = None


class SessionIn(BaseModel):
    tenant_id: str
    user_id: str
    agent_id: str
    source_type: str
    session_date: datetime  # anchor for turns without their own timestamp; tz-aware
    turns: list[TurnIn] = Field(min_length=1, max_length=2000)
    session_uri: str | None = None  # shared source_uri of all chunks (default: generated)
    trust_tier: int | None = None
    visibility: Literal["private_agent", "shared_user", "shared_org"] = "shared_user"


@router.post("/memories/ingest_session")
async def ingest_session_endpoint(
    body: SessionIn,
    session: AsyncSession = Depends(get_session),
    llm: LLMClient | None = Depends(get_llm_dep),
) -> dict:
    """Long multi-turn conversation -> ordered episodes, one LLM call each."""
    if body.session_date.tzinfo is None or any(t.at and t.at.tzinfo is None for t in body.turns):
        raise HTTPException(422, "session_date and turn timestamps must include a timezone")
    uri = body.session_uri or f"session:{uuid4()}"
    base = IngestRequest(
        tenant_id=body.tenant_id, user_id=body.user_id, agent_id=body.agent_id,
        source_type=body.source_type, raw_content="", occurred_at=body.session_date,
        visibility=body.visibility, source_uri=uri, requested_tier=body.trust_tier,
    )
    res = await ingest_session(
        session, base, [Turn(t.role, t.content, t.at) for t in body.turns],
        body.session_date, llm,
    )
    episodes = [_ingest_json(r) for r in res.episodes]
    totals = {k: sum(e["metrics"].get(k) or 0 for e in episodes)
              for k in ("total_ms", "llm_calls", "embedding_calls", "total_tokens")}
    return {"session_uri": uri, "episodes": episodes, "totals": totals}


class SearchIn(BaseModel):
    tenant_id: str
    user_id: str
    agent_id: str
    query: str = Field(min_length=1)
    as_of_valid: datetime | None = None
    as_of_belief: datetime | None = None
    min_trust_tier: int = Field(default=0, ge=0, le=50)
    token_budget: int = Field(default=1000, ge=50, le=20000)
    include_raw_fallback: bool = True
    limit: int = Field(default=10, ge=1, le=50)


def _jsonable(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}


@router.post("/memories/search")
async def search(
    body: SearchIn,
    session: AsyncSession = Depends(get_session),
    llm: LLMClient | None = Depends(get_llm_dep),
) -> dict:
    res = await retrieval.search(session, retrieval.SearchRequest(**body.model_dump()), llm)
    return {
        "context_block": res.context_block,
        "facts": [_jsonable(f) | {"provenance": f["provenance"]} for f in res.facts],
        "episodes": [_jsonable(e) for e in res.episodes],
        "diagnostics": res.diagnostics,
    }


@router.get("/entities/{entity_id}/timeline")
async def entity_timeline(
    entity_id: str,
    tenant_id: str,
    user_id: str,
    agent_id: str,
    min_trust_tier: int = Query(0, ge=0, le=50),
    session: AsyncSession = Depends(get_session),
) -> dict:
    try:
        UUID(entity_id)
    except ValueError:
        raise HTTPException(422, "entity_id must be a UUID") from None
    scope = q.Scope(tenant_id, user_id, agent_id, min_trust_tier)
    entity, facts = await q.entity_timeline(session, scope, entity_id)
    if entity is None:
        raise HTTPException(404, "entity not found")
    prov = await q.provenance_for(session, [f["id"] for f in facts])
    return {
        "entity": entity,
        "timeline": [
            _jsonable(f) | {"provenance": prov.get(f["id"], []),
                            "state": "active" if f["superseded_at"] is None else "superseded"}
            for f in facts
        ],
        "as_of": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------- #
# Unlearning (Plan.md 6.4)
# --------------------------------------------------------------------------- #


def _unlearn_json(r: UnlearnResult) -> dict:
    return {
        "episodes_deleted": r.episodes_deleted,
        "facts_unlearned": r.facts_unlearned,
        "facts_kept_corroborated": r.facts_kept,
        "facts_reactivated": r.facts_reactivated,
        "facts_relinked": r.facts_relinked,
        "facts_downgraded": r.facts_downgraded,
    }


@router.delete("/episodes/{episode_id}")
async def delete_episode(
    episode_id: str,
    tenant_id: str,
    user_id: str,
    agent_id: str,
    purge: bool = Query(False, description="also wipe raw_content and embedding (GDPR purge)"),
    session: AsyncSession = Depends(get_session),
) -> dict:
    try:
        UUID(episode_id)
    except ValueError:
        raise HTTPException(422, "episode_id must be a UUID") from None
    # TODO(auth): require a credential allowed to delete this episode's tier/owner.
    res = await unlearn_episodes(session, q.Scope(tenant_id, user_id, agent_id), [episode_id], purge)
    if not res.episodes_deleted:
        raise HTTPException(404, "episode not found (or already deleted)")
    return _unlearn_json(res)


@router.delete("/sources")
async def delete_source(
    source_uri: str,
    tenant_id: str,
    user_id: str,
    agent_id: str,
    purge: bool = Query(False),
    session: AsyncSession = Depends(get_session),
) -> dict:
    res = await unlearn_source(session, q.Scope(tenant_id, user_id, agent_id), source_uri, purge)
    if not res.episodes_deleted:
        raise HTTPException(404, "no live episodes for that source_uri")
    return _unlearn_json(res)
