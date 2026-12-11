"""Hybrid fact + raw-evidence retrieval (Plan.md 6.3).

 1. Query analysis (deterministic): temporal intent + mandatory ACL scope
 2. Retrievers A (fact vector+FTS), B (graph expansion, depth <= 2), C (raw episodes)
 3. Trust-weighted Reciprocal Rank Fusion
 4. Low-confidence raw-evidence fallback
 5. Structured response + token-budgeted context block (trust-labelled)

Query-time embeddings are best-effort: with no LLM/embedder the engine degrades to
full-text + graph retrieval instead of failing.
"""

from __future__ import annotations

import calendar
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem.core.llm import LLMClient
from chronos_mem.core.temporal import UNKNOWN_START
from chronos_mem.core.trust import TrustTier, trust_weight
from chronos_mem.db import queries as q
from chronos_mem.db.queries import Scope, Temporal

log = logging.getLogger(__name__)

RRF_K = 60
# Weight per ranked list r in the fusion sum (Plan.md 6.3 step 3).
WEIGHTS = {"fact_vec": 1.0, "fact_fts": 0.8, "graph": 0.5, "ep_vec": 0.7, "ep_fts": 0.5}
CANDIDATES_PER_LIST = 30
GRAPH_MAX_DEPTH = 2
MIN_VECTOR_SIM = 0.5  # absolute cosine floor for vector candidates
LOW_CONFIDENCE_SIM = 0.65  # best fact cosine similarity below this triggers raw fallback
FALLBACK_EPISODES = 3
SNIPPET_CHARS = 300

TIER_LABEL = {
    int(TrustTier.UNTRUSTED_EXTERNAL): "UNTRUSTED EXTERNAL",
    int(TrustTier.AGENT_INFERRED): "AGENT INFERRED",
    int(TrustTier.VERIFIED_SYSTEM): "VERIFIED SYSTEM",
    int(TrustTier.VERIFIED_USER): "TRUSTED USER",
    int(TrustTier.SYSTEM_POLICY): "SYSTEM POLICY",
}


# --------------------------------------------------------------------------- #
# 1. Query analysis
# --------------------------------------------------------------------------- #

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTH_YEAR = re.compile(
    r"\b(?:in|during|around|of)\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.IGNORECASE
)
_YEAR = re.compile(r"\b(?:in|during|around|of)\s+(\d{4})\b", re.IGNORECASE)
_MENTION = re.compile(r"[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}")
_PHRASING = re.compile(
    r"\"|\b(exact(ly)?|verbatim|word for word|wording|what did (i|he|she|they|we) (say|write|tell)|"
    r"quote|said|wrote)\b", re.IGNORECASE)
_STOP = frozenset("what where when who how does did the and for are was were has have you your "
                  "with from that this about know live lives".split())


def _utc(y: int, m: int, d: int, end: bool = False) -> datetime:
    if end:
        return datetime(y, m, d, 23, 59, 59, 999999, tzinfo=timezone.utc)
    return datetime(y, m, d, tzinfo=timezone.utc)


def detect_valid_window(query: str) -> tuple[datetime, datetime] | None:
    """Deterministic temporal-intent detection ("in March 2025", "in 2024")."""
    m = _MONTH_YEAR.search(query)
    if m:
        month, year = _MONTHS[m.group(1).lower()], int(m.group(2))
        return _utc(year, month, 1), _utc(year, month, calendar.monthrange(year, month)[1], True)
    m = _YEAR.search(query)
    if m:
        year = int(m.group(1))
        if 1900 <= year <= 2200:
            return _utc(year, 1, 1), _utc(year, 12, 31, True)
    return None


def _as_aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _day_window(dt: datetime) -> tuple[datetime, datetime]:
    dt = _as_aware(dt)
    return dt, dt  # an explicit instant: facts valid at exactly that moment


@dataclass(frozen=True)
class SearchRequest:
    tenant_id: str
    user_id: str
    agent_id: str
    query: str
    as_of_valid: datetime | None = None  # "what was true then"
    as_of_belief: datetime | None = None  # "what did the system believe then"
    min_trust_tier: int = 0
    token_budget: int = 1000
    include_raw_fallback: bool = True
    limit: int = 10


@dataclass
class SearchResult:
    context_block: str
    facts: list[dict]
    episodes: list[dict]
    diagnostics: dict = field(default_factory=dict)


def analyze(req: SearchRequest, now: datetime) -> tuple[Scope, Temporal, dict]:
    scope = Scope(req.tenant_id, req.user_id, req.agent_id, req.min_trust_tier)
    valid = _day_window(req.as_of_valid) if req.as_of_valid else detect_valid_window(req.query)
    belief = _as_aware(req.as_of_belief) if req.as_of_belief else None
    mode = "belief" if belief and not valid else "valid" if valid and not belief else (
        "valid+belief" if valid and belief else "current")
    return scope, Temporal(now=now, valid=valid, belief=belief), {"mode": mode}


# --------------------------------------------------------------------------- #
# 3. Trust-weighted RRF
# --------------------------------------------------------------------------- #


def rrf(
    lists: dict[str, list[tuple[str, str]]], tiers: dict[tuple[str, str], int], k: int = RRF_K
) -> dict[tuple[str, str], float]:
    """score(d) = w_trust(d) * sum_r w_r / (k + rank_r(d)); keys are (kind, id)."""
    scores: dict[tuple[str, str], float] = {}
    for name, ranked in lists.items():
        w = WEIGHTS[name]
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + w / (k + rank)
    return {key: s * trust_weight(tiers[key]) for key, s in scores.items()}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


async def search(
    session: AsyncSession, req: SearchRequest, llm: LLMClient | None, now: datetime | None = None
) -> SearchResult:
    now = now or datetime.now(timezone.utc)
    scope, temporal, diag = analyze(req, now)
    own_name = frozenset(t.lower() for t in re.findall(r"[A-Za-z0-9]+", req.user_id))
    tsq = q.ts_or_query(req.query, exclude=own_name)

    emb: list[float] | None = None
    if llm is not None:
        try:
            emb = await llm.embed_query(req.query)
        except Exception as exc:  # noqa: BLE001 - degrade to FTS + graph
            log.warning("query embedding failed: %s", exc)
    diag["vector_used"] = emb is not None

    n = CANDIDATES_PER_LIST
    # Retrievers A and C (independent queries on one session run sequentially;
    # SQLAlchemy sessions are not safe for concurrent use).
    fact_vec = await q.facts_by_vector(session, scope, temporal, emb, n) if emb else []
    fact_vec = [f for f in fact_vec if f["sim"] >= MIN_VECTOR_SIM]
    fact_fts = await q.facts_by_fts(session, scope, temporal, tsq, n)
    ep_vec = await q.episodes_by_vector(session, scope, temporal, emb, n) if emb else []
    ep_vec = [e for e in ep_vec if e["sim"] >= MIN_VECTOR_SIM]
    ep_fts = await q.episodes_by_fts(session, scope, temporal, tsq, n)

    # Retriever B: anchors = entities named in the query + entities of the top A hits.
    hubs = await q.hub_entity_ids(session, scope)
    mentions = {m.group(0) for m in _MENTION.finditer(req.query)} | {
        t for t in re.findall(r"[A-Za-z]{3,}", req.query)
        if t.lower() not in _STOP and t.lower() not in own_name
    }
    anchors = [
        a
        for a in dict.fromkeys(
            await q.match_entities(session, scope, sorted(mentions)[:8])
            + [
                eid
                for f in (fact_vec[:5] + fact_fts[:5])
                for eid in (f["subject_entity_id"], f["object_entity_id"])
                if eid
            ]
        )
        if a not in hubs
    ][:12]
    graph = await q.graph_expand(session, scope, temporal, anchors, GRAPH_MAX_DEPTH, n, hubs)

    docs: dict[tuple[str, str], dict] = {}
    for f in fact_vec + fact_fts + graph:
        docs.setdefault(("fact", f["id"]), f)
    for e in ep_vec + ep_fts:
        docs.setdefault(("episode", e["id"]), e)

    lists = {
        "fact_vec": [("fact", f["id"]) for f in fact_vec],
        "fact_fts": [("fact", f["id"]) for f in fact_fts],
        "graph": [("fact", f["id"]) for f in graph],
        "ep_vec": [("episode", e["id"]) for e in ep_vec],
        "ep_fts": [("episode", e["id"]) for e in ep_fts],
    }
    scores = rrf(lists, {k: d["trust_tier"] for k, d in docs.items()})
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)

    # 4. Low-confidence raw-evidence fallback
    best_sim = max((f["sim"] for f in fact_vec), default=None)
    has_fact_hit = bool(fact_vec or fact_fts)
    low_conf = (not has_fact_hit) or (best_sim is not None and best_sim < LOW_CONFIDENCE_SIM)
    diag.update(
        best_fact_similarity=None if best_sim is None else round(float(best_sim), 3),
        low_confidence=low_conf,
        retriever_hits={k: len(v) for k, v in lists.items()},
        anchors=len(anchors),
    )

    # Raw episodes are evidence, not the default answer: they are surfaced only when the
    # structured facts are low-confidence or the query asks for exact phrasing/details.
    want_raw = req.include_raw_fallback and (low_conf or bool(_PHRASING.search(req.query)))
    diag["phrasing_intent"] = bool(_PHRASING.search(req.query))
    top = [k for k in ranked if k[0] == "fact"][: req.limit]
    if want_raw:
        top = sorted(
            top + [k for k in ranked if k[0] == "episode"][:FALLBACK_EPISODES],
            key=scores.__getitem__, reverse=True,
        )

    facts = [{**docs[k], "score": round(scores[k], 6)} for k in top if k[0] == "fact"]
    if temporal.belief is not None:
        # valid_to written by a LATER supersession was not yet known at the belief instant.
        for f in facts:
            if f["superseded_at"] is not None and f["superseded_at"] > temporal.belief:
                f["valid_to"] = None
    episodes = [{**docs[k], "score": round(scores[k], 6)} for k in top if k[0] == "episode"]
    prov = await q.provenance_for(session, [f["id"] for f in facts])
    for f in facts:
        f["provenance"] = prov.get(f["id"], [])

    diag["raw_fallback_used"] = bool(want_raw and episodes)
    block = build_context_block(facts, episodes, ranked_order=top, budget=req.token_budget)
    return SearchResult(block, facts, episodes, diag)


# --------------------------------------------------------------------------- #
# 5. Context block
# --------------------------------------------------------------------------- #


def _fmt(dt: datetime | None) -> str:
    if dt is None:
        return "present"
    if dt <= UNKNOWN_START:
        return "unknown"
    return dt.date().isoformat()


def _est_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def build_context_block(
    facts: list[dict], episodes: list[dict], ranked_order: list[tuple[str, str]], budget: int
) -> str:
    by_key = {("fact", f["id"]): f for f in facts} | {("episode", e["id"]): e for e in episodes}
    lines: list[str] = []
    used = 0
    for key in ranked_order:
        d = by_key.get(key)
        if d is None:
            continue
        label = TIER_LABEL.get(int(d["trust_tier"]), "UNKNOWN")
        if key[0] == "fact":
            line = (f"[{label}] {d['fact_text']} "
                    f"(valid {_fmt(d['valid_from'])} -> {_fmt(d['valid_to'])})")
        else:
            snippet = " ".join(d["raw_content"].split())[:SNIPPET_CHARS]
            line = (f"[RAW EVIDENCE, {label}, unverified quote] \"{snippet}\" "
                    f"(occurred {_fmt(d['occurred_at'])})")
        cost = _est_tokens(line)
        if used + cost > budget:
            break
        lines.append(line)
        used += cost
    return "\n".join(lines)
