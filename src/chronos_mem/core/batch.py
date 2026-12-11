"""Bulk loader for benchmark datasets and backfills.

Input: JSONL, one record per line, either a single episode

    {"id": "q1-s3", "tenant_id": "lme", "user_id": "q1", "occurred_at": "2023-05-20T10:00:00Z",
     "content": "...", "source_type": "user_chat", "agent_id": "loader"}

or a multi-turn session (chunked exactly like POST /v1/memories/ingest_session)

    {"id": "q1-s4", "tenant_id": "lme", "user_id": "q1", "session_date": "2023-05-21T09:00:00Z",
     "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Guarantees:
  * per user: strictly sequential, in time order (supersession depends on order); different
    users run in parallel (--users-parallel), which the per-user commit lock makes safe
  * rate limits: one shared LLM client (pacing + server retryDelay + shared cooldown); an
    episode whose extraction still fails is recorded, not lost (its raw text is stored)
  * resumable: every unit of work is appended to a state file; a rerun skips finished
    units and RE-EXTRACTS failed ones without storing their raw text again
  * missing embeddings (best-effort failures) are filled at the end (repair_embeddings)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from chronos_mem.core.ingest import (
    IngestRequest,
    IngestResult,
    ingest_episode,
    reextract_episode,
    repair_embeddings,
)
from chronos_mem.core.llm import LLMClient
from chronos_mem.core.session import Turn, chunk_turns, context_tail, render
from chronos_mem.db.session import SessionLocal

log = logging.getLogger(__name__)


def _ts(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {value}")
    return dt


@dataclass
class Unit:
    """One episode to ingest (a plain record, or one chunk of a session)."""
    key: str
    req: IngestRequest


@dataclass
class Report:
    units: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0  # finished in an earlier run
    reextracted: int = 0
    degraded: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0
    tokens: int = 0
    rate_limited: int = 0
    repaired: dict = field(default_factory=dict)
    wall_s: float = 0.0
    failures: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "failures"}
        d["episodes_per_min"] = round(60 * (self.ok + self.reextracted) / self.wall_s, 1) \
            if self.wall_s else 0.0
        d["failures"] = self.failures[:20]
        return d


def expand(records: Iterable[dict], keep_order: bool = False) -> dict[tuple[str, str], list[Unit]]:
    """Records -> per-(tenant, user) ordered units of work."""
    per_user: dict[tuple[str, str], list[tuple[datetime, int, list[Unit]]]] = defaultdict(list)
    for n, r in enumerate(records):
        rid = str(r.get("id") or f"line{n + 1}")
        common = dict(
            tenant_id=r["tenant_id"], user_id=r["user_id"],
            agent_id=r.get("agent_id", "loader"), source_type=r.get("source_type", "user_chat"),
            visibility=r.get("visibility", "shared_user"), requested_tier=r.get("trust_tier"),
        )
        if "turns" in r:
            when = _ts(r["session_date"])
            uri = r.get("session_uri") or f"session:{rid}"
            turns = [Turn(t["role"], t["content"], _ts(t["at"]) if t.get("at") else None)
                     for t in r["turns"]]
            units, prev = [], None
            for i, chunk in enumerate(chunk_turns(turns)):
                occurred = next((t.at for t in chunk if t.at), None) or when
                units.append(Unit(f"{rid}#{i}", IngestRequest(
                    **common, raw_content=render(chunk), occurred_at=occurred, source_uri=uri,
                    context=context_tail(prev) if prev else None)))
                prev = chunk
        else:
            when = _ts(r["occurred_at"])
            units = [Unit(rid, IngestRequest(**common, raw_content=r["content"],
                                             occurred_at=when, source_uri=r.get("source_uri")))]
        per_user[(r["tenant_id"], r["user_id"])].append((when, n, units))
    out = {}
    for user, items in per_user.items():
        if not keep_order:
            items.sort(key=lambda x: (x[0], x[1]))  # time order, stable on file order
        out[user] = [u for _, _, units in items for u in units]
    return out


class StateFile:
    """Append-only JSONL of finished units; the last line per key wins."""

    def __init__(self, path: Path | None):
        self.path = path
        self.done: dict[str, dict] = {}
        if path and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.done[row["key"]] = row
        self._fh = path.open("a") if path else None

    def record(self, row: dict) -> None:
        self.done[row["key"]] = row
        if self._fh:
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()


async def load(
    records: Iterable[dict],
    llm: LLMClient,
    *,
    users_parallel: int = 4,
    state_path: Path | None = None,
    keep_order: bool = False,
    progress_every: int = 25,
) -> Report:
    work = expand(records, keep_order)
    state = StateFile(state_path)
    report = Report(units=sum(len(u) for u in work.values()))
    sem = asyncio.Semaphore(users_parallel)
    started = time.perf_counter()
    finished = 0

    def account(res: IngestResult) -> None:
        m = res.metrics or {}
        report.llm_calls += m.get("llm_calls") or 0
        report.embedding_calls += m.get("embedding_calls") or 0
        report.tokens += m.get("total_tokens") or 0
        report.degraded += bool(res.degraded)

    async def run_user(units: list[Unit]) -> None:
        nonlocal finished
        async with sem:
            async with SessionLocal() as session:
                for unit in units:
                    prior = state.done.get(unit.key)
                    try:
                        if prior and prior["status"] == "ok":
                            report.skipped += 1
                            continue
                        if prior and prior.get("episode_id"):
                            res = await reextract_episode(
                                session, unit.req.tenant_id, unit.req.user_id,
                                prior["episode_id"], llm)
                            if res.extraction in ("ok", "already_extracted"):
                                report.reextracted += 1
                        else:
                            res = await ingest_episode(session, unit.req, llm)
                        account(res)
                        status = "ok" if res.extraction in ("ok", "already_extracted") \
                            else "failed"
                        if status == "ok" and not (prior and prior.get("episode_id")):
                            report.ok += 1
                        state.record({"key": unit.key, "status": status,
                                      "episode_id": res.episode_id, "error": res.error,
                                      "degraded": res.degraded, "metrics": res.metrics})
                    except Exception as exc:  # noqa: BLE001 - keep loading other units
                        await session.rollback()
                        status, res = "failed", None
                        state.record({"key": unit.key, "status": "failed",
                                      "episode_id": prior.get("episode_id") if prior else None,
                                      "error": f"{type(exc).__name__}: {exc}"[:300]})
                    if status == "failed":
                        report.failed += 1
                        report.failures.append({"key": unit.key,
                                                "error": state.done[unit.key]["error"]})
                    finished += 1
                    if progress_every and finished % progress_every == 0:
                        rate = 60 * finished / (time.perf_counter() - started)
                        log.warning("loaded %d/%d units (%.1f/min, %d failed)",
                                    finished + report.skipped, report.units, rate, report.failed)

    try:
        await asyncio.gather(*(run_user(units) for units in work.values()))
        tenants = {t for t, _ in work}
        if report.degraded:
            async with SessionLocal() as session:
                for t in tenants:
                    report.repaired[t] = await repair_embeddings(session, llm, t)
    finally:
        state.close()
    report.rate_limited = getattr(llm, "rate_limited", 0)
    report.wall_s = round(time.perf_counter() - started, 1)
    return report


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
