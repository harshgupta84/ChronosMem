"""Long multi-turn sessions -> ordered episodes (one LLM call each).

A chat session (user + assistant turns) can be far longer than one good extraction call and
than the embedding model's input window (gemini-embedding-001: 2048 tokens; overflow would be
truncated silently). The plan's unit of work stays "one structured LLM call per episode", so
a session is split into turn-aligned chunks, each ingested as one episode, in order:

  * chunks never split a turn unless the turn alone exceeds the budget (then by paragraph /
    sentence)
  * every chunk carries the tail of the previous chunk as CONTEXT ONLY (not extracted), so
    references like "there" or "that job" still resolve across the boundary
  * all chunks share the session's source_uri: DELETE /v1/sources forgets the whole session
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from chronos_mem.core.ingest import IngestRequest, IngestResult, ingest_episode
from chronos_mem.core.llm import LLMClient

CHUNK_TOKENS = 1200  # target size of one episode
MAX_EPISODE_TOKENS = 1800  # hard cap: stays under the 2048-token embedding window
CONTEXT_TOKENS = 250  # previous-chunk tail carried as context


def est_tokens(s: str) -> int:
    return max(1, (len(s) + 3) // 4)


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant" | other speaker label
    content: str
    at: datetime | None = None  # per-turn timestamp, if known


def render(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.role}]: {t.content.strip()}" for t in turns)


def _split_long_turn(turn: Turn, budget: int) -> list[Turn]:
    """A single turn larger than the budget: split on paragraphs, then sentences, then hard."""
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", turn.content.strip()):
        if est_tokens(para) <= budget:
            pieces.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while est_tokens(sent) > budget:
                pieces.append(sent[: budget * 4])
                sent = sent[budget * 4:]
            if sent:
                pieces.append(sent)
    out: list[Turn] = []
    buf = ""
    for p in pieces:
        candidate = f"{buf}\n\n{p}" if buf else p
        if buf and est_tokens(candidate) > budget:
            out.append(replace(turn, content=buf))
            buf = p
        else:
            buf = candidate
    if buf:
        out.append(replace(turn, content=buf))
    return out


def chunk_turns(turns: list[Turn], budget: int = CHUNK_TOKENS) -> list[list[Turn]]:
    """Greedy turn-aligned packing into chunks of <= budget tokens (rendered)."""
    expanded: list[Turn] = []
    for t in turns:
        if not t.content.strip():
            continue
        if est_tokens(render([t])) > budget:
            expanded.extend(_split_long_turn(t, budget - 10))
        else:
            expanded.append(t)
    chunks: list[list[Turn]] = []
    cur: list[Turn] = []
    for t in expanded:
        if cur and est_tokens(render(cur + [t])) > budget:
            chunks.append(cur)
            cur = []
        cur.append(t)
    if cur:
        chunks.append(cur)
    return chunks


def context_tail(turns: list[Turn], budget: int = CONTEXT_TOKENS) -> str:
    """Last turns of the previous chunk, newest last, within the budget."""
    tail: list[Turn] = []
    for t in reversed(turns):
        if tail and est_tokens(render([t] + tail)) > budget:
            break
        tail.insert(0, t)
    text = render(tail)
    return text if est_tokens(text) <= budget else "..." + text[-budget * 4:]


@dataclass
class SessionResult:
    source_uri: str
    episodes: list[IngestResult]


async def ingest_session(
    session: AsyncSession,
    base: IngestRequest,  # tenant/user/agent/source_type/visibility/source_uri; content unused
    turns: list[Turn],
    session_date: datetime,
    llm: LLMClient | None,
) -> SessionResult:
    """Ingest chunks sequentially (order matters for supersession)."""
    results: list[IngestResult] = []
    prev: list[Turn] | None = None
    for chunk in chunk_turns(turns):
        occurred = next((t.at for t in chunk if t.at is not None), None) or session_date
        req = replace(
            base,
            raw_content=render(chunk),
            occurred_at=occurred,
            context=context_tail(prev) if prev else None,
        )
        results.append(await ingest_episode(session, req, llm))
        prev = chunk
    return SessionResult(base.source_uri or "", results)
