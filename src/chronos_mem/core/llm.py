"""Provider-agnostic LLM + embedding layer (Plan.md sections 4 and 9).

`LLMClient` is the only thing the rest of the engine depends on. `GeminiLLMClient` is the
implementation backed by the unified `google-genai` SDK; it works with AI Studio API keys
and Vertex AI (settings.google_genai_use_vertexai).

`get_llm()` returns None when no credentials are configured; callers treat that as
"extraction unavailable", never as a reason to drop the raw episode.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from chronos_mem.config import Settings, settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

EMBED_BATCH_LIMIT = 100  # embed_content accepts at most 100 inputs per request


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Usage metering (Plan.md Suite 2 "write tax": calls, tokens, latency per operation)
# --------------------------------------------------------------------------- #


@dataclass
class UsageMeter:
    """Accumulates every provider call made while it is active (see `metered`)."""

    calls: list[dict] = field(default_factory=list)

    def record(self, **call: Any) -> None:
        self.calls.append(call)

    def summary(self) -> dict:
        def total(key: str, kind: str | None = None) -> int:
            return sum((c.get(key) or 0) for c in self.calls
                       if kind is None or c["op"].startswith(kind))

        gen = [c for c in self.calls if c["op"] == "generate_structured"]
        emb = [c for c in self.calls if c["op"].startswith("embed")]
        return {
            "llm_calls": len(gen),
            "embedding_calls": len(emb),
            "retries": total("retries"),
            "prompt_tokens": total("prompt_tokens", "generate"),
            "output_tokens": total("output_tokens", "generate"),
            "thinking_tokens": total("thinking_tokens", "generate"),
            "total_tokens": total("total_tokens", "generate"),
            "embedding_inputs": total("inputs", "embed"),
            "llm_ms": round(sum(c["latency_ms"] for c in gen), 1),
            "embedding_ms": round(sum(c["latency_ms"] for c in emb), 1),
        }


_meter: contextvars.ContextVar[UsageMeter | None] = contextvars.ContextVar(
    "chronos_usage_meter", default=None
)


@contextmanager
def metered() -> Iterator[UsageMeter]:
    """`with metered() as m:` -> m collects every LLM/embedding call in this context."""
    meter = UsageMeter()
    token = _meter.set(meter)
    try:
        yield meter
    finally:
        _meter.reset(token)


class LLMClient(Protocol):
    async def generate_structured(
        self, prompt: str, response_model: type[T], system_instruction: str | None = None
    ) -> T: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


def _is_transient(exc: BaseException) -> bool:
    """429 rate limits and 5xx server errors are retried; everything else is not."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code == 429 or (isinstance(code, int) and code >= 500)
    return False


_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")


def _retry_after(exc: BaseException | None) -> float | None:
    """Server-suggested wait from a Gemini 429 (google.rpc.RetryInfo.retryDelay), if any."""
    if not isinstance(exc, genai_errors.APIError) or getattr(exc, "code", None) != 429:
        return None
    m = _RETRY_DELAY.search(f"{getattr(exc, 'details', '')} {exc}")
    return float(m.group(1)) if m else None


class RateLimiter:
    """Client-side pacing: at most `per_minute` calls, spaced evenly (no bursts). Shared by
    every coroutine using the client, so N concurrent workers stay under one quota."""

    def __init__(self, per_minute: int):
        self._interval = 60.0 / per_minute
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self._interval
        if slot > now:
            await asyncio.sleep(slot - now)


def _normalize(vec: list[float]) -> list[float]:
    # Gemini only returns unit-norm vectors at the full 3072 dims; renormalise truncations.
    norm = math.sqrt(sum(x * x for x in vec))
    return vec if norm == 0 else [x / norm for x in vec]


class GeminiLLMClient:
    def __init__(
        self,
        client: Any,
        model: str,
        embedding_model: str,
        dimensions: int,
        *,
        max_attempts: int = 5,
        retry_wait: wait_base | None = None,
        rpm: int = 0,  # generate_content calls per minute; 0 = unpaced
        embed_rpm: int = 0,  # embed_content calls per minute; 0 = unpaced
        max_retry_delay: float = 120.0,
    ):
        self._client = client
        self._model = model
        self._embedding_model = embedding_model
        self._dim = dimensions
        self._max_attempts = max_attempts
        self._wait = retry_wait or wait_exponential(multiplier=1, min=1, max=20)
        self._max_retry_delay = max_retry_delay
        self._limiters = {
            "generate": RateLimiter(rpm) if rpm > 0 else None,
            "embed": RateLimiter(embed_rpm) if embed_rpm > 0 else None,
        }
        # After a 429, every caller of this client waits until here (monotonic clock): one
        # rate-limited worker pauses all of them instead of each hammering the quota.
        self._cooldown_until = 0.0
        self.rate_limited = 0  # 429s seen (for batch reports)

    @classmethod
    def from_settings(cls, s: Settings = settings) -> GeminiLLMClient:
        if s.google_genai_use_vertexai:
            client = genai.Client(
                vertexai=True, project=s.google_cloud_project or None,
                location=s.google_cloud_location,
            )
        else:
            client = genai.Client(api_key=s.gemini_api_key)
        return cls(client, s.gemini_model, s.gemini_embedding_model, s.embedding_dimensions,
                   max_attempts=s.gemini_max_attempts, rpm=s.gemini_rpm,
                   embed_rpm=s.gemini_embed_rpm)

    # ------------------------------------------------------------------ #

    def _retry_wait(self, retry_state: Any) -> float:
        """Server retryDelay when the 429 carries one, else exponential backoff. A 429 also
        opens a shared cooldown so concurrent callers back off together."""
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        hinted = _retry_after(exc)
        delay = min(hinted, self._max_retry_delay) if hinted is not None \
            else float(self._wait(retry_state))
        if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429:
            self.rate_limited += 1
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
        return delay

    async def _admit(self, kind: str) -> None:
        wait = self._cooldown_until - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        limiter = self._limiters[kind]
        if limiter is not None:
            await limiter.acquire()

    async def _call(self, op: str, model: str, fn: Any, **kwargs: Any) -> Any:
        """Run one SDK call with transient-error retries; log latency and token usage."""
        kind = "embed" if op.startswith("embed") else "generate"
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_transient),
            wait=self._retry_wait,
            stop=stop_after_attempt(self._max_attempts),
            before_sleep=before_sleep_log(log, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                await self._admit(kind)
                start = time.perf_counter()
                response = await fn(model=model, **kwargs)
                usage = getattr(response, "usage_metadata", None)
                n_attempt = attempt.retry_state.attempt_number
                call = {
                    "op": op,
                    "model": model,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    "attempt": n_attempt,
                    "retries": n_attempt - 1,
                    "inputs": len(kwargs["contents"]) if isinstance(kwargs.get("contents"), list)
                    else 1,
                    "prompt_tokens": getattr(usage, "prompt_token_count", None),
                    "output_tokens": getattr(usage, "candidates_token_count", None),
                    "thinking_tokens": getattr(usage, "thoughts_token_count", None),
                    "total_tokens": getattr(usage, "total_token_count", None),
                }
                log.info("gemini_call", extra=call)
                meter = _meter.get()
                if meter is not None:
                    meter.record(**call)
                return response

    async def generate_structured(
        self, prompt: str, response_model: type[T], system_instruction: str | None = None
    ) -> T:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_model,  # schema is passed natively, not in the prompt
            temperature=0.0,
            system_instruction=system_instruction,
        )
        response = await self._call(
            "generate_structured", self._model,
            self._client.aio.models.generate_content, contents=prompt, config=config,
        )
        parsed = response.parsed
        if isinstance(parsed, response_model):
            return parsed
        if isinstance(parsed, (dict, list)):
            return response_model.model_validate(parsed)
        raise LLMError("model returned no parseable structured output")

    async def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_LIMIT):
            batch = texts[i : i + EMBED_BATCH_LIMIT]
            response = await self._call(
                f"embed[{task_type}]", self._embedding_model,
                self._client.aio.models.embed_content, contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self._dim
                ),
            )
            vecs = [list(e.values) for e in response.embeddings]
            if len(vecs) != len(batch) or any(len(v) != self._dim for v in vecs):
                raise LLMError(f"unexpected embedding shape (wanted {self._dim} dims)")
            out.extend(_normalize(v) for v in vecs)
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT") if texts else []

    async def embed_query(self, query: str) -> list[float]:
        return (await self._embed([query], "RETRIEVAL_QUERY"))[0]


def get_llm(s: Settings = settings) -> LLMClient | None:
    if s.google_genai_use_vertexai:
        if not s.google_cloud_project:
            return None
    elif not s.gemini_api_key:
        return None
    return GeminiLLMClient.from_settings(s)
