"""Provider-agnostic LLM + embedding layer (Plan.md sections 4 and 9).

`LLMClient` is the only thing the rest of the engine depends on. Two implementations:

- `GeminiLLMClient`: generation + embeddings via the unified `google-genai` SDK (AI Studio
  API keys or Vertex AI, settings.google_genai_use_vertexai).
- `BedrockLLMClient`: generation via Amazon Bedrock's Converse API (e.g. Amazon Nova 2
  Lite); embeddings are delegated to an `embedder` (TitanEmbedder or a Gemini client).
- `TitanEmbedder`: embeddings only, Amazon Titan Text Embeddings V2 on Bedrock.

settings.llm_provider picks the generator, settings.embedding_provider the embedder.

`get_llm()` returns None when no credentials are configured; callers treat that as
"extraction unavailable", never as a reason to drop the raw episode.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)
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
            "cache_read_tokens": total("cache_read_tokens", "generate"),
            "cache_write_tokens": total("cache_write_tokens", "generate"),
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


class _PacedClient:
    """Retries, pacing and metering shared by every provider. Subclasses say which errors
    are transient / rate limits and how to read token usage off a response."""

    _log_event = "llm_call"

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        retry_wait: wait_base | None = None,
        rpm: int = 0,  # generate calls per minute; 0 = unpaced
        embed_rpm: int = 0,  # embed calls per minute; 0 = unpaced
        max_retry_delay: float = 120.0,
    ):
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
        self._rate_limited = 0

    @property
    def rate_limited(self) -> int:
        """Rate-limit responses seen (for batch reports)."""
        return self._rate_limited

    # --- provider hooks --- #
    def _is_transient(self, exc: BaseException) -> bool:
        raise NotImplementedError

    def _is_rate_limit(self, exc: BaseException) -> bool:
        raise NotImplementedError

    def _retry_after(self, exc: BaseException) -> float | None:
        return None

    def _usage(self, response: Any) -> dict:
        return {}

    # ------------------------------------------------------------------ #

    def _retry_wait(self, retry_state: Any) -> float:
        """Server-suggested delay when the error carries one, else exponential backoff. A
        rate limit also opens a shared cooldown so concurrent callers back off together."""
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        hinted = self._retry_after(exc) if exc is not None else None
        delay = min(hinted, self._max_retry_delay) if hinted is not None \
            else float(self._wait(retry_state))
        if exc is not None and self._is_rate_limit(exc):
            self._rate_limited += 1
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
        return delay

    async def _admit(self, kind: str) -> None:
        wait = self._cooldown_until - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        limiter = self._limiters[kind]
        if limiter is not None:
            await limiter.acquire()

    async def _call(self, op: str, model: str, fn: Any, *, inputs: int = 1) -> Any:
        """Run one provider call (`fn`: zero-arg coroutine factory) with transient-error
        retries; log latency and token usage."""
        kind = "embed" if op.startswith("embed") else "generate"
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(self._is_transient),
            wait=self._retry_wait,
            stop=stop_after_attempt(self._max_attempts),
            before_sleep=before_sleep_log(log, logging.WARNING),
            reraise=True,
        ):
            with attempt:
                await self._admit(kind)
                start = time.perf_counter()
                response = await fn()
                n_attempt = attempt.retry_state.attempt_number
                call = {
                    "op": op,
                    "model": model,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    "attempt": n_attempt,
                    "retries": n_attempt - 1,
                    "inputs": inputs,
                    "prompt_tokens": None,
                    "output_tokens": None,
                    "thinking_tokens": None,
                    "total_tokens": None,
                    "cache_read_tokens": None,
                    "cache_write_tokens": None,
                    **self._usage(response),
                }
                log.info(self._log_event, extra=call)
                meter = _meter.get()
                if meter is not None:
                    meter.record(**call)
                return response


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #


class GeminiLLMClient(_PacedClient):
    _log_event = "gemini_call"

    def __init__(
        self,
        client: Any,
        model: str,
        embedding_model: str,
        dimensions: int,
        **pacing: Any,  # max_attempts, retry_wait, rpm, embed_rpm, max_retry_delay
    ):
        super().__init__(**pacing)
        self._client = client
        self._model = model
        self._embedding_model = embedding_model
        self._dim = dimensions

    @classmethod
    def from_settings(cls, s: Settings = settings, **overrides: Any) -> GeminiLLMClient:
        if s.google_genai_use_vertexai:
            client = genai.Client(
                vertexai=True, project=s.google_cloud_project or None,
                location=s.google_cloud_location,
            )
        else:
            client = genai.Client(api_key=s.gemini_api_key)
        pacing = {"max_attempts": s.gemini_max_attempts, "rpm": s.gemini_rpm,
                  "embed_rpm": s.gemini_embed_rpm, **overrides}
        return cls(client, s.gemini_model, s.gemini_embedding_model, s.embedding_dimensions,
                   **pacing)

    # 429 rate limits and 5xx server errors are retried; everything else is not.
    def _is_transient(self, exc: BaseException) -> bool:
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            return code == 429 or (isinstance(code, int) and code >= 500)
        return False

    def _is_rate_limit(self, exc: BaseException) -> bool:
        return isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429

    def _retry_after(self, exc: BaseException) -> float | None:
        return _retry_after(exc)

    def _usage(self, response: Any) -> dict:
        usage = getattr(response, "usage_metadata", None)
        return {
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
            "total_tokens": getattr(usage, "total_token_count", None),
        }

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
            lambda: self._client.aio.models.generate_content(
                model=self._model, contents=prompt, config=config),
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
            config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dim)
            response = await self._call(
                f"embed[{task_type}]", self._embedding_model,
                lambda b=batch, c=config: self._client.aio.models.embed_content(
                    model=self._embedding_model, contents=b, config=c),
                inputs=len(batch),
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


# --------------------------------------------------------------------------- #
# Amazon Bedrock (Converse API)
# --------------------------------------------------------------------------- #

_BEDROCK_RATE_LIMIT = {"ThrottlingException", "TooManyRequestsException"}
_BEDROCK_TRANSIENT = _BEDROCK_RATE_LIMIT | {
    "ServiceUnavailableException", "InternalServerException", "ModelNotReadyException",
    "ModelTimeoutException",
}
_TOOL_NAME = "emit_result"


def _bedrock_client(s: Settings) -> Any:
    return boto3.client(
        "bedrock-runtime", region_name=s.aws_region,
        # Retries are ours (shared cooldown + pacing), not botocore's.
        config=BotoConfig(retries={"max_attempts": 1, "mode": "standard"},
                          read_timeout=120, max_pool_connections=50),
    )


class _BedrockErrors:
    def _is_rate_limit(self, exc: BaseException) -> bool:
        return isinstance(exc, ClientError) and \
            exc.response.get("Error", {}).get("Code") in _BEDROCK_RATE_LIMIT

    def _is_transient(self, exc: BaseException) -> bool:
        if isinstance(exc, (ReadTimeoutError, EndpointConnectionError, ConnectionClosedError)):
            return True
        if not isinstance(exc, ClientError):
            return False
        code = exc.response.get("Error", {}).get("Code")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0
        return code in _BEDROCK_TRANSIENT or status == 429 or status >= 500


# Bedrock prompt caching (cachePoint) is only accepted by some model families; others reject
# the whole request ("did not allow prompt caching").
_CACHE_CAPABLE = ("amazon.nova", "anthropic.claude")


def _supports_prompt_cache(model: str) -> bool:
    return any(f in model for f in _CACHE_CAPABLE)


def _wants_strict_schema(model: str) -> bool:
    """GLM (and similar) fill only the schema's required fields, returning bare operations;
    Nova ignores `required` and gets worse with it (drops objects). Strict for all but Nova."""
    return "amazon.nova" not in model


def _inline_refs(schema: dict, *, all_required: bool = False) -> dict:
    """Pydantic emits $defs/$ref; tool input schemas are safer fully inlined. With
    all_required, every property is listed as required (nullable ones stay nullable)."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            out = {k: walk(v) for k, v in node.items() if k != "$defs"}
            if all_required and isinstance(out.get("properties"), dict):
                out["required"] = list(out["properties"])
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class TitanEmbedder(_BedrockErrors, _PacedClient):
    """Amazon Titan Text Embeddings V2 via InvokeModel. One text per request, so batches
    fan out with bounded concurrency; pacing/cooldown still apply per request. Titan has no
    query/document distinction, so both calls embed the same way."""

    _log_event = "bedrock_embed_call"
    MAX_CHARS = 50_000  # Titan V2 input limit (also 8k tokens); chunks are far below this

    def __init__(self, client: Any, model: str, dimensions: int, *, concurrency: int = 4,
                 **pacing: Any):
        super().__init__(**pacing)
        if dimensions not in (256, 512, 1024):
            raise ValueError(f"Titan V2 supports 256/512/1024 dims, not {dimensions}")
        self._client = client
        self._model = model
        self._dim = dimensions
        self._concurrency = concurrency

    @classmethod
    def from_settings(cls, s: Settings = settings, **overrides: Any) -> TitanEmbedder:
        pacing = {"max_attempts": s.bedrock_max_attempts, "embed_rpm": s.bedrock_embed_rpm,
                  "concurrency": s.bedrock_embed_concurrency, **overrides}
        return cls(_bedrock_client(s), s.bedrock_embedding_model, s.embedding_dimensions,
                   **pacing)

    def _usage(self, response: Any) -> dict:
        return {"prompt_tokens": response.get("inputTextTokenCount")}

    def _invoke(self, text_: str) -> dict:
        body = json.dumps({"inputText": text_[: self.MAX_CHARS], "dimensions": self._dim,
                           "normalize": True})
        r = self._client.invoke_model(modelId=self._model, body=body,
                                      contentType="application/json", accept="application/json")
        return json.loads(r["body"].read())

    async def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        sem = asyncio.Semaphore(self._concurrency)

        async def one(t: str) -> list[float]:
            async with sem:
                r = await self._call(f"embed[{kind}]", self._model,
                                     lambda: asyncio.to_thread(self._invoke, t))
            vec = r.get("embedding") or []
            if len(vec) != self._dim:
                raise LLMError(f"unexpected embedding shape (wanted {self._dim} dims)")
            return _normalize(vec)

        return list(await asyncio.gather(*(one(t) for t in texts)))

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT") if texts else []

    async def embed_query(self, query: str) -> list[float]:
        return (await self._embed([query], "RETRIEVAL_QUERY"))[0]


class BedrockLLMClient(_BedrockErrors, _PacedClient):
    """Structured generation on Bedrock via forced tool use: the response model's JSON
    schema becomes the only tool's input schema and toolChoice forces the call, so the
    model's tool input is the structured result. Embeddings go to `embedder`."""

    _log_event = "bedrock_call"

    def __init__(
        self,
        client: Any,  # boto3 "bedrock-runtime" client
        model: str,
        embedder: LLMClient,
        *,
        max_tokens: int = 4096,
        prompt_cache: bool = True,  # used only where the model supports it
        strict_schema: bool | None = None,  # None = decide from the model id
        **pacing: Any,  # max_attempts, retry_wait, rpm, max_retry_delay
    ):
        super().__init__(**pacing)
        self._client = client
        self._model = model
        self._embedder = embedder
        self._max_tokens = max_tokens
        self._prompt_cache = prompt_cache and _supports_prompt_cache(model)
        self._strict_schema = _wants_strict_schema(model) if strict_schema is None \
            else strict_schema

    @classmethod
    def from_settings(cls, s: Settings = settings, embedder: LLMClient | None = None,
                      model: str | None = None, **overrides: Any) -> BedrockLLMClient:
        client = _bedrock_client(s)
        kw = {"max_attempts": s.bedrock_max_attempts, "rpm": s.bedrock_rpm,
              "max_tokens": s.bedrock_max_tokens, "prompt_cache": s.bedrock_prompt_cache,
              **overrides}
        return cls(client, model or s.bedrock_model, embedder or get_embedder(s), **kw)

    @property
    def rate_limited(self) -> int:
        return self._rate_limited + getattr(self._embedder, "rate_limited", 0)

    def _usage(self, response: Any) -> dict:
        u = response.get("usage") or {}
        return {"prompt_tokens": u.get("inputTokens"), "output_tokens": u.get("outputTokens"),
                "total_tokens": u.get("totalTokens"),
                "cache_read_tokens": u.get("cacheReadInputTokens"),
                "cache_write_tokens": u.get("cacheWriteInputTokens")}

    async def generate_structured(
        self, prompt: str, response_model: type[T], system_instruction: str | None = None
    ) -> T:
        request: dict[str, Any] = {
            "modelId": self._model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": self._max_tokens, "temperature": 0.0},
            "toolConfig": {
                "tools": [{"toolSpec": {
                    "name": _TOOL_NAME,
                    "description": f"Return the result as a {response_model.__name__} object.",
                    "inputSchema": {"json": _inline_refs(response_model.model_json_schema(),
                                                         all_required=self._strict_schema)},
                }}],
                "toolChoice": {"tool": {"name": _TOOL_NAME}},
            },
        }
        if system_instruction:
            request["system"] = [{"text": system_instruction}]
            if self._prompt_cache:  # the system prompt is the stable prefix across calls
                request["system"].append({"cachePoint": {"type": "default"}})
        response = await self._call(
            "generate_structured", self._model,
            lambda: asyncio.to_thread(self._client.converse, **request),
        )
        for block in response.get("output", {}).get("message", {}).get("content", []):
            tool_use = block.get("toolUse")
            if tool_use and tool_use.get("name") == _TOOL_NAME:
                return response_model.model_validate(tool_use.get("input") or {})
        raise LLMError(
            f"model returned no structured output (stopReason={response.get('stopReason')})")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embedder.embed_documents(texts)

    async def embed_query(self, query: str) -> list[float]:
        return await self._embedder.embed_query(query)


def _has_gemini(s: Settings) -> bool:
    return bool(s.google_cloud_project) if s.google_genai_use_vertexai else bool(s.gemini_api_key)


def get_embedder(s: Settings = settings, **overrides: Any) -> LLMClient:
    """The configured embedding client (its generate side is unused when it is Gemini)."""
    if s.embedding_provider == "bedrock":
        return TitanEmbedder.from_settings(s, **overrides)
    return GeminiLLMClient.from_settings(s, **overrides)


def get_llm(s: Settings = settings) -> LLMClient | None:
    """None when the configured providers have no credentials (Gemini: no key/project).
    Bedrock uses the standard AWS credential chain, resolved on first call."""
    needs_gemini = s.llm_provider != "bedrock" or s.embedding_provider != "bedrock"
    if needs_gemini and not _has_gemini(s):
        return None
    if s.llm_provider == "bedrock":
        return BedrockLLMClient.from_settings(s)
    if s.embedding_provider == "bedrock":
        raise ValueError("embedding_provider=bedrock needs llm_provider=bedrock")
    return GeminiLLMClient.from_settings(s)
