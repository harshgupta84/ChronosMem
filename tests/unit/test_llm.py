"""Unit tests for the Gemini client layer. The google.genai client is fully mocked."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel
from tenacity import wait_none

from chronos_mem.core.llm import GeminiLLMClient, LLMError

DIM = 768


class Out(BaseModel):
    name: str
    score: float


def _api_error(cls, code: int):
    return cls(code, {"error": {"code": code, "message": "boom", "status": "X"}})


def make_client(**kw) -> tuple[GeminiLLMClient, MagicMock]:
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock()
    sdk.aio.models.embed_content = AsyncMock()
    client = GeminiLLMClient(sdk, "gemini-test", "embed-test", DIM, retry_wait=wait_none(), **kw)
    return client, sdk


def gen_response(parsed):
    return SimpleNamespace(
        parsed=parsed,
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        ),
    )


def emb_response(n: int, dim: int = DIM):
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1 * (i + 1)] * dim) for i in range(n)]
    )


async def test_structured_returns_parsed_model_and_config():
    client, sdk = make_client()
    sdk.aio.models.generate_content.return_value = gen_response(Out(name="a", score=0.5))

    out = await client.generate_structured("hello", Out, system_instruction="be terse")

    assert out == Out(name="a", score=0.5)
    kwargs = sdk.aio.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-test"
    assert kwargs["contents"] == "hello"  # schema is NOT duplicated in the prompt
    cfg = kwargs["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is Out
    assert cfg.temperature == 0.0
    assert cfg.system_instruction == "be terse"


async def test_structured_validates_dict_fallback():
    client, sdk = make_client()
    sdk.aio.models.generate_content.return_value = gen_response({"name": "b", "score": 1})
    assert (await client.generate_structured("x", Out)).name == "b"


async def test_structured_unparseable_raises():
    client, sdk = make_client()
    sdk.aio.models.generate_content.return_value = gen_response(None)
    with pytest.raises(LLMError):
        await client.generate_structured("x", Out)


async def test_embed_documents_batch_dims_task_type_and_norm():
    client, sdk = make_client()
    sdk.aio.models.embed_content.return_value = emb_response(3)

    vecs = await client.embed_documents(["a", "b", "c"])

    assert len(vecs) == 3 and all(len(v) == DIM for v in vecs)
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-6) for v in vecs)
    sdk.aio.models.embed_content.assert_awaited_once()  # one batched call
    kwargs = sdk.aio.models.embed_content.call_args.kwargs
    assert kwargs["contents"] == ["a", "b", "c"]
    assert kwargs["model"] == "embed-test"
    assert kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert kwargs["config"].output_dimensionality == DIM


async def test_embed_query_uses_query_task_type():
    client, sdk = make_client()
    sdk.aio.models.embed_content.return_value = emb_response(1)

    vec = await client.embed_query("where do I live?")

    assert len(vec) == DIM
    cfg = sdk.aio.models.embed_content.call_args.kwargs["config"]
    assert cfg.task_type == "RETRIEVAL_QUERY"
    assert cfg.output_dimensionality == DIM


async def test_embed_documents_splits_over_100():
    client, sdk = make_client()
    sdk.aio.models.embed_content.side_effect = [emb_response(100), emb_response(20)]
    vecs = await client.embed_documents([f"t{i}" for i in range(120)])
    assert len(vecs) == 120 and sdk.aio.models.embed_content.await_count == 2


async def test_embed_wrong_dimension_raises():
    client, sdk = make_client()
    sdk.aio.models.embed_content.return_value = emb_response(1, dim=3072)
    with pytest.raises(LLMError):
        await client.embed_query("x")


async def test_embed_empty_makes_no_call():
    client, sdk = make_client()
    assert await client.embed_documents([]) == []
    sdk.aio.models.embed_content.assert_not_awaited()


async def test_retries_429_then_succeeds():
    client, sdk = make_client()
    sdk.aio.models.generate_content.side_effect = [
        _api_error(genai_errors.ClientError, 429),
        _api_error(genai_errors.ServerError, 503),
        gen_response(Out(name="ok", score=1)),
    ]
    out = await client.generate_structured("x", Out)
    assert out.name == "ok"
    assert sdk.aio.models.generate_content.await_count == 3


async def test_gives_up_after_max_attempts():
    client, sdk = make_client(max_attempts=3)
    sdk.aio.models.embed_content.side_effect = _api_error(genai_errors.ClientError, 429)
    with pytest.raises(genai_errors.ClientError):
        await client.embed_query("x")
    assert sdk.aio.models.embed_content.await_count == 3


async def test_non_transient_error_not_retried():
    client, sdk = make_client()
    sdk.aio.models.generate_content.side_effect = _api_error(genai_errors.ClientError, 400)
    with pytest.raises(genai_errors.ClientError):
        await client.generate_structured("x", Out)
    assert sdk.aio.models.generate_content.await_count == 1


async def test_logs_model_latency_and_tokens(caplog):
    client, sdk = make_client()
    sdk.aio.models.generate_content.return_value = gen_response(Out(name="a", score=1))
    with caplog.at_level("INFO", logger="chronos_mem.core.llm"):
        await client.generate_structured("x", Out)
    rec = next(r for r in caplog.records if r.message == "gemini_call")
    assert rec.model == "gemini-test"
    assert rec.latency_ms >= 0
    assert (rec.prompt_tokens, rec.output_tokens, rec.total_tokens) == (10, 5, 15)


# --- rate limiting -------------------------------------------------------------------- #

def _429_with_delay(seconds: str):
    return genai_errors.ClientError(429, {"error": {
        "code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo",
                     "retryDelay": seconds}]}})


def test_retry_after_parses_server_delay():
    from chronos_mem.core.llm import _retry_after
    assert _retry_after(_429_with_delay("17s")) == 17.0
    assert _retry_after(_429_with_delay("0.5s")) == 0.5
    assert _retry_after(_api_error(genai_errors.ClientError, 429)) is None
    assert _retry_after(_api_error(genai_errors.ServerError, 503)) is None


async def test_429_honours_server_delay_and_opens_shared_cooldown(monkeypatch):
    import chronos_mem.core.llm as llm_mod
    slept: list[float] = []

    async def fake_sleep(d):
        slept.append(d)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
    client, sdk = make_client()
    sdk.aio.models.generate_content.side_effect = [
        _429_with_delay("7s"), gen_response(Out(name="ok", score=1))]
    await client.generate_structured("x", Out)
    assert any(abs(d - 7.0) < 0.01 for d in slept)  # tenacity slept the server delay
    assert client.rate_limited == 1
    # the cooldown is shared: another caller right now waits too
    client._cooldown_until = llm_mod.time.monotonic() + 5
    slept.clear()
    sdk.aio.models.embed_content.side_effect = None
    sdk.aio.models.embed_content.return_value = emb_response(1)
    await client.embed_query("y")
    assert slept and 4.0 < slept[0] <= 5.0


async def test_server_delay_is_capped(monkeypatch):
    import chronos_mem.core.llm as llm_mod
    slept: list[float] = []

    async def fake_sleep(d):
        slept.append(d)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
    client, sdk = make_client(max_retry_delay=30)
    sdk.aio.models.generate_content.side_effect = [
        _429_with_delay("3600s"), gen_response(Out(name="ok", score=1))]
    await client.generate_structured("x", Out)
    assert max(slept) == 30


async def test_rate_limiter_spaces_calls(monkeypatch):
    import chronos_mem.core.llm as llm_mod
    clock = [100.0]
    slept: list[float] = []

    async def fake_sleep(d):
        slept.append(d)

    monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])
    lim = llm_mod.RateLimiter(per_minute=60)  # one per second
    for _ in range(3):
        await lim.acquire()
    assert slept == [1.0, 2.0]  # 1st immediate, then 1 s and 2 s later
