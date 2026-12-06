"""Live Gemini smoke test: one structured call + one document/query embedding pair.

Run from the repo root:  python scripts/test_gemini.py
Reads GEMINI_API_KEY etc. from .env. Never prints the key.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import time

from pydantic import BaseModel

from chronos_mem.config import settings
from chronos_mem.core.ingest import ExtractionOutput
from chronos_mem.core.llm import GeminiLLMClient, get_llm


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == "gemini_call":
            self.records.append(record)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


async def main() -> int:
    llm = get_llm()
    if llm is None:
        print("FAIL: no credentials. Set GEMINI_API_KEY in .env (or Vertex AI settings).")
        return 1
    assert isinstance(llm, GeminiLLMClient)
    cap = _Capture()
    logging.getLogger("chronos_mem.core.llm").addHandler(cap)
    logging.getLogger("chronos_mem.core.llm").setLevel(logging.INFO)
    ok = True

    print(f"model={settings.gemini_model} embedding={settings.gemini_embedding_model} "
          f"dims={settings.embedding_dimensions}")

    # 1) structured extraction through the real prompt + schema
    from chronos_mem import prompts
    from chronos_mem.core.ingest import build_user_prompt
    from datetime import datetime, timezone

    t0 = time.perf_counter()
    out = await llm.generate_structured(
        build_user_prompt("I moved to Bangalore last Friday.",
                          datetime(2026, 6, 12, tzinfo=timezone.utc), "harsh", []),
        ExtractionOutput,
        system_instruction=prompts.load("extraction_system"),
    )
    print(f"\n[structured] {(time.perf_counter() - t0) * 1000:.0f} ms, {len(out.operations)} op(s)")
    for op in out.operations:
        print("  ", op.op, op.predicate, op.object_entity or op.object_literal,
              "valid_from=", op.valid_from)
    ok &= bool(out.operations) and any(
        (o.valid_from and o.valid_from.date().isoformat() == "2026-06-05") for o in out.operations
    )
    print("   relative date resolved against occurred_at (2026-06-05):", ok)

    # 2) embeddings
    t0 = time.perf_counter()
    docs = await llm.embed_documents(["Harsh lives in Bangalore.", "The sky is blue."])
    q = await llm.embed_query("Where does Harsh live?")
    print(f"\n[embeddings] {(time.perf_counter() - t0) * 1000:.0f} ms")
    dims_ok = all(len(v) == settings.embedding_dimensions == 768 for v in docs + [q])
    sim_rel, sim_irr = cosine(q, docs[0]), cosine(q, docs[1])
    print(f"   vector length == 768: {dims_ok}")
    print(f"   cosine(query, relevant doc)   = {sim_rel:.3f}")
    print(f"   cosine(query, irrelevant doc) = {sim_irr:.3f}")
    ok &= dims_ok and sim_rel > sim_irr

    print("\n[usage / latency per call]")
    for r in cap.records:
        print(f"   {r.op:<28} {r.model:<22} {r.latency_ms:>8} ms  "
              f"tokens in/out/total = {r.prompt_tokens}/{r.output_tokens}/{r.total_tokens}")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
