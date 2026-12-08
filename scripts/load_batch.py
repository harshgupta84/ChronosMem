"""Bulk-load a JSONL dataset into ChronosMem (see chronos_mem/core/batch.py for the format).

    docker compose run --rm -v "$PWD/data:/data" test \
        python scripts/load_batch.py --input /data/set.jsonl --state /data/set.state.jsonl \
        --users-parallel 4 --rpm 300 --embed-rpm 1000

With LLM_PROVIDER=bedrock, --rpm paces the Bedrock Converse calls (extraction) and
--embed-rpm paces the embedding calls (Titan with EMBEDDING_PROVIDER=bedrock, else Gemini). Nova on a new AWS account has a small quota:
set --rpm just under it and keep --users-parallel low; throttles are retried with a shared
cooldown, and an interrupted run resumes from --state.

Rerunning with the same --state resumes: finished units are skipped, failed ones are
re-extracted (their raw episodes are already stored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from chronos_mem.config import settings
from chronos_mem.core.batch import load, read_jsonl
from chronos_mem.core.llm import BedrockLLMClient, GeminiLLMClient, get_embedder, get_llm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--state", type=Path, help="resume file (default: <input>.state.jsonl)")
    ap.add_argument("--users-parallel", type=int, default=4)
    bedrock = settings.llm_provider == "bedrock"
    ap.add_argument("--rpm", type=int,
                    default=settings.bedrock_rpm if bedrock else settings.gemini_rpm,
                    help="generate calls per minute (0 = unpaced)")
    ap.add_argument("--embed-rpm", type=int, default=settings.bedrock_embed_rpm
                    if settings.embedding_provider == "bedrock" else settings.gemini_embed_rpm)
    ap.add_argument("--max-attempts", type=int, default=max(
        8, settings.bedrock_max_attempts if bedrock else settings.gemini_max_attempts))
    ap.add_argument("--keep-order", action="store_true",
                    help="file order per user instead of time order")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")

    if get_llm() is None:
        print("no Gemini credentials configured", file=sys.stderr)
        return 2
    if bedrock:
        embedder = get_embedder(max_attempts=a.max_attempts, embed_rpm=a.embed_rpm)
        llm = BedrockLLMClient.from_settings(embedder=embedder, max_attempts=a.max_attempts,
                                             rpm=a.rpm)
    else:
        llm = GeminiLLMClient.from_settings(max_attempts=a.max_attempts, rpm=a.rpm,
                                            embed_rpm=a.embed_rpm)
    print(f"provider={settings.llm_provider} embeddings={settings.embedding_provider} "
          f"rpm={a.rpm} embed_rpm={a.embed_rpm}",
          file=sys.stderr)
    state = a.state or a.input.with_suffix(".state.jsonl")
    report = asyncio.run(load(read_jsonl(a.input), llm, users_parallel=a.users_parallel,
                              state_path=state))
    print(json.dumps(report.summary(), indent=2, default=str))
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
