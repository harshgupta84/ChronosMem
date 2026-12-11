"""LongMemEval runner (Plan.md 8, Suite 1 + Suite 2): systems compared under the SAME answer
model and the SAME judge.

Systems
  full     full-context stuffing: every haystack session in the prompt (upper bound)
  rag      plain vector RAG over raw conversation rounds (user turn + assistant reply)
  chronos  ChronosMem: haystack loaded through the batch loader, then /search context block

Judge: LongMemEval's official answer-check prompts (src/evaluation/evaluate_qa.py), per
question type, with the abstention prompt for *_abs questions.

Provider (--provider, default settings.llm_provider): every model call in the run (ChronosMem
ingest, the answer model and the judge) goes to the same provider, so the three systems stay
comparable. gemini uses GEMINI_MODEL; bedrock uses BEDROCK_MODEL (e.g. Nova 2 Lite).
Embeddings (ChronosMem and the RAG baseline) follow EMBEDDING_PROVIDER: Titan V2 on bedrock,
else Gemini.

Phases are cached in --out, so an interrupted run resumes:
  selection.json -> load.state.jsonl (ChronosMem ingest) -> answers.jsonl -> judged.jsonl
  -> summary.json / summary.md

    docker compose run --rm test python benchmarks/run_longmemeval.py \
        --data data/longmemeval/longmemeval_s_cleaned.json --out benchmarks/results/pilot \
        --types knowledge-update,temporal-reasoning,multi-session --per-type 10

    # same, on Bedrock (results default to benchmarks/results/pilot-bedrock)
    docker compose run --rm test python benchmarks/run_longmemeval.py --provider bedrock
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from chronos_mem.config import settings
from chronos_mem.core.batch import load
from chronos_mem.core.llm import (
    BedrockLLMClient,
    GeminiLLMClient,
    LLMClient,
    get_embedder,
    metered,
)
from chronos_mem.core.retrieval import SearchRequest, search
from chronos_mem.db.session import SessionLocal

log = logging.getLogger("lme")
TENANT = "lme"
AGENT = "loader"

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


def lme_date(s: str) -> datetime:
    """'2023/05/20 (Sat) 02:21' -> aware UTC datetime."""
    return datetime.strptime(re.sub(r"\s*\(\w+\)", "", s), "%Y/%m/%d %H:%M").replace(
        tzinfo=timezone.utc)


def select(data: list[dict], types: list[str], per_type: int, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    out = []
    for t in types:
        pool = sorted((q for q in data if q["question_type"] == t), key=lambda q: q["question_id"])
        out += rnd.sample(pool, min(per_type, len(pool)))
    return out


def sessions_of(q: dict) -> list[tuple[datetime, str, list[dict]]]:
    rows = [(lme_date(d), sid, turns) for d, sid, turns in
            zip(q["haystack_dates"], q["haystack_session_ids"], q["haystack_sessions"])]
    return sorted(rows, key=lambda r: r[0])


def records_for(q: dict) -> list[dict]:
    """One ChronosMem user per question (each question has its own haystack)."""
    return [{"id": f"{q['question_id']}:{sid}", "tenant_id": TENANT, "user_id": q["question_id"],
             "agent_id": AGENT, "source_type": "user_chat", "session_date": d.isoformat(),
             "session_uri": f"lme:{q['question_id']}:{sid}",
             "turns": [{"role": t["role"], "content": t["content"]} for t in turns
                       if t["content"].strip()]}
            for d, sid, turns in sessions_of(q)]


# --------------------------------------------------------------------------- #
# Answering (identical prompt for every system; only MEMORY differs)
# --------------------------------------------------------------------------- #


class Answer(BaseModel):
    reasoning: str
    answer: str
    insufficient_information: bool


ANSWER_SYSTEM = (
    "You are a helpful assistant with memory of earlier conversations with the user. "
    "Answer the user's question using ONLY the MEMORY provided. Dates matter: use the date "
    "of each item and today's date for anything time-related (durations, order, 'how long "
    "ago', the most recent value). If several values were stated over time, the latest one "
    "is current unless the question asks about the past. If the memory does not contain "
    "the information, say so and set insufficient_information to true. Keep the answer "
    "short and direct."
)


def answer_prompt(q: dict, memory: str) -> str:
    return (f"Today's date: {q['question_date']}\n\nMEMORY:\n{memory or '(empty)'}\n\n"
            f"QUESTION: {q['question']}")


def memory_full(q: dict) -> str:
    parts = []
    for d, _, turns in sessions_of(q):
        body = "\n".join(f"[{t['role']}]: {t['content']}" for t in turns)
        parts.append(f"### Session on {d:%Y-%m-%d %H:%M}\n{body}")
    return "\n\n".join(parts)


RAG_K = 10
RAG_CHARS = 6000  # keep each round under the embedding input window


def rag_rounds(q: dict) -> list[tuple[datetime, str]]:
    rounds = []
    for d, _, turns in sessions_of(q):
        i = 0
        while i < len(turns):
            chunk = [turns[i]]
            if turns[i]["role"] == "user" and i + 1 < len(turns) and \
                    turns[i + 1]["role"] == "assistant":
                chunk.append(turns[i + 1])
                i += 1
            i += 1
            text_ = "\n".join(f"[{t['role']}]: {t['content']}" for t in chunk)[:RAG_CHARS]
            if text_.strip():
                rounds.append((d, text_))
    return rounds


async def memory_rag(q: dict, llm: LLMClient) -> str:
    rounds = rag_rounds(q)
    docs = await llm.embed_documents([r[1] for r in rounds])
    qv = await llm.embed_query(q["question"])
    scored = sorted(range(len(rounds)),
                    key=lambda i: -sum(a * b for a, b in zip(docs[i], qv)))[:RAG_K]
    top = sorted(scored, key=lambda i: rounds[i][0])  # chronological, like the other systems
    return "\n\n".join(f"### {rounds[i][0]:%Y-%m-%d %H:%M}\n{rounds[i][1]}" for i in top)


async def memory_chronos(q: dict, llm: LLMClient, budget: int) -> tuple[str, float, dict]:
    async with SessionLocal() as session:
        t0 = time.perf_counter()
        res = await search(session, SearchRequest(
            tenant_id=TENANT, user_id=q["question_id"], agent_id=AGENT, query=q["question"],
            token_budget=budget, limit=30), llm, now=lme_date(q["question_date"]))
        ms = (time.perf_counter() - t0) * 1000
    return res.context_block, ms, res.diagnostics


# --------------------------------------------------------------------------- #
# Judge (official LongMemEval prompts)
# --------------------------------------------------------------------------- #

_BASE = ("I will give you a question, a correct answer, and a response from a model. Please "
         "answer yes if the response contains the correct answer. Otherwise, answer no. If the "
         "response is equivalent to the correct answer or contains all the intermediate steps "
         "to get the correct answer, you should also answer yes. If the response only contains "
         "a subset of the information required by the answer, answer no. ")
_TAIL = ("\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model "
         "response correct? Answer yes or no only.")
JUDGE = {
    "single-session-user": _BASE + _TAIL,
    "single-session-assistant": _BASE + _TAIL,
    "multi-session": _BASE + _TAIL,
    "temporal-reasoning": _BASE + (
        "In addition, do not penalize off-by-one errors for the number of days. If the "
        "question asks for the number of days/weeks/months, etc., and the model makes "
        "off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's "
        "response is still correct. ") + _TAIL,
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. Please "
        "answer yes if the response contains the correct answer. Otherwise, answer no. If the "
        "response contains some previous information along with an updated answer, the "
        "response should be considered as correct as long as the updated answer is the "
        "required answer.") + _TAIL,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a "
        "response from a model. Please answer yes if the response satisfies the desired "
        "response. Otherwise, answer no. The model does not need to reflect all the points in "
        "the rubric. The response is correct as long as it recalls and utilizes the user's "
        "personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: "
        "{}\n\nIs the model response correct? Answer yes or no only."),
}
JUDGE_ABS = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. The "
    "model could say that the information is incomplete, or some other information is given "
    "but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: "
    "{}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no "
    "only.")


class Verdict(BaseModel):
    verdict: str  # "yes" | "no"


def judge_prompt(q: dict, response: str) -> str:
    abstention = q["question_id"].endswith("_abs")
    tpl = JUDGE_ABS if abstention else JUDGE[q["question_type"]]
    return tpl.format(q["question"], q["answer"], response)


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #


def read_jsonl(p: Path) -> dict[str, dict]:
    if not p.exists():
        return {}
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return {r["key"]: r for r in rows}


def append(p: Path, row: dict) -> None:
    with p.open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


PROVIDER = "gemini"  # set from --provider in main()
_embedder: LLMClient | None = None


def default_model(provider: str) -> str:
    return settings.bedrock_model if provider == "bedrock" else settings.gemini_model


def embedding_model() -> str:
    return settings.bedrock_embedding_model if settings.embedding_provider == "bedrock" \
        else settings.gemini_embedding_model


def embedder() -> LLMClient:
    """One embedding client for the whole run, so its pacing and rate-limit cooldown are
    shared by the loader, RAG and ChronosMem search."""
    global _embedder
    if _embedder is None:
        _embedder = get_embedder(max_attempts=8)
    return _embedder


def client(model: str, max_attempts: int = 8) -> LLMClient:
    if PROVIDER == "bedrock":
        return BedrockLLMClient.from_settings(embedder=embedder(), model=model,
                                              max_attempts=max_attempts)
    base = GeminiLLMClient.from_settings()
    return GeminiLLMClient(base._client, model, settings.gemini_embedding_model,
                           settings.embedding_dimensions, max_attempts=max_attempts,
                           rpm=settings.gemini_rpm, embed_rpm=settings.gemini_embed_rpm)


async def phase_load(qs: list[dict], out: Path, users_parallel: int) -> dict:
    records = [r for q in qs for r in records_for(q)]
    log.warning("loading %d sessions for %d questions into ChronosMem", len(records), len(qs))
    report = await load(records, client(default_model(PROVIDER)), users_parallel=users_parallel,
                        state_path=out / "load.state.jsonl", progress_every=50)
    return report.summary()


async def phase_answer(qs, systems, out, parallel, budget) -> None:
    path = out / "answers.jsonl"
    done = read_jsonl(path)
    llm = client(default_model(PROVIDER))
    sem = asyncio.Semaphore(parallel)

    async def one(system: str, q: dict) -> None:
        key = f"{system}:{q['question_id']}"
        if key in done:
            return
        async with sem:
            extra: dict = {}
            try:
                if system == "full":
                    memory = memory_full(q)
                elif system == "rag":
                    memory = await memory_rag(q, llm)
                else:
                    memory, ms, diag = await memory_chronos(q, llm, budget)
                    extra = {"search_ms": round(ms, 1), "diagnostics": diag}
                with metered() as m:
                    ans = await llm.generate_structured(answer_prompt(q, memory), Answer,
                                                        system_instruction=ANSWER_SYSTEM)
                usage = m.summary()
                append(path, {"key": key, "system": system, "qid": q["question_id"],
                              "answer": ans.answer, "reasoning": ans.reasoning,
                              "insufficient": ans.insufficient_information,
                              "prompt_tokens": usage.get("prompt_tokens"),
                              "memory_chars": len(memory), **extra})
            except Exception as exc:  # noqa: BLE001 - record and continue
                log.warning("answer %s failed: %s", key, exc)

    await asyncio.gather(*(one(s, q) for s in systems for q in qs))


async def phase_judge(qs, out, parallel, judge_model) -> None:
    answers = read_jsonl(out / "answers.jsonl")
    path = out / "judged.jsonl"
    done = read_jsonl(path)
    by_id = {q["question_id"]: q for q in qs}
    judge = client(judge_model)
    sem = asyncio.Semaphore(parallel)

    async def one(a: dict) -> None:
        if a["key"] in done or a["qid"] not in by_id:
            return
        async with sem:
            try:
                v = await judge.generate_structured(judge_prompt(by_id[a["qid"]], a["answer"]),
                                                    Verdict)
                append(path, {"key": a["key"], "correct": "yes" in v.verdict.lower()})
            except Exception as exc:  # noqa: BLE001
                log.warning("judge %s failed: %s", a["key"], exc)

    await asyncio.gather(*(one(a) for a in answers.values()))


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, math.ceil(p / 100 * len(xs)) - 1)], 1)


def summarize(qs, systems, out, load_report) -> dict:
    answers = read_jsonl(out / "answers.jsonl")
    judged = read_jsonl(out / "judged.jsonl")
    types = sorted({q["question_type"] for q in qs})
    res: dict = {"questions": len(qs), "systems": {}}
    for s in systems:
        rows = [(q, answers.get(f"{s}:{q['question_id']}"), judged.get(f"{s}:{q['question_id']}"))
                for q in qs]
        graded = [(q, a, j) for q, a, j in rows if a and j]
        acc = lambda sub: round(100 * sum(j["correct"] for _, _, j in sub) / len(sub), 1) \
            if sub else None  # noqa: E731
        answerable = [(q, a, j) for q, a, j in graded if not q["question_id"].endswith("_abs")]
        res["systems"][s] = {
            "graded": len(graded),
            "accuracy": acc(graded),
            "by_type": {t: acc([x for x in graded if x[0]["question_type"] == t]) for t in types},
            "abstention_accuracy": acc([x for x in graded if x[0]["question_id"].endswith("_abs")]),
            "false_abstention_rate": round(100 * sum(a["insufficient"] for _, a, _ in answerable)
                                           / len(answerable), 1) if answerable else None,
            "avg_prompt_tokens": round(statistics.mean(
                a["prompt_tokens"] for _, a, _ in graded if a.get("prompt_tokens"))) if graded
            else None,
        }
        if s == "chronos":
            ms = [a["search_ms"] for _, a, _ in graded if a.get("search_ms")]
            res["systems"][s]["search_ms_p50"] = pct(ms, 50)
            res["systems"][s]["search_ms_p95"] = pct(ms, 95)
    state = read_jsonl(out / "load.state.jsonl")
    m = [r["metrics"] for r in state.values() if r.get("metrics")]
    if m:
        res["write_tax"] = {
            "episodes": len(m),
            "llm_calls_per_episode": round(sum(x.get("llm_calls") or 0 for x in m) / len(m), 3),
            "tokens_per_episode": round(sum(x.get("total_tokens") or 0 for x in m) / len(m)),
            "cached_input_share_pct": round(100 * sum(x.get("cache_read_tokens") or 0 for x in m)
                                            / max(1, sum((x.get("prompt_tokens") or 0)
                                                         + (x.get("cache_read_tokens") or 0)
                                                         + (x.get("cache_write_tokens") or 0)
                                                         for x in m)), 1),
            "ingest_ms_p50": pct([x["total_ms"] for x in m], 50),
            "ingest_ms_p95": pct([x["total_ms"] for x in m], 95),
            "failed": sum(r["status"] == "failed" for r in state.values()),
        }
    res["load_report"] = load_report
    return res


def markdown(res: dict) -> str:
    systems = list(res["systems"])
    types = sorted({t for s in res["systems"].values() for t in s["by_type"]})
    head = "| metric | " + " | ".join(systems) + " |\n|---|" + "---|" * len(systems)
    rows = [("accuracy (%)", "accuracy")] + [(f"  {t}", ("by_type", t)) for t in types] + [
        ("abstention accuracy (%)", "abstention_accuracy"),
        ("false abstention (%)", "false_abstention_rate"),
        ("avg answer prompt tokens", "avg_prompt_tokens")]
    lines = [head]
    for label, k in rows:
        vals = [(res["systems"][s][k[0]].get(k[1]) if isinstance(k, tuple)
                 else res["systems"][s].get(k)) for s in systems]
        lines.append(f"| {label} | " + " | ".join("-" if v is None else str(v) for v in vals)
                     + " |")
    run = res.get("run", {})
    md = f"# LongMemEval pilot ({res['questions']} questions)\n\n"
    if run:
        md += (f"provider: {run['provider']} · answer/extract model: {run['model']} · "
               f"judge: {run['judge_model']} · embeddings: {run['embedding_model']}\n\n")
    md += "\n".join(lines)
    if "write_tax" in res:
        md += "\n\n## ChronosMem write tax\n\n" + "\n".join(
            f"- {k}: {v}" for k, v in res["write_tax"].items())
    if "chronos" in res["systems"]:
        c = res["systems"]["chronos"]
        md += f"\n- search ms p50 / p95: {c.get('search_ms_p50')} / {c.get('search_ms_p95')}"
    return md + "\n"


async def main_async(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel_path = out / "selection.json"
    data = json.loads(Path(a.data).read_text())
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        if sel.get("provider", "gemini") != PROVIDER:
            sys.exit(f"{out} holds a {sel.get('provider', 'gemini')} run; use another --out")
        ids = sel["question_ids"]
        qs = [q for q in data if q["question_id"] in set(ids)]
    else:
        qs = select(data, a.types.split(","), a.per_type, a.seed)
        sel_path.write_text(json.dumps({"seed": a.seed, "types": a.types, "per_type": a.per_type,
                                        "provider": PROVIDER, "model": default_model(PROVIDER),
                                        "judge_model": a.judge_model,
                                        "embedding_model": embedding_model(),
                                        "question_ids": [q["question_id"] for q in qs]}, indent=1))
    del data
    systems = a.systems.split(",")
    log.warning("%d questions, systems=%s", len(qs), systems)
    load_report = {}
    if "chronos" in systems and not a.skip_load:
        load_report = await phase_load(qs, out, a.users_parallel)
        log.warning("load: %s", {k: v for k, v in load_report.items() if k != "failures"})
    await phase_answer(qs, systems, out, a.parallel, a.budget)
    await phase_judge(qs, out, a.parallel, a.judge_model)
    res = summarize(qs, systems, out, load_report)
    res["run"] = {"provider": PROVIDER, "model": default_model(PROVIDER),
                  "judge_model": a.judge_model, "embedding_model": embedding_model()}
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "summary.md").write_text(markdown(res))
    print(markdown(res))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/longmemeval/longmemeval_s_cleaned.json")
    ap.add_argument("--provider", choices=["gemini", "bedrock"], default=settings.llm_provider)
    ap.add_argument("--out", help="results dir (default benchmarks/results/pilot[-bedrock])")
    ap.add_argument("--types", default="knowledge-update,temporal-reasoning,multi-session")
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--systems", default="full,rag,chronos")
    ap.add_argument("--users-parallel", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=6, help="concurrent answer/judge calls")
    ap.add_argument("--budget", type=int, default=2000, help="ChronosMem context token budget")
    ap.add_argument("--judge-model", help="default: the provider's model")
    ap.add_argument("--skip-load", action="store_true")
    a = ap.parse_args()
    global PROVIDER
    PROVIDER = a.provider
    a.judge_model = a.judge_model or default_model(PROVIDER)
    a.out = a.out or ("benchmarks/results/pilot-bedrock" if PROVIDER == "bedrock"
                      else "benchmarks/results/pilot")
    if settings.embedding_provider == "bedrock" and PROVIDER != "bedrock":
        sys.exit("EMBEDDING_PROVIDER=bedrock needs --provider bedrock")
    if PROVIDER == "bedrock":  # small new-account Bedrock quota: don't stampede it
        a.users_parallel = min(a.users_parallel, 2)
        a.parallel = min(a.parallel, 2)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("chronos_mem").setLevel(logging.ERROR)
    logging.getLogger("chronos_mem.core.batch").setLevel(logging.WARNING)
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
