Here is your **final, prioritized list of changes**, mapped directly to your existing files so you can execute them cleanly in order and measure accuracy after each phase.

---

## Phase 1: Immediate Bug Fixes (Do First — Highest Accuracy ROI)

1. **Fix Candidate Lookup Hub Bug (`core/ingest.py` → `_candidates`)**
   - **Remove `user_id`** from entity-name candidate matching (right now it grabs the 15 newest facts regardless of topic and completely starves `pgvector` search).
   - Run **pgvector + BM25 search first** (top 12–15 active facts), then union with non-hub entity matches.

2. **Remove Hard `sim >= 0.5` Threshold for Titan V2 (`db/queries.py`, `core/retrieval.py`)**
   - Drop `sim >= 0.5` on `fact_vec` and `ep_vec` — instead fetch `ORDER BY embedding <=> :q LIMIT 30` and let fusion/reranking score them.
   - Recalibrate `low_confidence` (or remove the gate completely — see #5 below).

3. **Shrink Chunk Size & Increase Read Token Budget (`core/session.py`, `core/retrieval.py`)**
   - Lower `CHUNK_TOKENS` from `1200` → **`350–450`** (roughly 2–4 turns per episode so embeddings stay sharp and the LLM doesn't drop secondary details).
   - Raise retrieval `token_budget` from `1000` → **`2500–3500`** and default fact `limit` from `10` → **`20`**.

4. **Fix `current` Mode Hiding Future Plans & Historical Queries (`db/queries.py`, `core/retrieval.py`)**
   - Remove `valid_from <= now` from `current` mode so upcoming/future plans aren't hidden.
   - Add historical/change intent detection (*"before"*, *"previously"*, *"used to"*, *"former"*, *"originally"*, *"how many"*, *"ever"*, *"changed"*, *"last summer"*, *"ago"*) → return **both active and superseded/closed facts** clearly labeled `[HISTORICAL, valid X -> Y]`.

5. **Always Include Top Raw Episodes Alongside Facts (`core/retrieval.py`, `prompts/extraction_system.md`)**
   - Stop hiding raw episodes behind `low_confidence < 0.65`. Always attach the **top 3–5 small raw episode chunks** (within your new 3000-token budget) alongside facts so detail & assistant-turn questions stop failing.
   - Update extraction prompt to also capture concrete assistant recommendations/commitments (`"Assistant recommended <X> to <user>"`) as `event` facts.

6. **Fix `caller_max_tier` & Remove Permanent Cardinality Locking (`api/memories.py`, `core/trust.py`, `core/predicates.py`, `core/ingest.py`)**
   - Raise default `caller_max_tier` from `30` → **`40`** (until auth middleware sets it per API key) so `user_chat` behavioral rules aren't silently blocked as `BLOCKED_INJECTION`.
   - Remove permanent first-write cardinality locking and single-slot auto-supersession for non-seed predicates. Rely on **fact-vs-fact NLI** (`ADD | CORROBORATE | SUPERSEDE | INVALIDATE`) with a deterministic **confidence gate (`>= 0.85` required to supersede/invalidate)** so dual citizenship, multiple properties, and multiple jobs don't overwrite each other.
   - Add **`INVALIDATE`** as a first-class operation for explicit endings (*"sold the house"*, *"quit Google"*) without needing a replacement value.

---

## Phase 2: Core Pipeline & Retrieval Upgrades (To Beat Zep)

7. **Upgrade Write Path to 2-Stage Split (`core/ingest.py`, `prompts/`)**
   - **Call 1 (Pure Extraction):** Given the 350–450 token chunk + previous context tail + `occurred_at`, extract atomic claims + ISO dates + `entity_tags` (no conflict reasoning yet → higher recall).
   - **Per-Claim SQL Fan-Out (0 LLM calls):** Batch-embed each extracted claim individually and fetch top-5 active candidate facts **per claim** (`pgvector` + BM25).
   - **Call 2 (Conditional Batched NLI Resolver):** Claims with no close match fast-path straight to `ADD`; claims with nearby candidates go into **one batched LLM call** to emit `ADD / CORROBORATE / SUPERSEDE / INVALIDATE`, then pass through your deterministic **Trust + Confidence Gate**.

8. **Simplify Graph Overhead / Add `entity_tags` Bridge (Optional Cleanup: `db/`, `core/retrieval.py`)**
   - Either keep your existing `entities` table *without* strict triple-squeezing, **or** drop the rigid triple graph in favor of atomic claims + a `GIN`-indexed `entity_tags TEXT[]` column for 1-query 2-hop expansion (`WHERE entity_tags && :tags_from_top_hits`).

9. **Add a Cross-Encoder Reranker (`core/retrieval.py`)**
   - Pull top 40 fused candidates (facts + raw chunks) from PostgreSQL and rerank them with **Bedrock Rerank (`amazon.rerank-v1:0` / `cohere.rerank-v3-5:0`)** or local **`BAAI/bge-reranker-v2-m3`** before packing the top 20 facts + top 5 episodes.

10. **Add a Lightweight LLM Query Planner & Query Date Anchor (`core/retrieval.py`)**
    - Use a tiny fast LLM call (~150ms) at read time to resolve natural temporal phrases (*"last summer"*, *"before I moved"*) into explicit `temporal_mode` (`current | historical_all | date_range`) + 2–3 sub-queries for multi-session aggregation questions.
    - Always inject **`Current Date: YYYY-MM-DD`** at the top of `context_block` (plus `occurred_at` on every fact/episode) so the answer LLM can do date math accurately.

11. **Parallelize Retrievers (`core/retrieval.py`)**
    - Run the independent PostgreSQL retrievers concurrently (using separate sessions from the pool or combined CTEs) to cut read latency.

---

## Phase 3: Model & Diagnostic Verification (Measure Every Gain)

12. **Add the 3-Stage Diagnostic Metric to Your Benchmark Script (`benchmarks/`)**
    - On every failed question (grouped by LongMemEval category), log:
      1. **In DB?** (If no → Extraction / Chunking bug)
      2. **In `context_block`?** (If in DB but not in context → Retrieval / Filter / Reranker bug)
      3. **In `context_block` but wrong answer?** (Reader LLM / Prompt / Date-formatting bug)

13. **A/B Test Your Models on 30–50 Questions (`core/llm.py`, `.env`)**
    - **Embeddings:** Benchmark Titan V2 vs. local **`BAAI/bge-m3`** (also 1024d — zero schema migration!) or **`gemini-embedding-001`** (`RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT`).
    - **Extractor & Reader LLMs:** Compare **`zai.glm-4.7`** vs. **`gemini-2.5-flash`** (native `response_schema`, no tool-choice schema pressure) or **Claude on Bedrock** on the exact same 30 questions.

---

### Recommended Execution Order
1. Ship **Phase 1 (#1–#6)** + **#12 (diagnostics)** first → re-run your benchmark. You should immediately see a major jump.
2. Ship **Phase 2 (#7, #9, #10)** one change at a time, recording the before/after score for each (great data for your README's *"What Broke & What I Changed"* table!).
3. Run **Phase 3 (#13)** to pick the highest-accuracy embedder + extractor + reader combo for your final published benchmark numbers.




First off: **the systems engineering in this repo is genuinely impressive.** Two-phase transactions, per-user advisory locks never held across LLM calls, trust-laundering prevention during unlearning, supersession-chain re-linking, lenient date parsing, and resumable batch state files—that's real production architecture.

Now for the honest part: **there are 6 concrete, silent accuracy killers baked directly into the pipeline you just described.** Fixing these alone will likely jump your benchmark score dramatically before you even touch prompts or models.

---

## Tier 1: The 6 Silent Accuracy Killers (Fix These First)

### 1. Your Candidate Lookup (`_candidates`) Never Runs Vector Search Once a User Has >15 Facts
Look at **§4 Step 2**:
> *"The regex pulls capitalized phrases from the text, **plus `user_id` itself**... Active facts where any matched entity is the subject or object are fetched, newest first... **If fewer than 15 were found**, the remainder comes from a pgvector cosine search."*

- Nearly **every** fact has `subject = user_id`.
- So matching `user_id` immediately returns the **15 newest facts regardless of topic**, filling `TOP_K = 15` completely.
- **Result:** Your `pgvector` candidate search **never runs at all** after the first 15 facts. Any fact from an earlier session is invisible during ingestion, so the LLM can never `SUPERSEDE` or `CORROBORATE` it—creating rampant duplicates and stale active facts.
- **Fix:** Exclude the hub (`user_id`) from entity-name candidate matching (just like you already excluded it in `graph_expand`!). Run **vector + BM25 search first** (top 10–15), then union with non-hub entity matches.

---

### 2. `sim >= 0.5` Cutoff Is Brutal for Titan Text Embeddings V2
Look at **§1** and **§7.2**:
- You're using **Amazon Titan Text Embeddings V2** (`1024d`) with a hard filter `sim >= 0.5` on `fact_vec` and `ep_vec`, and `low_confidence < 0.65`.
- Titan V2 produces noticeably **lower cosine similarities** than OpenAI or BGE-m3 on asymmetric question→fact pairs (relevant matches routinely score **`0.30–0.48`**!).
- **Result:** `fact_vec` and `ep_vec` are silently dropping valid hits before RRF even sees them.
- **Fix:** Remove the hard `sim >= 0.5` SQL filter (just take `ORDER BY embedding <=> :q LIMIT 30` and let RRF + a reranker score them), or calibrate thresholds against actual cosine distributions from your Titan V2 embeddings.

---

### 3. Your `CHUNK_TOKENS` (1200) Is Larger Than Your Read `token_budget` (1000)!
Look at **§5** vs **§7.5**:
- Episodes are chunked up to **`1200` tokens** (`MAX_EPISODE_TOKENS = 1800`).
- Retrieval `context_block` stops at **`token_budget = 1000`**.
- **Result:** Even when raw-episode fallback *does* trigger, a single 1200-token episode either **doesn't fit at all** or consumes the entire budget and pushes facts out!
- Plus, 1200-token chunks cause two other accuracy hits:
  1. **Lazy extraction:** Asking 1 LLM call to extract every detail from ~20 turns drops 30–50% of secondary facts.
  2. **Blurred episode embeddings:** 1 vector averaging 15–20 turns has terrible recall for a specific detail buried in turn 14.
- **Fix:** Shrink `CHUNK_TOKENS` to **`300–450` tokens** (roughly 2–4 turns per episode) and bump `token_budget` to **`2500–3500`** (Zep uses ~1.6k just for facts/entities, and modern models handle 3k effortlessly).

---

### 4. `current` Mode Hides BOTH Historical Context *and* Future Plans
Look at **§7.1**:
```sql
superseded_at IS NULL AND valid_from <= now AND (valid_to IS NULL OR valid_to > now OR category='event')
```
Two huge classes of questions fail immediately in `current` mode:
- **Future plans get hidden:** User says *"I'm flying to Tokyo next month"* → `valid_from` is in the future → `valid_from <= now` **filters it out** when the user asks *"What trips do I have coming up?"*
- **Relative historical questions get hidden:** User asks *"Where did I live before Porto?"*, *"What job did I have previously?"*, or *"How many cities have I lived in?"* Because there's no explicit `"in 2023"` year string in the query, `analyze()` stays in `current` mode (`superseded_at IS NULL`), **hiding Lisbon and Berlin completely**.
- **Fix:**
  1. Drop `valid_from <= now` in `current` mode (future scheduled facts are *currently true plans*!).
  2. Detect historical/change intent keywords (*"before"*, *"previously"*, *"used to"*, *"former"*, *"originally"*, *"how many"*, *"ever"*, *"changed"*, *"last summer"*, *"ago"*) → **include superseded/closed facts** (clearly labeled `[HISTORICAL, valid X -> Y]`) instead of hiding them in SQL!

---

### 5. Assistant Turns Are Ignored at Write Time *and* Rarely Retrieved at Read Time
Look at **§4 Step 3** and **§7.4**:
- Prompt says: *"Assistant turns are context unless the user adopts them."*
- Retrieval says: *Only include raw episodes if `best_fact_similarity < 0.65`.*
- **Result:** On benchmarks like LongMemEval (`single-session-assistant` — where Zep *already* dropped `-17.7%`), if the user asks *"What book/restaurant did you recommend to me?"*, it was never extracted as a fact, and if any loosely related user fact scores `>= 0.65`, **zero raw episodes are returned**, guaranteeing a wrong answer.
- **Fix:**
  1. **Always include top-3 to top-5 small raw episode chunks (300–400 tokens each) alongside facts** — don't gate raw episodes behind `< 0.65`! Treat facts as the structured timeline + state-update truth, and raw chunks as the lossless safety net.
  2. Also extract concrete assistant recommendations/commitments as `fact_category = 'event'` (e.g., `"Assistant recommended <X> to Asha"`).

---

### 6. `caller_max_tier = 30` + Permanent First-Write Cardinality Locking
- **Trust bug (§2 + §12 #8):** `user_chat` is capped at `30`, but `behavioral_rule` requires `40` → **every user preference/instruction classified as `behavioral_rule` is silently dropped as `BLOCKED_INJECTION`!** Set `caller_max_tier = 40` for local/benchmark runs (or `default=40` until auth middleware overrides it).
- **Cardinality lock bug (§4.1 + §12 #3):** Permanently locking a predicate's cardinality from the **very first time** the LLM labels it is a ticking time bomb. One wrong `single` on `VISITED`, `OWNS`, or `PROJECTS` makes your single-slot safety net silently **supersede and hide** all prior items in `current` mode! Drop the single-slot auto-supersede for non-seed predicates (only supersede when the LLM explicitly outputs `SUPERSEDE` with `confidence >= 0.85`).

---

## Tier 2: High-ROI Upgrades to Push Accuracy Past Zep

Once Tier 1 is fixed, these 4 upgrades will push you from "decent" to genuinely SOTA:

1. **Add a Cross-Encoder Reranker (Huge accuracy jump, low effort):**
   RRF only fuses ranks—it doesn't actually read the query + fact together. Zep's paper specifically uses **BGE-m3 reranking** over the top-30 candidates before taking top-K.
   - You can use **Bedrock Rerank (`amazon.rerank-v1:0` or `cohere.rerank-v3-5:0`)** since you're already on Bedrock, or local `BAAI/bge-reranker-v2-m3`.
   - Pull top 40 candidates (facts + small episode chunks) → cross-encoder rerank → take top **20 facts + top 5 episode chunks** (`limit=20` instead of `10`, matching Zep!).

2. **Switch to the 2-Stage Write Pipeline (Better Extraction Recall + True Per-Claim Conflict Lookup):**
   - Right now you extract facts and resolve conflicts in 1 call against a single chunk-level candidate list.
   - Splitting into **Call 1 (Pure Extraction on a 350-token chunk)** → **Per-Claim `pgvector` + BM25 Lookup** → **Call 2 (Batched NLI only for claims with nearby matches)** fixes both lazy extraction *and* multi-topic candidate blindness.

3. **Include `occurred_at` AND Turn Dates on Every Retrieved Fact & Episode:**
   - In your `context_block`, make sure the reader LLM sees **today's query date** (`Current Date: YYYY-MM-DD`) plus each fact's `valid_from -> valid_to` *and* `occurred_at`. Without the query anchor date, the reader LLM fails temporal arithmetic questions (*"How many months ago did I..."*).

4. **Upgrade Embeddings (Optional but Measurable):**
   - Titan V2 is symmetric (no query/document asymmetry, as you noted in §12 #11). Testing `BAAI/bge-m3` locally (free, 1024d — exact same vector dimension as your current schema!) or `gemini-embedding-001` (`RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT`) is a zero-migration swap that often adds **+5–10% Recall@20**.

---

## Tier 3: How to Measure Where Every Lost Point Is Going

Since you're obsessed with accuracy, **never tune blind**. Add a 3-number diagnostic to your benchmark script broken down by LongMemEval category (`single-session-user`, `single-session-assistant`, `single-session-preference`, `knowledge-update`, `temporal-reasoning`, `multi-session`):

1. **Retrieval Recall@K (Oracle Check):** Is the ground-truth answer *present anywhere* in your returned `context_block`?
   - If **NO** → check if it exists in `facts` (if not, **Write/Extraction bug**; if yes, **Retrieval/Filter bug**).
   - If **YES** → it's a **Reader Prompt / Context Formatting bug** (e.g., missing query date, contradictory facts both shown, or weak reader model).

If you run that breakdown on just **50–100 questions**, you will immediately see which exact stage is eating your accuracy—and I bet 70%+ of your current errors trace straight back to **Tier 1 bugs #1–#6**.

If you want to share your current accuracy breakdown by category (or what benchmark you're testing on), I can tell you *exactly* which of these to fix first!