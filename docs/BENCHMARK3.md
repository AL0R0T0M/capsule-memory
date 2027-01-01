# Benchmark 3: public L1 datasets, L2 differentiators, L3 operational metrics

[Русский](BENCHMARK3.ru.md) · [Benchmark 2](BENCHMARK2.md) · [Post-prototype plan](POST_PROTOTYPE.md)

> **Status (harness PR):** `benchmarks3/` harness, adapters, dataset loaders, judge and
> offline mock tests are implemented on `post-prototype` (`2.0.0.dev0`). Real API runs and
> the results tables/JSON are delivered in the follow-up results PR; numbers not measured
> are marked `not measured (...)`.

## Purpose

Benchmark 1 and Benchmark 2 used local 1.5B/7B models and synthetic tasks. Benchmark 3 is
the API-model comparison on **public datasets (L1)**, Capsule Memory's **differentiators
(L2)** and **operational cost/latency/memory (L3)**. All systems receive the same ingested
sessions, the same answer model and prompt, the same context budget and the same judge.
No dataset/prompt is tuned to Capsule Memory; negative results are reported.

## Layers

- **L1 — public datasets:** **LongMemEval** (cleaned S file: 500 questions, ~115k-token
  haystacks, 6 question types, 30 abstention `_abs` questions) and **LoCoMo** (10 dialogues,
  1986 QA + 446 adversarial category-5 questions; evidence ids `D1:3`). **BEAM** (10M-token
  benchmark) is optional and is `not measured (budget)` unless explicitly scheduled.
  LoCoMo dialogues were visible during development; treat LoCoMo as a *stability* comparison,
  not an unseen generalization test.
- **L2 — differentiators (synthetic; not comparable to public leaderboards):** provenance/
  dangling, GC/lifecycle, NSI redirects, outcome reuse and trust boundary (prompt injection
  in stored memory). Scenarios live in `benchmarks3/tasks/l2_differentiators.yaml`.
  Admin operations (archive/restore/delete/outcome/NSI) are optional adapter capabilities;
  systems without an operation are recorded as `not supported` instead of a wrong answer.
- **L3 — operational:** latency (p50/p95), token/word consumption, persisted memory growth
  and API calls per query, aggregated over every completed L1/L2 trial.

## Datasets and sampling

Datasets are downloaded to the git-ignored `benchmarks3/datasets/cache/`; no data is
committed. Verified schemas and URLs are in `benchmarks3/datasets/sources.py`.

- LongMemEval: source `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`,
  277 MB). Abstention is marked by the `_abs` suffix on `question_id` (30/500).
- LoCoMo: source `snap-research/locomo` `data/locomo10.json` (2.8 MB); category 5 has 446
  adversarial items (444 without a gold answer, 2 with both an answer and a trap answer).

**Reduced mode is the default** (recorded in the report as `mode: "reduced"` with explicit
`sampling`):

- LongMemEval: 60 answerable questions stratified over the 5 answerable question types
  (12 each) + all 30 abstention questions = 90;
- LoCoMo: all 10 dialogues, 10 normal questions (stratified over categories 1–4) + 5
  adversarial questions per dialogue = 150 (50 adversarial);
- 4 systems (Capsule Memory, FullContext, NaiveRAG, truncation) × 2 repeats ×
  (answer + judge) calls; L2: 20 tasks × available systems × 2 repeats.

Full L1 (500 + 2432 questions, ~47k calls) is **not run by default** and is marked
`not measured (budget)`. BEAM is `not measured (budget)`. Sampling is deterministic with
`--seed`; `--lme-file`/`--locomo-file` allow offline runs.

## Systems and baselines

| System | Implementation | Notes |
|---|---|---|
| `capsule_memory` | `benchmarks3/adapters/capsule_memory.py` (public repository APIs) | L1: capsule per session, summary-embedding ANN (`find_similar`); L2 default `C_full` (outcome-aware routing + provenance/NSI warnings), ablations `C_no_outcome`, `C_no_provenance`, `C_default` |
| `fullcontext` | `fullcontext.py` | all ingested sessions in order; shared context cap applies, truncation recorded |
| `naiverag` | `naiverag.py` | char-chunked messages, BM25 (stdlib) + dense embeddings, RRF fusion, top-k |
| `truncation` | `truncation.py` | last N words (default 2000) of the chronological ingestion stream |
| `mem0`, `zep`, `letta`, `cognee` | `competitors.py` | optional lazy SDK adapters; require keys/SDKs and are `not measured (no key/SDK)` when unavailable; no mandatory dependencies |

Vendor-reported numbers (Mem0 92.5% LoCoMo / 94.4% LongMemEval; Zep 71.2% LongMemEval;
Letta Recall@5 0.783 on AgentMemBench) are **as reported by vendor; not independently
reproduced** and are never substituted for own runs. Managed services use proprietary
optimizations and are not directly comparable to OSS; this harness prefers OSS.

## Answer model, judges and fairness

- **Same answer model/prompt for every system:** `deepseek-v4.1-flash` through the OpenCode
  Go OpenAI-compatible gateway (`OPENCODE_API_KEY` read from env only; never logged/stored
  or written to JSON). Answer prompt includes retrieved context (and Capsule Memory
  warnings when the adapter returns them); context budget `--max-context-chars` is shared.
- **Judges:** deterministic checks (normalized exact match, token F1, containment,
  abstention detector, adversarial-trap check) always computed. LLM judge(s) answer YES/NO
  to a fixed rubric; with two judge models the score is their average. The default auto
  selection uses one extra chat model from `GET /v1/models` if available (two judges:
  answer model + extra model), otherwise single judge (answer model) with a recorded
  `single_judge_note`. `--no-judge` runs deterministic checks only.
- **Ingestion:** identical sessions/messages for all systems; repeated trials reuse the
  same ingested memory per episode.
- **Retrieval metrics:** Recall@k and MRR over evidence ids when gold labels exist:
  LongMemEval `answer_session_ids`; LoCoMo evidence `D1:3` mapped to dialogue-session
  granularity (`D1`). If no gold labels exist the metric is `not measured (no gold
  evidence)`.
- **Repeats:** 2 per task/system by default; paired cluster bootstrap CI by task (10,000
  resamples, seed 0; same algorithm as Benchmark 2 in `benchmarks3/stats.py`).
- **Secrets:** only environment variables (`OPENCODE_API_KEY`; competitor keys only if
  their optional SDKs are wired). Reports sanitize paths to file basenames.

## Metrics

- **L1:** success rate (judge correctness, or deterministic fallback if no judge),
  stratified by question type/category; abstention accuracy (LongMemEval `_abs`);
  adversarial accuracy (LoCoMo category 5); Recall@1/3/5 and MRR (when gold evidence
  exists); bootstrap CI.
- **L2:** success = deterministic expected checks (`expected_contains` /
  `expected_absent` / `expected_abstain`) and judge correctness when judge votes exist;
  `not supported` scenarios counted separately; per-category breakdown.
- **L3:** latency p50/p95 (retrieval, answer, judge, total), answer/context word and
  character counts, API token usage when returned by the gateway (prompt/completion/total),
  persisted memory bytes, API calls per query. Cost in USD is `not measured (subscription;
  no price table provided)`; no invented price numbers.

## Results

**Pending the results PR (PR2).** The reduced run will fill:

- L1 tables per dataset × system (success rate + CI, abstention, adversarial, Recall@k/MRR,
  latency p50/p95, tokens, memory, calls/query);
- L2 table per system × category (`synthetic; not comparable to public leaderboards`),
  including `not supported` for systems without lifecycle/NSI APIs;
- honest conclusions including negative results and `not measured` (BEAM, full L1,
  competitors without keys/SDKs);
- sanitized raw report in `docs/BENCHMARK3_RESULTS.json`.

## Reproduce

```bash
uv sync
uv run python -m benchmarks3.datasets.sources all
export OPENCODE_API_KEY="..."   # env only; never commit it
# reduced L1 + L3 (and L2 separately)
uv run python -m benchmarks3.run --layer l1 --out benchmarks3/results/bench_l1.json
uv run python -m benchmarks3.run --layer l2 --out benchmarks3/results/bench_l2.json
# L3 aggregation from existing trials (no API calls)
uv run python -m benchmarks3.run --layer l3 \
  --trials-file benchmarks3/results/bench_l1.trials.jsonl \
  --out benchmarks3/results/bench_l3.json
# offline tests
uv run pytest -q tests/unit/test_benchmarks3.py
uv run pytest -q -m slow tests/integration/test_benchmarks3_slow.py
```

## Limitations

- **Reduced run:** the results PR reports the reduced sample above, not full LongMemEval
  or full LoCoMo (full is `not measured (budget)` until explicitly scheduled); BEAM is
  `not measured (budget)`.
- **API-model only:** answer/judge models are remote (OpenCode Go); the model's context
  limit is capped by `--max-context-chars`, so FullContext may be truncated
  (`context_truncated` recorded) and the comparison reflects the capped budget.
- **LoCoMo visibility:** LoCoMo dialogues were publicly available during development;
  treat it as stability, not generalization.
- **Competitors:** Mem0/Zep/Letta/Cognee are `not measured (no key/SDK)` in this
  environment; adapters check availability and keep SDK wiring unverified; no vendor
  numbers are presented as our own.
- **L2 is synthetic:** 20 authored scenarios, not leaderboard-comparable; admin operations
  exist only in Capsule Memory, so baselines/competitors are `not supported` on those rows.
- **Capsule Memory L1 adapter** retrieves capsule summaries by embedding ANN; it does not
  use `TurnExecutor`'s full turn pipeline in L1 (that pipeline's opt-in mechanisms are
  exercised in L2). Chunk ANN remains hash-space; embeddings are `fastembed` (or `hash` for
  offline tests) and recorded.
- **Judge bias:** single/dual LLM judge with fixed rubric and deterministic checks; no
  human evaluation in the reduced run (manual spot-check noted in the results PR if done);
  same answer model as one judge when no second chat model is available is a limitation
  recorded as `single_judge`.
- **Cost:** subscription gateway; USD cost per query is not measured without a price table;
  API `usage` tokens are recorded only when the gateway returns them.
- **No frontier models:** OpenAI/Anthropic keys are absent; frontier APIs are
  `not measured (no key)`.
