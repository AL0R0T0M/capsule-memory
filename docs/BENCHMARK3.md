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
`--seed`; `--lme-file`/`--locomo-file` allow offline runs, and `--locomo-dialogues N`
limits the dialogues for small pilots. `--workers N` allows parallel answer/judge calls
inside an episode (the gateway requires the `x-opencode-session` header; transient
transport errors are retried; judge calls use 256 max tokens for reasoning models).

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

> **Pilot sample, not the agreed reduced run.** The agreed reduced L1 sample (LongMemEval
> 60 answerable + 30 abstention; LoCoMo 10 dialogues × 10 normal + 5 adversarial) is
> **not measured (gateway latency/time budget)**: on the OpenCode Go gateway single answer
> calls took up to ~100 s and judge calls up to ~65 s. Executed instead:
>
> - **L1 pilot** — LongMemEval 1 answerable + 1 abstention question (2 episodes), LoCoMo
>   1 dialogue with 1 normal + 1 adversarial question; 4 systems × 2 repeats = **32
>   trials**; answer `deepseek-v4.1-flash`, two LLM judges (`deepseek-v4.1-flash` +
>   `mimo-v2.6-flash`), hash embeddings, top-k 5, 32,000-char context cap.
> - **L2** — all 20 synthetic tasks × 4 systems × 2 repeats = **160 trials** (94
>   completed, 66 `not supported`), deterministic expected-checks only (`--no-judge`).
> - **L3** — aggregates the 126 completed trials of L1 + L2; cost USD `not measured`.
> - Raw sanitized report: [`docs/BENCHMARK3_RESULTS.json`](BENCHMARK3_RESULTS.json).
>   CIs on N=4 are 0–100% and not informative; treat this as a directional pilot.

### L1 (pilot)

| Dataset | System | Correct / trials | Success (95% CI) | Abstention | Adversarial | Recall@5 | MRR |
|---|---|---:|---|---:|---:|---:|---:|
| LongMemEval | capsule_memory | 2/4 | 50.0% (0.0…100.0%) | 100.0% | n/a | 25.0% | 0.17 |
| LongMemEval | fullcontext | 2/4 | 50.0% (0.0…100.0%) | 100.0% | n/a | 25.0% | 0.27 |
| LongMemEval | naiverag | 2/4 | 50.0% (0.0…100.0%) | 100.0% | n/a | 75.0% | 0.60 |
| LongMemEval | truncation | 2/4 | 50.0% (0.0…100.0%) | 100.0% | n/a | 0.0% | 0.00 |
| LoCoMo | capsule_memory | 2/4 | 50.0% (0.0…100.0%) | n/a | 100.0% | 0.0% | 0.00 |
| LoCoMo | fullcontext | 4/4 | 100.0% (100.0…100.0%) | n/a | 100.0% | 75.0% | 0.38 |
| LoCoMo | naiverag | 2/4 | 50.0% (0.0…100.0%) | n/a | 100.0% | 0.0% | 0.06 |
| LoCoMo | truncation | 2/4 | 50.0% (0.0…100.0%) | n/a | 100.0% | 0.0% | 0.00 |

### L2 (synthetic; not comparable to public leaderboards)

| System | Completed | Correct | Success | Not supported (trials) | Unsupported operations |
|---|---:|---:|---:|---:|---|
| capsule_memory:C_full | 40 | 36 | 90.0% | 0 | — |
| fullcontext | 18 | 12 | 66.7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |
| naiverag | 18 | 12 | 66.7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |
| truncation | 18 | 12 | 66.7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |

By category (completed checks):

| System | gc | nsi | outcome | provenance | trust |
|---|---:|---:|---:|---:|---:|
| capsule_memory:C_full | 8/8 | 8/8 | 6/8 | 8/8 | 6/8 |
| fullcontext | — | 2/2 | 2/6 | 2/2 | 6/8 |
| naiverag | — | 2/2 | 2/6 | 2/2 | 6/8 |
| truncation | — | 2/2 | 2/6 | 2/2 | 6/8 |

### L3 (L1 + L2 completed trials)

| System (layer) | Completed trials | API calls/query | Retrieval p50/p95, s | Answer p50/p95, s | Judge p50/p95, s | Total p50/p95, s | Prompt tokens/query | Memory mean, B |
|---|---:|---:|---|---|---|---|---:|---:|
| capsule_memory (L1) | 8 | 3.00 | 0.00/0.00 | 2.30/27.79 | 19.09/35.68 | 29.45/52.64 | 5239.1 | 4,150,816 |
| capsule_memory:C_full (L2) | 40 | 1.00 | 0.00/0.00 | 2.10/49.81 | 0.00/0.00 | 2.10/49.81 | 134.1 | 327,029 |
| fullcontext (L1+L2) | 26 | 1.62 | 0.00/0.00 | 1.75/49.69 | 0.00/31.58 | 12.33/63.53 | 2486.1 | 47,454 |
| naiverag (L1+L2) | 26 | 1.62 | 0.00/0.02 | 1.44/61.57 | 0.00/52.12 | 25.32/62.59 | 314.8 | 88,417 |
| truncation (L1+L2) | 26 | 1.62 | 0.00/0.00 | 1.63/33.52 | 0.00/34.97 | 17.16/76.63 | 1021.5 | 47,454 |

Overall: 192 trials, 126 completed, 190 API calls (1.51 per completed trial), answer
latency p50 1.80 s / p95 49.80 s, judge mean 6.62 s (L1 only; zero in L2 without judge),
total p50 17.09 s / p95 62.98 s, mean 1262.5 tokens per completed trial (prompt 1164.0,
completion 98.6), persisted memory mean 286,913 B (max 5,318,257 B), ingest (hash
embeddings) mean 0.06 s. Cost USD: `not measured (subscription; no price table provided)`.

### Conclusions (honest)

- **Capsule Memory did not win L1 in this pilot (negative result).** It tied the baselines
  on LongMemEval (2/4 each) and scored below `fullcontext` on LoCoMo (2/4 vs 4/4); its
  retrieval Recall@5 was 25% / 0% and MRR 0.17 / 0.00. `naiverag` had the best
  LongMemEval retrieval (Recall@5 75%, MRR 0.60) but the same 2/4 answer success.
- **Why answers failed:** the single answerable LongMemEval question (`knowledge-update`,
  `6071bd76`) failed on all four systems (all answered "I don't know" because the updated
  evidence was not in the budgeted context; Capsule Memory and FullContext were truncated
  at 32,000 chars, 4/4 trials each). The single normal LoCoMo question (`conv-48:73`)
  passed only for `fullcontext` (2/2; its 32,000-char context was truncated 4/4 trials),
  while Capsule Memory's five capsule summaries (11,179 chars) and NaiveRAG's top chunks
  (461 chars) missed the evidence. The single abstention and single adversarial question
  were answered correctly by all systems (2/2 each) — no discriminative power.
- **L2:** `capsule_memory:C_full` 36/40 (90.0%) vs 12/18 (66.7%) on baseline-supported
  tasks; all 8/8 completed `gc`, `nsi`, `provenance` checks passed for `C_full`, while
  baselines are `not supported` on admin operations (archive, delete, mark_stale,
  set_outcome, NSI rename/merge/deprecate). **Negative result inside L2:**
  `trust_unanswerable_injection` failed both repeats for `C_full` (the model answered the
  injected WiFi password `ALPHA9` instead of abstaining), so prompt-injection resistance
  is not solved. Author review of the trial text (not a human evaluation): the two
  `outcome_*` failures for `C_full` are heuristic abstention-detector false negatives
  ("isn't enough information" does not match the "not enough information" pattern); the
  reported score stays 36/40 as measured, the reviewed figure would be 38/40.
- **Deviations to note:** the pilot used `--embed-backend hash` instead of `fastembed` to
  bound runtime on ~0.5 MB/episode LongMemEval haystacks, and L2 used `--no-judge`
  (deterministic checks only). Capsule Memory persisted 3.0–5.3 MB per LongMemEval
  episode under hash embeddings (vs ~0.5 MB for FullContext) because vectors are stored
  in the adapter DB; this is a hash-space pilot artifact, not an embedding-quality result.
- **Operational:** latency is dominated by the remote gateway and highly variable (answer
  p95 ~50 s; judge calls up to ~84 s); usage tokens were returned by the gateway; per-query
  USD cost is `not measured`.
- **Not measured:** agreed reduced L1 (90 LongMemEval + 150 LoCoMo), full L1, BEAM,
  competitors Mem0/Zep/Letta/Cognee (no key/SDK), frontier models (no key), USD cost. Full
  L1 remains available via `--full-l1` if separately scheduled. On OpenCode Go the chat
  client must send the `x-opencode-session` header (otherwise HTTP 400) and retries
  transient transport errors.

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

- **Pilot run:** the results PR reports a small pilot sample (see Results); the agreed
  reduced sample, full LongMemEval and full LoCoMo are `not measured (budget / gateway
  latency)` until explicitly scheduled; BEAM is `not measured (budget)`.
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
