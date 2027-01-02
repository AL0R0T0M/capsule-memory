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

### Rerun: `hy4-flash` + fastembed multilingual (expanded L1 pilot)

Sanitized report: [`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`](BENCHMARK3_RESULTS_HY4_FASTEMBED.json).
This rerun closes the main caveat of the first pilot ("hash embeddings could distort the
result") and changes the answer model too: `hy4-flash` (OpenCode Go; a manual
`OpenAICompatBackend.check_available()` / `generate()` probe with this model id passed)
and `fastembed` multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(384-dim). Judges stay the same (`deepseek-v4.1-flash` + `mimo-v2.6-flash`); top-k 5,
32,000-char context cap and 2 repeats are unchanged. Sample: LongMemEval 10 answerable +
5 abstention questions (15 episodes); LoCoMo 2 dialogues × (1 normal + 1 adversarial) = 4
questions; 4 systems × 2 repeats = **152 trials** (all completed, 456 API calls, 0 judge
errors). `--answer-max-tokens 8192` is used because `hy4-flash` is a reasoning model
(hidden reasoning counts toward completion tokens; at 1024 a call ended with empty content,
`finish_reason=length`; `ChatClient` retries empty content up to 2 times with the same
model).

Embedding spaces: Capsule Memory L1 capsules have `chunks=()`; capsule summaries and
queries are embedded in the fastembed 384-dim text space (`adapter_stats.embedder_model`
= multilingual model and `embedder_dim=384` on all 38 capsule trials), while the repository
chunk ANN (always hash space, 64-dim) stays empty and is never mixed with text vectors.
NaiveRAG embeds its chunks and queries with the same fastembed model (384-dim);
`fullcontext`/`truncation` use no embeddings.

#### Expanded pilot (new run, 19 questions)

| Dataset | System | Correct / trials | Success | 95% CI | Abstention | Adversarial | Recall@5 | MRR |
|---|---|---:|---|---:|---:|---:|---:|---:|
| LongMemEval | capsule_memory | 24/30 | 80.0% (60.0…100.0%) | 80.0% | n/a | 93.3% | 0.79 |
| LongMemEval | fullcontext | 10/30 | 33.3% (13.3…60.0%) | 100.0% | n/a | 16.7% | 0.15 |
| LongMemEval | naiverag | 20/30 | 66.7% (40.0…86.7%) | 100.0% | n/a | 87.8% | 0.84 |
| LongMemEval | truncation | 10/30 | 33.3% (13.3…60.0%) | 100.0% | n/a | 6.7% | 0.13 |
| LoCoMo | capsule_memory | 6/8 | 75.0% (25.0…100.0%) | n/a | 100.0% | 8.3% | 0.25 |
| LoCoMo | fullcontext | 8/8 | 100.0% (100.0…100.0%) | n/a | 100.0% | 45.8% | 0.47 |
| LoCoMo | naiverag | 4/8 | 50.0% (0.0…100.0%) | n/a | 100.0% | 83.3% | 0.63 |
| LoCoMo | truncation | 4/8 | 50.0% (0.0…100.0%) | n/a | 100.0% | 8.3% | 0.25 |

#### Matched subset: before (DeepSeek + hash) → after (hy4-flash + fastembed)

Matched subset = the 4 questions of the first pilot, which are also present in the
expanded sample (`longmemeval:6071bd76`, `longmemeval:19b5f2b3_abs`, `locomo:conv-48:73`,
`locomo:conv-48:192`); same systems, repeats, judges and context cap; only answer model
and embedding backend differ (plus reasoning `max_tokens`). CIs on N=4 remain 0–100%.

| Dataset | System | Success before → after | Recall@5 before → after | MRR before → after | Abstention before → after | Adversarial before → after |
|---|---|---|---|---|---|---|
| LongMemEval | capsule_memory | 50.0% → 100.0% (+50.0 pp) | 25.0% → 100.0% | 0.17 → 0.67 | 100.0% → 100.0% | n/a |
| LongMemEval | fullcontext | 50.0% → 50.0% (0.0 pp) | 25.0% → 25.0% | 0.27 → 0.27 | 100.0% → 100.0% | n/a |
| LongMemEval | naiverag | 50.0% → 100.0% (+50.0 pp) | 75.0% → 100.0% | 0.60 → 1.00 | 100.0% → 100.0% | n/a |
| LongMemEval | truncation | 50.0% → 50.0% (0.0 pp) | 0.0% → 0.0% | 0.00 → 0.00 | 100.0% → 100.0% | n/a |
| LoCoMo | capsule_memory | 50.0% → 50.0% (0.0 pp) | 0.0% → 0.0% | 0.00 → 0.00 | n/a | 100.0% → 100.0% |
| LoCoMo | fullcontext | 100.0% → 100.0% (0.0 pp) | 75.0% → 75.0% | 0.38 → 0.38 | n/a | 100.0% → 100.0% |
| LoCoMo | naiverag | 50.0% → 50.0% (0.0 pp) | 0.0% → 100.0% | 0.06 → 0.27 | n/a | 100.0% → 100.0% |
| LoCoMo | truncation | 50.0% → 50.0% (0.0 pp) | 0.0% → 0.0% | 0.00 → 0.00 | n/a | 100.0% → 100.0% |

L3 for the new run (152 completed trials): 456 API calls (3.0/query); answer p50 5.43 s /
p95 16.14 s; judge p50 3.09 s / p95 6.17 s; total p50 9.00 s / p95 19.66 s; mean 5394.1
tokens per trial (prompt 4548.1, completion 846.0; answer completion includes reasoning,
mean 759.3, max 4746); persisted memory mean 1,874,139 B (`capsule_memory` 4,808,811 B,
`naiverag` 1,870,761 B, `fullcontext`/`truncation` 408,492 B); ingest mean 4.70 s
(`capsule_memory` 1.77 s, `naiverag` 17.04 s, baselines 0.001 s); cost USD `not measured
(subscription; no price table provided)`.

#### What changed with hash → fastembed (honest)

- **LongMemEval retrieval and success improved sharply for the embedding-based systems.**
  On the matched subset `capsule_memory` went 50.0% → 100.0% success (+50.0 pp), Recall@5
  25.0% → 100.0%, MRR 0.17 → 0.67; `naiverag` 50.0% → 100.0% success, Recall@5 75.0% →
  100.0%, MRR 0.60 → 1.00. The previously failing knowledge-update question (`6071bd76`)
  now passes both repeats for `capsule_memory` and `naiverag` (the updated ratio enters
  their retrieved context), while `fullcontext`/`truncation` still fail it (they have no
  embeddings and were unchanged on the matched subset). On the expanded sample
  `capsule_memory` leads LongMemEval: 24/30 (80.0%, 95% CI 60.0–100.0%) vs `naiverag`
  20/30 (66.7%, CI 40.0–86.7%), `fullcontext` 10/30 (33.3%) and `truncation` 10/30
  (33.3%); `capsule_memory` Recall@5 93.3% / MRR 0.79.
- **Confound:** both the answer model and embeddings changed together, the expanded sample
  differs from the first pilot, and the matched subset has only 4 questions. These numbers
  are not a controlled ablation of fastembed vs hash alone; the unchanged
  `fullcontext`/`truncation` rows and retrieval-only movement of the two embedding systems
  are consistent with fastembed driving the LongMemEval retrieval gain, but do not prove
  it. A `fastembed` + same-answer-model ablation was not run (budget).
- **LoCoMo did not improve for Capsule Memory.** On the matched subset all four LoCoMo
  deltas are 0 for `capsule_memory` (50.0% success, Recall@5 0.0%, MRR 0.00) and
  `fullcontext` (100.0%); on the expanded sample `capsule_memory` is 6/8 (75.0%,
  CI 25.0–100.0%) vs `fullcontext` 8/8 (100.0%), `naiverag` 4/8 (50.0%),
  `truncation` 4/8 (50.0%). Capsule Memory still fails the normal `conv-48:73` question
  (0/2) and passes `conv-49:0` (2/2); its session-level retrieval Recall@5 is only 8.3%
  on LoCoMo. NaiveRAG's LoCoMo retrieval improved (matched Recall@5 0.0% → 100.0%, MRR
  0.06 → 0.27) but answer success stayed at 50.0% because its top-5 chunks were often too
  small to contain the answer (e.g. 340/549 chars). All systems passed both adversarial
  questions in both repeats (100%) — no discriminative power.
- **Abstention is a remaining Capsule Memory weakness:** 8/10 (80.0%) vs 10/10 for all
  baselines; it failed `longmemeval:09ba9854_abs` both repeats by answering with concrete
  taxi/bus savings instead of abstaining. Answerable-only: `capsule_memory` 16/20 (80.0%),
  `naiverag` 10/20 (50.0%), `fullcontext`/`truncation` 0/20.
- **Net:** with fastembed multilingual and `hy4-flash`, Capsule Memory is the best system
  on this LongMemEval sample (wide CI, small N) but still does not win LoCoMo
  (`fullcontext` remains ahead). `not measured`: agreed reduced L1, full L1, BEAM,
  competitors (no key/SDK), frontier models (no key), USD cost; L2 was not rerun.

## Reproduce

```bash
uv sync
uv run python -m benchmarks3.datasets.sources all
export OPENCODE_API_KEY="..."   # env only; never commit it
# reduced L1 + L3 (and L2 separately)
uv run python -m benchmarks3.run --layer l1 --out benchmarks3/results/bench_l1.json
uv run python -m benchmarks3.run --layer l2 --out benchmarks3/results/bench_l2.json
# expanded L1 pilot: hy4-flash + fastembed multilingual (see Results)
uv run python -m benchmarks3.run --layer l1 --model hy4-flash \
  --judge-models deepseek-v4.1-flash,mimo-v2.6-flash \
  --embed-backend fastembed \
  --fastembed-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --answer-max-tokens 8192 --lme-answerable 10 --lme-abstention 5 \
  --locomo-dialogues 2 --locomo-normal 1 --locomo-adversarial 1 \
  --workers 4 --out benchmarks3/results/l1_hy4_fastembed.json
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
- **Tokenizer:** Benchmark 3 uses the default hash tokenizer (`tokenizer_backend="hash"`);
  the opt-in real tokenizer backends are not used by the benchmark adapters.
- **Judge bias:** single/dual LLM judge with fixed rubric and deterministic checks; no
  human evaluation in the reduced run (manual spot-check noted in the results PR if done);
  same answer model as one judge when no second chat model is available is a limitation
  recorded as `single_judge`.
- **Cost:** subscription gateway; USD cost per query is not measured without a price table;
  API `usage` tokens are recorded only when the gateway returns them.
- **No frontier models:** OpenAI/Anthropic keys are absent; frontier APIs are
  `not measured (no key)`.
