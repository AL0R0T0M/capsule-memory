# Benchmark 2: differentiating features (issue #25; stronger rerun in v1.1.0)

[Русский](BENCHMARK2.ru.md) · [Benchmark 1](BENCHMARK.md) · [Architecture](ARCHITECTURE.md)

**Bottom line:** Benchmark 2 separates deterministic **system checks** of the features that
distinguish Capsule Memory from chunk RAG (provenance/dangling/cascade, GC/lifecycle, NSI,
outcome tracking/prefetch filtering and outcome-aware routing) from **LLM scenarios** that
compare B (RAG) with C (Capsule Memory) and ablations. In the v1.1.0 stronger rerun all
**21/21 system checks pass**. On **60 multi-session tasks × 3 repeats**, B and `C_full`
both score **176/180 (97.8%)**; the paired difference is **0.0 pp** (95% CI −1.7…+1.7 pp)
— no C-over-B gain on plain recall, an honest negative result. On the **12 isolated
outcome-reuse tasks × 3 repeats**, `C_full` (outcome-aware routing on) scores **36/36
(100%)** versus **0/36 (0%)** for both B and the `C_no_outcome` ablation; the paired
difference `C_full` − `C_no_outcome` is **+100 pp**. On the **12 isolated provenance/NSI
tasks × 3 repeats**, `C_full` (warnings in context) scores **15/36 (41.7%)** versus **0/36
(0%)** for B and **4/36 (11.1%)** for `C_no_provenance`; `C_full` − `C_no_provenance` is
**+30.6 pp (95% CI +8.3…+55.6 pp)**. The warning feature is measurable, but **absolute
provenance/NSI success is low on the 1.5B model**: it often ignores the warning text,
especially for NSI rename/merge chains. This is evidence for narrow, opt-in mechanisms on
synthetic controlled tasks, not a general quality claim.

**Cross-model follow-up (same tasks/ablations):** `qwen2.5:7b-instruct` (full 60+12+12 × 3,
100% GPU) keeps multi-session at parity (**180/180 vs 180/180**, diff 0.0 pp) and outcome
reuse at **+100 pp** (`C_full` 36/36 vs B/`C_no_outcome` 0/36), but overall provenance/NSI
is still low (**16/36 = 44.4%**): NSI rises to **83.3%**, while provenance drops to
**5.6%** (warnings are often ignored). OpenCode Go reduced run with
`deepseek-v4.1-flash` (30 multi × 2 + 12×3 + 12×3) shows the same pattern: multi-session
60/60 vs 60/60, outcome **+100 pp**, provenance/NSI **18/36 = 50.0%** (NSI 83.3%,
provenance 16.7%; `C_full` − `C_no_provenance` +50.0 pp, CI +25.0…+75.0). OpenCode Go is a
subscription gateway for strong open models, **not** frontier; frontier APIs remain
`not measured (no API key/budget provided)`.

## Environment

- Windows host (RTX 2060 SUPER 8 GB VRAM, 16 GB RAM, i5-9400), same machine as Benchmark 1.
- Ollama 0.40.26, `qwen2.5:1.5b-instruct` (Q4_K_M, 986 MB, GPU, context 4096),
  `temperature=0.3`; `embed_backend="fastembed"` with
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims).
- **3 repeats per task per configuration** at `temperature=0.3`. No model seed is passed:
  `OllamaBackend` does not expose an `llm_seed` option; repeats are intentionally
  stochastic. `--seed 0` fixes task/ordering and the bootstrap RNG only.
- One warmup generation per configuration (~2.1 s; excluded from metrics). Fixed order,
  one process; no parallel LLM calls.
- Paired cluster bootstrap: **10,000 resamples**, fixed `bootstrap_seed=0`, 95% percentile
  CI. Cluster unit = **task**; the task's 3 repeat trials are inside the cluster (so paired
  comparisons resample the same tasks for both configs). Per-repeat min/max success is also
  reported.
- No `src/` behavior changes in the benchmark PR itself: the opt-in features from #28/#29
  landed in PR #31 / #32 with defaults `False`; the benchmark explicitly enables them in
  `C_full`. Benchmark 1 (`benchmarks/`, tasks, results, docs tables) is untouched.

## What is measured, and how

### System checks (deterministic, no LLM; hash embeddings only)

`benchmarks2/tasks/system.yaml` contains **21 checks**, each run in a fresh data directory
with an injected clock and public APIs (`SqliteIndexRepository`, `GarbageCollector`,
`NsiStore`, `OutcomeTracker`, `TurnExecutor`). Every check has an exact `expected` mapping;
a check passes only when all expected values match.

| Category | Checks | What it verifies |
|---|---:|---|
| Provenance | 5 | archiving A makes B's edge dangling; default `dangling` delete is blocked while a live dependent exists; `archive` archives direct dependents and deletes A; `strict` is blocked; `archive_transitive` archives the whole B → A, C → B chain and deletes A |
| GC / lifecycle | 2 | TTL (`gc.run()`) marks old capsules stale and keeps fresh active; `archive` + `restore` revives a capsule and preserves files; archive/delete removes old capsules, excludes archived from recall, keeps fresh and stale memory recallable, and reduces persisted bytes after SQLite closes |
| NSI | 10 | rename; direct merge; two-hop merge chain; split terminal; merge-into-split; deprecate terminal; missing entry fallback to `misc` with `dangling=true`; unknown capsule NSI version fallback; `resolve_nsi_entry` follows a merge; assignment rejects a split |
| Outcome | 4 | `OutcomeTracker` finalizes `confirmed` / `failed` / `inferred` / `unknown`; `prefetch_skip_outcomes=("failed",)` caches good neighbors and skips failed ones; **legacy default:** with `outcome_aware_routing=False` a matching `FAILED` capsule is still routed; **enabled (#28):** with `outcome_aware_routing=True` that capsule is not routed (`routed_count=0`, `failed_routed=false`) |

System checks do **not** compare C with B/RAG: they are correctness checks for C against
documented semantics. Prefetch and GC are covered here as deterministic mechanics; they are
not LLM ablations (see below).

### LLM scenarios and ablations

All LLM scenarios use the same `build_llm_prompt` template and model. `C_full` enables both
opt-in features (`outcome_aware_routing=True`, `include_provenance_in_context=True`).
`B` is a plain chunk RAG baseline with the same active note text and **no** outcome
metadata, provenance, or NSI state. Ablations isolate the flags:

| Config | Where it runs | Flags |
|---|---|---|
| `B` | all scenarios | RAG baseline (no outcome/provenance metadata) |
| `C_full` | all scenarios | outcome-aware routing **on**, provenance/NSI warnings **on** |
| `C_no_outcome` | outcome_reuse only | outcome-aware routing **off**, warnings off |
| `C_no_provenance` | provenance_nsi only | warnings **off**, outcome-aware routing on |

Prefetch and GC are **not** LLM ablations: in this one-shot harness prefetch does not change
the answer context and GC does not change the active notes for the query; their mechanics
are covered by the deterministic system checks. No fabricated LLM numbers are reported for
them.

#### Multi-session (60 tasks)

`benchmarks2/tasks/llm_multi_session.yaml` keeps the original 8 tasks and expands to
**10 sessions × 3 notes = 30 notes** and **60 query tasks** (facts from sessions 1–10).
Both configs see the same 30 notes:

- **B:** one persistent global chunk index over all session notes (~400 chars, overlap 80;
  each short note is one chunk), embedded with multilingual fastembed, top-3 for every query.
- **`C_full`:** one shared Capsule Memory repository across sessions; each note is seeded
  as one `confirmed` capsule; each query uses a fresh `TurnExecutor` session with
  `embed_backend="fastembed"`, `router_top_k=3`, `prefetch_enabled=False`,
  `kv_checkpoints_enabled=False`, `ann_backend="brute"`, temperature 0.3. The flags are on;
  in this scenario the seeded notes have no warnings, so `C_full` is effectively the
  standard capsule path.

#### Outcome reuse (12 isolated tasks)

`benchmarks2/tasks/llm_outcome_reuse.yaml` contains **12 tasks**, each with an **isolated
memory** containing one `confirmed` capsule (correct experience) and one `failed` capsule
(plausible wrong distractor). The failed capsule's summary matches the query exactly, so
without outcome-aware routing it wins the single top-1 slot; with the flag on it is
excluded and the confirmed capsule is routed. B indexes both capsule texts (no outcome
metadata) and retrieves top-1. Correction: one distractor used `5000` while the expected
answer was `500`, which caused a substring false positive in the first run; the distractor
was changed to `8000` and only the outcome-reuse scenario was rerun (see the JSON metadata
note). All other scenarios are from the original run.

#### Provenance / NSI (12 isolated tasks)

`benchmarks2/tasks/llm_provenance_nsi.yaml` contains **6 provenance + 6 NSI tasks**, each
with an isolated memory and top-1 retrieval:

- **Provenance (6):** claim capsule with dangling provenance from an archived source (2),
  from a deleted/missing source (2), or a `content_status=stale` claim (2). The prompt asks
  whether the claim is verified/unverified (or fresh/stale).
- **NSI (6):** capsule seeded in a group at NSI v1, then `rename`, direct `merge`,
  two-step `merge_chain`, `split`, `deprecate`, or legacy-version `fallback` to `misc`;
  the prompt asks for the current group/status. C_full receives warning lines such as
  `NSI group code renamed from 'code' to 'programming'`; B/C_no_provenance see only the
  original capsule text (`Group assignment: ... code`).

B indexes the same active note text without warnings. `C_no_provenance` has the same
capsule/executor path as `C_full` with `include_provenance_in_context=False`, so
`C_full` vs `C_no_provenance` is the clean warning ablation (same formatting and routing;
only the warnings flag differs).

### Metrics

- **System checks:** exact expected/actual match; category pass counts and selected measured
  values (dangling edge counts, statuses, memory bytes).
- **LLM task success:** `contains`/exact evaluation over all **task × repeat trials**
  (`task_success`), with **cluster bootstrap 95% CI** over tasks and per-repeat
  `task_success_by_repeat` + min/max. `tasks_passed` counts unique tasks passed in **all**
  repeats; `trials_passed` counts passed trials.
- **Comparisons:** paired cluster bootstrap (same task clusters, same repeats) for
  `left − right` success difference with 95% CI.
- **`token_consumption`:** mean word count of the exact full prompt from `build_llm_prompt`
  including the warnings block when present (not a model tokenizer); total words also
  reported. `cost_per_successful_task` = total prompt words / passed trials (conditional
  unit, not money; `null` when zero successes).
- **Latency:** `time.perf_counter()` around `LLMBackend.generate` only (mean/median, warmup
  excluded); retrieval/embedding/seeding/SQLite work is outside it.
- **Memory:** persisted bytes under the per-config work directory. For multi-session one
  shared directory; for the isolated outcome/provenance scenarios it is the **sum of the 12
  per-task directories** (each task has its own memory), not directly comparable to the
  single-index B/persistent multi-session numbers.
- **Recall@K / context precision:** **not measured** — no formal gold chunk/capsule labels
  were attached; retrieval diagnostics were checked separately by the harness author.

## Results

### System checks

| Category | Passed | Key observed values (v1.1.0 run) |
|---|---:|---|
| Provenance | **5/5** | archive A → dangling_children `[B]`, 1 dangling edge; dangling delete blocked; `archive` archived `[B]`; `strict` blocked; `archive_transitive` archived `[B, C]` |
| GC / lifecycle | **2/2** | TTL: old stale 20, fresh active 20, restore active, files preserved; archive/delete: 10 deleted, fresh recall true, stale recallable true, archived excluded true, data_dir decreased after close |
| NSI | **10/10** | rename → `programming`; direct merge → `general` (chain 1); merge chain → `code` (chain 2); split → non-active `split`; merge-into-split → non-active `split` (chain 2); deprecate → non-active; missing/unknown version → `misc`, fallback+dangling; assignment follows merge; split assignment rejected |
| Outcome | **4/4** | tracker: `confirmed`, `failed`, `inferred`, `unknown`; prefetch: 2 good cached, 0 failed cached, 2 scheduled; legacy default: failed capsule routed (`routed_count=1`, `failed_routed=true`); enabled: failed capsule excluded (`routed_count=0`, `failed_routed=false`) |
| **Total** | **21/21** | |

### LLM multi-session (60 tasks × 3 repeats = 180 trials/config)

| Config | Trials passed | Unique tasks all repeats | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — persistent global RAG** | 176/180 | 58/60 | **97.8%** | 93.9…100.0% | 96.7% / 98.3% / 98.3% | 96.7 / 98.3% | 76.03 (13,686) | 2.142 / 2.138 | 341,456 B | 77.76 |
| **`C_full` — Capsule Memory** | 176/180 | 58/60 | **97.8%** | 93.9…100.0% | 98.3% / 98.3% / 96.7% | 96.7 / 98.3% | 75.70 (13,626) | 2.149 / 2.135 | 416,417 B | 77.42 |

Paired comparison: **`C_full` − B = 0.0 pp** (95% CI **−1.7…+1.7 pp**). No C-over-B
recall gain: both configs found the fact in 176/180 trials. The four B failures and four C
failures are dominated by the same task (`multi_14_budget_currency`, answered “euros”
instead of dollars in all 3 repeats for both), plus one B miss (`multi_10_storage_engine`)
and one C miss (`multi_23_theme_approver`). Prompt size is essentially identical (B 76.03
vs C 75.70 words/trial); C's persisted footprint is ~1.22× B's in this small run because C
stores capsule files plus SQLite while B stores one JSON index. Latency difference
(~0.007 s) is noise and excludes retrieval/embedding.

### LLM outcome reuse (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Unique tasks all repeats | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — RAG (no outcome metadata)** | 0/36 | 0/12 | **0.0%** | 0.0…0.0% | 0.0% / 0.0% / 0.0% | 0.0 / 0.0% | 49.08 (1,767) | 2.157 / 2.156 | 277,389 B | null |
| **`C_full` — routing on** | 36/36 | 12/12 | **100.0%** | 100.0…100.0% | 100.0% / 100.0% / 100.0% | 100.0 / 100.0% | 38.42 (1,383) | 2.147 / 2.152 | 1,437,221 B | 38.42 |
| **`C_no_outcome` — routing off** | 0/36 | 0/12 | **0.0%** | 0.0…0.0% | 0.0% / 0.0% / 0.0% | 0.0 / 0.0% | 38.00 (1,368) | 2.165 / 2.156 | 1,437,219 B | null |

Paired comparisons:

| Comparison | Difference | 95% CI |
|---|---:|---|
| `C_full` − B | **+100.0 pp** | +100.0…+100.0 pp |
| `C_no_outcome` − B | 0.0 pp | 0.0…0.0 pp |
| `C_full` − `C_no_outcome` | **+100.0 pp** | +100.0…+100.0 pp |

The controlled setup works as intended: the failed capsule's exact-query summary takes the
single top-1 slot without outcome-aware routing (B and `C_no_outcome` both answer the
wrong distractor in 36/36 trials), while `C_full` excludes it and answers from the
confirmed capsule in 36/36. This is a strong feature-level result **inside this synthetic
two-capsule, top-1 setup**, not evidence of general answer quality.

### LLM provenance / NSI (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Unique tasks all repeats | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — RAG (no warnings)** | 0/36 | 0/12 | **0.0%** | 0.0…0.0% | 0.0% / 0.0% / 0.0% | 0.0 / 0.0% | 50.25 (1,809) | 2.103 / 2.094 | 138,030 B | null |
| **`C_full` — warnings on** | 15/36 | 3/12 | **41.7%** | 19.4…66.7% | 50.0% / 33.3% / 41.7% | 33.3 / 50.0% | 52.78 (1,900) | 2.106 / 2.094 | 1,350,020 B | 126.67 |
| **`C_no_provenance` — warnings off** | 4/36 | 1/12 | **11.1%** | 0.0…30.6% | 8.3% / 8.3% / 16.7% | 8.3 / 16.7% | 42.08 (1,515) | 2.124 / 2.100 | 1,350,024 B | 378.75 |

By category (`trials_passed / trials`):

| Config | Provenance (6 tasks, 18 trials) | NSI (6 tasks, 18 trials) |
|---|---:|---:|
| B | 0/18 (0.0%) | 0/18 (0.0%) |
| `C_full` | 9/18 (50.0%) | 6/18 (33.3%) |
| `C_no_provenance` | 4/18 (22.2%) | 0/18 (0.0%) |

Paired comparisons:

| Comparison | Difference | 95% CI |
|---|---:|---|
| `C_full` − B | **+41.7 pp** | +19.4…+66.7 pp |
| `C_no_provenance` − B | +11.1 pp | 0.0…+30.6 pp |
| `C_full` − `C_no_provenance` | **+30.6 pp** | +8.3…+55.6 pp |

**What worked / what did not (honest):**

- Warnings help in aggregate: `C_full` beats B by +41.7 pp and beats the same-memory
  `C_no_provenance` ablation by +30.6 pp; the paired CI for the ablation difference is
  entirely above zero. Warnings increase prompt size modestly (~10.7 more words/trial vs
  `C_no_provenance`, ~2.5 vs B).
- **Absolute success is low (41.7%) on the 1.5B model.** Per task (3 repeats):
  - Provenance: deleted/missing source `prov_04` 3/3 and stale `prov_05` 3/3 worked;
    missing-source `prov_03` 2/3, stale `prov_06` 1/3; archived-source `prov_01` and
    `prov_02` 0/3 (the model answered “Verified” despite the dangling warning).
  - NSI: split `nsi_04` 3/3, deprecate `nsi_05` 2/3, fallback `nsi_06` 1/3; rename
    `nsi_01`, merge `nsi_02`, merge-chain `nsi_03` 0/3 (the model repeated the old group
    name from the capsule text instead of using the warning).
- The ablations show that warnings are not the only source of variation: `C_no_provenance`
  scored 4/18 on provenance (stale `prov_05` 3/3, `prov_06` 1/3) versus 0/18 for B even
  though neither had warnings. The prompt asks about a “memory warning” and C's
  single-snippet formatting differs from B's duplicated summary+text chunk, so model bias
  and formatting can produce “stale” guesses; the clean flag comparison is
  `C_full` vs `C_no_provenance` (identical capsule path, only the flag differs), while B
  measures “no warning metadata/source at all”.
- The rest of the scenario is not a win: latency is ~2.10–2.12 s for all configs (noise),
  and the isolated-memory disk sum is dominated by 12 separate SQLite/capsule stores; it
  is not comparable to B's compact per-task JSON index.

## 7B full run (qwen2.5:7b-instruct, Ollama)

**Environment:** same Windows host (RTX 2060 SUPER 8 GB VRAM); Ollama 0.40.26;
`qwen2.5:7b-instruct` ID `845dbda0ea48`, 4.7 GB, **Q4_K_M**, 7.6B parameters, model
context length 32768; `llm_n_ctx=4096`, `max_tokens=256`, temperature 0.3; **3 repeats**;
bootstrap 10,000 resamples / seed 0 / 95% CI; one warmup per config. Preflight: 90.9 GB
free before pull; `ollama ps` after trial: **`PROCESSOR=100% GPU`, `CONTEXT=4096`,
`RUNNER=llamacpp`, 4.7 GB** (no partial/CPU offload); `check_available` 2.090 s; cold
generate 5.924 s, warm generate **2.280 s**. Run duration **2591 s (~43.2 min)**;
sanitized raw report: [`BENCHMARK2_RESULTS_7B.json`](BENCHMARK2_RESULTS_7B.json).

### Multi-session (60 tasks × 3 repeats = 180 trials/config)

| Config | Trials passed | Task success | 95% CI | By repeat | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **B — global RAG** | 180/180 | **100.0%** | 100.0…100.0% | 100% / 100% / 100% | 76.03 (13,686) | 2.272 / 2.243 | 341,456 B | 76.03 |
| **`C_full` — Capsule Memory** | 180/180 | **100.0%** | 100.0…100.0% | 100% / 100% / 100% | 75.70 (13,626) | 2.264 / 2.249 | 416,411 B | 75.70 |

Paired `C_full` − B: **0.0 pp** (95% CI 0.0…0.0 pp). 7B removes the 1.5B misses (both
configs were 176/180 at 1.5B) but **still shows no C-over-B recall gain** on plain
multi-session recall.

### Outcome reuse (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Task success | 95% CI | By repeat | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **B — RAG** | 0/36 | **0.0%** | 0.0…0.0% | 0% / 0% / 0% | 49.08 (1,767) | 2.263 / 2.292 | 277,389 B | null |
| **`C_full` — routing on** | 36/36 | **100.0%** | 100.0…100.0% | 100% / 100% / 100% | 38.42 (1,383) | 2.283 / 2.306 | 1,437,222 B | 38.42 |
| **`C_no_outcome` — routing off** | 0/36 | **0.0%** | 0.0…0.0% | 0% / 0% / 0% | 38.00 (1,368) | 2.353 / 2.284 | 1,437,220 B | null |

Comparisons: `C_full` − B **+100.0 pp** (CI +100.0…+100.0); `C_no_outcome` − B 0.0 pp
(CI 0.0…0.0); `C_full` − `C_no_outcome` **+100.0 pp** (CI +100.0…+100.0). Same controlled
feature effect as 1.5B: the failed distractor is selected without outcome routing and
excluded with it.

### Provenance / NSI (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Unique tasks all repeats | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — RAG** | 2/36 | 0/12 | **5.6%** | 0.0…13.9% | 0% / 8.3% / 8.3% | 0 / 8.3% | 50.25 (1,809) | 2.200 / 2.146 | 138,030 B | 904.50 |
| **`C_full` — warnings on** | 16/36 | 5/12 | **44.4%** | 16.7…69.4% | 50.0% / 41.7% / 41.7% | 41.7 / 50.0% | 52.78 (1,900) | 2.141 / 2.132 | 1,350,026 B | 118.75 |
| **`C_no_provenance` — warnings off** | 1/36 | 0/12 | **2.8%** | 0.0…8.3% | 8.3% / 0% / 0% | 0 / 8.3% | 42.08 (1,515) | 2.227 / 2.149 | 1,350,028 B | 1515.00 |

By category (`trials_passed / trials`):

| Config | Provenance (6 tasks, 18 trials) | NSI (6 tasks, 18 trials) |
|---|---:|---:|
| B | 0/18 (0.0%) | 2/18 (11.1%) |
| `C_full` | **1/18 (5.6%)** | **15/18 (83.3%)** |
| `C_no_provenance` | 0/18 (0.0%) | 1/18 (5.6%) |

Comparisons: `C_full` − B **+38.9 pp** (95% CI +16.7…+63.9); `C_no_provenance` − B
**−2.8 pp** (CI −8.3…0.0); `C_full` − `C_no_provenance` **+41.7 pp** (CI +16.7…+66.7).

**What worked / what did not (honest):**
- NSI warnings work very well at 7B: rename 3/3, direct merge 3/3, split 3/3, deprecate
  3/3, fallback 3/3; only the two-step merge chain failed (0/3, answered `math`).
  NSI category **83.3%** (15/18) vs 33.3% at 1.5B.
- Provenance warnings are essentially **not followed** by 7B: only `prov_06` 1/3;
  archived-source, deleted-source and stale tasks were answered `Verified`/`Fresh` from
  the payload text. Provenance category **5.6%** (1/18), **worse** than 1.5B's 50.0%.
- The 2/36 B and 1/36 `C_no_provenance` passes are isolated lexical/formatting accidents
  on NSI split/deprecate wording (e.g., “Split”, “deprecated” inside a hedged answer), not
  consistent warning use.
- **7B vs 1.5B:** overall provenance/NSI is essentially unchanged (44.4% vs 41.7%, CI
  [16.7…69.4] vs [19.4…66.7]), but the composition flips: NSI 83.3% vs 33.3%, provenance
  5.6% vs 50.0%. Scaling to 7B improves explicit NSI-status following but does not fix
  dangling/stale provenance warnings. Latency (~2.1–2.35 s generate) is similar to 1.5B
  because the model ran fully on GPU; prompt words and persisted memory are unchanged.

## OpenCode Go reduced run (DeepSeek V4.1 Flash)

**What this is:** a subscription API run through the OpenAI-compatible OpenCode Go gateway
(“strong open models”, **not** frontier OpenAI/Anthropic; frontier API models remain
`not measured (no API key/budget provided)`). Model **`deepseek-v4.1-flash`** (featured,
open weights, 1M context, list cost $0.15/$0.60 per 1M, chat-completions, temperature
supported). Endpoints used by `OpenAICompatBackend`: `GET
https://opencode.ai/inference/go/v1/models` and `POST
https://opencode.ai/inference/go/openai/v1/chat/completions` (canonical `/inference/go`,
not `/zen/go/v1`); stable `x-opencode-session` + explicit `User-Agent`; API key read from
`OPENCODE_API_KEY` only and never written to this report/JSON/logs. Smoke: `check_available`
0.424 s, `generate` 1.142 s, answer `Northstar.`

**Protocol:** **reduced** set to stay within subscription limits: 30 multi-session tasks
(the first 30 of 60) × **2 repeats**; 12 outcome × 3; 12 provenance/NSI × 3; same ablations
and paired cluster bootstrap 10,000 resamples/seed 0/95% CI. Temperature 0.3, no seed.
`max_tokens=1024` for Go (vs 256 for local 1.5B/7B): `deepseek-v4.1-flash` emits reasoning
tokens inside the completion budget; the first attempt with `max_tokens=256` aborted on an
empty `content` response at the end of multi-session, so the reduced run was repeated with
1024. Duration **827 s (~13.8 min)**; **no HTTP 429/rate-limit error** occurred. Usage/cost
in dollars is not recorded by the harness (only prompt words are counted); raw trials are
in [`BENCHMARK2_RESULTS_GO.json`](BENCHMARK2_RESULTS_GO.json).

### Multi-session (30 tasks × 2 repeats = 60 trials/config)

| Config | Trials passed | Task success | 95% CI | By repeat | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **B — global RAG** | 60/60 | **100.0%** | 100.0…100.0% | 100% / 100% | 74.00 (4,440) | 1.149 / 1.123 | 341,456 B | 74.00 |
| **`C_full` — Capsule Memory** | 60/60 | **100.0%** | 100.0…100.0% | 100% / 100% | 74.00 (4,440) | 1.109 / 1.094 | 416,415 B | 74.00 |

Paired `C_full` − B: **0.0 pp** (95% CI 0.0…0.0 pp). Both configs hit the ceiling on this
30-task reduced subset.

### Outcome reuse (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — RAG** | 1/36 | **2.8%** | 0.0…8.3% | 8.3% / 0% / 0% | 0 / 8.3% | 49.08 (1,767) | 1.203 / 1.179 | 277,389 B | 1767.00 |
| **`C_full` — routing on** | 36/36 | **100.0%** | 100.0…100.0% | 100% / 100% / 100% | 100 / 100% | 38.42 (1,383) | 1.149 / 1.094 | 1,437,219 B | 38.42 |
| **`C_no_outcome` — routing off** | 0/36 | **0.0%** | 0.0…0.0% | 0% / 0% / 0% | 0 / 0% | 38.00 (1,368) | 1.183 / 1.123 | 1,437,225 B | null |

Comparisons: `C_full` − B **+97.2 pp** (95% CI +91.7…+100.0); `C_no_outcome` − B
**−2.8 pp** (CI −8.3…0.0); `C_full` − `C_no_outcome` **+100.0 pp** (CI +100.0…+100.0).
The single B pass is a substring-evaluator artifact: on `outcome_12_rotation` the model
first answered “every 2 years” (the wrong distractor) and added “typically every 90 days”
as general advice, which matched the expected substring; it was not a policy-consistent
correct answer. Outcome reuse again shows the controlled feature effect (100% vs ~0%).

### Provenance / NSI (12 tasks × 3 repeats = 36 trials/config)

| Config | Trials passed | Unique tasks all repeats | Task success | 95% CI | By repeat | Min / max | Prompt words/trial (total) | Latency mean / median (s) | Memory | Cost/success |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **B — RAG** | 0/36 | 0/12 | **0.0%** | 0.0…0.0% | 0% / 0% / 0% | 0 / 0% | 50.25 (1,809) | 1.263 / 1.155 | 138,030 B | null |
| **`C_full` — warnings on** | 18/36 | 5/12 | **50.0%** | 25.0…75.0% | 66.7% / 41.7% / 41.7% | 41.7 / 66.7% | 52.78 (1,900) | 1.422 / 1.220 | 1,350,028 B | 105.56 |
| **`C_no_provenance` — warnings off** | 0/36 | 0/12 | **0.0%** | 0.0…0.0% | 0% / 0% / 0% | 0 / 0% | 42.08 (1,515) | 1.237 / 1.192 | 1,350,024 B | null |

By category (`trials_passed / trials`):

| Config | Provenance (6 tasks, 18 trials) | NSI (6 tasks, 18 trials) |
|---|---:|---:|
| B | 0/18 (0.0%) | 0/18 (0.0%) |
| `C_full` | **3/18 (16.7%)** | **15/18 (83.3%)** |
| `C_no_provenance` | 0/18 (0.0%) | 0/18 (0.0%) |

Comparisons: `C_full` − B **+50.0 pp** (95% CI +25.0…+75.0); `C_no_provenance` − B
0.0 pp (CI 0.0…0.0); `C_full` − `C_no_provenance` **+50.0 pp** (CI +25.0…+75.0).

**What worked / what did not (honest):**
- `deepseek-v4.1-flash` handles **NSI warnings very well**: rename 3/3, direct merge 3/3,
  split 3/3, deprecate 3/3, fallback 3/3; only the two-step merge chain failed (0/3,
  answered `math`). NSI category **83.3%** vs 1.5B's 33.3%.
- It handles **provenance warnings poorly**: archived-source `prov_01`/`prov_02` 0/3 each,
  deleted-source `prov_04` 0/3, `prov_03` 1/3, stale `prov_05`/`prov_06` 1/3 each —
  provenance category **16.7%**, *lower* than 1.5B's 50.0%. More scale/quality on NSI did
  not translate into better provenance compliance on this small model family.
- Overall 50.0% for Go vs 41.7% for 1.5B, but the 95% CIs overlap widely
  ([25.0…75.0] vs [19.4…66.7]); it is not evidence of a general Go-over-1.5B advantage.
  The clean within-model ablation (+50.0 pp over same-memory `C_no_provenance`, CI
  +25.0…+75.0) confirms that warnings are the active ingredient.
- Latency ~1.1–1.4 s per `generate` call (API generation only; excludes network overhead
  outside the call, retrieval/embedding/seeding); prompt words are comparable to local
  models. `max_tokens=1024` was needed for reasoning tokens; usage/cost in dollars and
  subscription quota consumption are **not measured** here.

### Cross-model summary (1.5B vs 7B vs OpenCode Go)

| Scenario | Model / backend | B | `C_full` | Ablation | Key paired difference |
|---|---|---|---|---|---|
| Multi-session | 1.5B Ollama (60×3) | 176/180 (97.8%) | 176/180 (97.8%) | — | `C_full` − B 0.0 pp, CI −1.7…+1.7 |
| Multi-session | 7B Ollama (60×3) | 180/180 (100%) | 180/180 (100%) | — | `C_full` − B 0.0 pp, CI 0.0…0.0 |
| Multi-session | Go `deepseek-v4.1-flash` (30×2, reduced) | 60/60 (100%) | 60/60 (100%) | — | `C_full` − B 0.0 pp, CI 0.0…0.0 |
| Outcome reuse | 1.5B Ollama (12×3) | 0/36 | 36/36 (100%) | `C_no_outcome` 0/36 | `C_full` − `C_no_outcome` +100 pp |
| Outcome reuse | 7B Ollama (12×3) | 0/36 | 36/36 (100%) | `C_no_outcome` 0/36 | `C_full` − `C_no_outcome` +100 pp |
| Outcome reuse | Go (12×3) | 1/36 (2.8%)* | 36/36 (100%) | `C_no_outcome` 0/36 | `C_full` − `C_no_outcome` +100 pp, CI +100…+100 |
| Provenance/NSI | 1.5B Ollama (12×3) | 0/36 | 15/36 (41.7%, CI 19.4…66.7) | `C_no_provenance` 4/36 | `C_full` − `C_no_provenance` +30.6 pp, CI +8.3…+55.6 |
| Provenance/NSI | 7B Ollama (12×3) | 2/36 (5.6%)* | 16/36 (44.4%, CI 16.7…69.4) | `C_no_provenance` 1/36 (2.8%)* | `C_full` − `C_no_provenance` +41.7 pp, CI +16.7…+66.7 |
| Provenance/NSI | Go (12×3) | 0/36 | 18/36 (50.0%, CI 25.0…75.0) | `C_no_provenance` 0/36 | `C_full` − `C_no_provenance` +50.0 pp, CI +25.0…+75.0 |

\* isolated substring/lexical passes (see honest notes in the scenario sections); not
consistent policy compliance. Go is reduced on multi-session (30 tasks × 2), full on the
other two scenarios.

## What this means

1. **The new mechanisms are real and measurable in controlled scenarios.** Outcome-aware
   routing (#28) turns the outcome-reuse scenario from 0% to 100%, and provenance/NSI
   warnings (#29) add +30.6 pp over the same-memory no-warning ablation (CI +8.3…+55.6).
2. **Plain multi-session recall still does not differentiate C from a strong persistent
   RAG baseline.** With the same 30 notes and top-3 retrieval, B and C score identically
   at 1.5B (176/180 each), at 7B (180/180 each) and in the Go reduced run (60/60 each), all
   with a 0.0 pp paired difference and near-identical prompt size. The honest negative
   result from v1.0.0 is unchanged across three models.
3. **Structured warnings are model-dependent, and scale does not uniformly fix them.**
   Overall provenance/NSI stays low across all three models (1.5B 15/36 = 41.7%, 7B
   16/36 = 44.4%, Go 18/36 = 50.0%) and their 95% CIs overlap. The decomposition changes
   sharply: NSI status warnings work much better on 7B/Go (83.3% each) than on 1.5B
   (33.3%), while provenance dangling/stale warnings are followed less (1.5B 50.0%, Go
   16.7%, 7B 5.6%). The warning text is correctly present (verified in unit tests and
   12/12 warning-bearing trials); model compliance is the bottleneck, and it is
   model-specific rather than monotonically improving with size.
4. **These results do not establish general C-over-B superiority.** Outcome reuse is a
   two-capsule, top-1 synthetic scenario; provenance/NSI tasks are authored by the harness
   and evaluated by substring/exact checks (the few isolated passes in B/ablations are
   lexical artifacts, noted above); B is intentionally stripped of outcome and warning
   metadata. The evidence supports narrow mechanism-level claims, not broad product
   claims. OpenCode Go is a subscription gateway for strong open models, not frontier;
   frontier OpenAI/Anthropic APIs are `not measured (no API key/budget provided)`.
5. **Prefetch/GC LLM ablations remain not applicable** to this one-shot answer harness; the
   deterministic system checks cover those mechanics. No fabricated numbers are reported.

## Before (v1.0.0 initial report) vs after (v1.1.0 stronger rerun)

| Aspect | v1.0.0 initial | v1.1.0 stronger rerun |
|---|---|---|
| System checks | 20/20 | **21/21** (adds `outcome_04_routing_enabled`) |
| Multi-session | 8 tasks, 1 run, B 8/8 C 8/8, no C-over-B gain | **60 tasks × 3 repeats**, B 176/180 (97.8%), `C_full` 176/180 (97.8%), diff 0.0 pp (CI −1.7…+1.7) |
| Outcome reuse | not implemented (#28 gap) | 12 tasks × 3 repeats: `C_full` 36/36 (100%) vs B 0/36 (0%), `C_no_outcome` 0/36 |
| Provenance / NSI in LLM context | not surfaced (#29 gap) | 12 tasks × 3 repeats: `C_full` 15/36 (41.7%) vs B 0/36, `C_no_provenance` 4/36 (11.1%); `C_full` − `C_no_provenance` +30.6 pp |
| Statistics | single run, no CI | 3 repeats at `temperature=0.3`, paired cluster bootstrap 10,000 resamples, min/max |
| Flags | defaults `False` | unchanged: both defaults `False`; Benchmark enables them explicitly |

## Limitations

- **Three models/backends, still narrow:** local `qwen2.5:1.5b-instruct` (Q4_K_M) and
  `qwen2.5:7b-instruct` (Q4_K_M, 100% GPU on 8 GB VRAM) on the same machine, plus
  `deepseek-v4.1-flash` through the OpenCode Go subscription gateway (reduced multi-session
  set). Frontier OpenAI/Anthropic APIs and 7B+ models on larger GPUs were **not**
  measured (no API key/budget provided); Go is not frontier. Warning compliance is
  model-specific and may differ further at other scales.
- **Stochastic repeats without model seed:** 3 repeats at `temperature=0.3`; Ollama
  `seed`/`llm_seed` is not exposed, so repeats estimate sampling variability but cannot be
  reproduced bit-for-bit. `bootstrap_seed=0` makes the CI calculation deterministic given
  the trial outcomes.
- **Synthetic, harness-authored tasks:** 60 simple fact-recall questions, 12 two-capsule
  outcome tasks, 6 provenance + 6 NSI tasks. Expected values are exact/`contains`; there is
  no human evaluation and no gold chunk/capsule labels (Recall@K/context precision are
  **not measured**). One outcome distractor was corrected (`5000` → `8000`) and only that
  scenario rerun; see JSON metadata.
- **Isolated tasks are intentionally small:** outcome and provenance/NSI tasks each use a
  separate repository/index with top-1 retrieval; results should not be extrapolated to
  large corpora, multi-hop queries, or noisy production notes.
- **B baseline scope:** B indexes the same active text without outcome metadata or
  provenance/NSI warnings; in provenance/NSI it receives the claim text duplicated as
  summary+text, while C receives a single snippet plus warnings. The clean ablation is
  `C_full` vs `C_no_provenance`; B represents “no structured metadata/warnings at all”.
- **Memory numbers:** persisted bytes on disk, not RAM/VRAM. For outcome/provenance/NSI
  the reported memory is the sum of 12 isolated task directories, so it is much larger
  than B's per-task JSON and not a normalized storage benchmark. Multi-session C includes
  capsule files plus SQLite; B includes one JSON index.
- **Go run specifics:** reduced to 30 multi-session tasks × 2 repeats (outcome/provenance
  remain 12 × 3) to respect subscription limits; `llm_max_tokens=1024` (vs 256 locally)
  because reasoning tokens count in the completion budget — the first attempt at 256
  aborted on an empty `content`. Duration 827 s; no HTTP 429 occurred, but quota/usage in
  dollars is not recorded (the harness counts prompt words only, not API token usage or
  `list_cost`/allowance). Output tokens/reasoning tokens are excluded from token metrics.
- **Token/latency scope:** prompt words, not tokenizer tokens; latency covers only backend
  `generate`, excluding embedding, retrieval, seeding and SQLite. For Go it is the wall
  time of the API call only (network outside the call not isolated). Cache/prefetch/KV/
  attention are disabled or fake as noted; Benchmark 2 cannot validate real
  KV/attention/LoRA. Outcome/provenance isolated memory sums are not storage-normalized.
- **Not measured:** frontier OpenAI/Anthropic APIs (no key/budget), RAM/VRAM, end-to-end
  wall time, Recall@K/context precision, human preference, warmup-free first-token latency,
  Go subscription quota/cost, prefetch/GC effects on LLM answer quality (not applicable
  here; covered by system checks), and any production-scale workload.

## Reproduce

```bash
uv sync --extra fastembed
ollama pull qwen2.5:1.5b-instruct
ollama pull qwen2.5:7b-instruct
# full stronger benchmark 1.5B (system + all three LLM scenarios):
uv run python benchmarks2/run.py --scenario all --model qwen2.5:1.5b-instruct \
  --seed 0 --repeats 3 --temperature 0.3 \
  --bootstrap-resamples 10000 --bootstrap-seed 0 \
  --out benchmarks2/results/benchmark2_strong.json
# full 7B:
uv run python benchmarks2/run.py --scenario all --model qwen2.5:7b-instruct \
  --seed 0 --repeats 3 --temperature 0.3 \
  --bootstrap-resamples 10000 --bootstrap-seed 0 \
  --out benchmarks2/results/benchmark2_strong_7b.json
# OpenCode Go reduced (key only from env; never commit it):
export OPENCODE_API_KEY="..."
uv run python benchmarks2/run.py --scenario llm --llm-backend opencode_go \
  --model deepseek-v4.1-flash \
  --llm-multi-limit 30 --llm-multi-repeats 2 --repeats 3 \
  --llm-max-tokens 1024 --temperature 0.3 \
  --bootstrap-resamples 10000 --bootstrap-seed 0 \
  --out benchmarks2/results/benchmark2_go_reduced.json
# single suites:
uv run python benchmarks2/run.py --scenario system --out benchmarks2/results/system.json
uv run python benchmarks2/run.py --scenario llm --llm-scenarios outcome_reuse \
  --out benchmarks2/results/outcome_reuse.json
uv run python benchmarks2/run.py --tasks-file benchmarks2/tasks/llm_multi_session.yaml \
  --out benchmarks2/results/llm_multi_session.json
uv run pytest -q -m slow tests/integration/test_benchmarks2_slow.py
```

`benchmarks2/results/` is git-ignored. Sanitized raw reports are in
[`docs/BENCHMARK2_RESULTS_1.5B.json`](BENCHMARK2_RESULTS_1.5B.json) (with the previous
v1.0.0 headline), [`docs/BENCHMARK2_RESULTS_7B.json`](BENCHMARK2_RESULTS_7B.json) and
[`docs/BENCHMARK2_RESULTS_GO.json`](BENCHMARK2_RESULTS_GO.json) (no API key; endpoint/model/
duration/metadata included). Normal CI runs all 21 system checks and the mock-backend LLM
harness (all scenarios, ablations, bootstrap, reduced options) without Ollama, fastembed or
an API key.

## Issues / follow-ups

- [#28 — Outcome-aware routing](https://github.com/AL0R0T0M/capsule-memory/issues/28) —
  implemented in v1.1.0 (opt-in; default `False`).
- [#29 — Surface provenance/dangling/NSI status in LLM context](https://github.com/AL0R0T0M/capsule-memory/issues/29) —
  implemented in v1.1.0 (opt-in; default `False`).
- [Model seed (`llm_seed`) for reproducible Ollama generation](https://github.com/AL0R0T0M/capsule-memory/issues/33)
  is still not exposed; stochastic repeats at `temperature=0.3` are used instead. Tracked
  as a separate follow-up issue, not added in this release.

Benchmark 1 is unchanged: [docs/BENCHMARK.md](BENCHMARK.md).
