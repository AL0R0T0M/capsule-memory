# Benchmark 2: differentiating features (issue #25)

[Русский](BENCHMARK2.ru.md) · [Benchmark 1](BENCHMARK.md) · [Architecture](ARCHITECTURE.md)

**Bottom line:** Benchmark 2 separates deterministic **system checks** of the features that
distinguish Capsule Memory from chunk RAG (provenance/dangling/cascade, GC/lifecycle, NSI,
outcome tracking/prefetch filtering) from **LLM multi-session recall** (C vs B). All **20/20
system checks pass** for C's documented mechanics. On the **8 multi-session LLM tasks both B
(RAG with a persistent global index) and C (Capsule Memory) score 8/8**; no C-over-B quality
gain was measured. B used slightly fewer prompt words and less disk in this run. The
differentiating outcome-reuse scenario is **not implemented as outcome-aware routing** and
provenance/NSI status is **not surfaced to the LLM context**; those are recorded as gaps in
[#28](https://github.com/AL0R0T0M/capsule-memory/issues/28) and
[#29](https://github.com/AL0R0T0M/capsule-memory/issues/29), not as wins for C.

## Environment

- Windows host (RTX 2060 SUPER 8 GB VRAM, 16 GB RAM, i5-9400), same machine as Benchmark 1.
- Ollama 0.40.26, `qwen2.5:1.5b-instruct` (Q4_K_M, 986 MB, GPU, context 4096),
  `temperature=0.0`; `embed_backend="fastembed"` with
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims).
- One fixed order, seed `0`; one warmup generation per config (~2.07–2.11 s) excluded from
  metrics; one run per config (no repeated-run confidence intervals).
- No `src/` changes. Benchmark 1 (`benchmarks/`, tasks, results, docs tables) is untouched.

## What is measured, and how

### System checks (deterministic, no LLM; hash embeddings only)

`benchmarks2/tasks/system.yaml` contains **20 checks**, each run in a fresh data directory
with an injected clock and public APIs (`SqliteIndexRepository`, `GarbageCollector`,
`NsiStore`, `OutcomeTracker`, `TurnExecutor`). Every check has an exact `expected` mapping;
`system_checks` pass only when all expected values match.

| Category | Checks | What it verifies |
|---|---:|---|
| Provenance | 5 | archiving A makes B's edge dangling; default `dangling` delete is blocked while a live dependent exists; `archive` archives direct dependents and deletes A; `strict` is blocked; `archive_transitive` archives the whole B → A, C → B chain and deletes A |
| GC / lifecycle | 2 | TTL (`gc.run()`) marks 20 old capsules stale and keeps 20 fresh active; `archive` + `restore` revives a capsule and preserves files; archive/delete removes 10 old capsules, excludes archived from recall, keeps fresh and stale memory recallable, and reduces persisted bytes after SQLite closes |
| NSI | 10 | rename; direct merge; two-hop merge chain; split terminal; merge-into-split; deprecate terminal; missing entry fallback to `misc` with `dangling=true`; unknown capsule NSI version fallback; `resolve_nsi_entry` follows a merge; assignment rejects a split |
| Outcome | 3 | `OutcomeTracker` finalizes `confirmed` / `failed` / `inferred` / `unknown`; `prefetch_skip_outcomes=("failed",)` caches 2 good neighbors and skips failed ones; **gap check:** a `FAILED` capsule matching the query is still routed when `router_top_k=1` (`outcome_aware_routing=false`) |

System checks do **not** compare C with B/RAG: they are correctness checks for C against
documented semantics. The outcome routing check is deliberately a gap detector: it passes
when the current (documented) outcome-ignoring behavior is observed.

### LLM multi-session tasks (C vs B)

`benchmarks2/tasks/llm_multi_session.yaml` contains **5 sessions × 2 notes = 10 notes** and
**8 query tasks** requiring facts from sessions 1–5. Both configs see the **same 10 notes**:

- **B — persistent global RAG index:** all session notes are chunked (~400 chars, overlap 80;
  each short note is one chunk), embedded with multilingual fastembed, and searched top-3
  across the whole accumulated index for every query.
- **C — Capsule Memory:** one shared repository across sessions; each note is seeded as one
  `confirmed` capsule (summary and payload answer = note text) in its session; each query
  uses `TurnExecutor` with `embed_backend="fastembed"` and `llm_backend="ollama"`, fresh
  query-session id, `router_top_k=3`, `prefetch_enabled=False`, `kv_checkpoints_enabled=False`,
  `ann_backend="brute"`. Chunk/slice token space remains hash (prototype limitation).

The query prompt and `build_llm_prompt` template are the same for B and C. C does not read a
different model or temperature. C's executor still has the standard architecture (capsules,
ANN, slices, trace), but this scenario does not test provenance/GC/NSI status in the prompt:
those are system-only here (see gaps #29).

### Metrics

- **System checks:** exact expected/actual match; category pass counts and selected measured
  values (dangling edge counts, statuses, memory bytes).
- **LLM tasks:** `task_success` by `contains`/exact; `token_consumption` = mean word count of
  the exact full prompt from `build_llm_prompt` (not a model tokenizer); `latency_seconds` =
  `time.perf_counter()` around `LLMBackend.generate` only (mean/median, warmup excluded);
  `memory_growth_bytes` = bytes under the per-config work directory (B: chunk+embedding JSON;
  C: capsules/SQLite; no fake KVPT because KV checkpoints are disabled in C here);
  `cost_per_successful_task` = total prompt words / passed tasks (conditional unit, not money).
- **Recall@K / context precision:** **not measured** — no formal gold chunk/capsule labels
  were attached to the tasks.

## Results

### System checks

| Category | Passed | Key observed values (this run) |
|---|---:|---|
| Provenance | **5/5** | archive A → dangling_children `[B]`, 1 dangling edge; dangling delete blocked; `archive` archived `[B]`; `strict` blocked; `archive_transitive` archived `[B, C]` |
| GC / lifecycle | **2/2** | TTL: old stale 20, fresh active 20, restore active, files preserved; archive/delete: 20 stale + 1 active, 10 deleted, fresh recall true, stale recallable true, archived excluded true, data_dir 265,287 → 255,754 B |
| NSI | **10/10** | rename → `programming`; direct merge → `general` (chain 1); merge chain → `code` (chain 2); split → non-active `split`; merge-into-split → non-active `split` (chain 2); deprecate → non-active; missing/unknown version → `misc`, fallback+dangling; assignment follows merge; split assignment rejected |
| Outcome | **3/3** | tracker: `confirmed`, `failed`, `inferred`, `unknown`; prefetch: 2 good cached, 0 failed cached, 2 scheduled (failed skipped); routing gap: 1 routed, failed capsule routed, outcome-aware routing absent |
| **Total** | **20/20** | |

The GC delete memory values are measured after closing SQLite connections (so WAL files are
not inflating the "before" measurement). The reduction is small (~9.5 KB in this workload)
because embedding/DB rows dominate this synthetic small-note scenario; the check verifies
that removing archived capsules lowers persisted bytes rather than claiming a large win.

### LLM multi-session (qwen2.5:1.5b-instruct, 8 tasks)

| Config | Task success | Passed | Prompt words/task (mean) | Total words | Latency mean / median (s) | Memory growth | Cost per success |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B — persistent global RAG** | 100.0% | 8/8 | 65.4 | 523 | 2.175 / 2.178 | 113,816 B (0.109 MiB) | 65.4 |
| **C — Capsule Memory** | 100.0% | 8/8 | 65.6 | 525 | 2.159 / 2.152 | 201,280 B (0.192 MiB) | 65.6 |

All eight tasks passed under both configs: codename (session 1), launch city (session 1),
pilot contact and budget (session 2), deployment window (session 3), support email
(session 4), review meeting and rollout office (session 5). No C-over-B quality difference
was measured. Token use is within 0.25 word/task; the latency difference (~0.016 s mean) is
single-run noise and excludes retrieval/embedding work; C's persisted footprint is about
1.8× B's in this small run because C writes capsule files plus SQLite while B writes one
compact chunk+vector JSON.

## What this means

1. **C's differentiating mechanics are correct on the deterministic checks.** Provenance
   dangling detection, cascade modes, TTL/archive/restore lifecycle, persisted-file cleanup,
   NSI redirects/terminals/fallback, outcome finalization and prefetch filtering behave as
   documented. This is evidence of implementation correctness, not of LLM quality advantage.
2. **Multi-session recall alone is not a differentiator against a strong RAG baseline.**
   When B keeps one persistent global chunk index over the same notes, it matches C at 8/8
   with essentially the same prompt size and less disk. A fair negative result: Benchmark 2
   does not show a recall gain for capsules in this scenario.
3. **Two architectural gaps prevent testing the strongest LLM claims today.**
   - Outcome-aware routing is absent: `TurnExecutor._route` ignores outcome, and a failed
     capsule is still selected. The prefetch filter works, but it is not retrieval-time
     reuse. Tracked in [#28](https://github.com/AL0R0T0M/capsule-memory/issues/28).
   - Provenance/dangling/NSI status is not surfaced to the real LLM context; the model only
     sees payload text. This is why provenance/NSI are system checks here, not LLM tasks.
     Tracked in [#29](https://github.com/AL0R0T0M/capsule-memory/issues/29).
4. **Outcome reuse is not claimed as measured.** The system check verifies tracking and
   prefetch filtering and explicitly records the routing gap; no LLM outcome-reuse success
   or token advantage is claimed.

## Limitations

- **System checks are small deterministic scenarios**, authored with the harness, using hash
  embeddings and synthetic capsules; they validate documented invariants, not production
  scale, concurrent writers, crash recovery or real-world note distributions. Expected
  values encode the current documented semantics; a deliberate gap check (outcome routing)
  is expected to fail future behavior and must be updated when #28 is implemented.
- **Memory numbers are persisted bytes on disk**, not RAM/VRAM; GC memory is measured in a
  small synthetic workload after closing SQLite. B and C use different storage formats, so
  the disk comparison is indicative, not a normalized storage benchmark.
- **LLM scope:** only `qwen2.5:1.5b-instruct` (Q4_K_M) on one machine; 8 tasks, 5 sessions,
  10 short notes, one run, no confidence intervals. Both configs hit the 8/8 ceiling, so the
  benchmark cannot distinguish small quality differences. A 7B+/frontier model may behave
  differently; no such claim is made.
- **Seeded notes, fresh query executors.** C's notes are seeded as completed capsules and
  each query runs in a fresh executor session sharing the repository; this is cross-session
  recall, not a multi-turn conversation with draft/outcome/promotion dynamics. B's index is
  a single persistent global chunk store.
- **Prototype limits remain:** chunk/ANN token space is hash (even with fastembed text
  retrieval), KV checkpoints are fake and disabled here, `attention_ema` is a proxy, LoRA
  is fake. Benchmark 2 cannot validate real KV/attention/LoRA.
- **Token estimate and latency scope:** prompt words, not tokenizer tokens; latency covers
  only backend `generate`; embedding, retrieval, seeding and SQLite work are outside it.
- **Not measured:** Recall@K/context precision (no gold labels), end-to-end wall time,
  RAM/VRAM, provenance/NSI/outcome effects on LLM answers (gaps #28/#29), and any 7B/frontier
  model behavior.

## Reproduce

```bash
uv sync --extra fastembed
ollama pull qwen2.5:1.5b-instruct
uv run python benchmarks2/run.py --scenario system --out benchmarks2/results/system.json
uv run python benchmarks2/run.py --scenario llm --model qwen2.5:1.5b-instruct --seed 0 --out benchmarks2/results/llm.json
# one suite from a chosen YAML file:
uv run python benchmarks2/run.py --tasks-file benchmarks2/tasks/system.yaml --out benchmarks2/results/system.json
uv run python benchmarks2/run.py --tasks-file benchmarks2/tasks/llm_multi_session.yaml --out benchmarks2/results/llm.json
uv run pytest -q -m slow tests/integration/test_benchmarks2_slow.py
```

`benchmarks2/results/` is git-ignored. Combined sanitized raw reports are in
[`docs/BENCHMARK2_RESULTS_1.5B.json`](BENCHMARK2_RESULTS_1.5B.json). Normal CI runs the
system checks and mock-backend LLM harness without Ollama or fastembed.

## Follow-up issues found by this benchmark

- [#28 — Outcome-aware routing: use confirmed/inferred experience in retrieval](https://github.com/AL0R0T0M/capsule-memory/issues/28)
- [#29 — Surface provenance/dangling/NSI status in LLM context](https://github.com/AL0R0T0M/capsule-memory/issues/29)

Benchmark 1 is unchanged: [docs/BENCHMARK.md](BENCHMARK.md).
