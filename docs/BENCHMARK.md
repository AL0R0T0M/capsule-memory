# Benchmark: A (truncation) vs B (RAG) vs C (Capsule Memory)

[Русский](BENCHMARK.ru.md)

**Bottom line:** on this small 20-task smoke test with the 1.5B local model, both retrieval
configs beat truncation (A: 5/20), but **Capsule Memory did not beat RAG** (C: 19/20, B:
20/20). RAG also used slightly fewer prompt words and about 2.4× less persisted storage in
this run. This is a negative result for the hypothesis that capsules improve task success at
this scale; it is not evidence that the capsule model is useless. The benchmark exercises
single-turn retrieval from short notes, not the lifecycle/provenance/GC features that
distinguish capsules from chunks. The honest conclusion is: **no C-over-B advantage was
measured here**.

## Run environment

- Windows host: NVIDIA RTX 2060 SUPER 8 GB VRAM, 16 GB RAM, Intel i5-9400.
- Ollama 0.40.26, `qwen2.5:1.5b-instruct` (986 MB, GPU, context 4096), `temperature=0.0`.
- `embed_backend="fastembed"` with
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims).
- One fixed task order, seed `0`; one warmup generation per config (~2.08 s) excluded from
  all metrics; one run per config (no repeated-run confidence intervals).
- Harness: `benchmarks/run.py`; raw results:
  [`BENCHMARK_RESULTS_1.5B.json`](BENCHMARK_RESULTS_1.5B.json). The git-ignored
  `benchmarks/results/` directory holds the same A/B/C files locally.

## Tasks

`benchmarks/tasks/tasks.yaml` contains **20 automated tasks** — 7 coding, 7 QA, 6 multi-step —
plus **2 optional human tasks** that are listed but not run automatically. Each automated task
is self-contained: a short setup of several notes/documents, one user prompt and a success
criterion.

- 6 coding tasks are graded by `test_command` (isolated temporary directory, 10 s timeout,
  minimal environment, proxy variables pointing at a closed local port, trusted YAML only).
  The SQL task is graded by required SQL patterns (`contains`).
- QA/multi-step tasks use `contains` (single/any/all values, case-insensitive) or normalized
  `exact`. The “unknown” task accepts both “I don't know” and “not enough information”.
- Setup contains the relevant note(s) and unrelated distractor notes. With the default
  truncation budget of **220 words**, the relevant early note is dropped in the truncation
  config while retrieval can still find it.
- The setup/note/query pattern is synthetic and authored together with the harness; it is not
  an independently held-out benchmark.

## Configurations

All three configs call the same `OllamaBackend` (`qwen2.5:1.5b-instruct`,
`temperature=0.0`, `num_ctx=4096`, `num_predict=256`, `timeout=120 s`) and use the same
`build_llm_prompt` template. `--seed 0` is recorded and applied; task order is fixed.

| Config | What it does |
|---|---|
| **A — truncation** | Concatenates the task setup notes and keeps only the **last 220 words** as context. No retrieval or storage. |
| **B — RAG** | Splits setup notes into chunks of ~**400 characters** with **80-character overlap**, embeds chunks with multilingual fastembed, selects the **top 3** by cosine similarity, and passes them as context. No graph/provenance. Persists a per-task JSON index (chunks + vectors) to measure storage. |
| **C — Capsule Memory** | Runs `TurnExecutor` with `embed_backend="fastembed"`, `llm_backend="ollama"`, one fresh data directory per task, and one confirmed capsule seeded per setup note (summary and answer = note text; hash-token chunks). Router `top_k=3`; `prefetch_enabled=False`; `ann_backend="brute"`; default fake KV checkpoints enabled; **chunk/ANN token space remains hash**. |

For C, the text retrieval of capsules uses fastembed; the chunk/slice ANN is still the
prototype's hash space. This is a known limitation of v1.0.0 and is not hidden by the
benchmark. For B and C, the LLM sees the selected note texts through the same prompt
builder; A sees only the truncated tail.

## Metrics

- **task_success** — fraction of the 20 automated tasks whose answer passes the task
  criterion.
- **token_consumption** — mean (and total) **word count of the exact full prompt** returned
  by `build_llm_prompt(query, context)` (system instructions + memory context + query). It is
  a uniform estimate, **not** a model-tokenizer count and **not** the completion length.
- **latency_seconds** — `time.perf_counter()` around `LLMBackend.generate` only; mean and
  median across tasks, warmup excluded. Retrieval/embedding pre-processing and test-command
  execution are outside this timer.
- **memory_growth_bytes** — total bytes under the per-config work directory after the run:
  A stores nothing (0); B stores the per-task chunk+embedding JSON; C stores the per-task
  `.capsule` files, SQLite index, fake `.kvpt` checkpoints and generated draft capsule.
  This is persisted bytes, not process RAM/VRAM.
- **cost_per_successful_task** — `total prompt words / passed tasks`; a **conditional unit**,
  not money.
- **Recall@K / context_precision** — **not measured**: the tasks have no per-task gold
  chunk/capsule labels. No numbers are invented for them.

## Results

| Config | Task success | Passed | Prompt words/task (mean) | Total prompt words | Latency mean / median (s) | Memory growth | Cost per success |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A — truncation** | 25.0% | 5/20 | 250.1 | 5002 | 2.410 / 2.274 | 0 B | 1000.4 |
| **B — RAG** | 100.0% | 20/20 | 131.4 | 2628 | 2.349 / 2.244 | 2,327,684 B (2.22 MiB) | 131.4 |
| **C — Capsule Memory** | 95.0% | 19/20 | 133.2 | 2663 | 2.300 / 2.239 | 5,685,453 B (5.42 MiB) | 140.2 |

Cost per success is prompt words per successful task (conditional unit, not money).

### By category

| Category | A — truncation | B — RAG | C — Capsule Memory |
|---|---:|---:|---:|
| Coding (7) | 2/7 (28.6%) | 7/7 (100%) | 7/7 (100%) |
| QA (7) | 3/7 (42.9%) | 7/7 (100%) | 7/7 (100%) |
| Multi-step (6) | 0/6 (0%) | 6/6 (100%) | 5/6 (83.3%) |

Mean prompt words per category: coding A 250.3 / B 152.4 / C 157.6; QA A 248.6 / B 129.9 /
C 127.0; multi-step A 251.7 / B 108.7 / C 111.8.

## What the numbers say

1. **Retrieval clearly beats recency-only truncation on this setup.** A passes 5/20. Its
   passes are two coding tasks where the model can implement a generic function from the
   prompt alone (`dedupe`, `chunk_list`), two recency/update QA tasks where the answer is in
   the last notes (`updated_drink`, `latest_launch_date`), and the unknown CEO task. A passes
   no multi-step tasks because the relevant facts are early and get truncated away.
2. **B and C are both near the ceiling; B is slightly ahead.** B passes 20/20, C 19/20. C's
   only failure is `multi_02_receipt_total`: its context contains both receipts (retrieval
   worked), but the 1.5B model answered “11 dollars” instead of 32; B answered 32. This is a
   generation/arithmetic failure, not a retrieval miss, but it still counts as a failed task.
3. **No C-over-B quality gain was measured.** On 20 short single-turn tasks, a simple
   top-3 RAG baseline is at least as good as Capsule Memory. Token use is similar (B 131.4 vs
   C 133.2 words/task); the latency difference (2.35 vs 2.30 s mean) is within a single-run
   noise band and excludes retrieval overhead.
4. **C uses more persisted bytes in this run.** C grows about 5.42 MiB vs B 2.22 MiB because
   C writes `.capsule` files, SQLite index, fake `.kvpt` checkpoints and a generated draft
   capsule per task; B writes a compact per-task JSON chunk+embedding index. The formats and
   feature sets are different, so this is not a storage-engine comparison — but it is the
   measured prototype footprint.
5. **A's low success drives a poor conditional cost.** A uses ~250 prompt words per task yet
   succeeds only 5/20 times, so its prompt-words-per-success is 1000.4 vs 131–140 for B/C.
   This is not a monetary cost.

The benchmark therefore supports a modest, useful claim: indexing setup notes and retrieving
the relevant parts helps a small local model compared with naive truncation. It does **not**
show that capsules beat ordinary chunk RAG on task success, prompt size, latency or storage
at this scale.

## Limitations (read before quoting)

- **1.5B model.** `qwen2.5:1.5b-instruct` is small; the failures above are model failures as
  much as architecture signals. Results may differ substantially with 7B+ or frontier models.
  Nothing here justifies a general claim about larger models.
- **20 tasks, one run.** The sample is small, synthetic, not independently held out, and has
  no repeated-run confidence intervals. A one-task difference (19/20 vs 20/20) is noise-sized.
- **Single-turn retrieval only.** C creates a fresh executor per task and seeds setup notes;
  it does not test long multi-turn conversations, capsule reuse, outcome tracking, GC,
  provenance, prefetch or adapter routing — the features that distinguish C from B.
- **Prototype limitations.** Chunk/ANN tokens in C remain hash tokens; KV checkpoints are
  fake SHAKE-256 layers; `attention_ema` is not real attention; LoRA is not trained or
  composed. Fake KV checkpoints are enabled in C and add storage overhead. C uses
  `prefetch_enabled=False` and `ann_backend="brute"` for deterministic runs.
- **Token estimate, not tokenizer.** Prompt words are counted from the exact prompt string
  for all configs; completion tokens, embedding tokens and provider-specific tokenization
  are not counted.
- **Latency scope.** The timer covers only the backend `generate` call; fastembed retrieval,
  capsule seeding, SQLite/KVPT work and `test_command` execution are outside it.
- **Memory scope.** `memory_growth_bytes` is bytes on disk under a per-config work directory,
  not RAM/VRAM and not a normalized storage benchmark. A has no store by design.
- **Grader is trusted-YAML only.** `test_command` runs in a temporary directory with a
  timeout, minimal environment and proxy variables pointed at a closed local port, but this
  is not a full OS/network sandbox; never pass untrusted task files to the harness.
- **Two optional human tasks are not in the metrics.** They are included in the task file
  for manual review only.

## What this benchmark does not measure

**Benchmark 1 measures retrieval quality, not the differentiating features of Capsule
Memory.** It compares A (truncation), B (RAG) and C (Capsule Memory) on 20 single-hop tasks.
Retrieval beats truncation (A 5/20), but no C-over-B quality gain was measured (B 20/20,
C 19/20). This does not mean the capsule architecture has no advantage; it means this
benchmark does not test what distinguishes C from B.

Not measured here:

- **Provenance / dangling / cascade** — B depending on A, archiving/deleting A and detecting
  the dangling dependency or applying `delete_capsule` cascades.
- **GC / lifecycle / TTL / archive** — memory growth before/after GC, recall after GC,
  `archive_transitive` and stale/archived exclusion.
- **NSI** — merge/rename/split of groups and resolving old capsules to the current name.
- **Outcome reuse** — repeated tasks reusing `confirmed`/`inferred` capsules.
- **Multi-session memory** — accumulation and recall across 3–5 sessions.
- **Prefetch / `attention_ema` / KVPT** — fake or proxy mechanisms in the prototype.

Benchmark 2 is now implemented: [docs/BENCHMARK2.md](BENCHMARK2.md) (tracking issue
[#25](https://github.com/AL0R0T0M/capsule-memory/issues/25)). It measures the differentiating features — provenance/dangling/cascade,
GC/lifecycle, NSI and outcome tracking/prefetch filtering as deterministic system checks,
plus multi-session recall as LLM C-vs-B tasks. Benchmark 1 still cannot support claims
that Capsule Memory is better than RAG on retrieval quality alone; the outcome-aware
routing gap and provenance/NSI status-in-context gap are tracked in [#28](https://github.com/AL0R0T0M/capsule-memory/issues/28) and
[#29](https://github.com/AL0R0T0M/capsule-memory/issues/29).

## Reproduce

Prerequisites: Ollama with `qwen2.5:1.5b-instruct` pulled, and `uv sync --extra fastembed`.

```bash
uv sync --extra fastembed
ollama pull qwen2.5:1.5b-instruct
uv run python benchmarks/run.py --config A --model qwen2.5:1.5b-instruct --seed 0 --out benchmarks/results/A.json
uv run python benchmarks/run.py --config B --model qwen2.5:1.5b-instruct --seed 0 --out benchmarks/results/B.json
uv run python benchmarks/run.py --config C --model qwen2.5:1.5b-instruct --seed 0 --out benchmarks/results/C.json
uv run pytest -q -m slow tests/integration/test_benchmark_slow.py
```

`benchmarks/results/` is git-ignored. The combined raw reports used for the tables above are
in [`docs/BENCHMARK_RESULTS_1.5B.json`](BENCHMARK_RESULTS_1.5B.json). Normal CI runs the
mock-backend harness tests without Ollama or fastembed.

## What would make the next benchmark stronger

- More tasks, multiple runs/seeds, and an independently authored or held-out task set.
- Larger models (for example 7B+ with enough VRAM, or a frontier API model) and a fixed
  model/hardware report for every run.
- Multi-turn and long-horizon tasks where capsule lifecycle, provenance, outcome tracking,
  GC and prefetch can matter, not just single-turn retrieval.
- Gold retrieval labels for Recall@K/context precision.
- Separate end-to-end latency and cost accounting for embedding, retrieval and generation.
- Real KV/attention/LoRA backends before claiming anything about those layers.
