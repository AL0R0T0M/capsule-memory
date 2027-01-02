# Benchmark 3 — public L1, differentiators L2, operational L3

API-model comparison of Capsule Memory with baselines and (when keys/SDKs are available)
competitors. See `docs/BENCHMARK3.md` / `docs/BENCHMARK3.ru.md` for methodology, results and
honest limitations.

## Layers

- **L1 — public datasets:** LongMemEval (`longmemeval_s_cleaned.json`, 500 questions incl.
  30 `_abs` abstention) and LoCoMo (`locomo10.json`, 10 dialogues, 1986 QA incl. 446
  adversarial category-5 items). Default CLI mode is **reduced** (LongMemEval 60
  answerable + 30 abstention; LoCoMo 10 normal + 5 adversarial per dialogue; explicitly
  recorded in `sampling`). Full L1 requires an explicit `--full-l1` decision and budget.
- **L2 — differentiators:** synthetic scenarios (`benchmarks3/tasks/l2_differentiators.yaml`)
  for provenance/dangling, GC/lifecycle, NSI redirects, outcome reuse and trust boundary.
  Marked `synthetic; not comparable to public leaderboards`.
- **L3 — operational:** latency (p50/p95), token/word consumption, persisted memory growth
  and API calls per query; aggregated over every completed L1/L2 trial. Cost in USD is
  `not measured (subscription; no price table provided)`; API usage tokens are recorded when
  the gateway returns `usage`.

## Systems

- Baselines (built-in, no new dependencies): `fullcontext`, `naiverag` (BM25 + dense RRF),
  `truncation`.
- `capsule_memory` (Capsule Memory; L2 defaults to `C_full` = outcome-aware routing +
  provenance/NSI warnings; optional `:C_no_outcome`, `:C_no_provenance`, `:C_default`
  ablations via `--systems`).
- Optional competitors: `mem0`, `zep` (Zep/Graphiti), `letta`, `cognee`. They are **not**
  added to `pyproject.toml`/`uv.lock` and require keys/SDKs; without them the runner records
  `not measured (no key/SDK)` and continues. To try a competitor later, install its SDK
  yourself (e.g. `pip install mem0ai`, `zep-cloud`, `letta`, `cognee`) and set its key
  (`MEM0_API_KEY`, `ZEP_API_KEY`, `LETTA_API_KEY`, `COGNEE_API_KEY`). The adapter wiring is
  deliberately conservative in this release: availability is checked, but competitor
  responses stay `not measured` until the SDK-specific wiring is verified.
- Managed variants (Mem0 managed, Zep Cloud) are proprietary and not directly comparable to
  OSS; vendor-reported scores (e.g. Mem0 92.5% LoCoMo, 94.4% LongMemEval; Zep 71.2%
  LongMemEval; Letta Recall@5 0.783 on AgentMemBench) are never substituted for own runs —
  cite them only as “as reported by vendor; not independently reproduced”.

## Datasets and cache

Datasets are downloaded into `benchmarks3/datasets/cache/` (git-ignored) and never
committed:

```bash
uv run python -m benchmarks3.datasets.sources all          # LongMemEval cleaned S + LoCoMo
# or: python -m benchmarks3.datasets.sources longmemeval oracle
```

Verified schemas (as of this harness):
- LongMemEval cleaned: `question_id`, `question_type`, `question`, `answer`, `question_date`,
  `haystack_dates`, `haystack_session_ids`, `haystack_sessions`, `answer_session_ids`;
  abstention = `question_id` ending in `_abs` (30/500).
- LoCoMo: 10 dialogues with `conversation` (`session_N`, `speaker`, `dia_id`, `text`),
  `qa` (`question`, `answer?`, `evidence`, `category`, `adversarial_answer?`); category 5 =
  446 adversarial items (444 without gold `answer`), evidence ids like `D1:3`.

No dataset files or credentials are committed; `benchmarks3/results/` and the cache are
ignored.

## Running

```bash
# reduced L1 + L3 metrics (key only from env; default reduced sampling)
export OPENCODE_API_KEY="..."   # never commit/log it
uv run python -m benchmarks3.run --layer l1 --out benchmarks3/results/bench_l1.json

# L2 differentiators (synthetic)
uv run python -m benchmarks3.run --layer l2 --out benchmarks3/results/bench_l2.json

# L3 aggregation from an existing trials JSONL (no API calls)
uv run python -m benchmarks3.run --layer l3 \
  --trials-file benchmarks3/results/bench_l1.trials.jsonl --out benchmarks3/results/bench_l3.json
```

Useful flags: `--systems`, `--datasets`, `--model`, `--judge-models` (default auto: one
extra chat model if `/models` exposes one, otherwise the answer model as single judge),
`--no-judge`, `--repeats`, `--seed`, `--embed-backend hash|fastembed`, `--top-k`,
`--max-context-chars`, `--answer-max-tokens`, `--temperature`, `--capsule-variant`,
`--full-l1`, `--lme-answerable`, `--lme-abstention`, `--locomo-normal`,
`--locomo-adversarial`, `--locomo-dialogues`, `--bootstrap-resamples`, `--bootstrap-seed`,
`--lme-file`, `--locomo-file`, `--no-download`, `--workers N` (parallel answer/judge calls
per episode; default 1). The chat client sends the required `x-opencode-session` header and
retries transient transport errors; judge calls use 256 max tokens (reasoning models need
room for reasoning before the YES/NO answer). Reasoning answer models such as `hy4-flash`
spend completion tokens on hidden reasoning first: with `--answer-max-tokens 1024` a call
can finish with empty content (`finish_reason=length`); the `hy4-flash` + fastembed pilot
used `--answer-max-tokens 8192`. For multilingual fastembed pass both flags explicitly:
`--embed-backend fastembed --fastembed-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(384-dim text space). Capsule Memory L1 capsules have no chunks, so the repository chunk
ANN (always hash space, 64-dim) stays empty and is never mixed with the capsule text
space; NaiveRAG embeds its chunks and queries with the same fastembed model. Empty
`content` responses from reasoning models are retried up to 2 times with the same model
(no substitution) before stopping with an error that includes `finish_reason`. Adapter
stats record `embedder_model`/`embedder_dim`; the expanded L1 pilot results are in
`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json` and `docs/BENCHMARK3.md`/`.ru.md`.

### Resumability and rate limits

Every completed trial is appended to `<out>.trials.jsonl` (or `--trials-file`). Re-running
the same command skips completed trials. On HTTP 429 (or another API error) the runner
stops, writes a partial report with `stopped` (`reason`, `completed_trials`,
`remaining_trials`) and exits with code 2; resume with the same command when the limit
resets. No secrets are written to JSON/logs; reports contain sanitized metadata only.

## Answer, judge and fairness

- One answer prompt and one answer model for every system (`benchmarks3/judge.py`); only
  the retrieved context and optional Capsule Memory warnings differ. Same ingestion
  sessions, same `top_k`, same context character budget (`--max-context-chars`);
  `FullContext` truncation is recorded as `context_truncated`.
- Judge: deterministic checks (normalized exact/F1, containment, abstention detector,
  adversarial-trap check) plus optional LLM judge(s) returning YES/NO; with two judges the
  result is their average. `single_judge` and `judge_models` are recorded in the report.
- Repeats: 2 by default; paired cluster bootstrap CI by task (`benchmarks3/stats.py`,
  same algorithm as Benchmark 2: 10,000 resamples, seed 0).
- Honest results: negative outcomes are reported, `not measured`/`not supported` are
  explicit, L2 is synthetic, frontier/other competitors without keys are not fabricated.

## Tests

- `tests/unit/test_benchmarks3.py` — offline mock tests (no API/datasets): adapters,
  dataset loaders/sampling on fixtures, metrics, judge/client transport, L1/L2/L3 runner,
  resume/429 partial report, sanitization, no keys in JSON.
- `tests/integration/test_benchmarks3_slow.py` — slow live smoke (`-m slow`), skipped with
  a clear reason without `OPENCODE_API_KEY` or cached datasets; not run in baseline CI.
