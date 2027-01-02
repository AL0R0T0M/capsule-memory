# Changelog

**English** | [Русский](CHANGELOG.ru.md)

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Release dates: `2026-12-28` for 0.6.0 (initial public release), `2026-12-31` for 1.0.0
(prototype closed) and `2027-01-01` for 1.1.0; 0.7.0–0.11.0 follow their merged commits
(`2026-12-30`–`2026-12-31`).
Earlier phases 0.1.0–0.5.0 are marked `TBD` because their historical dates were not preserved.
See [CHANGELOG.ru.md](CHANGELOG.ru.md) for the Russian version.

## [Unreleased]

### Added

- `post-prototype` staging branch bootstrap (`2.0.0.dev0`): `docs/POST_PROTOTYPE.md`
  (EN + RU) with the Phase 1–3 plan, branch/version policy, extraction strategy and
  same-prefix / backend capability boundaries; empty `capsule_memory_runtime` package
  skeleton (`src/capsule_memory_runtime/`); CI triggers now also run for the
  `post-prototype` branch (push and pull requests); version `2.0.0.dev0` in
  `pyproject.toml`, `capsule_memory.__version__`, `capsule_memory_runtime.__version__`,
  `uv.lock` and the OpenCode Go `User-Agent`. `main` stays at `v1.1.0`.
- Real KV state checkpoints (KVPT v2, issue #13; `Refs #13` on `post-prototype`):
  `version=2` KVPT with raw `llama_cpp` state bytes in a single frame, META
  `KvCheckpointStateMeta` (`model_fingerprint`, `n_ctx`, `rope_theta`, `tokenizer_id`,
  `state_sha256`, `prefix_sha256`, `prefix_token_count`, `dtype`, `content_hash`),
  same-prefix guard, v1 artifacts/readers unchanged; `LlamaCppBackend` in-memory
  `save_state`/`load_state`, `model_fingerprint`, `tokenizer_id`, `rope_theta`,
  `tokenize_text`, `capture_prefix_state` (`generate` unchanged); `KvCheckpointBank`
  `create_real_state`/`load_real_state` + `KVCheckpointIncompatibleError`;
  `Settings.kv_real_state=False` (env `CAPSULE_MEMORY_KV_REAL_STATE`) is opt-in and only
  active with `llm_backend="llama_cpp"`: same-prefix load or real prefill, with fallback
  to fake KV/prefill; CLI `kv show` supports v2; mock + slow tests (the GGUF slow test
  skips without a model), docs EN/RU. No SQLite schema change; native
  `state_save_file`/`state_load_file` persistence remains #38.
- Benchmark 3 harness (`benchmarks3/`, API-model L1/L2/L3; `2.0.0.dev0`): resumable CLI
  (`run.py`) with L1 public dataset loaders/sampling for LongMemEval (500 questions, 30
  `_abs` abstention) and LoCoMo (10 dialogues, 446 adversarial; BEAM marked `not measured
  (budget)`), default reduced sampling; L2 synthetic differentiator tasks (provenance, GC,
  NSI, outcome reuse, trust boundary; `synthetic; not comparable to public leaderboards`);
  adapters for Capsule Memory (with `C_full`/ablations and admin operations), FullContext,
  NaiveRAG (BM25 + dense RRF), truncation, and lazy optional competitor placeholders
  (Mem0/Zep/Letta/Cognee, `not measured (no key/SDK)` when unavailable; no new mandatory
  or optional dependencies); shared OpenCode Go chat client (env `OPENCODE_API_KEY` only),
  judge with deterministic checks + one/two LLM judges, paired cluster bootstrap CI, L3
  operational metrics (latency p50/p95, tokens/usage, memory, API calls; USD cost
  `not measured` on subscription). JSONL trial checkpoint with 429/auth stop and resume,
  sanitized report, git-ignored `benchmarks3/results/` and dataset cache, offline mock
  tests + slow live smoke (skips without key/dataset), `docs/BENCHMARK3.md`/`.ru.md`
  methodology (results/`docs/BENCHMARK3_RESULTS.json` follow in the results PR), CI ruff
  includes `benchmarks3`.
- Benchmark 3 pilot results (`docs/BENCHMARK3_RESULTS.json`, `docs/BENCHMARK3.md`/`.ru.md`):
  sanitized report of L1 pilot (LongMemEval 1 answerable + 1 abstention, LoCoMo 1 dialogue
  with 1 normal + 1 adversarial; 4 systems × 2 repeats = 32 trials; `deepseek-v4.1-flash`
  answer + two LLM judges `deepseek-v4.1-flash`/`mimo-v2.6-flash`; hash embeddings),
  L2 synthetic differentiators (20 tasks × 4 systems × 2 repeats = 160 trials; 94
  completed, 66 `not supported`; deterministic checks only) and L3 operational metrics
  (126 completed trials, 190 API calls). `capsule_memory:C_full` 36/40 (90.0%) on L2 vs
  12/18 (66.7%) on baseline-supported tasks, with a real trust-boundary failure (answered
  an injected WiFi password) and two heuristic abstention-detector false negatives; L1
  pilot shows no Capsule Memory advantage (tied on LongMemEval 2/4, below `fullcontext`
  2/4 vs 4/4 on LoCoMo). Agreed reduced L1, full L1 and BEAM are `not measured (budget /
  gateway latency)`; competitors `not measured (no key/SDK)`. Harness: OpenCode Go
  `x-opencode-session` header, transient transport retries, judge max tokens 256,
  `--workers` parallel calls, `--locomo-dialogues` limit, judge latency aggregation fix.
- Benchmark 3 L1 rerun with `hy4-flash` + fastembed multilingual
  (`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`, `docs/BENCHMARK3.md`/`.ru.md`): expanded
  pilot of LongMemEval (10 answerable + 5 abstention) and LoCoMo (2 dialogues × 1 normal +
  1 adversarial), 4 systems × 2 repeats = 152 trials, answer `hy4-flash` (OpenCode Go;
  `OpenAICompatBackend` probe with the id passed, `--answer-max-tokens 8192` because it is
  a reasoning model), same two judges, text embeddings `fastembed` multilingual
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim; Capsule Memory
  L1 capsules have no chunks so the hash chunk ANN stays empty; NaiveRAG chunks use
  fastembed). Results: on LongMemEval `capsule_memory` 24/30 (80.0%, CI 60–100%) vs
  `naiverag` 20/30 (66.7%), `fullcontext`/`truncation` 10/30 (33.3%); matched old
  DeepSeek+hash → new subset `capsule_memory` success 50%→100%, Recall@5 25%→100%, MRR
  0.17→0.67 (`naiverag` 50%→100%, R@5 75%→100%, MRR 0.60→1.00; `fullcontext`/`truncation`
  unchanged); LoCoMo `capsule_memory` 6/8 (75.0%) still below `fullcontext` 8/8 (100.0%).
  Confounded with the answer-model change (not an isolated embedding ablation); agreed
  reduced L1, full L1 and BEAM remain `not measured`; L2 not rerun. Harness:
  `ChatClient` retries empty content (reasoning-model truncation) up to 2 times with the
  same model, includes `finish_reason` in the error, and adapter stats record
  `embedder_model`/`embedder_dim` (Capsule Memory also records that the hash chunk space is
  unused).

- Tokenizer backend for capsule/chunk tokens (#16, `Refs #16`, `post-prototype`):
  `TokenizerBackend` Protocol (`core/tokenizer.py`) with `FakeTokenizer` (default hash,
  unchanged), `LlamaCppTokenizer` (lazy `llama-cpp-python`, GGUF path from
  `Settings.tokenizer_model` or fallback `llm_model_path`, `llama_cpp:gguf:<sha256>`) and
  `TransformersTokenizer` (lazy `transformers.AutoTokenizer`, new optional extra
  `transformers`, model id in `tokenizer_model`); `TokenizerUnavailableError` and fail-fast
  `create_tokenizer_backend(settings)`. Settings `tokenizer_backend`
  (`hash`/`llama_cpp`/`transformers`, env `CAPSULE_MEMORY_TOKENIZER_BACKEND`) and
  `tokenizer_model` (env `CAPSULE_MEMORY_TOKENIZER_MODEL`). `FakeEncoder`/`TurnExecutor`
  use the tokenizer for `encode`/`decode`/`answer_tokens`; real capsules write
  `tokenizer_id=tokenizer.model_name` and optional `tokenizer_backend` in META only for
  non-hash (hash keeps `Settings.tokenizer_id`, omits the field; old capsules decode as
  `None`); unavailable real backend fails fast in `TurnExecutor.__init__` (repository
  closed); existing capsules with another `tokenizer_id` log `tokenizer_id_mismatch`;
  `embed_tokens`/chunk ANN remain feature-hashed hash space (real chunk ANN is a separate
  follow-up). CLI `tokenizer status|encode|decode`; unit tests with mocked
  llama_cpp/transformers + slow tests that skip without package/GGUF/model; docs EN/RU.

- Attention provider for `attention_ema` (#14, `Refs #14`, `post-prototype`):
  `AttentionProvider` Protocol (`core/attention.py`) with `ProxyAttentionProvider`
  (default; `get_attention -> None`, historical `alpha * 1.0` proxy, demo unchanged),
  `TransformersAttentionProvider` (opt-in lazy `transformers` + PyTorch,
  `output_attentions=True`/eager; last-query-token weights pooled over layers/heads and
  normalized into `AttentionResult` with `weights`/`mean_weight`/`max_weight`/`entropy`/
  `timestamp`) and `create_attention_provider(settings)` (fail-fast; `llama_cpp` attention
  is an explicit TODO `AttentionUnavailableError` because llama-cpp-python exposes no
  attention weights; API backends `opencode_go`/`ollama` stay on proxy). Settings
  `attention_backend` (`proxy` default, `transformers`, `llama_cpp`, env
  `CAPSULE_MEMORY_ATTENTION_BACKEND`) and `attention_model` (env
  `CAPSULE_MEMORY_ATTENTION_MODEL`); `attention_backend="transformers"` requires
  `tokenizer_backend="transformers"` with the same model id (fail-fast; hash token ids are
  rejected). `SliceCache.record_access`/`get` accept `attention_value` (validated `[0,1]`
  before mutation; `ema = alpha*value + (1-alpha)*ema`, default `None` keeps the proxy);
  `SqliteIndexRepository.record_access` accepts optional `attention_value`. `TurnExecutor`
  fails fast on unavailable provider (repository closed), uses attention mass on
  `slice_tokens + query_tokens` (capped at `MAX_ATTENTION_TOKENS=512`), initializes the
  first real slice access from attention, capsule EMA from mean slice mass, falls back to
  proxy with warning `attention_provider_fallback` on runtime provider errors/`None`/
  invalid output, and records `TurnOutput.attention_source`/`attention_fallbacks` (also in
  `turn_completed` logs). CLI `attention status`; unit tests with mocked
  transformers/torch + cache/repository/executor/CLI tests and a slow skip test; docs
  EN/RU. Benchmark 1/2/3 untouched (proxy default).

## [1.1.0] - 2027-01-01

**Feature release on top of v1.0.0.** Keeps all six phases and the post-prototype work from
0.7.0 to 0.11.0 (multilingual `fastembed`, `embedding_model` metadata and outcome
calibration, `archive_transitive`, `float16` ADPT/KVPT, opt-in Ollama) and adds the items
below.

### Added

- Opt-in outcome-aware routing (#28): `Settings.outcome_aware_routing` (default `False`,
  env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`). When enabled, `_route()` excludes
  `failed` capsules on all paths (session history, ANN hits, `SEMANTIC_KNN` neighbors,
  widening the ANN fetch window before filtering) and breaks score ties in favor of
  `confirmed`/`inferred` over `draft`/`unknown` (then `capsule_id`). No numeric boost or
  band priority; `archived` is never routed; default `False` keeps the previous routing
  and demo numbers unchanged. Docs/architecture updated; new
  `tests/unit/runtime/test_outcome_routing.py`.
- Opt-in provenance/NSI warnings in real-LLM context (#29):
  `Settings.include_provenance_in_context` (default `False`, env
  `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`). `build_llm_prompt(query,
  context=(), *, warnings=())` adds a `Warnings:` block before `User:`; `LLMBackend.generate`
  gains a keyword-only `warnings=()` (Ollama forwards it, `FakeLLMBackend` ignores it, old
  custom backends without it still work at the default `False`). Executor collects
  warnings for routed capsules only when enabled: dangling provenance (archived/missing
  source), NSI rename/merge/split/deprecated/fallback/resolution failure,
  `content_status=stale/archived`, `outcome=failed`. Warnings are validated, escaped from
  newlines/control characters, deduplicated, sorted, length/count-bounded; without
  warnings the prompt is byte-for-byte identical to the previous one. Docs/architecture
  updated; tests in `test_llm.py`, `test_llm_ollama.py`, `test_provenance_warnings.py`.
- Stronger Benchmark 2 rerun (v1.1.0): 21/21 deterministic system checks (adds
  `outcome_04_routing_enabled` for #28); 60 multi-session tasks (10 sessions × 3 notes;
  the original 8 tasks are preserved), 12 isolated outcome-reuse tasks and 12 isolated
  provenance/NSI tasks, each run 3 times at `temperature=0.3` without `llm_seed`;
  ablations `B`/`C_full`/`C_no_outcome`/`C_no_provenance`; paired cluster bootstrap 95%
  CIs (10,000 resamples, fixed seed) and per-repeat min/max. Results: multi-session
  B 176/180 vs `C_full` 176/180 (97.8%, diff 0.0 pp, 95% CI −1.7…+1.7 pp); outcome
  `C_full` 36/36 (100%) vs B 0/36 and `C_no_outcome` 0/36; provenance/NSI `C_full` 15/36
  (41.7%) vs B 0/36 (0%) and `C_no_provenance` 4/36 (11.1%), `C_full` − `C_no_provenance`
  +30.6 pp (95% CI +8.3…+55.6 pp). Prefetch/GC are documented as not applicable to LLM
  ablations (covered by system checks). `docs/BENCHMARK2.md` / `.ru.md` and
  `docs/BENCHMARK2_RESULTS_1.5B.json` updated (previous v1.0.0 headline kept), README and
  Benchmark 1 docs links updated; version bumped to `1.1.0`. Negative/low results and
  limitations are documented honestly.
- Opt-in `bfloat16` storage for ADPT and KVPT (#19): two-byte little-endian
  values, direct binary64 round-to-nearest-even, finite overflow validation,
  CLI/Settings selection, and matching KV prefetch size accounting. Existing
  float32/float16 bytes and defaults, raw content hashes, and format version 1
  are unchanged for those dtypes; no extra dependencies.
- Benchmark 2 (`benchmarks2/`, issue #25): 20 deterministic system checks for provenance/
  dangling/cascade, GC/lifecycle, NSI merge/rename/split/fallback and outcome tracking/
  prefetch filtering, plus 8 multi-session LLM tasks comparing B (persistent global RAG
  index) and C (Capsule Memory across sessions). Mock tests in normal CI and a slow
  Ollama/fastembed smoke; `benchmarks2/results/` ignored.
- `docs/BENCHMARK2.md` / `.ru.md` and `docs/BENCHMARK2_RESULTS_1.5B.json`: 20/20 system
  checks pass; multi-session LLM is 8/8 for both B and C (no C-over-B gain measured);
  the gaps found then (#28/#29) are implemented in 1.1.0 and the stronger rerun below
  replaces the initial report.
- `benchmarks/` A/B/C harness (issue #22): 20 automated self-contained tasks (7 coding, 7 QA,
  6 multi-step) plus 2 optional human tasks; `benchmarks/run.py` CLI with
  `--config A|B|C`, `--tasks-file`, `--model`, `--out`, `--seed`; A=last-220-word
  truncation, B=fastembed chunk RAG (400/80 chars, top-3), C=Capsule Memory `TurnExecutor`
  with fastembed text retrieval and Ollama generation; mock-backend tests in normal CI and a
  slow real-model smoke test; `benchmarks/results/` ignored.
- `docs/BENCHMARK.md` / `docs/BENCHMARK.ru.md` with methodology, 1.5B results, limitations
  and the raw artifact `docs/BENCHMARK_RESULTS_1.5B.json`. The initial 20-task run has no
  C-over-B quality gain (B 20/20, C 19/20), documented honestly.
- `pyproject.toml`: pytest `pythonpath = ["."]` so the `benchmarks` package is importable in
  CI; CI lint now includes `benchmarks`.
- Optional in-process GGUF generation via `llama_cpp` (#20):
  `Settings.llm_backend="llama_cpp"`, `llm_model_path` (GGUF path), `llm_n_gpu_layers`
  (default 0, ge=-1), lazy import of `llama-cpp-python` through the optional extra
  `llama-cpp` (`uv sync --extra llama-cpp`; no mandatory dependency), `LlamaCppBackend` in
  `runtime/llm_llama_cpp.py`, `check_available()`/`generate()` with the shared prompt +
  warnings and clear `LLMUnavailableError` hints; default `llm_backend="fake"` unchanged;
  mock + slow smoke tests; README EN/RU, ARCHITECTURE TODO and CONTRIBUTING updated;
  persistent native state files (`state_save_file`/`state_load_file`) deferred to #38
  (in-memory `save_state`/`load_state` helpers were dropped as unused).
- OpenCode Go OpenAI-compatible Chat Completions backend (`llm_backend="opencode_go"`):
  `OpenAICompatBackend` uses only stdlib `urllib`, reads `OPENCODE_API_KEY` from the
  environment at request time (never stored/logged/committed), checks availability via
  `GET /v1/models`, and generates through `POST /openai/v1/chat/completions` with
  `build_llm_prompt` (including `Warnings:`) split into system/user messages, a stable
  `x-opencode-session` header and an explicit `User-Agent`. Clear
  `LLMUnavailableError` messages for missing key, 401/403, 429, 404/model-not-found,
  timeout, connection errors, invalid JSON and empty responses. New Settings
  `llm_opencode_base_url` (default `https://opencode.ai/inference/go`; the existing
  Ollama `llm_base_url` default is unchanged), `llm_backend="opencode_go"` accepted,
  `llm_backend="fake"` remains the default; `create_llm_backend` wired. Benchmark 2
  harness gains `--llm-backend opencode_go|ollama`, `--llm-opencode-base-url`,
  `--llm-multi-limit` and `--llm-multi-repeats` (recorded in metadata for reduced runs).
  Mock HTTP tests; no new dependencies.
- Benchmark 2 extended evidence (v1.1.0, docs/benchmark only; no version bump):
  **7B full** `qwen2.5:7b-instruct` (Ollama Q4_K_M, 100% GPU, 100% preflight/warm 2.28 s,
  21/21 system checks; 60×3 + 12×3 + 12×3): multi-session B and `C_full` both 180/180
  (100%; diff 0.0 pp), outcome `C_full` 36/36 vs B/`C_no_outcome` 0/36, provenance/NSI
  `C_full` 16/36 (44.4%; NSI 83.3%, provenance 5.6%) vs B 2/36 and `C_no_provenance`
  1/36 (`C_full` − `C_no_provenance` +41.7 pp, CI +16.7…+66.7). **OpenCode Go reduced**
  `deepseek-v4.1-flash` (30 multi × 2 + 12×3 + 12×3; `max_tokens=1024` for reasoning
  tokens; 827 s; no 429): multi 60/60 vs 60/60, outcome `C_full` 36/36 vs B 1/36
  (substring artifact)/`C_no_outcome` 0/36, provenance/NSI `C_full` 18/36 (50.0%;
  NSI 83.3%, provenance 16.7%) vs B/`C_no_provenance` 0/36 (`C_full` −
  `C_no_provenance` +50.0 pp, CI +25.0…+75.0). Added `--llm-max-tokens` harness option;
  updated `docs/BENCHMARK2.md`/`.ru.md` with 7B and OpenCode Go sections and cross-model
  summary; new sanitized artifacts `docs/BENCHMARK2_RESULTS_7B.json` and
  `docs/BENCHMARK2_RESULTS_GO.json` (no API key); frontier OpenAI/Anthropic APIs remain
  `not measured (no API key/budget provided)`. `docs/BENCHMARK2_RESULTS_1.5B.json` and
  Benchmark 1 untouched.

### Changed

- README EN/RU link the benchmark; the `TODO(Post-prototype)` table drops the implemented
  benchmark row; CONTRIBUTING good-first-issues table drops #22 after it is closed by the
  benchmark PR; current baseline lint command includes `benchmarks`.
- Docs: clarify Benchmark 1 scope ("What this benchmark does not measure") and link
  follow-up #25 (Benchmark 2: differentiating features); CONTRIBUTING/ARCHITECTURE
  updated.
- Benchmark 1 docs now link the implemented Benchmark 2; the temporary
  `TODO(Post-prototype)` rows for the gaps found by it (#28, #29) were removed after both
  features landed; CONTRIBUTING drops #25; CI lint includes `benchmarks2`.
- Docs freshness for v1.1.0: `docs/PUBLISHING.md` (metadata/About `v1.1.0`, 1244 tests /
  96.91% / 64 files, 4 LLM backends, Benchmark 2 1.5B/7B/OpenCode Go, honest caveats),
  GitHub About description; open issue #33 (`llm_seed`) added to the ARCHITECTURE
  `TODO(Post-prototype)` table and CONTRIBUTING (label `help wanted`); README EN/RU name
  `outcome_aware_routing` and `include_provenance_in_context`; docstrings/help, `slow`
  marker description and stale Phase 5/embedding comments refreshed. No code behavior
  changes; version stays `1.1.0`.
- Released as GitHub Release `v1.1.0` with `docs/RELEASE_NOTES_1.1.0.md` (EN + RU)
  and refreshed `docs/PUBLISHING.md` (Latest GitHub Release `v1.1.0`); the `v1.1.0`
  tag points at this release commit.

### Security

- `.env` and `.env.*` are ignored by git and a placeholder-only `.env.example` was added;
  README/CONTRIBUTING (EN/RU) document copying `.env.example` to `.env` for local keys
  such as `OPENCODE_API_KEY`.

## [1.0.0] - 2026-12-31

**Prototype closed.** Capsule Memory v1.0.0 is the final release of the reference prototype:
all six phases and the post-prototype work from 0.7.0 to 0.11.0 are included, and all
prototype issues (#2, #3, #5 and earlier) are closed. It is a reference implementation, not a
production deployment; the API may change in Post-prototype work.

### Included since v0.6.0

- **0.7.0** — multilingual fastembed setting (`MULTILINGUAL_FASTEMBED_MODEL`, RU + EN,
  optional extra; `hash` remains the default) and `kv delete-chunk` (PR #6, PR #7, issue #4).
- **0.8.0** — `embedding_model` metadata with same-dimension model-switch detection,
  ANN exclusion and `embedding rebuild`; outcome-detector question/request guard and
  margin-based semantic calibration (PR #8).
- **0.9.0** — opt-in transitive archive cascade
  `delete_capsule(cascade="archive_transitive")` (PR #9, issue #3).
- **0.10.0** — opt-in `float16` dtype for ADPT and KVPT artifacts
  (`adapter_dtype`/`kv_dtype`, CLI `--dtype`) (PR #10, issue #2).
- **0.11.0** — opt-in real local LLM generation via Ollama (`LLMBackend`/`OllamaBackend`,
  CLI `llm status`/`llm generate`; default remains deterministic `FakeLLMBackend`,
  `llm_backend="fake"`) (PR #11, issue #5).
- Post-prototype docs, tests, migrations and `TODO(Post-prototype)` table updates for the
  items above.

### Release notes

- **Reference prototype, not production.** The contribution is the architecture, file
  formats, invariants and tested reference implementation; the API may change in
  Post-prototype work.
- **Default behavior is deterministic.** `llm_backend="fake"` and `embed_backend="hash"`
  remain the defaults; `fastembed` is an optional extra and Ollama is an external opt-in
  service. No new mandatory dependencies were added after Phase 2.
- **Still mock/fake:** real KV values (KVPT layers are SHAKE-256 generated), real attention
  for `attention_ema`, real LoRA training/weights/composition, and a real tokenizer for
  chunk/ANN tokens (capsule/chunk tokens stay hash tokens). Other real LLM backends
  (`llama.cpp`/`transformers`) are not included.
- **No breaking changes relative to 0.11.0:** v1.0.0 is a milestone release.
- **Verification:** `ruff check src tests scripts`, `mypy --strict src` (61 source files),
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` (1142 passed, 1 skipped,
  9 slow deselected, 96.77% branch coverage), demo exit 0 with
  `confirmed=4, inferred=1, unknown=1, failed=2, draft=1`, quickstart exit 0. Slow
  real-model tests are excluded from CI; Ollama tests skip with a clear reason when the
  server/model is unavailable.
- **Not measured here:** no A/B/C benchmark or performance claim is included in v1.0.0;
  benchmarking is a separate Post-prototype task.
- Full release notes: `docs/RELEASE_NOTES_1.0.0.md`.

### Metadata

- Package version bumped to `1.0.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); README/ARCHITECTURE status and `docs/PUBLISHING.md` refreshed for the release.

## [0.11.0] - 2026-12-31

Closes #5: opt-in real local LLM generation via Ollama while the deterministic fake backend remains the default.

### Added

- `LLMBackend` Protocol, `LLMUnavailableError` and `FakeLLMBackend` in `core/llm.py`
  (`backend_name`, `model_name`, `is_available()`, `check_available()`, `generate(query, *,
  context=(), context_tokens=())`). `FakeEncoder.generate` now delegates to the shared
  `fake_generate` helper; default answers, demo numbers and capsule META bytes are unchanged.
- `OllamaBackend` (`runtime/llm_ollama.py`, stdlib `urllib.request` only, no new mandatory
  dependency): non-streaming `POST /api/generate` with `model`, prompt built from history and
  retrieved capsule text, `stream: false`, options `temperature`/`num_predict`/`num_ctx`;
  `GET /api/tags` availability check (server reachable and model present, implicit `:latest`
  supported). Connection/timeout/HTTP/invalid-JSON/empty-response/model-missing errors raise
  `LLMUnavailableError` with model/base URL and `ollama serve` / `ollama pull <model>` hints;
  no silent fallback to fake. Factory `runtime/llm.py::create_llm_backend(settings)`.
- Settings (opt-in; existing defaults unchanged): `llm_backend` (`"fake"` default | `"ollama"`),
  `llm_model="qwen2.5:1.5b-instruct"`, `llm_base_url="http://localhost:11434"`,
  `llm_n_ctx=4096`, `llm_max_tokens=512`, `llm_temperature=0.0` (0–2),
  `llm_timeout_seconds=60.0`; validation and `CAPSULE_MEMORY_*` env overrides.
- `TurnExecutor(..., llm_backend=None)` integration: `FakeLLMBackend` default; real backends
  fail fast with `check_available()` in the constructor (repository closed on error) and
  propagate `generate` errors without fake fallback. Real backends receive human-readable
  context (history + retrieved capsule `payload.answer`/`query`/summary) and hash
  `context_tokens`; `answer_tokens = FakeEncoder.encode(answer)` stays hash; capsule/chunk
  tokens, chunk ANN and slices are unchanged. Optional `Capsule/CapsuleMeta.llm_model`
  (msgpack key written only when non-None; old capsules decode `None`; no SQLite migration),
  `TraceEvent(kind="llm_generated")` only for real backends, `TurnOutput.llm_backend`
  (`"fake"` default) / `TurnOutput.llm_model` (`None` default), and `llm_backend`/`llm_model`
  fields in `turn_completed` / `capsule_created` logs.
- CLI `llm status [--data-dir DIR]` (backend/model/base_url availability; unavailable →
  `error:` with hint and exit 1, no traceback) and `llm generate TEXT [--data-dir DIR]`
  (direct backend smoke, works with fake too).
- Tests: `test_llm.py` (Protocol/FakeLLMBackend == FakeEncoder.generate, prompt builder,
  factory), `test_llm_ollama.py` (request/options, `/api/tags`, connection/timeout/HTTP/
  invalid JSON/empty response errors and hints, default urllib transport, constructor
  validation), `test_llm_meta.py` (`llm_model` round-trip/old meta/bad types and hardcoded
  byte-for-byte fake capsule regression), `test_executor_llm.py` (fake regression/trace/meta,
  mock real backend answer/trace/meta/hash tokens/context, fail-fast + repository close, no
  fallback), `test_llm_cli.py` (`llm status`/`llm generate`, env, errors, help), config
  validation/env tests, slow Ollama tests in `tests/integration/test_llm_slow.py` (skip with a
  clear reason when Ollama/model is unavailable); `slow` marker description updated.
- Docs EN + RU: README "Real local LLM (Ollama)" section (install, `ollama pull`, settings,
  8 GB VRAM guidance, what stays fake, slow tests), ARCHITECTURE `LLMBackend`/`OllamaBackend`
  section, pipeline/constructor/settings/CLI/tests updates and TODO table refresh (remaining
  real KV, attention, LoRA training, other backends, chunk tokenizer), CONTRIBUTING good-first
  issue removed and slow-test instructions updated.

### Changed

- Package version bumped to `0.11.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); README status metrics updated to the actual run (1142 non-slow passed,
  1 skipped, 9 slow deselected, 96.77% coverage).
- No breaking changes: `llm_backend="fake"` remains the default, existing settings/demo
  numbers/fake capsule bytes/trace are unchanged; KVPT, `attention_ema`, LoRA weights and
  hash chunk tokens are untouched. `llama_cpp`/`transformers` backends are not included.

## [0.10.0] - 2026-12-31

Closes #2: optional `float16` dtype for adapter (ADPT) and KV checkpoint (KVPT) artifacts.

### Added

- `AdapterDtype.FLOAT16` and `KvCheckpointDtype.FLOAT16` (`"float16"`; IEEE 754 binary16,
  little-endian via `struct` `'e'`, packed/unpacked in bounded blocks of 2048 elements).
  `float32` remains the default; unsupported values (`bfloat16`, `int8`, `float64`, empty
  string, ...) raise `ValueError` (meta decoding wraps them in `CorruptDataError`).
  `bfloat16` is a `TODO(Post-prototype)`.
- Fake-value generation quantizes to the target dtype: `generate_lora_matrices` and
  `generate_fake_kv_layer` (new keyword `dtype`) produce binary16-exact values for float16;
  explicit matrices/layers are coerced to the model dtype; finite values outside the float16
  range raise `ValueError` (no clamping). The KV SHAKE seed does not include `dtype`, so
  float32 values are byte-for-byte unchanged.
- ADPT/KVPT format version stays 1: `dtype` is stored in META; `uncompressed_len` in
  `CHUNK_TABLE` is `elements * 4` (float32) or `elements * 2` (float16); CRC32 still covers
  the compressed frame. `read_chunk`/`read_layer` partial reads return/unpack the target
  dtype (raw bytes width matches dtype).
- `content_hash` JSON already included `dtype`; it now hashes the raw packed bytes in the
  target dtype. `read_all()` verifies `content_hash` against the raw decompressed chunk/layer
  bytes **before** unpacking into matrices (mismatch/raw corruption → `CorruptDataError`;
  partial reads of other frames still work). Float32 artifacts/content hashes are unchanged.
- `Settings.adapter_dtype` / `Settings.kv_dtype` accept `"float32"` / `"float16"` (defaults
  stay `float32`; env overrides `CAPSULE_MEMORY_ADAPTER_DTYPE` / `CAPSULE_MEMORY_KV_DTYPE`
  work; Pydantic rejects unsupported values).
- `AdapterBank.create(..., dtype=None)` / `KvCheckpointBank.create(..., dtype=None)`:
  `None` uses the Settings default, explicit `float32`/`float16` overrides; validation runs
  before writing (invalid dtype leaves no artifact/row/index link). `AdapterBank` validates
  `default_dtype` in its constructor; adapters index `dtype` stores `"float32"`/`"float16"`
  (defensive validation in `SqliteStore.insert_adapter`; no schema migration; KV dtype stays
  in `.kvpt` meta only).
- CLI: optional `--dtype float32|float16` for `adapter create` and `kv create` (default from
  Settings; invalid values are rejected by the Typer enum with exit code 2);
  `adapter create` output ends with `dtype=...`; `adapter show` and `kv show`/`kv create`
  print `dtype` (existing defaults unchanged).
- `cache.prefetch_cache.estimate_prefetched_size` is dtype-aware for KV checkpoints
  (2 B/element for float16, 4 B for float32 + 256 B metadata); float32/demo numbers unchanged.
- Tests: float16 core generation/coercion/overflow/hash/pack-unpack and hardcoded float32
  content-hash regressions in `test_adapter_core.py`/`test_kv_core.py`; float16
  writer/reader round-trip, `uncompressed_len` widths, partial reads, CRC and
  raw-hash-before-unpack in `test_adapter_format.py`/`test_kv_format.py`; Hypothesis
  strategies draw both dtypes; banks/index (float16 round-trip/validation), CLI (`--dtype
  float16`, show, invalid enum exit 2, env default), `PrefetchCache` size and Settings
  validation/env override.
- Docs EN + RU: README "Compact artifacts (float16)" section; ARCHITECTURE ADPT/KVPT,
  domain, banks, CLI, PrefetchCache, Settings and test sections; `TODO(Post-prototype)` row
  now only for `bfloat16`; CONTRIBUTING good-first-issue for float16 removed.

### Changed

- Package version bumped to `0.10.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); README status metrics updated to the actual run (1081 non-slow passed,
  1 skipped, 7 slow deselected, 96.76% coverage).
- No breaking changes: float32 stays the default, ADPT/KVPT format versions stay 1, existing
  float32 artifacts remain readable and byte-for-byte compatible; demo numbers are unchanged.

## [0.9.0] - 2026-12-31

Closes #3: opt-in transitive archive cascade for `delete_capsule`.

### Added

- New explicit cascade mode `cascade="archive_transitive"` in
  `CascadeMode`/`CASCADE_MODES` (`index/repository.py`) and CLI
  `CascadeChoice.ARCHIVE_TRANSITIVE` (`cli/gc.py`): archives every reachable
  `active`/`stale` `PROVENANCE` dependent at any depth in the same transaction as the
  target deletion (`updated_at = now`), then deletes the target. The reverse traversal
  continues through already `archived` nodes without modifying them (status and
  `updated_at` stay untouched); cycles are broken by the visited set. Does not block and
  never raises `GcTransitionError`; missing target → `CapsuleNotFoundError` (GC) / `False`
  (repository).
- GC returns all newly archived ids (sorted), logs `gc_cascade_archive` with
  `cascade="archive_transitive"`, the full `archived_ids` list and `count` (only when
  non-empty), logs `gc_capsule_deleted`, and invalidates `PrefetchCache` for the target and
  every reachable dependent (any status, including archived nodes on the path).
- `keep_provenance_sources` keeps its meaning: it only preserves incoming dangling
  `PROVENANCE` edges from the listed ids; for `archive_transitive` the kept set also
  includes every reachable already archived or archived-by-cascade dependent. Explicit ids
  never exempt a reachable `active`/`stale` dependent from archiving.
- CLI `gc delete-capsule <id> --cascade archive_transitive` prints
  `cascade archive_transitive: archived N transitive dependent(s): ...` or
  `cascade archive_transitive: no transitive dependents archived`; the existing
  `dangling`/`archive`/`strict` output is unchanged.
- Tests: `tests/unit/index/test_index_archive_transitive.py` (all-active chain, archived
  on the path untouched with the same `updated_at`, active above archived, branching +
  stale, cycle, no dependents, missing target, unknown cascade, `keep_provenance_sources`,
  regression of `dangling`/`archive`/`strict`, transaction rollback on delete failure),
  `tests/unit/gc/test_gc_archive_transitive.py` (chain, archived on the path, active above
  archived, branching, cycle, no dependents / archived-only, missing target, audit
  `gc_cascade_archive` with the full list, `PrefetchCache` invalidation for target and all
  reachable dependents, `keep_provenance_sources`), CLI test for `--cascade
  archive_transitive` and help text.
- Docs EN + RU: ARCHITECTURE GC/cascade section (mode semantics, traversal through
  archived nodes, `keep_provenance_sources`, transaction order, audit/cache), removed the
  transitive-archive row from the `TODO(Post-prototype)` table and updated TODO/testing/CLI
  sections; README GC mentions, status metrics and version; CONTRIBUTING removed the
  transitive archive cascade good-first-issue. No new dependencies and no `Settings`
  changes.

### Changed

- Package version bumped to `0.9.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); README status metrics updated to the actual run (1047 non-slow passed,
  1 skipped, 7 slow deselected, 96.73% coverage).
- No breaking changes: `dangling`, `archive` and `strict` keep their previous behavior;
  demo main numbers are unchanged.

## [0.8.0] - 2026-12-30

Follow-up release for issues found on the real multilingual model in #4: embedding model
metadata (same-dimension model switches) and outcome detector calibration.

### Added

- Embedding metadata `embedding_model TEXT` (nullable) on `capsules`, `chunks` and
  `adapters`; idempotent SQLite migration from 0.7.0 adds the columns (existing rows get
  `NULL` = model unknown). `Embedder.model_name` is `"hash"` for `HashEmbedder` and the
  configured model id for `FastEmbedder`; capsules/adapters store `embedder.model_name`,
  chunks always store `"hash"` even with `embed_backend="fastembed"`.
- Startup warnings `capsule_embeddings_model_mismatch`, `chunk_embeddings_model_mismatch`,
  `adapter_embeddings_model_mismatch` (`count`, `expected`, `hint`) and the
  `adapter_embeddings_need_rebuild` flag; `capsule_embeddings_need_rebuild` /
  `chunk_embeddings_need_rebuild` now cover dim mismatch, model mismatch and a NULL model on
  a non-NULL embedding. Old/different-model vectors are excluded from the in-memory ANN
  (`ann_vectors_skipped`) until rebuild.
- `rebuild_embeddings` selects rows with `embedding IS NULL`, wrong dim,
  `embedding_model IS NULL` or `embedding_model != expected`, and fills `embedding_model`
  for every rebuilt capsule/chunk/adapter. Adapters keep the Phase 5 auto-heal for NULL/dim
  mismatch; a same-dimension model mismatch is warned and fixed only by
  `embedding rebuild --adapters-only`.
- Outcome detector guard `looks_like_question_or_request`: `?`/`？` or RU/EN question words
  and request imperatives (`QUESTION_START_WORDS`, plus `можно ли` / `есть ли` prefixes) run
  after the heuristic and before semantic scoring; guarded text returns `(None, None)`
  without embedding the query.
- Margin-based semantic decision: `OutcomeAnchors.min_margin` (default 0.05, validated
  `>= 0`), `Settings.outcome_semantic_min_margin`, YAML `min_margin` (YAML priority over
  Settings) and `load_outcome_anchors(..., default_min_margin=...)`; the winning side must
  reach `min_score` and lead the other side by `min_margin`, otherwise `None`.
- Tests: `test_embedding_metadata.py` (0.7.0 migration, NULL-model warnings, same-dim fake
  model switch A/B, hash→fastembed, chunks stay `"hash"`, ANN exclusion/rebuild, store
  validation); CLI rebuild test asserts `embedding_model`; guard/margin/YAML tests for the
  outcome detector; slow test for two real 384-dim fastembed models; updated slow
  multilingual outcome test and smoke checks (11).

### Changed

- **Breaking (semantic behavior):** `OutcomeDetector` no longer treats near-ties/conflicts
  as `failed`/`confirmed` — with default `min_margin=0.05` they return `None`; negative wins
  an exact tie only when `min_margin == 0`. Questions/requests are no longer scored
  semantically (heuristic still runs first and is unchanged). Rationale: a false outcome
  signal is worse than a miss because outcomes drive prefetch and capsule metadata;
  `min_score` default 0.55 and heuristic keyword lists are unchanged.
- **Behavior change for migrated/old-model DBs:** legacy rows (`embedding_model IS NULL`)
  and vectors from a different model are excluded from the ANN until `embedding rebuild`
  fills metadata/vectors; previously same-dimension vectors stayed searchable immediately.
  The Phase 4 → 5 migration test and the Phase 1 missing-file migration test now verify
  warnings/exclusion before rebuild and search after rebuild.
- Package version bumped to `0.8.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); README status metrics updated to the actual run (1028 non-slow passed,
  1 skipped, 7 slow deselected, 96.70% coverage).
- Docs EN + RU: README (embedding metadata/same-dim detection, guard/margin, status),
  ARCHITECTURE (migration/metadata, ANN exclusion, outcome detector heuristic → guard →
  margin, TODO table, testing), CONTRIBUTING version; smoke script updated to 11 checks.

### Fixed

- Same-dimension model switch (e.g. 384-dim `BAAI/bge-small-en-v1.5` ↔
  `paraphrase-multilingual-MiniLM-L12-v2`) is detected via `embedding_model` metadata and
  receives warnings/need_rebuild instead of silently keeping old vectors.
- Real-model outcome false positives on questions/short requests (`как сварить борщ`,
  `как дела?`, `расскажи о погоде`, etc.) are suppressed by the guard; near-tie semantic
  signals no longer produce false outcomes.
- `FastEmbedder` typing under an installed `fastembed` extra no longer reports an unused
  `type: ignore` (`import-not-found, unused-ignore`).

## [0.7.0] - 2026-12-30

Minor post-prototype release: multilingual fastembed support (issue #4) and single-chunk KV
checkpoint deletion (PR #6).

### Added

- Recommended multilingual fastembed setting `MULTILINGUAL_FASTEMBED_MODEL =
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"` (verified against
  fastembed 0.10.0: 384 dims, ~0.22 GB ONNX, ~50 languages, 128-token truncation, Apache-2.0,
  no prefixes). The default `embed_backend="hash"` and default model
  `BAAI/bge-small-en-v1.5` are unchanged; chunks and slices stay in the hash space.
- `FastEmbedder` wraps model-loading failures (unsupported model, download error, probe
  failure) into `EmbedderUnavailableError` with the model name, cause and hints (network/cache,
  `fastembed.TextEmbedding.list_supported_models()`, `uv sync --extra fastembed`).
- Real-model tests marked `pytest.mark.slow`: multilingual RU/EN dim consistency and relative
  cross-lingual cosine, multilingual outcome-detector check, and the existing real-package
  checks. Baseline CI runs `pytest -m "not slow"`; run them manually with `make test-slow` or
  `uv run pytest -m slow` after `uv sync --extra fastembed`.
- `scripts/check_multilingual_fastembed.py`: standalone manual smoke check (model name, dim,
  RU/EN cosine, outcome anchors, clear errors).
- CLI `embedding rebuild` regression test with the text space (`embedder.dim=6`) different
  from the hash space (`embedding_dim=12`) for `--capsules-only`, `--chunks-only`,
  `--adapters-only`, including ANN checks after rebuild.
- Documentation (EN + RU): multilingual section in `README.md` / `README.ru.md`; updated
  `docs/ARCHITECTURE.md` / `docs/ARCHITECTURE.ru.md` (text vs hash spaces, first-run download,
  CPU defaults, verified model list, same-dim caveat, `TODO(Post-prototype)` to store the model
  name in embedding metadata); updated `CONTRIBUTING.md` / `CONTRIBUTING.ru.md` and status
  metrics.
- CLI `kv delete-chunk <capsule_id|prefix> <chunk_id>`: removes one chunk's KV checkpoint
  (index link + `.kvpt` file) while leaving the capsule's other checkpoints untouched
  ([#6](https://github.com/AL0R0T0M/capsule-memory/pull/6)). The `TODO(Post-prototype)` row
  for this command was removed from `docs/ARCHITECTURE.md` and `docs/ARCHITECTURE.ru.md`;
  module docstring/help wording polished in the same release cycle.

### Changed

- Package version bumped to `0.7.0` (`pyproject.toml`, `capsule_memory.__version__`).
- Pytest marker `slow` registered; CI test step runs
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80`; `Makefile` adds
  `test-slow`.

## [0.6.0] - 2026-12-28

Final prototype release (Phase 6). Prototype closed.

### Added

- Transitive `PROVENANCE` inspection: `provenance_dependents(capsule_id, *, recursive=False)`
  and `provenance_dependents_transitive(capsule_id)` (iterative DFS with cycle protection).
- Transitive `strict` cascade mode in repository and GC: `delete_capsule(cascade="strict")`
  checks all reachable dependents at any depth, blocks only `active`/`stale` and logs
  `gc_delete_strict_blocked`. `dangling`/`archive` remain direct-only.
- Embedding maintenance: startup warnings `capsule_embeddings_dim_mismatch` /
  `chunk_embeddings_dim_mismatch` with hints and flags
  `capsule_embeddings_need_rebuild` / `chunk_embeddings_need_rebuild` (no auto-recompute for
  capsules/chunks; adapters remain auto-healed on open).
- `EmbeddingRebuildReport` and `SqliteIndexRepository.rebuild_embeddings(...)`: rebuild NULL
  or wrong-dimension BLOBs (capsules/adapters in text space, chunks in hash space from
  `.capsule` tokens), one SQLite transaction, ANN rebuild, strict no-op on repeat.
- CLI `embedding rebuild [--capsules-only | --chunks-only | --adapters-only | --all]` with
  mutually exclusive flags (`--all` default), skipped counters and clear no-op output.
- `runtime/outcome_detector.py`: `OutcomeAnchors`, `OutcomeDetector` (heuristic first, then
  anchor-based cosine fallback; negative wins conflicts/ties; `detect_with_source` /
  `last_source`), `load_outcome_anchors` (YAML `min_score` overrides Settings, malformed YAML
  fails fast with `ValueError`).
- `config/outcome_anchors.yaml` (positive/negative anchors, `min_score: 0.55`);
  `Settings.outcome_anchors_path`, `Settings.outcome_semantic_min_score`.
- `OutcomeTracker(outcome_detector=...)`, `last_signal_source`, and
  `turn_completed.outcome_signal_source` (`heuristic` / `semantic` / `None`); missing
  anchors file logs `outcome_anchors_unavailable` and keeps heuristic-only behavior.
- Demo Phase 6 isolated blocks after the main summary: outcome detector, transitive `strict`
  chain `T0 <- T1 <- T2`, and embedding rebuild on a mini-BD (`embedding_dim` 32 -> 64).
- Publication wrapper: MIT `LICENSE`, Contributor Covenant 2.1 `CODE_OF_CONDUCT.md`,
  bilingual README / ARCHITECTURE / PHASES / CHANGELOG / CONTRIBUTING, `docs/DETAILED.md`,
  `docs/PUBLISHING.md`, `.github/workflows/ci.yml`, issue and PR templates,
  `examples/quickstart.py` and its bilingual README.

### Changed

- **Breaking:** `strict` now blocks only reachable `active`/`stale` dependents; archived
  reachable dependents are not blockers (all-archived chain passes). Phase 5 blocked any
  direct existing dependent, including archived. This aligns `strict` with dangling
  provenance.
- All phase-numbered TODO markers were cleaned to `TODO(Post-prototype)`; the architecture
  document now has a consolidated `TODO(Post-prototype)` table with rationales.
- Version bumped to `0.6.0`.

### Fixed

- No additional bug fixes in this release; documentation now records the Phase 5/6 design
  decisions and limitations explicitly (including same-dimension backend change detection
  caveat and non-rebuildable chunks without capsule files).

## [0.5.0] - TBD

Phase 5 release: embeddings, semantic adapter routing, cascades.

### Added

- `Embedder` Protocol in `core/embedding.py`: `HashEmbedder` (default) and optional
  `FastEmbedder` (`uv sync --extra fastembed`, lazy import, `EmbedderUnavailableError` with
  install hint, probe-derived `dim`, default `BAAI/bge-small-en-v1.5`); `create_embedder`;
  `adapter_embedding_text(name, role)`.
- Two vector spaces: text space (`embedder.dim`) for capsule/adapter embeddings, capsule
  ANN queries, adapter routing and semantic queries; hash space (`embedding_dim`) for chunk
  embeddings and slice-selection queries, always hash even under `fastembed`.
- Repository-owned embedder (`repository.embedder`, `from_settings(settings, embedder=None)`);
  `adapters.embedding BLOB` with Phase 4 -> 5 migration (NULL backfill and dim-mismatch
  recompute from stored `name`/`role`, warning `adapter_embeddings_rebuilt`).
- Incompatible capsule/chunk vectors are skipped with `ann_vectors_skipped` (old BLOBs stay
  in SQLite; switching back restores them).
- `AdapterAnnIndex`, `AdapterHit`, `find_similar_adapters` (archived skipped inside growing
  batches, warning `adapter_archived_skipped` with `source="semantic"`),
  `rebuild_adapter_ann`, public `AdapterBank.embed_adapter_text`.
- Semantic adapter routing priority `explicit > agent > semantic > none`,
  `AdapterRouting.scores`, `semantic_routing_no_hits` with truncated query,
  `TurnOutput.routing_source` and `turn_completed.routing_source`; `embedder=None` disables
  semantic routing.
- `AdapterRouter` constructor options `embedder`, `top_k=2`, `min_score=0.5`; `AdapterRequest`
  now requires `text`; `TurnInput.text` is the semantic query.
- `delete_capsule` cascade modes `dangling` (default), `archive` (direct active/stale
  dependents archived in the same transaction) and `strict` (initially any direct dependent);
  `ProvenanceDependentsError`, `provenance_dependents`, GC `gc_cascade_archive` and
  `PrefetchCache` invalidation for target + archived dependents.
- `prefetch_skip_outcomes: tuple[str, ...] = ()` with Settings validation (5 `Outcome` values,
  duplicates dropped preserving order); target-outcome filter after archived/missing and
  before filling `top_k`; anchors not filtered; `skipped_by_outcome` in `prefetch_requested`.
- CLI `gc delete-capsule --cascade dangling|archive|strict` (archive prints archived ids) and
  `adapter list --with-scores [--query TEXT]` (semantic ranking with cosine scores).
- Demo session `demo-semantic` on a second `TurnExecutor` (one turn, no rotation): hash exact
  match with cosine 1.0 and honest hash-semantics warning; `fastembed` branch with an English
  query; `prefetch_skip_outcomes=("failed",)` in demo settings; `delete-capsule --cascade
  archive` on D0/D1.
- `Settings.embed_backend`, `fastembed_model`, `adapter_router_top_k`,
  `adapter_router_min_score`, `prefetch_skip_outcomes`.

### Changed

- **Breaking (later revised in 0.6.0):** `strict` cascade blocked any direct dependent,
  including archived.
- `FakeEncoder` accepts an injected `Embedder`; `embed()` delegates to the text embedder
  (hash default keeps previous values), `embed_tokens()` stays in the hash space;
  `_plan_slices` receives the hash-space query `embed_tokens(encode(text))`.
- Demo prefetch numbers changed intentionally after `prefetch_skip_outcomes=("failed",)`:
  scheduled/completed 23 -> 20, PrefetchCache 16 hit / 5 miss (76.2%) -> 15 / 6 (71.4%),
  entries 7 -> 5, bytes 330098 -> 185714.
- Optional extra `fastembed>=0.3` added to `pyproject.toml`; no new mandatory dependencies.

### Fixed

- No documented user-facing bug fixes beyond the embedder/vector-space consistency fixes
  covered by the new warnings and tests.

## [0.4.0] - TBD

Phase 4 release: KV checkpoints, background prefetch, adapter GC.

### Added

- KVPT checkpoint artifacts (`kv/<capsule_id>.<chunk_id>.kvpt`, one per capsule+chunk, fake
  SHAKE-256 layers), linked from the index via `chunks.kv_checkpoint_path` /
  `kv_checkpoint_created_at`; capsule format v1 unchanged (`kv_checkpoint_ref` stays null).
- Demand-load KV policy: `PrefetchCache -> index + pread -> fake prefill + create`; flags
  `kv_checkpoint_used` / `kv_checkpoint_created`; lost/corrupt file recovery with warnings.
- Real triggered `Prefetcher` (worker thread or `sync=True`) with `schedule` / `drain` /
  `close`; thread-safe byte-bounded `PrefetchCache`; `PrefetchCache` hit/miss counters and
  `prefetch_hit`.
- Prefetch candidates `SEQ_NEXT` (1) first, then `SEMANTIC_KNN` top-k by weight
  >= `prefetch_min_score`; archived/missing excluded.
- Adapter GC: TTL handling in `gc run`, `mark_adapter_stale`, `archive_adapter`,
  `restore_adapter`; `AdapterArchivedError` for explicit archived requests;
  `adapter_archived_skipped` in agent routing; `record_adapter_access` `stale -> active`.
- Checked `gc delete-capsule`: live `PROVENANCE` blocks deletion; archived dependents keep
  dangling `PROVENANCE` edges; KV files, `.capsule` file and `PrefetchCache` entry cleaned up.
- CLI `kv` (`create` / `show` / `delete`), `gc delete-capsule`, `gc *-adapter` commands.
- In-place Phase 3 -> 4 database migration.

### Changed

- **Breaking behavior change:** prefetch no longer filters targets by confirmed/inferred
  outcome (Phase 1-2 behavior removed); draft capsules are prefetched by default. Archived
  and missing capsules are excluded.
- `PrefetchCache` is independent of `SliceCache`; the prefetcher never prefills and never
  touches SQLite from the worker thread.

### Fixed

- No documented user-facing bug fixes; checkpoint recovery paths are covered by new tests.

## [0.3.0] - TBD

Phase 3 release: LoRA adapter bank and NSI agents.

### Added

- ADPT adapter artifacts (40-byte header, META, CHUNK_TABLE, A/B chunks, deterministic fake
  LoRA matrices, SHA-256 content hash including `name`).
- `AdapterBank` (create/load/delete), `AdapterCache` (plain LRU), `AdapterRouter`
  (`explicit > agent`), capsule meta `adapter_ids` / `agent_id` plus SQLite mirror columns.
- NSI agents (`entry_kind: group | agent`), `AGENT_USES` edges, `NsiKindMismatchError`,
  `resolve_for_assignment(expected_kind=...)`.
- `config/adapter_seed.yaml` and idempotent `scripts/seed_adapters.py`; CLI `adapter`
  (`create` / `list` / `show` / `delete`).
- In-place Phase 2 -> 3 database migration.

### Changed

- Capsule meta adds `adapter_ids = ()` and `agent_id = null` with backward-compatible
  defaults; older capsules decode without adapters.

### Fixed

- No documented bug fixes.

## [0.2.0] - TBD

Phase 2 release: NSI, GC, provenance dangling, chunk-ANN slice selection.

### Added

- Append-only NSI dictionary versions (full snapshot per version), redirect chains
  (`merge`, `split`, `deprecate`), resolver with `misc` fallback, `config/nsi_seed.yaml`
  and idempotent `scripts/seed_nsi.py`.
- `IN_GROUP` edges and capsule `nsi_version = current`; migrations from Phase 1.
- `content_status` GC: TTL `active -> stale`, explicit `archive` / `restore` / `mark_stale`,
  `stale -> active` on access; audit logs.
- `PROVENANCE` edges with dangling status computed on the fly (archived or missing source);
  `dangling_provenance`, `capsules_with_dangling_provenance`.
- Chunk-ANN slice selection with cosine threshold and deterministic `fallback_tail`; CLI
  `nsi` and `gc`; in-place Phase 1 -> 2 database migration.

### Changed

- Slice reason labels became `ann_chunk` / `fallback_tail`; `SLICE` slice extraction from
  Phase 1 was replaced.

### Fixed

- Stabilized flaky randomized cache invariant test in `test_cache.py` (Hypothesis).

## [0.1.0] - TBD

Phase 1 release: binary capsules, index, slice cache, sliding buffer, mock pipeline.

### Added

- CPSL v1 binary capsule format (40-byte header, zstd + msgpack + varint, chunk table,
  payload, per-chunk compression, CRC checks), atomic writer and `pread`-based reader.
- UUIDv7 ids, content hash, Chunk/TokenRange models.
- SQLite index + ANN backends (`hnswlib` target, `faiss-cpu` default, `BruteForceIndex`
  fallback); capsule and chunk vector search.
- `SliceCache` with byte capacity and high/low watermarks, eviction policy and metrics;
  `SlidingBuffer` with rotation; `Demand`/fallback slice selection.
- Deterministic `FakeEncoder` mock model and 9-step turn pipeline.
- CLI root and deterministic demo; first unit/integration tests.

### Changed

- Initial release; no prior API.

### Fixed

- Initial release.
