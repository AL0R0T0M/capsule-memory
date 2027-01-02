# Capsule Memory

**English** | [Русский](README.ru.md)

Capsule-based context memory for LLMs: indexable artifacts with provenance, graph index, NSI, GC, LoRA bank, KV checkpoints, prefetch. Reference prototype, v1.1.0 (prototype closed at v1.0.0).

[![CI](https://github.com/AL0R0T0M/capsule-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/AL0R0T0M/capsule-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Coverage: 96.91%](https://img.shields.io/badge/coverage-96.91%25-brightgreen.svg)](#status-prototype-closed)

> Reference prototype of capsule-based context memory for LLMs: binary capsules on disk,
> a SQLite graph + ANN index, versioned NSI dictionary, status GC with provenance,
> LoRA adapter bank, KV checkpoints, background prefetch, semantic adapter routing and a
> semantic outcome detector. The default answer generator is the deterministic
> `FakeLLMBackend` (no model needed); an opt-in real local LLM via Ollama
> (`llm_backend="ollama"`) is supported since 0.11.0. Hash tokens/embeddings, KV checkpoints
> and LoRA adapters remain deterministic mock layers; the contribution is the architecture,
> file formats, lifecycle rules and a tested reference implementation.

## The problem

Long-context inference spends VRAM and RAM on a token stream that grows linearly with every
turn. A KV cache is fast while it fits, but it is large, hard to index and hard to share
between sessions. Naive truncation loses the thread of reasoning. RAG helps with external
documents, but it was not designed around the lifetime of a conversation: it has no
capsule-as-attempt semantics, no provenance between derived context, no content-status GC
and no adapter routing. What is missing is a way to treat context as an indexed, versioned
store of reusable artifacts rather than a single flat buffer.

## The idea

Context is an indexable artifact store, not a tape of tokens pinned in VRAM. A **capsule**
is one successful attempt: a user query, a tool trace, an answer, its chunks and metadata.
Capsules live on NVMe, are indexed by SQLite + ANN, and are pulled into RAM or VRAM only
when a turn demands them (demand paging):

* **VRAM** — only the active slices and the current turn's buffer;
* **RAM** — LRU caches: `SliceCache` for slices, `PrefetchCache` for unpacked capsules and
  KV checkpoints, `AdapterCache` for loaded LoRA adapters;
* **NVMe** — capsules (`.capsule`), adapters (`.adpt`), KV checkpoints (`.kvpt`) and the
  SQLite index (`index.db`).

A capsule is not a text chunk. It is an artifact with an identity, a content hash, an
outcome, a content status (`active`/`stale`/`archived`), an orthogonal cache status
(`hot`/`warm`/`evicted`), provenance edges to the slices it was built from, an NSI group,
and the adapter stack / agent that produced it.

## How the storage tiers fit together

```
VRAM / active context
  |   current turn buffer (SlidingBuffer), pinned slices, active adapter stack
  |   demand paging: only routed capsules and selected slices are loaded
  v
RAM (caches, bounded by bytes/entries)
  |   SliceCache        LRU + watermark eviction, pinned active slices
  |   PrefetchCache     unpacked capsules / KV checkpoints, byte-bounded LRU
  |   AdapterCache      plain LRU of loaded LoRA adapters
  |   KV checkpoint RAM prefetched KV layers for the next turn
  v
NVMe (durable)
  |   capsules/<uuid7>.capsule   binary capsule v1 (META, CHUNK_TABLE, PAYLOAD, CHUNKS)
  |   adapters/<uuid7>.adpt      ADPT artifact (A/B LoRA matrices, fake values)
  |   kv/<capsule_id>.<chunk_id>.kvpt   KVPT checkpoint (fake layers)
  |   index.db                  SQLite graph + edges + SQLite rows + ANN source of truth
  |
  +-- ANN (in-memory, rebuilt from SQLite): capsule ANN, adapter ANN, chunk ANN
  +-- semantic embedder: hash by default, optional fastembed (text space only)
```

## Quick start

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

The demo is deterministic: it runs a virtual clock, 10 mock turns, builds capsules, shows
routing, KV checkpoints, prefetch, GC, cascading delete and isolated Phase 6 blocks
(outcome detector, transitive `strict`, embedding rebuild). See
[docs/DETAILED.md](docs/DETAILED.md) for the full technical tour and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete design.

Local keys: `.env` and `.env.*` are ignored by git. Copy `.env.example` to `.env` and fill
in local values (for example `OPENCODE_API_KEY`); never commit real keys.

## How it works (short)

1. **Capsule** — one successful attempt stored as a binary `.capsule` file (header, meta,
   chunk table, payload, zstd-compressed chunks); a content hash ties the file to the index.
2. **Index** — SQLite is the source of truth; graph edges (`PROVENANCE`, `SEQ_NEXT/PREV`,
   `SEMANTIC_KNN`, `CHUNK_OF`, `IN_GROUP`, `AGENT_USES`) plus derived in-memory ANN indexes
   (capsules, adapters, chunks).
3. **NSI** — append-only versioned dictionary with redirects (`merge`, `split`,
   `deprecate`); capsules reference an NSI version and a group edge, old names resolve to
   current ones.
4. **Two status axes** — durable `content_status` (`active`/`stale`/`archived`, managed by
   GC) and ephemeral `cache_status` (`hot`/`warm`/`evicted`, owned by `SliceCache`) never
   mix.
5. **GC** — TTL marks capsules/adapters `stale`, explicit `archive`/`restore`, dangling
   provenance computed on the fly, checked `delete_capsule` with `dangling`/`archive`/
   `archive_transitive` (opt-in transitive archive of reachable `active`/`stale`
   dependents, walking through `archived` nodes)/`strict` cascades.
6. **LoRA bank** — real ADPT structure and metadata, deterministic fake matrices; adapters
   are routed `explicit > agent > semantic > none` over an adapter ANN.
7. **KV checkpoints** — one `.kvpt` per capsule+chunk, linked through the index; fake
   prefill creates checkpoints on first demand load, later turns load them via `pread`.
8. **Prefetch** — after a turn, `SEQ_NEXT` and `SEMANTIC_KNN` targets are read into
   `PrefetchCache` by a background thread (or synchronously in tests); target outcomes can
   be filtered before the top-k is filled.
9. **Semantic outcome** — heuristic keywords first, then a question/request guard, then
   margin-based cosine similarity of the text embedding against positive/negative anchors
   from `config/outcome_anchors.yaml`; `outcome_signal_source` reports which path fired.

Every section has a detailed counterpart in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Compact artifacts (float16 / bfloat16)

ADPT and KVPT artifacts default to `float32`. Set `adapter_dtype="bfloat16"` /
`kv_dtype="bfloat16"` in `Settings` (or pass `--dtype bfloat16` to `adapter create` /
`kv create`) to store two-byte little-endian bfloat16 matrices; `float16` is also
supported. Both compact dtypes halve the uncompressed payloads. Bfloat16 has the
same exponent range as float32 but fewer significant bits than float16. Finite Python
floats are directly rounded to nearest-even (including subnormals and signed zero);
nonfinite matrix values and overflow to infinity are rejected. Fake SHAKE generation
is unchanged; `content_hash` covers raw packed bytes before unpacking. Format versions
stay 1, `float32` remains the default and existing float32/float16 artifacts stay
byte-for-byte compatible.

### Example: what one turn does

```python
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

with TurnExecutor(settings, session_id="demo") as executor:
    out = executor.execute(TurnInput("how do I cook borscht?"))
    print(out.routed, out.slice_uses, out.routed and out.routed[0].source)
    print(out.routing_source, out.prefetched, out.rotated_capsule_id)
```

In order, one turn validates the group/adapter routing, observes the outcome window,
routes capsules (history + capsule ANN + `SEMANTIC_KNN` expansion), demand-loads slices
through the chunk ANN or fallback window, serves/stores slices in `SliceCache`, runs the
mock encoder, rotates the sliding buffer into a draft `.capsule` file, updates access
statistics and asks the prefetcher to warm `PrefetchCache` for the next turn.

## Multilingual embeddings (RU + EN)

`embed_backend="hash"` remains the default (deterministic feature hashing, no model or
network). For real semantics install the optional extra (`uv sync --extra fastembed`) and
set `embed_backend="fastembed"`. The default fastembed model,
`BAAI/bge-small-en-v1.5`, stays unchanged and is English-only.

For Russian + English use the recommended model
**`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**
(`MULTILINGUAL_FASTEMBED_MODEL` in `core/embedding.py`). Verified against fastembed 0.10.0
(the version locked in `uv.lock`): 384 dims, ~0.22 GB ONNX, ~50 languages, 128-token
truncation, Apache-2.0, no query/document prefixes.

```bash
uv sync --extra fastembed
export CAPSULE_MEMORY_EMBED_BACKEND=fastembed
export CAPSULE_MEMORY_FASTEMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
uv run python scripts/check_multilingual_fastembed.py
```

In PowerShell set the same variables with `$env:CAPSULE_MEMORY_EMBED_BACKEND = "fastembed"`
and `$env:CAPSULE_MEMORY_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`,
or construct `Settings(embed_backend="fastembed", fastembed_model=...)` directly.

The multilingual model is used only for the **text space**: capsule embeddings / capsule
ANN, adapter embeddings / semantic adapter routing and the semantic outcome detector.
Chunk embeddings, chunk ANN and slice selection are always in the **hash space**
(`embedding_dim`) even with `fastembed` (capsules store hash tokens, not chunk text); the
two spaces are never mixed. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

* First use downloads the ONNX model into the fastembed cache (network needed once).
  `FastEmbedder` uses ONNX on CPU by default and does not expose CUDA/provider settings.
* A missing package, unsupported model name or failed download raises
  `EmbedderUnavailableError` with the model name, cause and hints (`uv sync --extra
  fastembed`, cache/network, `fastembed.TextEmbedding.list_supported_models()`).
* `capsules`, `chunks` and `adapters` store `embedding_model` metadata: the text embedder
  model name for capsules/adapters, always `"hash"` for chunks. On startup a dim/model
  mismatch or a legacy `NULL` model logs `*_embeddings_model_mismatch` warnings, sets
  `*_embeddings_need_rebuild` and excludes those vectors from the ANN until `embedding
  rebuild` (run `uv run python -m capsule_memory.cli embedding rebuild --all`, or
  `--capsules-only`, `--chunks-only`, `--adapters-only`). Capsules/adapters rebuild in the
  text space, chunks in the hash space from `.capsule` tokens. Same-dimension model
  switches (384-dim English ↔ 384-dim multilingual) are now detected; rows migrated from
  <= 0.7.0 have `embedding_model = NULL` and need a rebuild.
* Outcome guard + margin: before semantic scoring, questions/requests (ending in `?`/`？`
  or starting with RU/EN question words or request imperatives such as `как`, `что`,
  `расскажи`, `помоги`, `how`, `what`, `tell`, `help`, ...) return `None`; heuristic
  keywords still win first. Semantic decisions also require the winning side to lead by
  at least `min_margin=0.05` (`outcome_semantic_min_margin` / YAML `min_margin`), so
  near-ties return `None` instead of a false outcome. Tune anchors/`min_score`/`min_margin`
  for your domain; exact anchor phrases and the heuristic path work as documented.
* Slow real-model tests: `uv sync --extra fastembed` then `uv run pytest -m slow` (or
  `make test-slow`); baseline CI runs `pytest -m "not slow"` and never downloads models.
  In fastembed 0.10.0, `intfloat/multilingual-e5-small` is not supported; verified
  alternatives include `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
  (768 dims, ~1 GB) and `intfloat/multilingual-e5-large` (1024 dims, ~2.24 GB, prefixes
  required).

## Run a local GGUF model with llama.cpp

Use an existing local GGUF file. No server is required.

```bash
uv sync --extra llama-cpp
export CAPSULE_MEMORY_LLM_BACKEND=llama_cpp
export CAPSULE_MEMORY_LLM_MODEL_PATH=/path/to/model.gguf
uv run --extra llama-cpp capsule-memory llm status
uv run --extra llama-cpp capsule-memory llm generate "What is a capsule?"
```

The default uses the CPU (`llm_n_gpu_layers=0`). With a GPU build, select the number of
offloaded layers with `CAPSULE_MEMORY_LLM_N_GPU_LAYERS` (0, 1, …, -1; `-1` = all layers);
model path is `CAPSULE_MEMORY_LLM_MODEL_PATH` (`Settings.llm_model_path`). Load failures
raise `LLMUnavailableError` with hints. The default backend remains fake.

> **Build note:** `llama-cpp-python` is an **optional** extra only (`uv sync --extra
> llama-cpp`); normal `uv sync`/CI never installs it. In `uv.lock` it is an sdist (~79 MB,
> no wheel), so installing the extra may require a C/C++ toolchain — on Windows, MSVC
> Build Tools; GPU builds depend on the wheel/backend selected for `llama-cpp-python`.
> Persistent native state files (`state_save_file`/`state_load_file`) are not implemented
> yet; see [#38](https://github.com/AL0R0T0M/capsule-memory/issues/38).

**Real KV (opt-in, post-prototype `2.0.0.dev0`, issue #13):** on the `post-prototype`
branch `llama_cpp` can capture in-memory model state into KVPT v2 checkpoints with
`CAPSULE_MEMORY_KV_REAL_STATE=true` (`Settings.kv_real_state`, default `False`). A state
is valid for the exact same token prefix only (same-prefix; never spliced into another
context) and is bound to the GGUF fingerprint, `n_ctx`, tokenizer, RoPE base and
`state_sha256`; an incompatible or missing state falls back to the fake KV/prefill path.
Native state files remain issue #38; the GGUF slow test skips without a model. See
[docs/POST_PROTOTYPE.md](docs/POST_PROTOTYPE.md) and the KVPT v2 section of
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Real local LLM (Ollama)

`llm_backend="fake"` remains the default: the deterministic `FakeLLMBackend` needs no model
or network and keeps demo/tests unchanged. For real local answers install
[Ollama](https://ollama.com/), pull a model and select the HTTP backend (stdlib `urllib`, no
extra Python dependency):

```bash
ollama pull qwen2.5:1.5b-instruct
export CAPSULE_MEMORY_LLM_BACKEND=ollama
export CAPSULE_MEMORY_LLM_MODEL=qwen2.5:1.5b-instruct
uv run python -m capsule_memory.cli llm status
uv run python -m capsule_memory.cli llm generate "Explain capsule memory in one sentence."
```

In PowerShell use `$env:CAPSULE_MEMORY_LLM_BACKEND = "ollama"` etc., or
`Settings(llm_backend="ollama", llm_model=...)`. Settings: `llm_backend` (`fake` | `ollama` |
`llama_cpp` | `opencode_go`), `llm_model` (`qwen2.5:1.5b-instruct` by default),
`llm_model_path` (GGUF path, `None` by default), `llm_n_gpu_layers` (0), `llm_base_url`
(`http://localhost:11434`), `llm_opencode_base_url` (`https://opencode.ai/inference/go`),
`llm_n_ctx` (4096), `llm_max_tokens` (512), `llm_temperature`
(0.0, range 0–2), `llm_timeout_seconds` (60). For 8 GB VRAM: 1.5B–3B models fit comfortably;
7B Q4 is tight (keep `llm_n_ctx=4096`). `TurnExecutor` sends human-readable history and
retrieved capsule answers to the backend; capsule/chunk tokens stay **hash** tokens
(`FakeEncoder`), so chunk ANN and slices are unaffected. The real model name is recorded as
optional `llm_model` in `.capsule` META, `llm_generated` trace and logs (omitted for fake:
fake capsules/trace are unchanged). An unavailable server/model raises
`LLMUnavailableError` with an `ollama serve` / `ollama pull <model>` hint — there is no
silent fallback to fake. Still proxy/unchanged by default: KV checkpoints (`.kvpt`),
`attention_ema` proxy (opt-in local `transformers` attention exists; Ollama/API backends do
not expose attention), LoRA weights/composition; the `transformers` LLM backend is not
included (`LLMBackend` is extensible; optional `llama_cpp` is above). Slow tests:
`uv run pytest -m slow` —
Ollama tests skip with a clear reason when the server/model is unavailable; baseline CI
never runs them and needs no Ollama install.

### OpenCode Go (optional OpenAI-compatible backend)

`llm_backend="opencode_go"` uses the OpenCode Go subscription gateway through the same
stdlib-`urllib` `LLMBackend` protocol (`OpenAICompatBackend`). Put the API key in the
environment only — it is read from `OPENCODE_API_KEY` at request time and never stored in
the repository, logs or JSON/docs:

```bash
export OPENCODE_API_KEY="..."  # keep secret; never commit
export CAPSULE_MEMORY_LLM_BACKEND=opencode_go
export CAPSULE_MEMORY_LLM_MODEL=deepseek-v4.1-flash
uv run python -m capsule_memory.cli llm generate "Explain capsule memory in one sentence."
```

`llm_opencode_base_url` defaults to `https://opencode.ai/inference/go` and is separate
from Ollama's `llm_base_url`; availability is checked via `GET /v1/models` and generation
uses `POST /openai/v1/chat/completions` with a stable `x-opencode-session` header.
`llm_backend="fake"` remains the default; missing key/401/429/timeout/model errors raise
`LLMUnavailableError` with hints.

## Tokenizer backend (opt-in real tokenizer, #16)

`tokenizer_backend="hash"` stays the default (`FakeTokenizer` delegates to
`hash_tokens`/`decode_tokens`; fake capsules keep `tokenizer_id="fake-tokenizer-v1"`, omit
`tokenizer_backend` and stay byte-compatible). Opt-in real tokenizers: `llama_cpp` (install
`uv sync --extra llama-cpp`, GGUF path via `CAPSULE_MEMORY_TOKENIZER_MODEL` or fallback
`llm_model_path`, `model_name=llama_cpp:gguf:<sha256>`) or `transformers` (install
`uv sync --extra transformers`, `CAPSULE_MEMORY_TOKENIZER_MODEL=<hugging-face-id>`). Real
tokenizers change `encode`/`decode`/`answer_tokens` and capsule `tokenizer_id`/
`tokenizer_backend`; chunk embeddings and chunk ANN always stay feature-hashed hash space
(`embed_tokens`, `embedding_dim`), and real chunk ANN is a separate issue. Unavailable
real backends fail fast with `TokenizerUnavailableError` (no silent hash fallback); do not
mix hash/real in one index (fresh `data_dir`/re-ingest; `TurnExecutor` logs
`tokenizer_id_mismatch`). CLI:

```bash
uv run python -m capsule_memory.cli tokenizer status
uv run python -m capsule_memory.cli tokenizer encode "hello"
uv run python -m capsule_memory.cli tokenizer decode "1 2 3"
```

## Attention provider for `attention_ema` (opt-in, #14)

`attention_backend="proxy"` is the default: every cache access counts as attention `1.0`
(deterministic; API backends `opencode_go`/`ollama` do not expose attention and stay on
proxy). Opt-in `attention_backend="transformers"` requires the optional `transformers`
extra plus PyTorch **and** a matching real tokenizer: set
`CAPSULE_MEMORY_TOKENIZER_BACKEND=transformers`,
`CAPSULE_MEMORY_TOKENIZER_MODEL` and `CAPSULE_MEMORY_ATTENTION_MODEL` to the same Hugging
Face causal-LM id (hash tokens are a different vocabulary and are rejected fail-fast).
`TransformersAttentionProvider` runs the model with `output_attentions=True`, pools the
last-query-token attention over layers/heads, and the executor uses the attention mass on
slice positions as the EMA value (`ema = alpha * value + (1-alpha) * ema`, `alpha=0.3`);
input is capped at `MAX_ATTENTION_TOKENS=512`. Invalid/missing provider output logs
`attention_provider_fallback` and uses the proxy for that call; an unavailable provider
fails fast when `TurnExecutor` is constructed. `attention_backend="llama_cpp"` is
`TODO(Post-prototype)` (llama-cpp-python exposes no attention weights). CLI:
`uv run python -m capsule_memory.cli attention status`. Real attention uses raw
last-token weights, not attention rollout.

## What's interesting (vs RAG / KV-swap / tiered cache)

* **A capsule is one successful attempt, not a text chunk.** It carries query, trace,
  answer, chunks, outcome, NSI group, adapter stack and agent metadata as one unit.
* **Provenance edges are first-class.** A derived capsule knows which slices of other
  capsules it was built from; this supports audit, on-the-fly dangling status, deletion
  safety and cascade policies (`dangling` / `archive` / `archive_transitive` / `strict`).
* **Versioned NSI with redirects.** Groups and agents are append-only dictionary versions;
  merge/split/deprecate chains resolve old references to current names without rewriting
  historical capsules.
* **Two status axes are kept apart.** Content lifecycle (durable GC state) and cache state
  (ephemeral RAM state) are independent; a cache miss never mutates content status.
* **History of a breaking change is documented.** Phase 5 introduced `strict` as "no direct
  dependents at all"; Phase 6 changed it to "no live (`active`/`stale`) reachable dependents,
  archived are not blockers", matching the dangling-provenance model. See
  [CHANGELOG.md](CHANGELOG.md) and [docs/PHASES.md](docs/PHASES.md).
* **Two vector spaces are never mixed.** Text space (`embedder.dim`) covers capsule
  embeddings, adapter embeddings and semantic routing / outcome anchors; hash space
  (`embedding_dim`) covers chunk embeddings and slice selection, even when `fastembed` is
  enabled. This is enforced by the repository and tested.
* **The prototype is honest about its boundaries.** The default `FakeLLMBackend` does not
  run an LLM; the opt-in Ollama backend generates real answers, while adapters are
  fake-applied, KV layers are hash-generated and every deferred feature has a written
  rationale in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Design invariants

* SQLite is the source of truth; files are written atomically before the index row, and
  the in-memory ANN indexes are always rebuilt from SQLite on open.
* `content_status` (GC) and `cache_status` (RAM) are orthogonal; only GC transitions change
  the former, only cache operations change the latter.
* Text embeddings (`embedder.dim`) and chunk/hash embeddings (`embedding_dim`) never meet
  in one comparison; each vector is checked against its own expected BLOB length.
* A turn validates everything (group, explicit adapter ids, agent, anchors YAML) before it
  mutates state; failed validation rejects the whole turn.
* `archived` capsules/adapters are never routed and never revived by access; only explicit
  `restore` transitions bring them back.
* Every mutation that touches multiple rows (capsule + chunks + edges, cascade archive,
  embedding rebuild) happens inside one SQLite transaction.
* The GC and the turn pipeline accept an injectable clock; the demo and tests run on a
  virtual clock and are reproducible.
* Optional extras (`fastembed`, `hnswlib`) degrade with explicit warnings or errors; there
  is no silent fallback to a different semantic space.

## Status: prototype closed

Capsule Memory is a **closed reference prototype** (v1.1.0 feature release on v1.0.0),
not a production deployment. On the `post-prototype` branch the package version is
`2.0.0.dev0` (staging; see [docs/POST_PROTOTYPE.md](docs/POST_PROTOTYPE.md)); `main` stays
at v1.1.0.

* **v1.1.0** — opt-in outcome-aware routing (#28): `Settings.outcome_aware_routing`
  (env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`, default `False`); opt-in provenance/NSI/
  dangling warnings in real-LLM context (#29): `Settings.include_provenance_in_context`
  (env `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`, default `False`); and the stronger
  Benchmark 2 rerun (21 system checks; 60 multi-session + 12 outcome-reuse + 12
  provenance/NSI LLM tasks; 3 repeats; ablations; paired cluster bootstrap CIs).
* **v1.0.0** — release closing the reference prototype: all six phases and the
  post-prototype items from 0.7.0 to 0.11.0 are included; all prototype issues are closed.
* **6 phases** — capsule format/index/cache, NSI/GC/provenance, LoRA bank/agents, KV
  checkpoints/prefetch, semantic adapter routing/cascades, transitive strict/rebuild/outcome
  detector.
* **Post-prototype 0.9.0** — opt-in `delete_capsule(cascade="archive_transitive")` for
  transitive archiving of reachable `active`/`stale` dependents (issue #3).
* **Post-prototype 0.10.0** — optional `float16` dtype for ADPT/KVPT artifacts
  (`adapter_dtype`/`kv_dtype`, CLI `--dtype`; issue #2).
* **Post-prototype 0.11.0** — opt-in real local LLM generation via Ollama (`LLMBackend`,
  `llm_backend="ollama"`, CLI `llm status`/`generate`; default stays deterministic
  `FakeLLMBackend`; issue #5).
* **1244 tests passed, 1 skipped, 12 slow tests deselected** in the CI baseline (optional
  extras and Ollama models are not required; slow real-model tests run with
  `uv run pytest -m slow`; optional-backend tests skip when the package/model is unavailable).
* **96.91% coverage** (branch coverage; gate is 80%).
* **64 source files under `mypy --strict`**, plus `ruff check src tests scripts benchmarks benchmarks2 benchmarks3`.
* **~50 `TODO(Post-prototype)`** items with justifications, collected in the table in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); zero phase-numbered TODOs remain in source.
* **Version 1.1.0**; semantic version history in [CHANGELOG.md](CHANGELOG.md).

## Benchmark

A reproducible A/B/C harness (`benchmarks/`, issue #22) compares truncation (A), RAG (B)
and Capsule Memory (C) on 20 self-contained coding/QA/multi-step tasks with the same local
model. The initial 1.5B run found that retrieval beats truncation, but Capsule Memory did
not beat RAG (B 20/20, C 19/20); see [docs/BENCHMARK.md](docs/BENCHMARK.md) for
methodology, raw numbers, limitations and the honest negative result.

A second benchmark, [docs/BENCHMARK2.md](docs/BENCHMARK2.md), is the v1.1.0 stronger
rerun: **21/21 deterministic system checks** pass; on **60 multi-session tasks × 3
repeats** B and `C_full` both score **176/180 (97.8%)** (paired diff 0.0 pp, 95% CI
−1.7…+1.7 pp — no C-over-B gain); on **12 isolated outcome-reuse tasks × 3 repeats**
`C_full` (outcome-aware routing) scores **36/36** vs **0/36** for B and `C_no_outcome`;
on **12 isolated provenance/NSI tasks × 3 repeats** `C_full` (warnings in context)
scores **15/36 (41.7%)** vs **0/36** for B and **4/36 (11.1%)** for `C_no_provenance`
(`C_full` − `C_no_provenance` +30.6 pp, 95% CI +8.3…+55.6 pp). Both opt-in flags (#28,
#29) default `False`; negative/low results and limitations are documented honestly.

Follow-up runs in the same report: full **`qwen2.5:7b-instruct`** (Ollama, Q4_K_M,
100% GPU) keeps multi-session at **180/180 vs 180/180** (diff 0.0 pp) and outcome at
**+100 pp**, with provenance/NSI **16/36 (44.4%)** — NSI 83.3%, provenance 5.6%; a reduced
**OpenCode Go** run on `deepseek-v4.1-flash` (30 multi × 2 + 12×3 + 12×3, strong open
models via subscription — not frontier) gives multi **60/60 vs 60/60**, outcome **+100 pp**,
provenance/NSI **18/36 (50.0%)** — NSI 83.3%, provenance 16.7%; `C_full` − `C_no_provenance`
**+50.0 pp** (95% CI +25.0…+75.0). Raw artifacts:
[`docs/BENCHMARK2_RESULTS_7B.json`](docs/BENCHMARK2_RESULTS_7B.json) and
[`docs/BENCHMARK2_RESULTS_GO.json`](docs/BENCHMARK2_RESULTS_GO.json) (no API key stored).
Frontier OpenAI/Anthropic APIs are `not measured (no API key/budget provided)`.

## What's NOT done (honest)

This is a prototype; the following are intentionally outside its scope and marked
`TODO(Post-prototype)` (rationales in the architecture table):

* the `transformers` LLM backend and real prefill (optional `llama_cpp` GGUF backend is
  available via `uv sync --extra llama-cpp`); real KV values (SHAKE-256 fake layers; opt-in
  KVPT v2 real state exists for `llama_cpp`); real attention for `attention_ema` is opt-in
  via local `transformers` + matching real tokenizer (proxy default; `llama_cpp` attention
  TODO); real tokenizer (#16) is opt-in for `encode`/`decode`/`answer_tokens` while chunk
  ANN stays feature-hashed;
* real LoRA training/weights and real matrix composition (fake-applied only);
* MoE;
* HTTP/API, Docker, Kubernetes, distributed deployment, Postgres/Redis/Celery/Kafka;
* encryption (`enc_id` reserved; `UnsupportedFeatureError` for any other value) and JWT
  passports (both dropped in Phase 1; NSI version + `IN_GROUP` replaced JWT);
* NSI autoclustering and a semantic capsule boundary detector;
* `kv_checkpoint_ref` inside `CHUNK_TABLE` (format v2); the link lives in the index and
  works unchanged.

## Architecture

Full design, formats, invariants, diagrams and the `TODO(Post-prototype)` table:

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — English (primary);
* [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) — Русский;
* [docs/DETAILED.md](docs/DETAILED.md) — detailed technical README (CLI tour, phase notes,
  formats; preserved from the earlier root README);
* [docs/PHASES.md](docs/PHASES.md) — how the design evolved through Phases 1–6,
  breaking changes, rejected ideas;
* [CHANGELOG.md](CHANGELOG.md) — Keep a Changelog history from `0.1.0` to `1.0.0`.

Main sections of the architecture document:

* binary capsule format (CPSL v1) and its immutability across phases;
* adapter format (ADPT) and KV checkpoint format (KVPT);
* SQLite schema and migrations (Phase 1 → Phase 5);
* `SqliteIndex` / `SqliteIndexRepository` protocols, ANN backends and the three indexes;
* NSI versions, redirects, fallback and seed;
* GC, two status axes, checked/cascading delete and provenance dangling;
* embeddings: hash vs optional `fastembed`, two vector spaces, slice selection;
* `SliceCache`, LoRA adapters and router, KV checkpoints, prefetcher and `PrefetchCache`;
* sliding buffer, the 9-step turn pipeline, outcome model and semantic detector;
* configuration, testing strategy and the full `TODO(Post-prototype)` table.

## Repository layout

```text
benchmarks/              run.py (Benchmark 1 A/B/C harness), tasks/tasks.yaml; results/ is git-ignored
benchmarks2/             run.py (Benchmark 2 system + multi-session LLM), tasks/; results/ ignored
benchmarks3/             run.py (Benchmark 3 API L1/L2/L3), adapters/, datasets/ (cache ignored), tasks/
config/                  nsi_seed.yaml, adapter_seed.yaml, outcome_anchors.yaml
docs/                    ARCHITECTURE.md / .ru.md, BENCHMARK.md / .ru.md,
                         BENCHMARK2.md / .ru.md, BENCHMARK3.md / .ru.md, DETAILED.md,
                         PHASES.md / .ru.md,
                         POST_PROTOTYPE.md, PUBLISHING.md, RELEASE_NOTES_1.0.0.md,
                         RELEASE_NOTES_1.1.0.md
examples/                quickstart.py, README.md / README.ru.md
scripts/                 train_zstd_dict.py, seed_nsi.py, seed_adapters.py,
                         check_multilingual_fastembed.py
src/capsule_memory/
  config.py, logging.py
  core/                  capsule, chunk, status, embedding (Embedder, Hash/FastEmbedder),
                         adapter (fake LoRA matrices), kv_checkpoint
  format/                CPSL v1 codec/writer/reader, ADPT, KVPT, fileio
  index/                 schema.sql, sqlite_store, ann (3 wrappers + backends),
                         repository (embedder ownership, ANN, adapters, GC helpers,
                         transitive strict, embedding rebuild)
  nsi/                   models, append-only store, resolver, seed
  gc/                    models, GarbageCollector (TTL/archive/restore, delete_capsule)
  cache/                 slice_cache, eviction, metrics, adapter_cache, prefetch_cache
  buffer/                sliding buffer with provenance
  runtime/               executor (9-step pipeline), router, adapter_bank, adapter_seed,
                         kv_checkpoint_bank, prefetch, outcome, outcome_detector
  cli/                   app, nsi, gc, adapter, kv, embedding, demo
tests/                   unit/ (incl. embedding/, adapter/, kv_checkpoint/, cache/, nsi/,
                         gc/, index/, runtime/, cli/), integration/, fixtures/
.github/                 workflows/ci.yml, ISSUE_TEMPLATE/, PULL_REQUEST_TEMPLATE.md
```

## Development

```bash
uv sync --extra fastembed --extra hnswlib   # optional extras for real embeddings / hnswlib
make all                                    # lint + typecheck + tests (when make is available)
```

The baseline commands are:

```bash
uv run ruff check src tests scripts benchmarks benchmarks2 benchmarks3
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
```

Requirements: Python 3.12 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/),
SQLite and a C-free fallback (`faiss-cpu` by default; `BruteForceIndex` always available).
`fastembed` is optional (`uv sync --extra fastembed`), `hnswlib` is optional
(`uv sync --extra hnswlib`). No new mandatory dependencies were added after Phase 2.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the PR process, good first issues, style rules
and commit conventions.

## FAQ

**Is this a RAG replacement?** No. It is a reference architecture for conversation/context
memory with provenance and lifecycle rules. RAG indexes external documents; capsules are
attempts with an outcome, a content status, provenance and optional adapters. A real system
can use both.

**Can I use a real embedding model?** Yes, for the **text** space: install the optional
extra (`uv sync --extra fastembed`), set `embed_backend="fastembed"` and choose
`fastembed_model` (the default `BAAI/bge-small-en-v1.5` is English-only; for RU + EN see
[Multilingual embeddings](#multilingual-embeddings-ru--en)). Chunk embeddings and slice
selection stay in the hash space by design; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Why is `FakeEncoder` still there?** `FakeEncoder` owns hash tokens and embeddings for
chunks/ANN and the default deterministic mock model (`FakeLLMBackend`), so CI, demo and
formats need no GPU or model download. Real answer generation is opt-in via Ollama
(`llm_backend="ollama"`, see “Real local LLM”); opt-in real KVPT v2 state (llama_cpp),
opt-in real attention/tokenizer (#16/#14) and real LoRA training remain explicit
`TODO(Post-prototype)` items.

**What happens if I change `embed_backend` on an existing DB?** Old capsule/chunk vectors
are not searchable in the new space until you run
`uv run python -m capsule_memory.cli embedding rebuild --all` (capsules/adapters in text
space, chunks in hash space from `.capsule` tokens). A same-dimension model switch (for
example the 384-dim English model and the 384-dim multilingual model) is detected via the
stored `embedding_model`: startup logs `*_embeddings_model_mismatch`, vectors are excluded
from the ANN until `embedding rebuild` fills the new model name. Rows migrated from
<= 0.7.0 have `embedding_model = NULL` and also require a rebuild.

**Where are the exact numbers?** Current main (v1.1.0): 1244 passed, 1 skipped, 12 slow
tests deselected, 96.91% branch coverage, `mypy --strict` on 64 source files. The v1.0.0
release was verified at 1142 passed / 96.77%. Historical Phase 5
(895 tests / 96.78%) and Phase 6 (955 tests / 96.66%) metrics are preserved;
earlier phase outcomes are described qualitatively in [docs/PHASES.md](docs/PHASES.md).

**How do I contribute?** See [CONTRIBUTING.md](CONTRIBUTING.md); good first issues are
listed there and derived from the `TODO(Post-prototype)` table.

## Acknowledgments and related work

This prototype is a synthesis of ideas from: **TierKV, PMKS, MFlashKV, KVSwap, OV-Memory,
GRACE-Mem, FlashRT, LatentSkill, Micro-AGI, Fleet Semantic, Agentic JWT** — and others in
the LLM memory / KV cache / context management space. It is not a claim of novelty for any
single component; the contribution is the integration and the capsule-as-unit abstraction.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for what is different from existing work.
No external URLs are asserted here because link rot and attribution errors are worse than
omitting a link; if you maintain one of these projects, corrections are welcome.

## License

MIT — see [LICENSE](LICENSE). By participating, you agree to the
[Code of Conduct](CODE_OF_CONDUCT.md).
