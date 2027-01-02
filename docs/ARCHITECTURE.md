# Capsule Memory Architecture — Phases 1–6 (final prototype)

**English** | [Русский](ARCHITECTURE.ru.md)

**Prototype is closed (v1.0.0).** The final phase of the "capsule memory" prototype for
LLMs: binary capsules on disk, SQLite + ANN graph index (capsules, adapters and chunks),
a versioned NSI dictionary with a group and agent resolver, GC of `content_status` (capsules and
adapters) with verifiable and cascading `delete_capsule`, provenance-dangling, slice-cache with
watermark eviction, sliding buffer, LoRA adapter bank (real LoRA structure,
fake values), KV checkpoints (`.kvpt`, real KVPT structure, fake layers), real
background prefetch with its own `PrefetchCache`, semantic adapter routing (ANN over
text embeddings; hash by default or optional `fastembed`), semantic
outcome detector (anchor-based, hash/fastembed, heuristic fallback), `embedding rebuild` and
the turn pipeline with a deterministic fake answer backend (`FakeLLMBackend`) and an opt-in
real local LLM via Ollama (0.11.0). Everything that is intentionally
left out of the prototype is listed in the `TODO(Post-prototype)` table below with justifications.

Phase 2 added: the `nsi/` package (append-only versions, resolver, seed), the `gc/` package (TTL +
explicit `content_status` transitions), `IN_GROUP` edges, `PROVENANCE` dangling edges
computed on the fly, semantic slice selection via ANN over chunks with fallback to the tail window,
the `nsi`/`gc` CLI, and the Phase 1 DB migration. The capsule format and header layout did not change.

Phase 3 added: the LoRA adapter bank (`core/adapter.py`, `format/adapter.py`,
`runtime/adapter_bank.py`, `runtime/adapter_seed.py`, `cache/adapter_cache.py`), NSI agents
(`entry_kind: group | agent`), `AGENT_USES` edges, adapter routing
(`runtime/router.py`), fake stack application, capsule meta fields `adapter_ids`/`agent_id`,
the `adapter` CLI, seed `config/adapter_seed.yaml` + `scripts/seed_adapters.py`, and the Phase
2 → 3 DB migration. The capsule format did not change: the new META fields are backward compatible
via defaults (`adapter_ids = ()`, `agent_id = null`).

Phase 4 added: KV checkpoints (`core/kv_checkpoint.py`, `format/kv_checkpoint.py`,
`runtime/kv_checkpoint_bank.py`, the `kv` CLI) — a separate `.kvpt` file per (capsule,
chunk) pair, linked through the index (`chunks.kv_checkpoint_path`); the capsule format **did not
change** (version 1, `CHUNK_TABLE` without new fields, `kv_checkpoint_ref` remains null); real
triggerable prefetch (`runtime/prefetch.py` — background thread + `sync=True`,
`cache/prefetch_cache.py` — thread-safe byte-based LRU, `PrefetchCache`), creation of
KV checkpoints on demand load (fake prefill) and their reuse; adapter GC
(TTL + `archive_adapter`/`restore_adapter`/`mark_adapter_stale`, `AdapterArchivedError` /
`adapter_archived_skipped` in the router, `record_adapter_access` `stale → active`);
`gc.delete_capsule` with a check of live `PROVENANCE` references; the Phase 3 → 4 DB migration
(`chunks.kv_checkpoint_path`, `chunks.kv_checkpoint_created_at`).

Phase 5 added: the `Embedder` Protocol in `core/embedding.py` — `HashEmbedder` (the previous
feature-hashing, dimension `embedding_dim`) and `FastEmbedder` (optional extra
`fastembed>=0.3`: lazy import, `EmbedderUnavailableError` with hints for a missing package
and model-load failures, `dim` from a probe embedding, model
`fastembed_model="BAAI/bge-small-en-v1.5"`; the recommended RU + EN setting is
`MULTILINGUAL_FASTEMBED_MODEL`); **two incomparable vector spaces**:
text (`embedder.dim`: capsules `embedding_text`, capsule-ANN queries, adapters
`adapter_embedding_text(name, role) = "<name> <role>"`, semantic routing query) and
chunk/hash (`embedding_dim`: chunks `embed_tokens(chunk.tokens)`, slice-selection query
`embed_tokens(hash_tokens(text))` — always hash, including with `embed_backend=fastembed`);
embedder ownership in the repository (`repository.embedder`,
`from_settings(settings, embedder=None) → create_embedder(settings)`); the
`adapters.embedding BLOB` column and the Phase 4 → 5 DB migration (backfill of NULLs and recomputation on
dimension mismatch from the stored `name`/`role`, warning
`adapter_embeddings_rebuilt`; incompatible capsule/chunk vectors are skipped with warning
`ann_vectors_skipped`, old BLOBs remain); `AdapterAnnIndex`, `AdapterHit`,
`find_similar_adapters` (archived ones are skipped inside the search by growing batches, warning
`adapter_archived_skipped` with `source="semantic"`), `rebuild_adapter_ann`; semantic
adapter routing with priority `explicit > agent > semantic > none`, `AdapterRouting.scores`,
warning `semantic_routing_no_hits`, `TurnOutput.routing_source`; cascading delete
`delete_capsule(cascade="dangling"|"archive"|"strict")` + `ProvenanceDependentsError`,
`gc_cascade_archive`, `provenance_dependents`; `prefetch_skip_outcomes` (filtering of targets by
outcome before selecting `top_k`, anchors are not filtered, `skipped_by_outcome` in
`prefetch_requested`); CLI `gc delete-capsule --cascade` and
`adapter list --with-scores --query TEXT`; the Phase 5 demo with a separate session
`demo-semantic`. Package version — `0.5.0`.

Phase 6 (final) added: **transitive `strict`** — `provenance_dependents_transitive`
(iterative DFS over reverse `PROVENANCE` edges with a `seen` set, cycle protection) and
`provenance_dependents(recursive=True)`; `delete_capsule(cascade="strict")` in the repository and
GC checks all nodes reachable at any depth and blocks only `active`/`stale` (audit
`gc_delete_strict_blocked`); reachable `archived` nodes are not a blocker (**breaking change**
relative to Phase 5, where `strict` blocked any direct dependent, including `archived`);
`dangling`/`archive` remain direct and do not archive anything transitively;
**`embedding rebuild`**: when the repository is opened — warning
`capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` with `count`, `expected`,
`hint` and flags `capsule_embeddings_need_rebuild` / `chunk_embeddings_need_rebuild` (no
auto-recomputation of capsules/chunks; adapters are still auto-recomputed on open,
Phase 5 `_backfill_adapter_embeddings`), `SqliteIndexRepository.rebuild_embeddings(...) ->
EmbeddingRebuildReport(capsules_rebuilt, chunks_rebuilt, adapters_rebuilt,
capsules_skipped=0, chunks_skipped=0, adapters_skipped=0)` (capsules/adapters — text
space `embedder.dim`, chunks — hash `embedding_dim` from the tokens of the `.capsule` file;
atomic transaction + ANN rebuild; a repeated run is a strict no-op), CLI
`embedding rebuild [--capsules-only|--chunks-only|--adapters-only|--all]`;
**semantic outcome detector** `runtime/outcome_detector.py` (`OutcomeAnchors`,
`OutcomeDetector` with heuristic-first, question/request guard and margin-based anchor cosine,
`detect_with_source`, `SignalSource`/`outcome_signal_source="heuristic"|"semantic"|None`)
+ `config/outcome_anchors.yaml` + Settings `outcome_anchors_path`,
`outcome_semantic_min_score`, `outcome_semantic_min_margin`; integration into
`OutcomeTracker(outcome_detector=...)` and
`TurnExecutor` (warning `outcome_anchors_unavailable` if the file is missing, `ValueError`
fail-fast on malformed YAML; `turn_completed.outcome_signal_source`); Phase 6 demo blocks after
the main summary (outcome detector, transitive `strict` on T0←T1←T2, `embedding rebuild`
on a mini-DB). Package version — `0.7.0`.

Post-prototype 0.7.0: recommended multilingual fastembed model
(`MULTILINGUAL_FASTEMBED_MODEL`; default stays `BAAI/bge-small-en-v1.5`), wrapped model-loading
errors, slow real-model tests (`-m slow`) and `scripts/check_multilingual_fastembed.py`
(issue #4), plus `kv delete-chunk` (PR #6). The prototype remains closed.

Post-prototype 0.8.0 (follow-up to #4): `embedding_model` metadata on capsules/chunks/adapters
detects same-dimension model switches (with migration and ANN exclusion until rebuild), and
`OutcomeDetector` adds a question/request guard plus margin-based semantic decisions
(near-ties return `None`; negative wins a tie only when `min_margin == 0`). The prototype
remains closed.

Post-prototype 0.9.0 (issue #3): opt-in transitive archive cascade
`delete_capsule(cascade="archive_transitive")` archives every reachable `active`/`stale`
dependent (walking through already archived nodes without touching them) and deletes the
target in one transaction; `dangling`/`archive`/`strict` are unchanged. The prototype
remains closed.

Post-prototype 0.10.0 (issue #2): opt-in `float16` dtype for ADPT and KVPT artifacts
(`adapter_dtype`/`kv_dtype`, CLI `--dtype`; format versions stay 1, float32 remains the
default and float32 artifacts are byte-for-byte compatible). The prototype remains closed.

Post-prototype 0.11.0 (issue #5): opt-in real local LLM generation via Ollama
(`llm_backend="ollama"`, `LLMBackend`/`OllamaBackend`, stdlib HTTP only; no extra
dependency). `FakeLLMBackend` remains the deterministic default; capsules keep hash tokens
and an optional `llm_model` audit field is written only for real backends. The prototype
remains closed.

Post-prototype benchmark (issue #22): `benchmarks/run.py` compares truncation (A), RAG (B)
and Capsule Memory (C) on 20 automated self-contained tasks (plus 2 optional human
tasks); methodology, results, raw artifact and limitations are in `docs/BENCHMARK.md` /
`docs/BENCHMARK.ru.md`. The initial 1.5B run found no C-over-B quality gain (B 20/20,
C 19/20). Benchmark 1 covers retrieval quality only; its scope and the features it does
not measure are listed in `docs/BENCHMARK.md` (“What this benchmark does not measure”).
The follow-up [issue #25](https://github.com/AL0R0T0M/capsule-memory/issues/25) is implemented in `benchmarks2/` and documented in
`docs/BENCHMARK2.md` / `.ru.md`: the v1.1.0 stronger rerun has 21 deterministic system
checks for provenance/GC/NSI/outcome mechanics and three repeated LLM scenarios
(60 multi-session, 12 outcome-reuse, 12 provenance/NSI tasks; 3 repeats at
temperature 0.3; ablations `B`/`C_full`/`C_no_outcome`/`C_no_provenance`; paired cluster
bootstrap 95% CIs). Outcome-aware routing
([#28](https://github.com/AL0R0T0M/capsule-memory/issues/28)) and provenance/NSI status
warnings in real-LLM context
([#29](https://github.com/AL0R0T0M/capsule-memory/issues/29)) are implemented in opt-in
form (both default `False`). Headline results: 21/21 system checks; multi-session B
176/180 vs `C_full` 176/180 (diff 0.0 pp, 95% CI −1.7…+1.7 pp); outcome-reuse `C_full`
36/36 vs B and `C_no_outcome` 0/36; provenance/NSI `C_full` 15/36 (41.7%) vs B 0/36 and
`C_no_provenance` 4/36 (11.1%) (`C_full` − `C_no_provenance` +30.6 pp, 95% CI
+8.3…+55.6 pp). Follow-up **7B full** (`qwen2.5:7b-instruct`, 100% GPU) and **OpenCode Go
reduced** (`deepseek-v4.1-flash`) runs keep multi-session parity (180/180 and 60/60, diff
0.0 pp) and outcome-reuse +100 pp, while provenance/NSI overall stays low (7B 44.4% =
NSI 83.3% / provenance 5.6%; Go 50.0% = NSI 83.3% / provenance 16.7%; Go `C_full` −
`C_no_provenance` +50.0 pp, CI +25.0…+75.0); frontier OpenAI/Anthropic APIs are not
measured (no API key/budget). Negative/low results and limitations are reported in
`docs/BENCHMARK2.md`; the prototype remains closed.

## Layer diagram

```
                 ┌──────────────────────────────────────────────────────────────────┐
  cli/           │  cli/app.py  (typer: demo | nsi | gc | adapter | kv | embedding) │
                 │  cli/demo.py · cli/nsi.py · cli/gc.py · cli/adapter.py ·         │
                 │  cli/kv.py · cli/embedding.py · common.py                        │
                 └───────────────────────────────┬──────────────────────────────────┘
                                                 │
                 ┌───────────────────────────────▼──────────────────────────────────┐
  runtime        │  runtime/executor.py         TurnExecutor (pipeline 9 steps, mock)│
                 │  runtime/router.py           AdapterRouter                       │
                 │                              (explicit > agent > semantic > none)│
                 │  runtime/outcome_detector.py OutcomeDetector (heuristic->anchors)│
                 │  runtime/adapter_bank.py     AdapterBank (create/load/delete)    │
                 │  runtime/adapter_seed.py     seed_adapters                       │
                 │  runtime/kv_checkpoint_bank.py KvCheckpointBank (.kvpt lifecycle)│
                 │  runtime/prefetch.py         Prefetcher (thread / sync=True)     │
                 │  runtime/outcome.py          OutcomeTracker                      │
                 └──┬──────────┬──────────┬──────────┬──────────┬───────────────────┘
                    │          │          │          │          │
       ┌────────────▼──┐ ┌─────▼─────┐ ┌──▼───────┐ ┌▼────────────┐   ┌──────────────────┐
       │ buffer/       │ │ cache/    │ │ index/   │ │ format/     │   │ gc/              │
       │ SlidingBuffer │ │SliceCache │ │Repo(If)  │ │Writer/Reader│   │GarbageCollector  │
       │ segments +    │ │watermark, │ │SqliteIndex│ │header/codec │   │capsules+adapters │
       │ provenance,   │ │LRU+access │ │Repository│ │zstd+msgpack │   │run/archive/rest. │
       │ rotation      │ │+attn EMA  │ │ + 2 ANN  │ │varint CRC32 │   │delete_capsule    │
       │               │ │AdapterCache│ │adapters  │ │adapter.py   │   └────────┬─────────┘
       │               │ │PrefetchCache│ │AGENT_USES│ │ADPT (A/B)   │            │
       │               │ │(bytes LRU)│ │kv_links  │ │kv_checkpoint│            │
       └───────┬───────┘ └─────┬─────┘ └──┬───┬───┘ └──────┬──────┘            │
               │               │          │   │            │                   │
               │               │          │   ▼            │                   │
               │               │          │ ┌────────────┐ │                   │
               │               │          │ │ nsi/       │ │                   │
               │               │          │ │ NsiStore   │ │                   │
               │               │          │ │ NsiResolver│ │                   │
               │               │          │ │ seed.py    │ │                   │
               │               │          │ └─────┬──────┘ │                   │
               └───────────────┴──────────┴───────┴────────┴───────────────────┘
                                         │
                 ┌───────────────────────▼──────────────────────┐
  core           │  core/capsule.py, chunk.py, status.py,       │
  (no I/O)       │  embedding.py, adapter.py, kv_checkpoint.py │
                 │  — models, validation, UUIDv7, content_hash, │
                 │  LoRA/KV matrices (fake), Embedder Protocol  │
                 │  (HashEmbedder / FastEmbedder) + hash encoder│
                 └──────────────────────────────────────────────┘
                 config.py (pydantic-settings) · logging.py (structlog)
```

Dependencies point downward: `core` knows nothing about other layers; `format`, `cache`, `buffer`
depend only on `core`; `index` — on `core` and `nsi` (group/agent resolver); `nsi.store`
works on the shared `SqliteIndex` connection; `gc` — on top of `IndexRepository` (and optionally
`PrefetchCache`/`kv_dir` for `delete_capsule`); `runtime` wires everything together; `cli` — on top of
`runtime`/`index`/`nsi`/`gc`. `AdapterRouter` depends on `IndexRepository` and the
`AdapterLoader` protocol (implemented by `AdapterBank`), `TurnExecutor → KvCheckpointBank` — via the
`KvCheckpointLoader` protocol (`exists/load/create`), so there are no circular imports.

## Domain entities (`core/`)

| Entity | Fields (main) | Notes |
|---|---|---|
| `Capsule` | `capsule_id` (UUIDv7), `timestamp`, `session_id`, `seq`, `tokenizer_id`, `model_id`, `nsi_version`, `payload`, `chunks[]`, `outcome`, `content_status`, `summary`, `provenance_edges[]`, `adapter_ids[]`, `agent_id`, `cache_status` | frozen dataclass; `cache_status` is runtime-only and not persisted; `content_hash` is a computed property (SHA-256 of chunk tokens + payload); `adapter_ids` (ordered stack of applied LoRA) and `agent_id` are meta-context (not included in `content_hash`) |
| `Chunk` | `chunk_id`, `token_range: TokenRange`, `tokens: tuple[int, ...]`, `kv_checkpoint_ref=None` | `kv_checkpoint_ref` in `CHUNK_TABLE` remains `None` in Phase 4 as well (capsule format v1 did not change); the link to the KV checkpoint lives in the index (`chunks.kv_checkpoint_path`). `TODO(Post-prototype): embed checkpoint ref in capsule file when format v2 is introduced` |
| `ProvenanceEdge` | `source_capsule_id`, `slice_range`, `reason` | a record in the META of the descendant capsule and in the `PROVENANCE` edge |
| `CapsulePayload` | `query`, `trace: tuple[TraceEvent, ...]`, `answer` | `TraceEvent(kind, content, tool_name)` covers tool calls; in Phase 3 `kind="adapter_applied"` was added |
| `CapsuleMeta` | everything from the META section, including `adapter_ids` (default `()`), `agent_id` (default `None`), `llm_model` (optional, default `None`) and `tokenizer_backend` (optional non-hash backend, default `None`) | `to_meta()` on `Capsule` builds it together with `content_hash`; old capsules without newer fields are decoded with defaults (`llm_model` is omitted from msgpack when `None`, so fake capsules stay byte-identical) |
| `Adapter` | `adapter_id` (UUIDv7), `name`, `role`, `rank`, `alpha`, `d_model`, `target_modules[]`, `dtype` (`float32` default, `float16` or `bfloat16`), `created_at`, `matrix_a` (`d_model × rank`), `matrix_b` (`rank × d_model`), `agent_ids[]`, `nsi_version` | `core/adapter.py`; frozen dataclass, shape/finiteness validation, values are quantized to `dtype` (binary16 for float16); `content_hash` is a property, `scaling = alpha / rank` |
| `AdapterMeta` | `adapter_id`, `name`, `role`, `rank`, `alpha`, `d_model`, `target_modules[]`, `dtype`, `created_at`, `agent_ids[]`, `content_hash` (stored), `nsi_version` | META section of ADPT; `agent_ids` is a denormalization, the source of truth is the `AGENT_USES` edges |
| `KvCheckpoint` | `meta: KvCheckpointMeta`, `layers: tuple[LayerMatrix, ...]` (per layer `n_tokens × d_kv`, meta `dtype`) | `core/kv_checkpoint.py`; frozen dataclass, shape/finiteness validation; `content_hash` is a property (SHA-256 of hyperparameters + packed layers), `layers` are coerced to tuple and quantized to `meta.dtype` |
| `KvCheckpointMeta` | `checkpoint_id` (UUIDv7), `capsule_id`, `chunk_id`, `token_range`, `n_layers`, `n_heads`, `d_kv`, `dtype` (`float32` default, `float16` or `bfloat16`), `content_hash` (stored), `created_at` | META section of KVPT; one checkpoint covers one chunk of a capsule |
| `Embedder` (Protocol, Phase 5) | `dim: int`, `embed(text) -> tuple[float, ...]`; implementations `HashEmbedder(dim, vocab_size)` and `FastEmbedder(model_name)` | text space (capsules, queries, adapters); `create_embedder(settings)`; `adapter_embedding_text(name, role) = f"{name} {role}"` — the single adapter text format; the chunk/hash space (`embed_tokens`, `embedding_dim`) is not comparable with the text space |
| `TokenizerBackend` (Protocol, post-prototype #16) | `backend_name`, `model_name`, `vocab_size`, `encode(text) -> list[int]`, `decode(tokens) -> str`, `is_available()`, `check_available()`; implementations `FakeTokenizer` (hash default), `LlamaCppTokenizer`, `TransformersTokenizer` | `core/tokenizer.py`; `create_tokenizer_backend(settings)`; `TokenizerUnavailableError`; real tokenizers change `encode`/`decode`/`answer_tokens` and capsule tokenizer metadata; chunk ANN stays feature-hashed |

`nsi_version` is opaque: starting from Phase 2 it is the integer NSI `version_id` at the time the
capsule was created; Phase 1 capsules have a string there (`"nsi-0.1"`), such capsules are resolved via a
fallback to `misc`. `group_id` is not stored in the capsule — the group is defined by the `IN_GROUP` edge
(capsule → `nsi_entry`) in the index.

### Statuses

* **`ContentStatus`** (`active` / `stale` / `archived`) — the state of a capsule or adapter,
  stored in SQLite, managed by GC (see the GC section). `archived` capsules are excluded by the
  router, capsule-ANN and chunk-ANN; `stale` remains accessible and becomes
  `active` when accessed. For adapters (Phase 4), `archived` is skipped by agent routing (warning
  `adapter_archived_skipped`) and rejected by `AdapterArchivedError` when `adapter_ids` are explicit;
  a `stale` adapter is available and comes back to life on `record_adapter_access`.
* **`CacheStatus`** (`hot` / `warm` / `evicted`) — an ephemeral state in RAM, the source of
  truth is `SliceCache`: `hot` — there is a `pinned` slice; `warm` — there is at least one slice;
  `evicted` — none. Not stored in SQLite.
* **`Outcome`** (`confirmed` / `inferred` / `unknown` / `failed` / `draft`) — see Outcome.

## Capsule binary format (`format/`) — unchanged in Phases 2–4

Little-endian, no encryption (`enc_id = 0x00`). One file = one capsule.

```
HEADER (40 bytes, "<4sBBBBIII20x")
  0   magic             4s   b"CPSL"
  4   version           u8   0x01
  5   comp_id           u8   0x01 = zstd + trained dict, 0x02 = zstd without dictionary
  6   enc_id            u8   0x00 (reserved)
  7   flags             u8   0x00 (reserved)
  8   uncompressed_len  u32  META length before compression
 12   compressed_len    u32  META length after compression
 16   checksum          u32  CRC32 of the compressed META frame
 20   reserved          20 B zeros
BODY
  META_FRAME     zstd(msgpack(CapsuleMeta)), compressed_len bytes
  CHUNK_TABLE    count:u32 + count × record (36 bytes): chunk_id u32 · token_start u32 ·
                 token_end u32 · data_offset u64 · comp_len u32 · uncompressed_len u32 ·
                 checksum u32 · kv_ref_len u32 (=0); ordered by token_start
  PAYLOAD_FRAME  comp_len u32 · uncompressed_len u32 · checksum u32 · zstd(msgpack(payload))
  CHUNK_DATA     one zstd frame per chunk (varint token ids), data_offset is absolute
```

* Header lengths/checksum refer only to META; integrity is verified per section
  (CRC32 of the META frame in the header, CRC32 of a chunk in its table record, CRC32 of the PAYLOAD frame).
  Whole-file integrity is not checked — a trade-off for the sake of partial reads.
* `comp_id=0x01` requires a trained dictionary (`zstd_dict_path`); a missing dictionary —
  `DictionaryError`, with no silent degradation. `comp_id=0x02` — zstd without a dictionary.
* Writing is atomic (tmp + `fsync` + `os.replace`); `content_hash` is verified in `read_all()`.
* `CapsuleReader`: `read_header` (a single `pread(40)`), `read_meta`, `read_chunk_table`,
  `read_chunk(path, chunk_id) -> bytes` (only the requested chunk; META, payload and other chunks are
  neither read nor decompressed), `read_chunk_tokens`, `read_payload`, `read_all`.
  On Windows, `pread` is emulated via `os.lseek` + `os.read`.
* Format errors: `BadMagicError`, `UnsupportedVersionError`, `UnsupportedCodecError`,
  `UnsupportedFeatureError`, `ChecksumMismatchError`, `TruncatedFileError`,
  `CorruptDataError`, `ChunkNotFoundError`, `DictionaryError` (all are `FormatError`).

The dictionary is trained by `scripts/train_zstd_dict.py` on a deterministic synthetic
corpus → `tests/fixtures/zstd.dict`.

## Adapter binary format ADPT (`format/adapter.py`) — Phase 3

One file `<adapters_dir>/<adapter_id>.adpt` = one LoRA adapter. Little-endian; the same
`comp_id` semantics and the same dictionary as capsules; the same `FormatError` error family.
The LoRA structure is real (matrices `A` and `B`, `rank`, `alpha`, `target_modules`, `dtype`),
the values are deterministic fake ones (see "LoRA adapters and agents").

```
HEADER (40 bytes, "<4sBBBBIII20x")
  0   magic            4s   b"ADPT"
  4   version          u8   0x01
  5   comp_id          u8   0x01 = zstd + trained dict, 0x02 = zstd without dictionary
  6   enc_id           u8   0x00 (reserved)
  7   flags            u8   0x00 (reserved)
  8   meta_comp_len    u32  length of the compressed META frame
 12   meta_uncomp_len  u32  META length before compression
 16   checksum         u32  CRC32 of the compressed META frame
 20   reserved         20 B zeros
BODY
  META_FRAME    zstd(msgpack(AdapterMeta)), meta_comp_len bytes
  CHUNK_TABLE   count:u32 (=2) + count × record (24 bytes, "<IQIII"):
                chunk_id u32 (0 = A, 1 = B) · data_offset u64 (absolute) ·
                comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 of the compressed frame)
  A_FRAME       zstd(A: d_model × rank, dtype LE row-major), separate frame
  B_FRAME       zstd(B: rank × d_model, dtype LE row-major), separate frame
```

* The chunk table comes **before** the data — `read_chunk(path, chunk_id)` reads only the header,
  the table and one frame (META and the other frame are neither read nor decompressed).
* `dtype` is `float32` (default) or `float16` (IEEE 754 binary16, little-endian via `struct`
  `'e'`, packed/unpacked in bounded blocks) or `bfloat16` (two-byte LE,
  direct nearest-even rounding); any other value (`int8`, `float64`, ...) →
  validation error / `CorruptDataError` in meta. **Format version stays 1** and float32/float16
  artifacts are byte-for-byte compatible. `A` has `d_model × rank` elements, `B` —
  `rank × d_model`; the table's `uncomp_len` is `elements * 4` for float32 and
  `elements * 2` for float16/bfloat16; `comp_len` and CRC32 refer to the compressed frame.
* Integrity is per section: CRC32 of META in the header, CRC32 of each chunk in the table;
  `read_all()` recomputes `content_hash` from the hyperparameters + **raw decompressed A/B
  bytes** (in `meta.dtype`) before unpacking and compares it with `content_hash` from META
  (mismatch → `CorruptDataError`). Partial reads (`read_chunk`/`read_meta`/table) do not
  touch the other frame.
* Writing is atomic via the shared `format/writer.py::atomic_write_bytes` (tmp + `fsync` +
  `os.replace`); `pread_exact`/`open_fd` are moved to `format/fileio.py` and shared by
  `CapsuleReader` and `AdapterReader`.
* `AdapterWriter(dictionary, level=3)` / `AdapterReader(dictionary)` +
  `from_dict_path(path)`; `comp_id=0x01` without a dictionary → `DictionaryError`.
* Errors — the same classes from `format/header.py`: `BadMagicError`, `UnsupportedVersionError`,
  `UnsupportedCodecError`, `UnsupportedFeatureError`, `ChecksumMismatchError`,
  `TruncatedFileError`, `CorruptDataError`, `ChunkNotFoundError`, `DictionaryError`.

## KV checkpoint binary format KVPT (`format/kv_checkpoint.py`) — Phase 4

One file `<kv_dir>/<capsule_id>.<chunk_id>.kvpt` = a KV checkpoint of **one chunk** of one
capsule (decision Q1-A: flat with a dot, the format stores a single `chunk_id`). Little-endian; the same
`comp_id` semantics, the same dictionary and the same `FormatError` family as capsules and
adapters. The structure is real (layers `n_layers × (n_tokens × d_kv)`, `n_heads`, `dtype`),
the layer values are deterministic fake ones (see "KV checkpoints").

```
HEADER (40 bytes, "<4sBBBBIII20x")
  0   magic            4s   b"KVPT"
  4   version          u8   0x01
  5   comp_id          u8   0x01 = zstd + trained dict, 0x02 = zstd without dictionary
  6   enc_id           u8   0x00 (reserved)
  7   flags            u8   0x00 (reserved)
  8   meta_comp_len    u32  length of the compressed META frame
 12   meta_uncomp_len  u32  META length before compression
 16   checksum         u32  CRC32 of the compressed META frame
 20   reserved         20 B zeros
BODY
  META_FRAME    zstd(msgpack(KvCheckpointMeta)), meta_comp_len bytes
  CHUNK_TABLE   count:u32 (=n_layers) + count × record (24 bytes, "<IQIII"):
                chunk_id u32 (= layer_idx, 0..n_layers-1) · data_offset u64 (absolute) ·
                comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 of the compressed layer frame)
  LAYER_DATA    one zstd frame per layer: (n_tokens × d_kv) dtype LE row-major
```

* `META`: `KvCheckpointMeta(checkpoint_id (UUIDv7), capsule_id, chunk_id, token_range,
  n_layers, n_heads, d_kv, dtype, content_hash, created_at)`; `dtype` is `float32` (default)
  or `float16` (IEEE 754 binary16 via `struct` `'e'` in bounded blocks) or `bfloat16`
  (two-byte LE, direct nearest-even rounding); any other value
  (`int8`, `float64`, ...) → validation error / `CorruptDataError` in meta. Format version
  stays 1 and float32/float16 artifacts are byte-for-byte compatible; `uncomp_len` is
  `elements * 4` (float32) or `elements * 2` (float16/bfloat16); `token_range` is non-empty,
  `n_tokens = token_range.length`.
* The table comes before the data: `read_layer(path, layer_idx)` reads the header, META (needed for
  shape/dtype), the table and **one** layer frame; the other layers are neither read nor
  decompressed. `read_chunk_table` does not touch layer data; `read_meta` — only
  header+META. `read_all()` reads all layers, verifies `content_hash` against the **raw
  decompressed layer bytes** (in `meta.dtype`) before unpacking, then assembles
  `KvCheckpoint` (mismatch → `CorruptDataError`).
* CRC32 per section: META in the header, each layer in its table record; duplicate
  `chunk_id`, zero lengths, `data_offset` out of file bounds, count > `MAX_KV_LAYERS`
  → `CorruptDataError`/`TruncatedFileError`.
* Writing is atomic via `atomic_write_bytes`; `KvCheckpointWriter`/`KvCheckpointReader` +
  `from_dict_path` (like capsules/adapters); `comp_id=0x01` without a dictionary → `DictionaryError`.
* **The capsule format did not change**: version 1, `CHUNK_TABLE` without new fields,
  `kv_checkpoint_ref` remains null (`TODO(Post-prototype): embed checkpoint ref in capsule file
  when format v2 is introduced`). The "chunk → checkpoint" link is stored in the index
  (`chunks.kv_checkpoint_path`), not in the capsule.

### KVPT v2 — real state (post-prototype `2.0.0.dev0`, issue #13)

Same 40-byte header with `version=2` (header validation accepts versions 1 and 2; any
other value → `UnsupportedVersionError`). V1 fake-matrix artifacts and the v1 API
(`write`, `read_meta`, `read_chunk_table`, `read_layer`, `read_all`) are unchanged; v2 is
written/read with `KvCheckpointWriter.write_state` / `KvCheckpointReader.read_state` /
`read_state_meta`, and calling a v1 method on a v2 file (or vice versa) raises
`UnsupportedVersionError`.

```
HEADER (40 bytes, version=2)
META_FRAME    zstd(msgpack(KvCheckpointStateMeta))
CHUNK_TABLE   count=1 + one 24-byte record (chunk_id=0, data_offset, comp_len,
              uncomp_len, checksum CRC32 of the state frame)
STATE_DATA    ONE zstd frame with opaque raw llama.cpp state bytes
```

* `KvCheckpointStateMeta`: `checkpoint_id` (UUIDv7), `capsule_id`, `chunk_id`,
  `token_range`, `model_fingerprint` (SHA-256 of the GGUF file bytes),
  `n_ctx`, `rope_theta` (optional positive float or `None`), `tokenizer_id`,
  `state_sha256` (SHA-256 of raw state bytes), `prefix_sha256` + `prefix_token_count`
  (same-prefix guard: SHA-256 and length of the exact llama.cpp token-id prefix),
  `dtype` (kept field, default `float32`), `content_hash`, `created_at`.
* `state_sha256` is verified against the raw decompressed state bytes before returning;
  `content_hash` = SHA-256 over domain `capsule-memory/kv/v2\0` + canonical JSON of the
  content fields (ids/created_at excluded) + `\0` + raw state bytes. V1 hashes/bytes are
  not touched. CRC32 per section, truncation, duplicate/extra table entries and tampered
  hashes → `FormatError`/`CorruptDataError`. Partial layer reads are a v1 feature; a v2
  state is atomic opaque bytes (single frame, no layer slicing).
* **Same-prefix only:** a v2 state is a snapshot of one llama.cpp context for one exact
  token prefix. It is bound to `model_fingerprint`, `n_ctx`, `tokenizer_id`, `rope_theta`
  (when both sides know it) and `prefix_sha256`/`prefix_token_count`; it must never be
  spliced into the middle of another context. It is not universal KV memory.
* **Backend hooks (`runtime/llm_llama_cpp.py`):** `model_fingerprint()` (streaming
  SHA-256 of the GGUF, cached; does not load the model), `tokenizer_id()`,
  `n_ctx`, `rope_theta()` (from `llama.rope.freq_base` metadata when present),
  `tokenize_text()`, `save_state()`/`load_state()` (in-memory through
  `llama_cpp.Llama`), and `capture_prefix_state(text)` (tokenize, reset, `eval(prefix)`,
  `save_state()`, reset). `generate()` is unchanged. Native `state_save_file` /
  `state_load_file` persistence remains issue #38.
* **Bank and executor (opt-in):** `Settings.kv_real_state=False` by default (env
  `CAPSULE_MEMORY_KV_REAL_STATE`); the real branch is used only when
  `llm_backend="llama_cpp"` (otherwise warning `kv_real_state_ignored` and the old path).
  `KvCheckpointBank.create_real_state(...)` writes a v2 artifact atomically and links the
  chunk via `set_kv_checkpoint` (no schema change); `load_real_state(...)` validates
  KVPT v2, identity, fingerprint/`n_ctx`/tokenizer/RoPE/prefix and raises
  `KVCheckpointIncompatibleError` on mismatch (a v1 fake artifact is incompatible with
  real KV; a lost file resets the link + `KvCheckpointNotFoundError`). In
  `TurnExecutor._demand_load_kv` with real enabled: existing compatible v2 → load state
  into the backend (`kv_real_state_loaded`); otherwise prefill = `capture_prefix_state`
  for the capsule snippet → `kv_real_state_created`. Any incompatibility/failure logs
  `kv_real_state_load_failed`/`kv_real_prefill_failed`/`kv_real_state_tokenize_failed`
  and falls back to the existing fake v1 path. With `False` (default) demo numbers and
  v1 behavior are byte-for-byte unchanged. Prefetched v1 fake checkpoints are not treated
  as real state. CLI `kv show` prints v2 meta/state frame; `kv create` stays fake v1.
  Slow test with a real GGUF skips without the package or model.
## Index (`index/`)

### Schema (`schema.sql`)

* `capsules` — id, `session_id`, `seq`, `timestamp`, `content_hash`, `tokenizer_id`,
  `model_id`, `nsi_version` (JSON string or number), `outcome`, `content_status`,
  `summary`, `file_path`, `token_count`, `embedding` (float32 BLOB), `access_count`,
  `attention_ema`, `created_at`, `updated_at`, `last_accessed_at` (TTL anchor for GC),
  `adapter_ids` (JSON array, `DEFAULT '[]'`), `agent_id` (NULL) — Phase 3, a mirror of the
  capsule meta for listing/observability (the source of truth is META in `.capsule`);
  `UNIQUE(session_id, seq)`; indexes on `session_id`, `(session_id, seq)`, `seq`,
  `content_status`, `outcome`. `cache_status` is absent from the schema.
* `chunks` — `(capsule_id, chunk_id, token_start, token_end, embedding,
  kv_checkpoint_path, kv_checkpoint_created_at)`; FK to the capsule with `ON DELETE CASCADE`.
  `embedding` is nullable only for rows migrated from the Phase 1 DB. Phase 4:
  `kv_checkpoint_path` (NULL or the path to `kv/<capsule_id>.<chunk_id>.kvpt`) and
  `kv_checkpoint_created_at` (NULL) — the **source of truth** for the "chunk → KV checkpoint"
  link (a file without a reference in the index is not used).
* `nsi_versions` — `version_id INTEGER PRIMARY KEY AUTOINCREMENT`, `created_at`, `comment`.
* `nsi_entries_versioned` — a snapshot of an entry in a version: `(version_id, entry_id, canonical_name,
  aliases JSON, status, entry_kind DEFAULT 'group' CHECK IN ('group','agent'),
  merged_into_id, split_into_ids JSON, created_at)`; PK `(version_id, entry_id)`, index
  `(entry_id, version_id)`. INSERT only.
* `adapters` — `adapter_id` PK, `name` UNIQUE, `role`, `rank`, `alpha`, `d_model`, `dtype`,
  `target_modules` (JSON), `file_path`, `content_hash`, `nsi_version`, `created_at`,
  `updated_at`, `content_status` (`active`/`stale`/`archived`, `DEFAULT 'active'`),
  `last_accessed_at`, `access_count`, `embedding` (BLOB, Phase 5 — the text embedding
  `adapter_embedding_text(name, role)`; NULL only for rows migrated from a pre-Phase-5 DB,
  until backfilled by the repository); index on `content_status`. Matrices are not stored in
  SQLite — only in the `.adpt` file.
* `edges` — `(src_id, src_type, dst_id, dst_type, kind, ordinal, weight, metadata,
  created_at)`, PK `(src_id, dst_id, kind, ordinal)`; `src_type`/`dst_type`:
  `capsule`, `chunk`, `nsi_entry`, `adapter`; kinds: `SEQ_NEXT`, `SEQ_PREV`,
  `SEMANTIC_KNN`, `PROVENANCE`, `CHUNK_OF`, `IN_GROUP`, `AGENT_USES`. Chunks are addressed by the id
  `"<capsule_id>#<chunk_id>"`, NSI entries by their own `entry_id`, adapters by their
  `adapter_id`. `ordinal` allows multiple edges of the same kind between one pair of nodes
  (multiple `PROVENANCE` records).
* `AGENT_USES` — the edge `nsi_entry (agent) -> adapter`, the source of truth for the
  "agent → its adapters" link (not `agent_ids` in the meta). Deleting an adapter also deletes
  the incoming `AGENT_USES` in the same transaction.

### DB migration (`SqliteIndex._migrate`)

Idempotent, within a transaction, in `SqliteIndex.__init__`; chain Phase 1 → 2 → 3 → 4 → 5:

* `ALTER TABLE capsules ADD COLUMN last_accessed_at` + backfill `last_accessed_at =
  updated_at` for old rows (Phase 1 → 2);
* `ALTER TABLE chunks ADD COLUMN embedding BLOB` (NULL) (Phase 1 → 2);
* `ALTER TABLE capsules ADD COLUMN adapter_ids TEXT NOT NULL DEFAULT '[]'` and
  `ADD COLUMN agent_id TEXT` (Phase 2 → 3; old capsules are read as having no adapters);
* `ALTER TABLE chunks ADD COLUMN kv_checkpoint_path TEXT` and
  `ADD COLUMN kv_checkpoint_created_at TEXT` (Phase 3 → 4; the NULL default — old chunks
  have no checkpoints);
* `ALTER TABLE adapters ADD COLUMN embedding BLOB` (Phase 4 → 5; the NULL default — old
  adapters have no embedding; on open, the repository backfills/recomputes it from the
  stored `name` + `role`, see below);
* `ALTER TABLE capsules/chunks/adapters ADD COLUMN embedding_model TEXT` (0.7.0 → 0.8.0;
  NULL default = model unknown for existing rows, see "Embedding metadata" below);
* `ALTER TABLE nsi_entries_versioned ADD COLUMN entry_kind TEXT NOT NULL DEFAULT 'group'`
  (if the table exists and the column does not): all records of old snapshots are groups, and the history
  remains semantically correct without rewriting rows;
* if the `edges` CHECK constraint does not contain `IN_GROUP`, `AGENT_USES`, or `'adapter'` —
  the table is recreated (`edges_previous` → new one with the constraints → indexes), and old rows
  are transferred. `CREATE TABLE IF NOT EXISTS adapters` is created when the schema is applied.
  Covered by the tests "Phase 2 DB → migration → operation" (Phase 3), "Phase 3 DB → 4 → operation",
  "Phase 4 DB → 5 → operation", and the chain "Phase 1 → 4/5" (`tests/unit/index/test_index_phase3.py`,
  `test_index_phase4.py`, `test_index_phase5.py`). No file format migration is required:
  `.capsule`/`.adpt` files from previous phases are read unchanged, and old rows simply have
  no KV references or adapter embeddings.

Chunk embedding backfill is performed by `SqliteIndexRepository._backfill_chunk_embeddings()`
on open: for chunks with `embedding IS NULL`, tokens are read from the capsule files
(`CapsuleReader.read_chunk_tokens`, dictionary from `zstd_dict_path`), and
`embed_tokens(tokens)` is written to `chunks.embedding` with
`embedding_model = "hash"` (`HASH_MODEL_NAME`). If the capsule file/dictionary is
unavailable, the chunk remains without an embedding with a warning
(`chunk_embedding_backfill_skipped`, `chunk_embeddings_missing`). The old stub table
`nsi_entries` is not created in new DBs; in old DBs it remains unused.

Adapter embedding backfill/recomputation is performed by
`SqliteIndexRepository._backfill_adapter_embeddings()` on open (Phase 5): rows with
`embedding IS NULL` receive `embedder.embed(adapter_embedding_text(name, role))`; rows
with a BLOB of the wrong length (the `embed_backend`/model changed) are **recomputed** from
the same stored `name`/`role`; both paths write `embedding_model = embedder.model_name`.
The fact of backfill/recomputation is logged as warning `adapter_embeddings_rebuilt`
(`count`, `backfilled`, `dim_mismatch`, `embedder_dim`, `adapter_ids`). Capsules and chunks
are **not recomputed on open**. A **same-dimension model-name mismatch** is also not
auto-healed for adapters: it triggers `adapter_embeddings_model_mismatch` +
`adapter_embeddings_need_rebuild=True` and is fixed only by
`embedding rebuild --adapters-only`.

**Embedding metadata (0.8.0): `embedding_model`.** `capsules`, `chunks` and `adapters` have
`embedding_model TEXT` (nullable). `Embedder.model_name` is `"hash"` for `HashEmbedder` and
the configured model id for `FastEmbedder`; `create_capsule` / `create_adapter` store
`embedder.model_name` for capsules/adapters, chunks always store `"hash"` (the chunk/hash
space is independent of `embed_backend`). Rows migrated from <= 0.7.0 have
`embedding_model IS NULL` (model unknown). On open, the repository compares each non-NULL
embedding against both its expected dimension and expected model name and logs, per scope,
`capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` (`count`,
`expected=dim`, `expected_bytes`, `hint`) and `capsule_embeddings_model_mismatch` /
`chunk_embeddings_model_mismatch` / `adapter_embeddings_model_mismatch` (`count`,
`expected=model_name`, `hint="run \`capsule-memory embedding rebuild --<scope>-only\`"`).
`capsule_embeddings_need_rebuild`, `chunk_embeddings_need_rebuild` and
`adapter_embeddings_need_rebuild` are true when a dim mismatch, a model mismatch or a NULL
model on a non-NULL embedding is present. Old/different-model vectors stay in SQLite but are
**excluded from the in-memory ANN** (counted in `ann_vectors_skipped`: `capsule_vectors`,
`chunk_vectors`, `adapter_vectors` and ids) until a rebuild; `find_similar*` returns nothing
for them and they are never mixed with new-model queries. This is how same-dimension model
switches (e.g. the 384-dim `BAAI/bge-small-en-v1.5` ↔ `paraphrase-multilingual-MiniLM-L12-v2`)
are detected.

**`embedding rebuild` + startup warnings (Phase 6, metadata 0.8.0).**
`SqliteIndexRepository.rebuild_embeddings(*, capsules=True, chunks=True, adapters=True) ->
EmbeddingRebuildReport(capsules_rebuilt, chunks_rebuilt, adapters_rebuilt,
capsules_skipped=0, chunks_skipped=0, adapters_skipped=0)`:
* capsules — text space: `embedder.embed(summary)` (or `payload.query` from the `.capsule`
  file when `summary` is empty); no file/text → skip + warning
  `capsule_embedding_rebuild_skipped`; stored with `embedding_model=embedder.model_name`;
* chunks — hash space: tokens from the `.capsule` file (`CapsuleReader.read_chunk_tokens`) →
  `embed_tokens(tokens, embedding_dim)`; no file/read error → skip + warning
  `chunk_embedding_rebuild_skipped`; stored with `embedding_model="hash"` (never the text
  embedder);
* adapters — text space: `embedder.embed(adapter_embedding_text(name, role))`; stored with
  `embedding_model=embedder.model_name`; no skips;
* rows are selected when `embedding IS NULL` OR the BLOB length differs from the expected
  space OR `embedding_model IS NULL` OR `embedding_model != expected` (`embedder.model_name`
  for capsules/adapters, `"hash"` for chunks). Written in one SQLite transaction, then
  `_rebuild_ann()` (all three ANN indexes) and the mismatch flags are recomputed; a repeat
  run is a strict no-op (all counters `0`). Adapters auto-healed on open show
  `adapters_rebuilt = 0`; a same-dimension model mismatch on adapters is rebuilt here.
* **Important:** `embedding_dim` is `Settings.embedding_dim` (hash space of
  `FakeEncoder.embed_tokens` and chunks), whereas `embedder.dim` is the text `Embedder`
  dimension; rebuild checks capsules/adapters against `embedder.dim * 4` and
  `embedder.model_name`, chunks against `embedding_dim * 4` and `"hash"`, and chunks are
  always computed with `embed_tokens(tokens, embedding_dim)` from `.capsule` file tokens.
* **Limitations:** metadata stores only the configured `model_name` string, not model
  weights, revision or a hash; two different models sharing a name, a custom embedder with an
  inaccurate name, or a remote model updated in place under the same name are not detected.
  Legacy rows with `embedding_model IS NULL` stay excluded from the ANN (and keep triggering
  the model-mismatch warning) until rebuilt; chunks without a `.capsule` file cannot be
  rebuilt (the DB stores only `token_start/token_end` and the BLOB) and stay skipped with
  `chunk_embedding_backfill_skipped` / `chunk_embedding_rebuild_skipped`.

### `SqliteIndex` and `SqliteIndexRepository`

`SqliteIndex` — low-level CRUD + `transaction()` (ACID; nested calls
join the outer transaction), `connection` (shared connection for `NsiStore`),
`record` methods, `list_chunks*`, `set_chunk_embedding`, `dangling_provenance_sources()`;
Phase 4: `set_chunk_kv_checkpoint` / `get_chunk_kv_checkpoint` /
`clear_chunk_kv_checkpoint` / `list_chunk_kv_checkpoints`,
`update_adapter_content_status`, `delete_adapter`, `delete_capsule(capsule_id, *,
keep_provenance_sources=())` (transaction: deletes the capsule row — chunks go via FK
cascade — and all edges touching it, **except** the incoming `PROVENANCE` from capsules in
`keep_provenance_sources`; those edges remain dangling with `dst_id` pointing to the deleted capsule).
`ChunkRow` gained optional `kv_checkpoint_path: Path | None` and
`kv_checkpoint_created_at: datetime | None` (defaults `None`, `create_capsule` was not changed).
Phase 5: `AdapterRow.embedding: bytes | None = None`, `set_adapter_embedding(adapter_id,
embedding: bytes) -> bool`, `list_adapters_without_embedding() -> list[AdapterRow]`;
`insert_adapter`/`_adapter_from_row` read/write `adapters.embedding`.

`IndexRepository(Protocol)` / `SqliteIndexRepository`:

* Phase 5, embedder ownership: `repository.embedder` (a protocol property);
  `SqliteIndexRepository(..., embedder=None)` — when `None`, creates `HashEmbedder(
  embedding_dim, vocab_size)` (constructor backward compatibility); `from_settings(
  settings, embedder=None)` — when `None`, calls `create_embedder(settings)` and puts it
  in the repository. All consumers (bank/router/`FakeEncoder`) use this same instance.
  Text ANNs (capsule + adapter) have dimensionality `embedder.dim`, chunk ANN —
  `embedding_dim` (the two spaces are never compared).
* `create_capsule(capsule, *, file_path=None, group_id=None)` — a single transaction: the
  capsule node (with `last_accessed_at = timestamp`) + chunks with embeddings
  `encode_embedding(embed_tokens(chunk.tokens, embedding_dim))` (always the hash space)
  + `CHUNK_OF` + `IN_GROUP` (`group_id` or `misc`) + `PROVENANCE` for each
  `provenance_edges` record (metadata `slice_range`, `reason`) + `SEQ_NEXT/SEQ_PREV` to the
  previous capsule in the session + `SEMANTIC_KNN` (bidirectional, k ≤ `semantic_knn_k`,
  weight = cosine). The capsule embedding is `embedder.embed(capsule.embedding_text)` (the text
  space). After commit, the vectors are added to the capsule ANN and chunk ANN.
* `find_similar(query_text, k)` — ANN over capsule embeddings (text space,
  `embedder.embed(query_text)`); archived ones are excluded.
* `find_similar_chunks(query_embedding, top_k, *, capsule_id=None, min_score=None)` —
  ANN over chunks: growing batches (archived/filtered ones are skipped), optionally
  only chunks of a single capsule, plus a threshold; returns `ChunkHit(capsule_id, chunk_id,
  token_range, score)`.
* `record_access(capsule_id, *, attention_alpha=None, attention_value=None, now=None) -> bool`
  — in one UPDATE: `access_count += 1`, `attention_ema = alpha*v + (1-alpha)*ema`
  (`v = attention_value` in `[0,1]` when given, otherwise the historical proxy `1.0`),
  `last_accessed_at = now`, `updated_at = now`, and **`stale -> active`**; `archived` stays
  `archived` (statistics are updated); a missing capsule → `False`; invalid
  `attention_value` raises `ValueError` before touching the row.
* `nsi_current_version() -> int` (`NsiNotSeededError` for an empty dictionary),
  `capsule_group_entry_id(capsule_id)`, `resolve_group(capsule_id) -> ResolvedEntry`
  (`NsiKindMismatchError` if `IN_GROUP` points to an agent),
  `resolve_nsi_entry(entry_id, *, expected_kind=GROUP) -> NsiEntry` (validation of an explicit
  reference for an assignment; `expected_kind=AGENT` — for agents), `nsi_store`.
* Phase 3/5, adapters: `create_adapter(adapter, *, file_path, agent_ids=(),
  embedding=None)` (a single transaction: the `adapters` row with `embedding` + `AGENT_USES` for
  each unique agent). With `embedding=None`, the vector is computed by the repository itself:
  `embedder.embed(adapter_embedding_text(adapter.name, adapter.role))`; a passed vector
  (or an already packed float32 BLOB) is validated before any changes (length ==
  `embedder.dim`, finiteness, non-zero) → `ValueError`. The BLOB is written to `adapters.embedding`, and the vector is added to the adapter ANN after
  commit. `get_adapter(id)`, `get_adapter_by_name(name)`,
  `list_adapters(content_status=None)` (by name), `delete_adapter(id) -> bool` (the row +
  incoming `AGENT_USES` in one transaction + removal from the adapter ANN), `add_agent_uses(
  agent_id, adapter_id, now=None) -> bool` (idempotent upsert; `False` for
  a non-existent adapter), `adapters_of_agent(agent_id)` (by name),
  `agents_of_adapter(adapter_id)` (sorted), `record_adapter_access(adapter_id,
  now=None) -> bool` — in one UPDATE: `access_count += 1`, `last_accessed_at = now`,
  `updated_at = now`, **`stale → active`** (like `record_access` for capsules); `archived`
  stays `archived` (it is resurrected only by an explicit `GarbageCollector.restore_adapter`).
  Phase 4: `update_adapter_content_status(adapter_id, status, *, now=None,
  last_accessed_at=None) -> bool` (adapter GC). Phase 5:
  `find_similar_adapters(query_embedding, top_k, *, min_score=None) -> list[AdapterHit]`
  (`AdapterHit(adapter_id, name, role, score)`, best first; growing batches; archived
  adapters are skipped inside the search, warning `adapter_archived_skipped` with
  `source="semantic"`, `adapter_ids`, `count`; `stale` participates; `min_score` — the cosine
  threshold), `rebuild_adapter_ann()` (backfill/recomputation of embeddings + ANN rebuild).
* Phase 4/5, KV references and deletion: `kv_checkpoint_path(capsule_id, chunk_id) -> Path | None`,
  `set_kv_checkpoint(capsule_id, chunk_id, path, *, now=None) -> bool` (updates
  `kv_checkpoint_path` + `kv_checkpoint_created_at`; `False` for a non-existent chunk),
  `clear_kv_checkpoint(capsule_id, chunk_id) -> bool`, `list_kv_checkpoints(capsule_id) ->
  list[tuple[int, Path, datetime]]` (by `chunk_id`), `live_provenance_sources(capsule_id) ->
  list[str]` (ids of capsules with status `active`/`stale` that have an incoming `PROVENANCE` edge to
  `capsule_id`; `archived` and missing sources are not considered live),
  `provenance_dependents(capsule_id, *, recursive=False) -> list[CapsuleRow]` (direct
  dependents via incoming `PROVENANCE`, any `content_status`, deduplicated by capsule —
  multiple `PROVENANCE` records between a pair yield one row, sorted by id; with
  `recursive=True` — all reachable at any depth) and
  `provenance_dependents_transitive(capsule_id) -> list[CapsuleRow]` (Phase 6: iterative
  DFS over reverse `PROVENANCE` edges with a `seen` set — cycles do not loop,
  missing rows and non-capsule sources are skipped and not traversed, the target itself is not
  in the result, sorted by id), `delete_capsule(capsule_id, *, cascade="dangling"|
  "archive"|"archive_transitive"|"strict"="dangling", keep_provenance_sources=(),
  now=None) -> bool` (Phases 5–6; `archive_transitive` 0.9.0):
  * `dangling` (the default, Phase 4 behavior): direct `active`/`stale` dependents block
    deletion (`ProvenanceDependentsError`); archived ones remain with a dangling edge;
  * `archive`: direct `active`/`stale` dependents are moved to `archived` (`updated_at =
    now`) in **the same transaction** as the deletion of the target; their `PROVENANCE` edges remain
    dangling; already archived ones are not touched;
  * `archive_transitive` (0.9.0, opt-in): every reachable dependent at any depth that is
    `active`/`stale` is moved to `archived` (`updated_at = now`) in **the same
    transaction** as the deletion of the target. The reverse `PROVENANCE` walk continues
    through already `archived` nodes without modifying them (status and `updated_at` stay
    untouched); cycles are broken by the `seen` set. Never raises
    `ProvenanceDependentsError`; transitive dependents are archived instead of left as is;
  * `strict` (Phase 6 — a **breaking change** relative to Phase 5): all
    reachable dependents at any depth are checked; any reachable `active`/`stale` blocks
    deletion (`ProvenanceDependentsError` with the list of all such ids). `archived`
    reachable dependents are **not a blocker** (in Phase 5, `strict` blocked any direct
    dependent, including `archived`). Deletion with `strict` archives nothing;
  * `ProvenanceDependentsError` (in `index/repository.py`; attributes `capsule_id`,
    `dependent_ids: tuple[str, ...]`, `cascade`) is raised before any DB changes;
    an unknown `cascade`/naive `now` → `ValueError`; a missing capsule → `False`.
  `keep_provenance_sources` additionally preserves incoming `PROVENANCE` edges from
  the specified ids (for `archive_transitive` the kept set is every reachable already
  archived or archived-by-cascade dependent plus the explicit ids; explicit ids only
  preserve dangling edges and never exempt a reachable `active`/`stale` dependent from
  archiving). In one transaction, the row/chunks/related edges are deleted (except the
  preserved `PROVENANCE`); the in-memory ANN vectors of the capsule and its chunks are
  removed immediately. `dangling`/`archive` do not touch transitive dependents; only
  `archive_transitive` archives them (`strict` only checks).
* `create_capsule` writes `adapter_ids`/`agent_id` from `capsule` into the mirror columns
  (the signature did not change); `CapsuleRow` carries these fields with defaults `()`/`None`.
* `dangling_provenance(capsule_id) -> list[ProvenanceEdgeWithStatus]`,
  `capsules_with_dangling_provenance() -> list[str]`.
* `list_capsules(content_status=None, outcome=None)`, `update_content_status(...,
  now=None, last_accessed_at=None)`, `update_outcome`, `add_edge`/`remove_edge`/`list_edges`
  (filters `src_id`, `dst_id`, `kind`), `neighbors`, `get_capsule`, `find_by_session_seq`,
  `list_session`, `latest_in_session`, `next_seq`, `close`; context manager.

### ANN (`index/ann.py`)

* Embeddings — two spaces (see "Embeddings and slice semantics"): text
  (`Embedder` from `core/embedding.py`) and chunk/hash (`embed_tokens`, `hash_tokens`,
  `decode_tokens`, `embed_text` — a hash helper for backward compatibility; `ann.embed_text`
  delegates to `core.embedding.embed_text`).
* Backends with the `AnnIndex` protocol (`add`, `search`, `delete`, `__len__`, cosine):
  `HnswIndex` (hnswlib, `mark_deleted`), `FaissIndex` (faiss-cpu `IndexFlatIP`, tombstones),
  `BruteForceIndex` (pure Python, always available). The `create_ann_index` factory, in the
  absence of a backend, degrades `hnswlib -> faiss -> brute` with a warning. `hnswlib` is an
  optional extra (no wheel for Windows/cp312).
* The repository has three ANN indexes: capsule ANN (text space, `embedder.dim`),
  adapter ANN via `AdapterAnnIndex` (`str(adapter_id)`, `add_adapter`/`delete_adapter`/
  `search_adapters`, also `embedder.dim`), and `ChunkAnnIndex` (hash space,
  `embedding_dim`; id `"<capsule_id>#<chunk_id>"`, `add_chunk`/`search_chunks`/
  `delete_chunk`). All three are in-memory derivatives of SQLite, rebuilt on open
  (`_rebuild_ann`; BLOBs of capsules/chunks incompatible in length are skipped with
  `ann_vectors_skipped`). `delete_capsule` additionally removes the vectors of the
  capsule/its chunks from the in-memory ANN immediately; `delete_adapter` removes the adapter vector. The two
  spaces are never compared: a text query goes only to the capsule/adapter
  ANN, a hash query only to the chunk ANN.
## NSI (`nsi/`)

### Version model: full snapshot per version

* `nsi_versions`: `version_id` monotonic (`1, 2, 3, ...`), `created_at`, `comment`.
* Every mutation (`add`, `rename`, `merge`, `split`, `deprecate`) publishes a **new
  version — a full snapshot of all entries**; old versions are immutable, the module does no UPDATE/DELETE
  on NSI tables. `list_entries_at_version(v)` = rows of version `v`;
  `current_version()` = `MAX(version_id)`.
* **`entry_id` is stable across versions**: rename/merge change only the fields of the entry.
  Seed entries have readable identifiers (`misc`, `general`, `code`, `math`, `code-agent`,
  `math-agent`), while `add` entries get UUIDv7.
* Entry: `NsiEntry(entry_id, canonical_name, aliases[], status, merged_into_id,
  split_into_ids[], created_at, entry_kind)`, statuses `NsiStatus`: `active`, `deprecated`,
  `merged`, `split`. **Phase 3:** `entry_kind: NsiEntryKind` (`group` by default | `agent`)
  — a capsule group (`IN_GROUP`) or an agent (owner of adapters via `AGENT_USES`).
  Validation: `merged` requires `merged_into_id` (≠ itself) and forbids `split_into_ids`;
  `split` requires a non-empty `split_into_ids` (≠ itself) and forbids `merged_into_id`;
  `active`/`deprecated` have neither. Canonical names are unique case-insensitively;
  `aliases` are unique non-empty strings (`aliases` are informational:
  the resolver and the group work only by `entry_id`).
* `NsiVersion(version_id, created_at, comment)`, `NsiEntryVersioned(version_id, entry)`
  (+ `entry_kind` property), `RedirectHop(from_id, to_id, reason)`, `ResolvedEntry`
  (below; `ResolvedGroup` is an alias for backward compatibility with Phase 2 names).

`NsiStore` (on the shared `SqliteIndex` connection, shared transactions):

* versions: `current_version`, `get_version`, `list_versions`, `count_versions`,
  `create_initial_version(entries, comment, now)`;
* reads: `get_entry_at_version`, `list_entries_at_version`, `get_current_entry`,
  `list_current_entries`, `list_agents_at_version` / `list_groups_at_version`,
  `list_current_agents` / `list_current_groups`;
* mutations: `add_entries` (batch, for seed), `add_entry(name, aliases, entry_id=None,
  entry_kind=GROUP)`, `rename_entry(id, new_name)` (same name — no-op without a new version),
  `merge_entries(from, into)` (chains are allowed; `into` may be merged; **source and
  target must be of the same kind**, otherwise `NsiKindMismatchError`), `split_entry(id,
  into_ids)` (all targets of the same kind as the source), `deprecate_entry(id)`; each
  returns the `NsiEntryVersioned` of the new version and preserves `entry_kind`;
* errors: `NsiError` → `NsiNotSeededError`, `NsiSeedError`, `NsiEntryNotFoundError`,
  `NsiConflictError`, `NsiResolutionError`, `NsiKindMismatchError` (a subclass of `NsiError`,
  **not** `NsiResolutionError`: the reference resolved, but the entry kind is wrong).

### Resolver (`NsiResolver`)

`resolve(capsule_nsi_version, entry_id) -> ResolvedEntry` (works identically for groups and
agents; the result carries `entry_kind`):

1. **Anchor**: `capsule_nsi_version` must be a known version (`int`, not `bool`), and
   `entry_id` must exist in its snapshot. If not (`entry_id is None` — no `IN_GROUP` edge;
   Phase 1 string version / unknown int; entry absent at that version) →
   fallback to `misc` with audit, `fallback_used=True`, `dangling=True`.
2. **Redirects follow the current version** (the latest snapshot): `active` — done;
   `merged` — step to `merged_into_id` (hop `from -> to`, reason `merged`); `split` —
   terminal: the split entry itself is returned (`entry_id` = its id, `status=split`,
   `split_into_ids` populated, `dangling=False`, audit), nothing is selected
   automatically; `deprecated` — terminal (`status=deprecated`, `dangling=False`, audit).
3. Broken chains: a cycle (`seen` set, including `A -> B -> A`), a chain longer than
   `MAX_REDIRECT_HOPS = 32` merged hops, a missing target (`merged_into_id` pointing to a
   non-existent entry) → fallback to `misc` with audit, `dangling=True`.
4. **Fallback** resolves `misc` by the same mechanism (if `misc` is merged, it follows the
   chain, hops are appended to `redirect_chain`). If `misc` is missing/not active (split,
   deprecated, broken chain) → `NsiResolutionError`.

`ResolvedEntry` (alias `ResolvedGroup`): `entry_id`, `canonical_name`, `status`,
`entry_kind` (`group` | `agent`), `dangling`, `redirect_chain`
(`tuple[RedirectHop, ...]`), `split_into_ids`, `fallback_used`, `origin_entry_id`,
`nsi_version` (the capsule's known version or `None`). `is_active` = `status is ACTIVE and not
dangling`. **`dangling`** = `True` if the reference did not resolve normally (fallback
triggered or the chain is broken); `split`/`deprecated` — the entry was found, `dangling=False`.
`misc` is always a group (`NsiSeedError` if the seed declares `misc` as an agent).

`resolve_for_assignment(entry_id, *, expected_kind=GROUP)` — for an explicit
`TurnInput.group_id` (the default `GROUP` preserves Phase 2 calls), `agent_id` in a turn,
and `--agent` on an adapter (`expected_kind=AGENT`): the entry must exist in the current
version; `merged` is followed through to `active`; `split`/`deprecated`/cycle/no entry →
`NsiResolutionError` / `NsiEntryNotFoundError`; a resolved entry of another kind →
`NsiKindMismatchError` (the kind check is after the activity check). `resolve_group(capsule_id)`
in the repository additionally rejects an agent (`NsiKindMismatchError`): `IN_GROUP` is
for groups only.

Audit (structlog): `nsi_redirect_resolved` (info), `nsi_split_resolved`,
`nsi_deprecated_resolved`, `nsi_resolution_broken` (`reason`: `cycle`, `chain_too_long`,
`missing_target`, `unknown_nsi_version`, `missing_group_reference`,
`entry_missing_at_capsule_version`), `nsi_fallback_misc`.

### Seed (`config/nsi_seed.yaml`, `nsi/seed.py`, `scripts/seed_nsi.py`)

* YAML: `comment`, `entries: [{entry_id, canonical_name, aliases, kind}]`; `kind` is
  `group` (default) or `agent`; `entry_id: misc` is mandatory (and only as a group).
  Starter set: 4 groups — `misc` (разное, прочее, other), `general` (общее, общий),
  `code` (код, программирование), `math` (математика) — and 2 agents: `code-agent`
  (код-агент, coder), `math-agent` (математик-агент, mathematician). Structure validation →
  `NsiSeedError`.
* `seed_nsi(store, seed_path, now=None) -> SeedResult(version, created_version,
  added_entry_ids)`: empty DB → version 1 with all entries; otherwise one new
  version is added containing only missing `entry_id`s (`comment = "seed: add ..."`); if all
  `entry_id`s already exist — no-op (no version is created). Existing entries (including
  renamed/merged ones) are not overwritten. The source of truth after seeding is the DB.
* `scripts/seed_nsi.py [--data-dir DIR] [--seed PATH]`: idempotent, prints
  `NSI seed applied: version N ...` or `NSI seed already applied ... nothing to do`.

### `IN_GROUP` and the capsule group

* The group is not a capsule field but an `IN_GROUP(capsule -> nsi_entry)` edge; `misc` by
  default. `create_capsule(..., group_id=...)` writes the edge in the same transaction.
* `TurnExecutor` requires a seeded NSI: with an empty DB — `NsiNotSeededError` immediately in
  `__init__` (fail fast, no hidden auto-bootstrap).
* `TurnInput.group_id`: if set, it is validated before any state changes
  (`resolve_nsi_entry`: `merged` is followed through to `active`, `split`/no entry → exception,
  the turn is not executed). The capsule's group = the group of the turn that triggered the rotation;
  `None` → `misc`. If `group_id` is passed but no rotation occurred, the log records
  `group_id_without_rotation`, nothing is saved.
* On rotation `nsi_version = repository.nsi_current_version()` (int) and
  `IN_GROUP -> resolved active entry_id` (or `misc`). `resolve_group(capsule_id)`
  reads `IN_GROUP` and calls `NsiResolver.resolve(row.nsi_version, entry_id)`.
* `TODO(Post-prototype)`: NSI auto-clustering (automatic assignment of capsules to groups);
  "moved to a new buffer, last-turn does not remember the previous turn's group".

### `nsi` CLI

`python -m capsule_memory.cli nsi <command> --data-dir DIR` (or `nsi.py` directly):
`list [--kind group|agent]` (current version; the row shows the kind `group`/`agent`),
`history` (all versions), `add <name> [--alias ...] [--kind group|agent] [--comment]`
(`--kind agent` — create an agent), `rename <entry_id> <new_name>`, `merge <from_id>
<into_id>`, `split <entry_id> <into...>`, `deprecate <entry_id>`, `resolve
<capsule_id|prefix>` (capsule's nsi_version, `IN_GROUP`, `kind=...`, resolution result,
`redirect chain`, `split into`). Errors → `error: ...` on stderr and exit code 1.

## GC (`gc/`)

`GarbageCollector(repository, stale_after_days=30.0, adapter_stale_after_days=None,
clock=utc_now, prefetch_cache=None, kv_dir=None)` /
`from_settings(repository, settings, clock=..., prefetch_cache=...)` (takes
`stale_after_days`, `adapter_stale_after_days`, `kv_dir = data_dir/kv`; `prefetch_cache`
is needed for invalidation on `delete_capsule`). `adapter_stale_after_days=None` → falls back to
`stale_after_days`. Report: `GcReport(scanned, transitions, adapter_transitions,
adapters_scanned)`; `transitions: tuple[GcTransition, ...]` (capsules, the Phase 1–3 API is not
broken), `adapter_transitions: tuple[AdapterGcTransition, ...]` (Phase 4;
`AdapterGcTransition(adapter_id, from_status, to_status, reason)`); properties `changed`
(all transitions), `capsule_ids`, `marked_stale`, `archived`, `restored`, `adapter_ids`,
`adapters_marked_stale`, `adapters_archived`, `adapters_restored`. Errors:
`GcTransitionError` (invalid transition / `delete_capsule` failure), `CapsuleNotFoundError`,
`GcAdapterNotFoundError` (adapter not found; all are subclasses of `GcError` except
`CapsuleNotFoundError`).

| Transition (capsules) | How | Details |
|---|---|---|
| `active -> stale` | `gc.run()` (TTL) or `gc.mark_stale(id)` | TTL: `last_accessed_at + stale_after_days < now` (strict); `run()` scans only `active`, archives nothing; `mark_stale`: `active -> stale` (reason `manual`), `stale` — no-op, `archived` — `GcTransitionError`, `last_accessed_at` is not changed |
| `stale -> active` | automatically on access (`record_access`) | happens in `TurnExecutor` on demand load (a routed capsule with slices); the capsule is included in `TurnOutput.reactivated`; the anchor `last_accessed_at` is updated |
| `active|stale -> archived` | explicit `gc.archive(id)` only | `archived` — no-op; the audit `gc_capsule_archived` records `previous_status` and the list of incoming `PROVENANCE` edges (`affected_provenance_edges`: `capsule_id`, `ordinal`, `slice_range`, `reason`), `affected_count`; **there is no cascade** — dependent capsules remain as they are |
| `archived -> active` | explicit `gc.restore(id)` only | non-`archived` → `GcTransitionError`; `last_accessed_at = now` (otherwise the capsule would immediately become stale by TTL), `updated_at = now`; audit `gc_capsule_restored` |
| `archived -> ...` on access | not allowed | `record_access` on an archived capsule updates statistics, but the status stays `archived` |

| Transition (adapters, Phase 4) | How | Details |
|---|---|---|
| `active -> stale` | `gc.run()` (TTL by `adapter_stale_after_days`) or `gc.mark_adapter_stale(id)` | `run()` scans `active` adapters together with capsules; transition `AdapterGcTransition(..., "ttl")`; `mark_adapter_stale`: reason `manual`, `stale` — no-op, `archived` — `GcTransitionError`, `last_accessed_at` is not changed |
| `stale -> active` | automatically on access (`record_adapter_access`) | inside the UPDATE (like `record_access` for capsules); happens in `TurnExecutor._apply_adapters` on a fake application of an adapter |
| `active|stale -> archived` | explicit `gc.archive_adapter(id)` only | `archived` — no-op; audit `gc_adapter_archived` (`previous_status`); **there is no cascade** — `AGENT_USES` remain; during agent routing `AdapterRouter` skips archived ones with the warning `adapter_archived_skipped`, an explicit `adapter_ids` pointing to an archived one → `AdapterArchivedError` (the turn is not executed) |
| `archived -> active` | explicit `gc.restore_adapter(id)` only | non-`archived` → `GcTransitionError`; `last_accessed_at = now`, `updated_at = now`; audit `gc_adapter_restored` |
| `archived -> ...` on access | not allowed | `record_adapter_access` updates statistics, but the status stays `archived` |

* `last_accessed_at` is set on creation (= `timestamp`/`created_at`), updated in
  `record_access`/`record_adapter_access` and `restore`/`restore_adapter`.
* `run()` logs `gc_marked_stale`/`gc_adapter_marked_stale` (per transition) and `gc_run`
  (`scanned`, `marked_stale`, `adapters_scanned`, `adapters_marked_stale`).
* Clocks are injected (in the CLI — system UTC). `TODO(Post-prototype)`: background GC run.
* **`gc.delete_capsule(capsule_id, *, cascade="dangling", keep_provenance_sources=())`
  (Phases 4–6; `archive_transitive` 0.9.0)** — verifiable deletion with a cascade over
  `PROVENANCE` dependents. Returns a tuple of ids of dependents archived by the cascade
  (`archive` — direct; `archive_transitive` — all reachable; otherwise `()`), sorted by id.
  1. Validate `cascade ∈ {"dangling", "archive", "archive_transitive", "strict"}` (otherwise
     `ValueError`); the capsule must exist (`CapsuleNotFoundError`).
  2. Pre-check: for `dangling`/`archive` — direct dependents
     (`repository.provenance_dependents(capsule_id)`), for `strict`/`archive_transitive` —
     all reachable at any depth (`repository.provenance_dependents_transitive(capsule_id)`):
     * `dangling` (default, Phase 4 behavior): direct `active`/`stale` dependents block
       deletion → `GcTransitionError` listing their ids (`live PROVENANCE ... (archive them
       first)`); archived ones do not block;
     * `strict` (Phase 6, **breaking change** relative to Phase 5): any reachable
       `active`/`stale` dependent (at any depth) blocks → audit
       `gc_delete_strict_blocked` (`capsule_id`, `cascade="strict"`, `dependent_ids`,
       `count`) and `GcTransitionError` listing all such ids and `cascade='strict'`.
       Reachable `archived` ones do not block; if all reachable ones are archived, deletion
       proceeds. In Phase 5 `strict` blocked any direct dependent, including `archived`;
     * `archive`: only direct `active`/`stale` dependents are archived in **the same
       transaction** of the repository (`content_status='archived'`, `updated_at = now` by the GC
       clock), then the target is deleted; already archived dependents are not changed; transitive ones are not
       archived;
     * `archive_transitive` (0.9.0, opt-in): every reachable `active`/`stale` dependent at
       any depth is archived in **the same repository transaction** (`content_status='archived'`,
       `updated_at = now` by the GC clock), then the target is deleted. The reverse
       `PROVENANCE` walk continues through `archived` nodes without modifying them (status
       and `updated_at` stay untouched); cycles are broken by the visited set. This mode
       never raises `GcTransitionError` and lists only newly archived ids (archived nodes on
       the path are not included).
     On refusal **nothing** changes (neither DB, nor files, nor cache).
  3. `archived` dependents (and those archived by the cascade) keep their incoming
     `PROVENANCE` edges as dangling audit (dst points to the deleted capsule;
     `dangling_provenance` shows `dangling=True`, `source_content_status=None`,
     `capsules_with_dangling_provenance` includes the sources). All other edges
     touching the target (outgoing, `CHUNK_OF`, `IN_GROUP`, `SEQ_NEXT`/`SEQ_PREV`,
     `SEMANTIC_KNN`, incoming `PROVENANCE` from non-archived ones) are deleted;
     `keep_provenance_sources` additionally preserves the specified incoming `PROVENANCE`
     (for `archive_transitive`, `keep` is every reachable archived or archived-by-cascade
     dependent plus the explicit ids; explicit ids never exempt a reachable dependent from
     archiving).
  4. `ProvenanceDependentsError` from the repository (e.g., a dependent appeared after the
     pre-check) is mapped to `GcTransitionError` with the ids and the cascade mode (only
     modes that block can raise it; `archive_transitive` never blocks).
  5. Order: DB transaction (`repository.delete_capsule(..., cascade=..., now=now)`: the `capsules`
     row, chunks via FK cascade, edges, for `archive`/`archive_transitive` — archiving of
     dependents, in-memory ANN vectors) → `unlink(missing_ok=True)` of the target's `.capsule`
     file and all `.kvpt` files (references from the index + glob
     `kv_dir/<capsule_id>.*.kvpt` if `kv_dir` is set; an FS error → warning `gc_unlink_failed`,
     not an exception) → `PrefetchCache.invalidate`: the target, and for `cascade="archive"` —
     all direct dependents, for `cascade="archive_transitive"` — all reachable dependents
     (any status, including `archived` nodes on the path). If the cascade archived
     anything — audit `gc_cascade_archive` (`capsule_id`, `cascade`, `archived_ids`, `count`
     with the full list of newly archived ids); then `gc_capsule_deleted`. The dependents'
     files remain.
* CLI: `python -m capsule_memory.cli gc run | mark-stale <id> | archive <id> | restore <id>
  | delete-capsule <id> [--cascade dangling|archive|archive_transitive|strict] |
  mark-adapter-stale <aid> | archive-adapter <aid> | restore-adapter <aid> [--data-dir DIR]`;
  id — full UUID or a unique prefix (capsules and adapters); `run` prints both capsules and
  adapters; `archive` prints the count and the list of capsules with dangling provenance
  after archiving; `delete-capsule --cascade` — a typer enum (default `dangling`), in
  `archive` mode it prints `cascade archive: archived N direct dependent(s): ...` or
  `... no direct dependents archived`; in `archive_transitive` mode it prints
  `cascade archive_transitive: archived N transitive dependent(s): ...` or
  `... no transitive dependents archived`; on refusal → `error:` with the list of capsules
  and exit code 1; errors → exit code 1 (an invalid `--cascade` value is rejected by the
  Typer enum before the command runs).

## Provenance-dangling

* **Not stored in the edge, computed on the fly**: for a `PROVENANCE` edge `B -> A` we look at
  the `content_status` of capsule `A`; if `A` is `archived` or not found → the edge is dangling.
  `stale` is not dangling. `gc.archive(A)` marks nothing in the edges and does not cascade;
  it only writes an audit log. `gc.delete_capsule(A)` (Phase 4) leaves incoming
  `PROVENANCE` edges from `archived` dependents in the `edges` table — their `dst` points to a
  missing row in `capsules`, so `dangling_provenance(B)` returns
  `dangling=True`, `source_content_status=None`; this is exactly the "dangling provenance" of an
  archived capsule after the deletion of its source. Explicit test: `test_gc_phase4.py`,
  `tests/integration/test_phase4_scenario.py`.
* `IndexRepository.dangling_provenance(capsule_id) -> list[ProvenanceEdgeWithStatus]` —
  all `PROVENANCE` edges of the capsule, ordered as in `list_edges` (`kind, src_id, dst_id,
  ordinal`): `source_capsule_id`, `slice_range`, `reason`, `ordinal`, `dangling`,
  `source_content_status` (`None` if the source is missing). Metadata is parsed
  defensively: broken `slice_range` → `(0, 0)`, empty `reason` → `"unknown"`. Missing
  capsule → `CapsuleNotFoundError`.
* `IndexRepository.capsules_with_dangling_provenance() -> list[str]` — SQL `edges LEFT JOIN
  capsules` on `kind='PROVENANCE'`: `src_id` of capsules that have at least one edge to an
  `archived` or non-existent capsule (sorted, DISTINCT).
* Restoring the source (`gc.restore`) automatically makes the edges live again —
  no "flag clearing" is required.
* `PROVENANCE` cascade (Phases 5–6; `archive_transitive` 0.9.0):
  `gc.delete_capsule(cascade="archive")` archives only direct `active`/`stale` dependents in
  the same transaction as the source deletion (their edges remain dangling), `dangling`
  blocks only live direct ones, `strict` (Phase 6, breaking change) checks
  **transitively** all reachable ones and blocks only `active`/`stale` — `archived` is not
  a blocker; deletion under `strict` archives nothing. Opt-in `archive_transitive` (0.9.0)
  archives all reachable `active`/`stale` dependents, walks through already `archived`
  nodes without modifying them, and deletes the source in the same transaction (incoming
  edges of the deleted target from archived/cascade-archived dependents stay dangling;
  cycles terminate).

## Embeddings and slice semantics: two vector spaces

### Text embedder (`core/embedding.py`)

* `Embedder` (Protocol, `@runtime_checkable`): `dim: int`, `model_name: str`,
  `embed(text) -> tuple[float, ...]`.
  * `HashEmbedder(dim=64, vocab_size=32_000)` — Phase 1–4 behavior (token-bag feature
    hashing via `embed_text`), dimension `embedding_dim`, `model_name="hash"`;
    used by default (`embed_backend="hash"`).
  * `FastEmbedder(model_name="BAAI/bge-small-en-v1.5")` — real semantic
    embeddings via the optional `fastembed` (ONNX, CPU; extra
    `uv sync --extra fastembed`). The import is lazy (in `__init__`); without the package —
    `EmbedderUnavailableError` with a hint about `uv sync --extra fastembed`, **with no silent
    fallback to hash**. Model loading errors (unsupported name, first-run download failure,
    probe failure) are wrapped into `EmbedderUnavailableError` with the model name, cause and
    hints (network/cache, `fastembed.TextEmbedding.list_supported_models()`,
    `uv sync --extra fastembed`). `dim` is determined by a probe embedding `_dim_probe_`; an
    empty probe → `EmbedderUnavailableError`; no vector on `embed` → `RuntimeError`.
    `embed_backend="fastembed"` enables it; the model is set by `fastembed_model`.
    **The default stays `BAAI/bge-small-en-v1.5` (English-only, 384 dims).** For RU + EN use
    the recommended `MULTILINGUAL_FASTEMBED_MODEL`
    (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, verified in fastembed
    0.10.0: 384 dims, ~0.22 GB ONNX, ~50 languages, 128-token truncation, Apache-2.0, no
    prefixes); check names against `fastembed.TextEmbedding.list_supported_models()` for the
    installed fastembed version. The first run downloads the model into the fastembed cache;
    ONNX runs on CPU by default and this wrapper does not expose CUDA/provider settings.
    `FastEmbedder.model_name` is the configured model id; it is stored in `embedding_model`
    next to the vectors. Same-dimension model switches are detected by the model-mismatch
    warnings and excluded from the ANN until `embedding rebuild` (see "DB migration").
    Outcome anchors are guarded and margin-calibrated in 0.8.0 (see "Outcome model").
* `create_embedder(settings) -> Embedder`: `hash` → `HashEmbedder(embedding_dim,
  vocab_size)`, `fastembed` → `FastEmbedder(fastembed_model)`, anything else → `ValueError`.
* `adapter_embedding_text(name, role) = f"{name} {role}"` — the canonical adapter text format
  (a single point for the bank, repository backfill, and tests).
* **Two spaces that are never compared** (Phase 5, Q1-A):
  * **text** (`embedder.dim`): capsule embeddings (`capsule.embedding_text`),
    capsule-ANN queries (`find_similar`), adapters (`adapter_embedding_text(name, role)`),
    the semantic routing query (`TurnInput.text`); ANN: capsule-ANN and adapter-ANN;
  * **chunk/hash** (`embedding_dim`): chunk embeddings
    `embed_tokens(chunk.tokens, embedding_dim)` and the slice selection query
    `embed_tokens(hash_tokens(text), embedding_dim)`; ANN: chunk-ANN. Chunks stay in
    hash under any `embed_backend` (`embedding_model="hash"`): the capsule stores only hash
    tokens, there is no real chunk text (fastembed on `"tok123 tok456"` is meaningless).
    `embedding_dim` is the dimension of the chunk/hash space; `embedder.dim` is that of the
    text space (equal only under `hash`). The multilingual model affects only the **text
    space** (capsule embeddings and capsule ANN, adapter embeddings/routing, outcome
    detector); chunk embeddings, chunk ANN and slice selection always stay in the hash space.
    Vectors whose `embedding_model` (or dimension) differs from the current space are
    excluded from the ANN with `ann_vectors_skipped` and remain in SQLite until
    `embedding rebuild` rewrites them and fills `embedding_model` (see "DB migration" and
    "Outcome model" for the 0.8.0 guard/margin changes).* `decode_tokens(tokens) -> str` — a deterministic chunk "text": `"tok12 tok345"`,
  an empty list → `""`.
* `hash_tokens(text, vocab_size)` (== `FakeEncoder.encode`): if the entire text consists of words
  `tok<number>` with id `< vocab_size`, exactly those ids are returned (round-trip
  `encode(decode(tokens)) == tokens`); otherwise — the Phase 1 SHA-256 stream (~1 token per 4 bytes of
  UTF-8). Tokens produced by the encoder are always `< vocab_size`.
* `embed_tokens(tokens, dim)` — **feature hashing over the bag of token ids**: for each token
  `PROJECTIONS_PER_TOKEN = 4` signed projections (`blake2b`) into `dim` buckets, a sum,
  L2 normalization; an empty bag — a fixed unit vector.
  `embed_text(text, dim, vocab_size)` == `embed_tokens(hash_tokens(text, vocab_size), dim)`.
* `FakeEncoder(vocab_size, embedding_dim, embedder=None)`: `embed(text) -> list[float]`
  delegates to the text embedder (by default `HashEmbedder(embedding_dim, vocab_size)`
  — the previous behavior; in the executor — `repository.embedder`); `embeddings_dim` remains
  the chunk/hash dimension; `embed_tokens(tokens) -> list[float]` is always the hash space;
  `decode` == `decode_tokens`; with the hash backend,
  `embed(decode(tokens)) == embed_tokens(tokens)` still holds. `generate(query, context)`
  delegates to `core.llm.fake_generate` (shared with `FakeLLMBackend`); real answer
  generation lives in the separate `LLMBackend` (0.11.0, see below) and never changes
  hash tokens, chunk embeddings or slice selection.
* **Hash limitations (conscious, not to be confused with semantics)**: the embedding is a bag of tokens,
  order does not matter ("кот ест рыбу" and "рыбу ест кот" will give the same vector for the same
  set of ids). Identical token sequences → cosine 1.0; partial overlap of ids
  → intermediate values; irrelevant ones → ~1/√dim noise. Since the block
  SHA-256 tokenizer yields identical tokens only for identical text (or its copies
  carried over by provenance), in practice score ≈ 1.0 for exact matches and ≈ 0 for
  the rest. This is a placeholder, not real semantics (in the hash demo the query is the exact text
  of the adapter, and stdout honestly warns about this). Noise variance ≈ `1/sqrt(dim)`,
  so in demos/tests `dim = 64` (threshold 0.5 ≈ 4σ). Post-prototype #16 adds an opt-in real
  `TokenizerBackend` for `encode`/`decode`/`answer_tokens` and capsule metadata, but chunk
  embeddings and the chunk ANN still stay in this feature-hashed space (`embed_tokens`,
  `embedding_dim`); a real chunk ANN/encoder is a separate follow-up.

### Tokenizer backend (post-prototype, #16)

* `TokenizerBackend` Protocol (`core/tokenizer.py`, `@runtime_checkable`): `backend_name`,
  `model_name`, `vocab_size`, `encode(text) -> list[int]`, `decode(tokens) -> str`,
  `is_available() -> bool`, `check_available() -> None`; `TokenizerUnavailableError`
  mirrors `LLMUnavailableError`/`EmbedderUnavailableError` with a clear hint and **no silent
  fallback to hash**. `create_tokenizer_backend(settings)` selects the backend and
  fail-fast checks non-hash availability.
* `FakeTokenizer` (default, `Settings.tokenizer_backend="hash"`): delegates to
  `hash_tokens`/`decode_tokens`; `backend_name="hash"`, internal `model_name="hash"`, vocab
  size from `Settings.vocab_size`. Hash capsules keep `tokenizer_id=Settings.tokenizer_id`
  (default `"fake-tokenizer-v1"`) and omit `tokenizer_backend`, so fake capsule META bytes
  and demo numbers are unchanged.
* `LlamaCppTokenizer` (opt-in `tokenizer_backend="llama_cpp"`): lazy
  `llama-cpp-python` (`uv sync --extra llama-cpp`); GGUF path from
  `Settings.tokenizer_model` or fallback `Settings.llm_model_path`; `encode` calls
  `Llama.tokenize(..., add_bos=False)`, `decode` uses `Llama.detokenize`; `model_name` is
  `llama_cpp:gguf:<sha256(gguf)>`; `vocab_size` comes from llama.cpp `n_vocab`. Missing
  path/package/model raises `TokenizerUnavailableError` with a hint.
* `TransformersTokenizer` (opt-in `tokenizer_backend="transformers"`): lazy
  `transformers.AutoTokenizer` (optional extra `transformers`, `uv sync --extra
  transformers`), model id from `Settings.tokenizer_model`; `encode(...,
  add_special_tokens=False)`, `decode(..., skip_special_tokens=False)`; `model_name` is the
  model id; `vocab_size` is the tokenizer vocabulary.
* `FakeEncoder` accepts the tokenizer: `encode`/`decode` and
  `answer_tokens = tokenizer.encode(answer)` use it. `TurnExecutor` writes
  `tokenizer_id=tokenizer.model_name` for real backends (hash keeps
  `Settings.tokenizer_id`) and optional `tokenizer_backend` in META only for non-hash
  (omitted for hash; old capsules without the field decode as `None`, treated as `"hash"`).
  `embed_tokens` over token ids and feature-hashing (`embedding_dim`) are unchanged: the
  chunk ANN always stays in hash space even with a real tokenizer. A real chunk ANN/encoder
  is a separate issue/PR (issue #16 stays open until promotion).
* **Migration:** switching to a real tokenizer changes chunk/answer token ids and capsule
  tokenizer metadata. Do not mix hash and real spaces in one index: use a fresh `data_dir`
  or re-ingest. `TurnExecutor` logs `tokenizer_id_mismatch` when existing capsules have a
  different `tokenizer_id`. Unavailable real backend is fail-fast in `TurnExecutor.__init__`
  (repository is closed). Env: `CAPSULE_MEMORY_TOKENIZER_BACKEND`,
  `CAPSULE_MEMORY_TOKENIZER_MODEL`. CLI: `tokenizer status|encode|decode`.

### LLM answer backend (0.11.0)

* `LLMBackend` Protocol (`core/llm.py`, `@runtime_checkable`): `backend_name`, `model_name`,
  `is_available() -> bool`, `check_available() -> None`, `generate(query, *, context=(),
  context_tokens=(), warnings=()) -> str`; `LLMUnavailableError(RuntimeError)` mirrors
  `EmbedderUnavailableError` with a clear message/hint and **no silent fallback to fake**.
  The LLM backend is separate from the tokenizer backend: with the default hash tokenizer
  `FakeEncoder.encode/decode/embed_tokens/embed` remain unchanged (hash tokens/embeddings
  for chunks/ANN). The opt-in core `TokenizerBackend` (#16, see above) may change
  `encode`/`decode`/`answer_tokens` and capsule metadata, but never chunk embeddings/ANN.
  Real text lives in `CapsulePayload` (`query`/`trace`/`answer`); `answer_tokens =
  FakeEncoder.encode(answer)` is hash by default and real token ids under a real tokenizer.
* `FakeLLMBackend` (default, `Settings.llm_backend="fake"`): deterministic
  `fake_generate(query, context_tokens)` — byte-for-byte the previous `FakeEncoder.generate`
  answer; always available; ignores `context` and `warnings`. Fake behavior, demo numbers,
  trace events and capsule META bytes are unchanged.
* `OllamaBackend` (`runtime/llm_ollama.py`, opt-in `llm_backend="ollama"`, stdlib
  `urllib.request` only, no extra dependency): `POST /api/generate` with `model`, `prompt`
  (`build_llm_prompt(query, context, warnings=warnings)`), `stream: false`, options `temperature`,
  `num_predict` (`llm_max_tokens`), `num_ctx` (`llm_n_ctx`); `GET /api/tags` checks that the
  server is reachable and the configured model is present (supports the implicit `:latest`
  tag). Errors (connection refused/timeout/HTTP/invalid JSON/empty response/missing model)
  raise `LLMUnavailableError` with model/base URL and hints (`ollama serve`,
  `ollama pull <model>`). No real model call in CI; slow tests skip when unavailable.
* `runtime/llm.py::create_llm_backend(settings)`: `fake` → `FakeLLMBackend`, `ollama` →
  `OllamaBackend` (`Settings.llm_model`, `llm_base_url`, `llm_n_ctx`,
  `llm_max_tokens`, `llm_temperature`, `llm_timeout_seconds`), `opencode_go` →
  `OpenAICompatBackend`, `llama_cpp` → `LlamaCppBackend` (lazy import of
  `runtime/llm_llama_cpp.py`). `transformers` is not included (`TODO(Post-prototype)`)
  and file-based native llama.cpp state persistence is deferred to #38; the Protocol is
  extensible.
* `OpenAICompatBackend` (`runtime/llm_openai_compat.py`, `backend_name="opencode_go"`):
  OpenAI-compatible Chat Completions for the OpenCode Go subscription, stdlib
  `urllib.request` only. The key is read from `OPENCODE_API_KEY` at request time and sent
  only in `Authorization: Bearer ...`; it is never stored, logged or written to JSON/docs.
  Base URL `Settings.llm_opencode_base_url` (default `https://opencode.ai/inference/go`);
  `check_available()` does `GET {base}/v1/models` and checks the configured model id,
  `generate()` does `POST {base}/openai/v1/chat/completions` with messages split from
  `build_llm_prompt` into `system` (instructions/context/warnings) and `user` (query),
  `temperature`, `max_tokens`, `stream: false`, stable `x-opencode-session` header and
  explicit `User-Agent`. Errors map to `LLMUnavailableError` (missing key, 401/403, 429,
  404/model not found, timeout/connection, invalid JSON, empty response) without leaking
  the key. Default `llm_backend="fake"` and the Ollama `llm_base_url` default are
  unchanged.
* `LlamaCppBackend` (`runtime/llm_llama_cpp.py`, opt-in `llm_backend="llama_cpp"`,
  optional extra `llama-cpp`, lazy import of `llama_cpp`): `llm_model_path` points to a
  local GGUF file; `check_available()` validates the path, imports `llama_cpp` and loads
  the model once with `llm_n_ctx` and `llm_n_gpu_layers` (`0` CPU default, `-1` all GPU
  layers). `generate()` uses the shared prompt (`build_llm_prompt`, including warnings),
  `llm_temperature` and `llm_max_tokens`; missing path/package, load failures, malformed
  completions and empty text raise `LLMUnavailableError` with hints (`uv sync --extra
  llama-cpp`, `CAPSULE_MEMORY_LLM_MODEL_PATH`, GGUF/memory). KVPT stores capsule hash
  tokens and is unrelated to native llama.cpp state; file persistence
  (`state_save_file`/`state_load_file`) is tracked in #38. No real model call in CI; the
  slow test skips without the optional package or a GGUF file.
* `TurnExecutor(..., llm_backend=None)`: default `FakeLLMBackend`; real backends (by
  `backend_name != "fake"`) are checked with `check_available()` at construction (fail-fast,
  repository closed on error) and `generate` errors propagate as `LLMUnavailableError`
  (no fake fallback). For real backends the executor passes human-readable `context`
  (history segments + retrieved capsule `payload.answer`/`query` fallback `summary` from
  demand-loaded slices) and the existing hash `context_tokens`; fake ignores `context` and
  uses `context_tokens`. Step 6 writes the real answer to the ANSWER segment/payload.
* Provenance/NSI warnings in LLM context (issue #29): `build_llm_prompt(query, context=(),
  *, warnings=())` adds a separate `Warnings:` block before `User:`; with the default empty
  `warnings` the prompt is byte-for-byte the previous one. Warning lines are validated,
  escaped (newlines/tabs/control characters become visible `\\n`/`\\t`/`\\xNN` escapes, so
  metadata cannot inject a new prompt section), deduplicated, sorted, truncated to
  `MAX_PROMPT_WARNING_LENGTH=240` chars per line and `MAX_PROMPT_WARNINGS=32` lines.
  `TurnExecutor` collects warnings only for real backends with
  `include_provenance_in_context=True` (default `False`): dangling PROVENANCE edges
  (archived/missing source), NSI resolution state (rename since the capsule's version,
  merge/redirect, split, deprecated, fallback to `misc`, resolution failure),
  `content_status=stale/archived`, and `outcome=failed`. Warnings are passed to
  `LLMBackend.generate(..., warnings=...)` only when enabled and non-empty; fake never sees
  them, and old custom backends without the `warnings` keyword keep working under the
  default `False`.
* Audit: optional `Capsule.llm_model` / `CapsuleMeta.llm_model` (`None` for fake; msgpack key
  written only when non-None; old capsules decode `None`; no SQLite column/migration);
  `TraceEvent(kind="llm_generated", content={"backend","model"})` only for real backends;
  `TurnOutput.llm_backend` (`"fake"` default) / `TurnOutput.llm_model` (`None` default);
  `turn_completed`/`capsule_created` logs carry both fields. `model_id` keeps its previous
  meaning (`settings.model_id`). CLI: `llm status` and `llm generate TEXT`.
* Real KV for `llama_cpp` is opt-in on the `post-prototype` branch (KVPT v2, same-prefix
  only; see "KVPT v2" in the KV format section); fake KV stays the default. Real attention
  for `attention_ema` is opt-in via `attention_backend="transformers"` (#14; proxy default;
  `llama_cpp` attention remains TODO); real LoRA training/composition remains
  `TODO(Post-prototype)`.

### Slice selection in `TurnExecutor`

For each routed capsule (strictly per-capsule, chunks of different capsules are never mixed):

1. `query_embedding = encoder.embed_tokens(encoder.encode(text))`
   (`embed_tokens(hash_tokens(text))`, hash space `embedding_dim`, not the text
   embedder);
   `repository.find_similar_chunks(query_embedding, slice_top_k, capsule_id=capsule_id,
   min_score=slice_min_score)` — top-k chunks of **this** capsule with score ≥ the threshold.
2. If there are hits: **each selected chunk is a separate slice** (best first): its own
   cache key `(capsule_id, (chunk_start, chunk_end))`, its own `SlicePayload`, its own
   buffer `Segment` with provenance `reason="ann_chunk"`. Non-adjacent chunks are not
   merged into one range.
3. If there are no hits: fallback — the tail window
   `[max(0, token_count - slice_fallback_tokens), token_count)` as a single slice,
   `reason="fallback_tail"`, `score=None`, `chunk_id=None`.

Reading from disk is still partial: only chunks intersecting the slice range
(`read_chunk_table` + `read_chunk_tokens` for the needed chunks); a mock prefill is logged with
`selection` (`ann_chunk` / `fallback_tail`). A cache hit does not read from disk.

Config: `slice_top_k = 3`, `slice_min_score = 0.5`, `slice_fallback_tokens = 512`
(replaced Phase 1's `slice_max_tokens`). `SlicePayload.metadata = {"selection",
"chunk_id"}`; `SlicePayload.reason` — `ann_chunk` / `fallback_tail`. `SliceUse`:
`capsule_id`, `slice_range`, `cache_hit`, `similarity` (router score of the capsule),
`selection: SliceSelection`, `score`, `chunk_id`. `TurnOutput.reactivated` — capsules
that transitioned `stale -> active` on access in this turn. On `record_access` for a
routed capsule — one access per capsule per turn.

## Slice cache (`cache/`)

Only slices are cached; the key is `(source_capsule_id, (slice_start, slice_end))`;
`SlicePayload(tokens, source_capsule_id, slice_range, reason, attention_ema, access_count,
pinned, last_access, created_at, metadata)`; `estimated_size() = 8 * len(tokens) + 64`.

* `SliceCache(capacity_bytes, high=0.9, low=0.7, policy, clock)`: `get(key, *,
  attention_value=None)` and `record_access(key, *, attention_value=None)` update LRU,
  `access_count` and `attention_ema = alpha*v + (1-alpha)*ema` (`v = attention_value` in
  `[0,1]`; `None` keeps the historical proxy `v = 1.0`); invalid values raise `ValueError`
  before mutation; `put` protects the new key and triggers watermark eviction; `pin`/`unpin`;
  `status_of_capsule` (`hot`/`warm`/`evicted`); `stats() -> CacheStats` (size, entries,
  pinned, watermarks, hits, misses, hit_rate, puts, evictions, evicted_bytes).
* In `TurnExecutor`, the cache clock is the executor's clock in epoch seconds (deterministic with
  fake clocks and consistent with wall-clock TTL).
* Eviction: when `size_bytes > capacity * high`, slices with the lowest score are evicted until
  `size_bytes <= capacity * low`; pinned and protected keys are skipped:

  ```
  age   = max(0, now - last_access)
  decay = exp(-age / tau)                               # tau = 3600 s
  score = w_recency * decay                             # 0.4
        + w_access  * log1p(access_count) / log1p(max_access_count)   # 0.3
        + w_attn    * attention_ema * decay             # 0.3
  ```

  Slices (not capsules) are evicted: the file, the SQLite record, and `content_status` are untouched.

### Attention provider for `attention_ema` (post-prototype, #14)

* `AttentionProvider` Protocol (`core/attention.py`, `@runtime_checkable`): `backend_name`,
  `model_name`, `is_available()`, `check_available()`,
  `get_attention(token_ids, *, layer=None) -> AttentionResult | None`;
  `AttentionUnavailableError(RuntimeError)` mirrors `LLMUnavailableError` with a hint and
  **no silent fallback to proxy** at construction. `create_attention_provider(settings)`
  selects the backend.
* `AttentionResult` (frozen): `backend_name`, `model_name`, `token_count`, `layer`,
  `weights` (distribution of the **last query token** over every input position, pooled as
  the mean over all selected layers — or one `layer` — and all heads; non-negative, finite,
  normalized to sum ≈ 1), `mean_weight`, `max_weight`, `entropy` (Shannon entropy divided by
  `log(token_count)`, bounded `[0,1]`), `timestamp` (UTC ISO). Invalid weights/shapes raise
  `ValueError`/`AttentionUnavailableError` and never reach the cache.
* `ProxyAttentionProvider` (default, `attention_backend="proxy"`): `"proxy"`/`"proxy"`,
  `get_attention(...) -> None`; the cache applies `alpha * 1.0 + (1-alpha) * ema` exactly
  as before (no provider call; demo numbers unchanged).
* `SliceCache.record_access`/`get` with `attention_value is None` preserve the proxy;
  with a value in `[0,1]` they use `ema = alpha * value + (1-alpha) * ema` (`alpha = 0.3`).
  On the first real access of a slice (`put` miss) the initial `attention_ema` is the
  attention value; for proxy it remains `plan.score`/router score as before. The capsule
  row (`SqliteIndexRepository.record_access`) receives the mean slice mass (fallback →
  proxy `1.0`).
* `TransformersAttentionProvider` (opt-in `attention_backend="transformers"`, optional
  extra `transformers` + PyTorch): lazy `AutoTokenizer`/`AutoModelForCausalLM` with
  `output_attentions=True` (eager attention), `torch.no_grad`; `get_attention` returns
  the pooled distribution described above. The executor passes
  `slice_tokens + query_tokens` (query at the end) and computes the scalar **attention
  mass on the slice positions**: `clamp(sum(weights[:len(slice_tokens)]), 0, 1)`. Input is
  bounded to `MAX_ATTENTION_TOKENS = 512` (slice tail is truncated to fit; query ≥ 512
  falls back to proxy); model context/`vocab_size` are checked too. This is raw attention
  from the last query token, not attention rollout; CPU cost is per slice access.
* **Tokenizer compatibility (fail-fast):** real attention needs real token ids with the
  same vocabulary. `attention_backend="transformers"` requires
  `tokenizer_backend="transformers"` and `tokenizer_model == attention_model`; otherwise
  `AttentionUnavailableError` with a hint (hash tokens are a different vocabulary).
  `TurnExecutor.__init__` creates the provider with `check_available()` and closes the
  repository on failure. At runtime a provider error / `None` / invalid result logs
  `attention_provider_fallback` and uses the proxy for that call (the turn does not fail).
* **API models:** `llm_backend="opencode_go"` and `llm_backend="ollama"` do not expose
  attention; they stay on the proxy (`attention_ema` proxy). Real attention is available
  only for local `transformers` models; `attention_backend="llama_cpp"` is an explicit
  `TODO(Post-prototype)` because `llama-cpp-python` does not expose attention weight
  matrices in its public API (`create_attention_provider` raises
  `AttentionUnavailableError` with a hint to use `transformers`/`proxy`).
* Observability: `TurnOutput.attention_source` (`"proxy"`/`"transformers"`) and
  `TurnOutput.attention_fallbacks`; `turn_completed` logs carry both. Env:
  `CAPSULE_MEMORY_ATTENTION_BACKEND`, `CAPSULE_MEMORY_ATTENTION_MODEL`. CLI:
  `attention status`. Benchmark 1/2/3 do not use real attention (proxy default).

## LoRA Adapters and Agents (Phase 3)

### Domain and fake values (`core/adapter.py`)

The LoRA structure is real: `A` (`d_model × rank`) and `B` (`rank × d_model`), `rank`, `alpha`,
`target_modules`, `dtype` (`float32` default, `float16` or `bfloat16`; any other value → error),
`scaling = alpha / rank`. The values are **fake** but deterministic: `generate_lora_matrices`
takes SHAKE-256 of the canonical JSON of the specification (`name`, `role`, `rank`, `alpha`,
`d_model`, `target_modules`, `dtype`); `A` is uniform floats in `[-1/√d_model, +1/√d_model]`,
`B` in `[-1/√rank, +1/√rank]`, quantized to the target dtype at generation time (float32, IEEE 754
binary16 via `struct` `'e'`, or bfloat16, so in-memory
values match on-disk bytes exactly).
The same specification → the same matrices and hash; `adapter_id`, `created_at`,
`agent_ids`, `nsi_version` are not included in the seed. `make_adapter(...)` builds an
`Adapter` (UUIDv7 if no id is given); `agent_ids` are sorted and deduplicated. Explicit
matrices are coerced to the adapter dtype. For bfloat16, finite Python floats are
rounded directly to nearest-even (preserving subnormals and signed zero, without
a float32 intermediate). Nonfinite matrix values and rounded overflow raise
`ValueError` rather than clamping.

**`content_hash`** = SHA-256 of the domain separator `capsule-memory/adapter/v1\0` +
canonical JSON `{alpha, d_model, dtype, name, rank, role, target_modules}` + `\0` +
packed `A` and `B` in the target dtype (float32/float16/bfloat16 LE row-major). **`name` is part of
`content_hash`**: renaming an adapter changes the hash (the name is part of the artifact's
identity). Not included: `adapter_id`, `created_at`, `agent_ids`, `nsi_version`.
`AdapterMeta` stores `content_hash` as a value; `Adapter.content_hash` is a computed
property; `AdapterReader.read_all()` verifies the hash from META against the **raw
decompressed frames** (before unpacking). Float32 hashes/bytes are unchanged from earlier
versions.

### `AdapterBank` (`runtime/adapter_bank.py`)

* `create(name, role, agent_ids=(), adapter_id=None, rank=None, alpha=None, d_model=None,
  target_modules=None, dtype=None, now=None) -> Adapter`: the name is unique
  (`AdapterNameConflictError`); seeded NSI is required (`NsiNotSeededError`); each
  `agent_id` is validated via `resolve_nsi_entry(..., expected_kind=AGENT)` (unknown
  → `NsiEntryNotFoundError`, group/wrong kind → `NsiKindMismatchError`); a merged agent
  is resolved to the active one; `nsi_version = repository.nsi_current_version()`; Phase 5 —
  `embedding = embed_adapter_text(name, role)` is computed **once** before writing the file
  (an embedder failure leaves neither `.adpt` nor a row); it writes
  `<adapters_dir>/<adapter_id>.adpt` (`AdapterWriter`) and the row + `AGENT_USES` via
  `repository.create_adapter(..., embedding=embedding)` (the vector is validated/written to
  `adapters.embedding` and the adapter ANN; on a DB error the file is deleted). Fields
  not specified are taken from `Settings` (`adapter_rank`, ..., `adapter_dtype`); `dtype=None`
  uses the Settings default, an explicit `float32`/`float16`/`bfloat16` overrides it; an invalid dtype
  fails validation before the artifact/row is written (constructor validates
  `default_dtype` too). The index stores `adapters.dtype` as `"float32"`/`"float16"`/`"bfloat16"`
  (validated in the store; no schema migration).
* `embed_adapter_text(name, role) -> tuple[float, ...]` (public, Phase 5):
  `repository.embedder.embed(adapter_embedding_text(name, role))` — the same embedder
  instance as the repository's (one `fastembed` per process).
* `load(adapter_id) -> Adapter`: a row in the DB is mandatory (`AdapterNotFoundError`,
  even if the id is in the cache); an `AdapterCache` hit → return from memory; a miss → `pread` +
  unpacking via `AdapterReader.read_all` (CRC + `content_hash`), verification of `adapter_id` and
  `content_hash` against the index row, `cache.put`.
* `delete(adapter_id) -> bool`: `repository.delete_adapter` (row + incoming
  `AGENT_USES` + adapter ANN vector, one transaction), `cache.invalidate(adapter_id)`,
  then `unlink(missing_ok=True)` (filesystem error → warning `adapter_file_unlink_failed`).
* `AdapterBank.from_settings(repository, settings, cache=None, clock=...)`;
  `adapters_dir` = `data_dir/adapters`; writer/reader use `zstd_dict_path`.
* Adapter GC (`content_status` TTL + `archive_adapter`/`restore_adapter`/
  `mark_adapter_stale`) lives in `GarbageCollector` (Phase 4, see "GC"); the bank remains
  create/load/delete. `TODO(Post-prototype)`: real training/adapter weights.

### `AdapterCache` (`cache/adapter_cache.py`)

Simple LRU without watermark or pin: the key is `adapter_id` (UUID), the value is `Adapter`.
`max_adapters` (by default from `Settings.adapter_cache_max_adapters = 32`); `get` —
a hit moves the entry to MRU, a miss is counted; `put` — insert/replace, on overflow
the LRU is evicted (the evicted id is returned), replacing an existing key does not evict;
`peek` (without changing order or counters), `invalidate`, `clear` (counters persist),
`keys()` (LRU → MRU), `stats() -> AdapterCacheStats(entries, max_adapters, hits, misses,
puts, evictions, lookups, hit_rate)`. Not thread-safe (the owner is the executor's thread).

### Routing (`runtime/router.py`)

`AdapterRouter(repository, loader, *, embedder=None, top_k=2, min_score=0.5)`
(`loader: AdapterLoader` is a protocol with `load(adapter_id)`, implemented by `AdapterBank`;
`AdapterRequest` is a protocol with properties `adapter_ids`, `agent_id`, `text`;
`TurnInput` structurally conforms to it). `route(turn_input) -> tuple[Adapter, ...]`;
`route_decision(turn_input) -> AdapterRouting(adapters, source, agent_id, scores=())`.
`embedder=None` (the default) **disables** semantics (Phase 3–4 behavior); when an embedder is
provided, `embedder.dim == repository.embedder.dim` is checked (otherwise `ValueError`);
`top_k >= 1`, `min_score ∈ [-1, 1]` are validated in the constructor.

Priority `explicit > agent > semantic > none`:

1. `turn_input.adapter_ids` is non-empty → exactly those adapters are applied **in list order**
   (`source="explicit"`); duplicates are dropped preserving the first occurrence;
   each id is a UUID and is **always checked against the DB** (`repository.get_adapter`), even if
   present in the cache (a deleted adapter does not "resurrect"); absent from the DB/invalid id →
   `AdapterNotFoundError`.
2. otherwise, `turn_input.agent_id` is set → all of the agent's adapters via `AGENT_USES`
   edges, **sorted by `name`** (then id) (`source="agent"`); adapters are loaded via
   `loader.load` (cache + disk). The agent has no adapters → warning `agent_has_no_adapters`,
   empty stack, the turn executes (there is no semantic fallback).
3. otherwise, if an `embedder` is set (Phase 5) → **semantic routing** (`source="semantic"`):
   `TurnInput.text` is embedded with `embedder.embed(text)`, then
   `repository.find_similar_adapters(query_embedding, top_k, min_score=min_score)`.
   Hits are loaded best first; `AdapterRouting.scores` is a tuple of cosine values aligned with
   `adapters` (for `explicit`/`agent`/`none` it is `()`). Archived adapters are skipped inside
   `find_similar_adapters` (warning `adapter_archived_skipped` with `source="semantic"`);
   `stale` ones participate (and are revived by `record_adapter_access` in the executor). Empty/
   whitespace `text` or no hits above the threshold → `source="none"`,
   `adapters=()`, `scores=()`, warning `semantic_routing_no_hits` (`query` truncated to 80
   characters, `reason="empty_query"` / `"no_hits_above_threshold"`, `top_k`, `min_score`) and
   `adapter_routing` with `source="none"`; for empty text the embedder is not called.
4. otherwise → empty stack (`source="none"`).

`agent_id` is the turn's "on behalf of whom" attribute, orthogonal to adapter selection: if set, it is
**always validated** (it must resolve to an active agent: `resolve_for_assignment
(expected_kind=AGENT)`; unknown/group/split/deprecated/broken chain →
`AgentNotFoundError` with a reason) and is returned in `AdapterRouting.agent_id` as the
canonical active `entry_id` (a merged reference is resolved to its target) — even if explicit
`adapter_ids` won the routing. Validation order: first explicit `adapter_ids`,
then `agent_id`, and all of this before the first state change in the executor. Errors:
`AdapterRouterError` → `AdapterNotFoundError`, `AdapterArchivedError`, `AgentNotFoundError`.

**Archived adapters (Phase 4/5):** if an `adapter_id` is requested explicitly and the adapter is in
`archived` status → `AdapterArchivedError` (a subclass of `AdapterRouterError`, not
`AdapterNotFoundError`): the user asked for a specific adapter, so this is an error. In agent
routing, `archived` adapters are **soft-skipped** with warning `adapter_archived_skipped`
(per adapter; in semantic search — inside `find_similar_adapters` with
`source="semantic"`); if the agent has no available adapters left —
`agent_has_no_adapters` and an empty stack, the turn executes. `stale` adapters are available in all
paths (and are revived to `active` in `record_adapter_access` when applied in the executor).
Order of checking an explicit id: presence in the DB (`AdapterNotFoundError`) → status
(`AdapterArchivedError`). All validation (`adapter_ids`, `agent_id`) happens before the
semantic search and before any state changes. Routing is stateless (except for
loading adapters into the cache); `record_adapter_access` is done by the executor.

### Integration into `TurnExecutor`

* `TurnInput(text, group_id=None, adapter_ids=(), agent_id=None)`: `adapter_ids`
  is normalized into a tuple of non-empty strings, `agent_id` is `None | str`.
* In `execute`, before any state changes: `group_id` validation →
  `adapter_router.route_decision(turn)` (an error rejects the entire turn: neither `turn_index`, nor
  the buffer, nor capsules, nor cache counters change). In the executor, the router is assembled with
  `embedder=self._repository.embedder`, `top_k=settings.adapter_router_top_k`,
  `min_score=settings.adapter_router_min_score`; `FakeEncoder` receives the same embedder
  (`FakeEncoder(..., embedder=repository.embedder)`).
* `TurnOutput.routing_source: str = "none"` (last field, default) — the source of the
  applied stack (`explicit` / `agent` / `semantic` / `none`); `routing_source` has been added to the
  `turn_completed` log (next to the previous `adapter_source`).
* **Fake application** (`_apply_adapters`): for each adapter in stack order —
  `repository.record_adapter_access(id, now=now)` and log `adapter_applied` (`adapter_id`,
  `name`, `order`, `source`, `agent_id`, `rank`, `alpha`, `scaling`, `target_modules`,
  `composition="fake"`); in the trace payload, immediately after the `user` event, events
  `TraceEvent(kind="adapter_applied", content=JSON{adapter_id, name, order, source})` are added.
  The `FakeEncoder.generate` response does not depend on adapters — in Phases 3–5 only the
  fact, order, and metadata of application are observable. `TODO(Post-prototype)`: real composition
  `W + Σ (alpha_i / rank_i) · B_i A_i` and real weights.
* In the metadata of the capsule created by a rotation of this turn, `adapter_ids` (the actually
  applied stack in application order) and `agent_id` (the resolved active agent, if
  `agent_id` was set, otherwise `None`; with explicit `adapter_ids` + `agent_id` — both) are written.
  `TurnOutput.applied_adapters: tuple[str, ...]` — adapter ids in application order.
  If there was no rotation on the turn, the turn's meta fields are visible only in logs/`TurnOutput`.
* Executor properties: `adapter_cache`, `adapter_bank`, `adapter_router`.
* The turn log (`turn_completed`) has been extended with `adapters`, `adapter_source`, `agent_id`,
  `routing_source`; `adapter_routing` for semantics writes `source="semantic"`, `scores`,
  `query` (truncated), `top_k`, `min_score`.

### Adapter seed (`config/adapter_seed.yaml`, `runtime/adapter_seed.py`, `scripts/seed_adapters.py`)

* YAML: `comment`, `adapters: [{name, role, agents?, rank?, alpha?, d_model?,
  target_modules?}]`; optional fields `None` → `Settings` defaults. Validation →
  `AdapterSeedError` (a subclass of `AdapterBankError`); duplicate names are forbidden.
* Starter set (3 adapters): `code-helper` (code-assistant → `code-agent`),
  `code-reviewer` (code-review → `code-agent`), `math-reasoner` (math-reasoning →
  `math-agent`); `rank=8`, `alpha=8.0`, `target_modules=[q_proj, v_proj]`.
* `seed_adapters(bank, seed_path, now=None) -> AdapterSeedResult(created, skipped)`
  (property `created_names`): adapters with an already existing `name` are skipped (not
  overwritten), missing ones are created via `AdapterBank.create`. NSI must be
  seeded in advance (`NsiNotSeededError`), agents are validated (`NsiEntryNotFoundError` /
  `NsiKindMismatchError`).
* `scripts/seed_adapters.py [--data-dir DIR] [--seed PATH]` (defaults from env
  `CAPSULE_MEMORY_DATA_DIR` / `CAPSULE_MEMORY_ADAPTER_SEED_PATH`): idempotent, prints
  `Adapter seed applied: N created (...), M skipped (...)` or `Adapter seed already
  applied: nothing to create (...)`; errors → `Adapter seed failed: ...` to stderr, exit code 1.

### `adapter` CLI

`python -m capsule_memory.cli adapter <command> --data-dir DIR`:

* `create --name N --role R [--agent ENTRY_ID ...] [--rank] [--alpha] [--d-model]
  [--target-module ...] [--dtype float32|float16|bfloat16]` — creates the artifact + row +
  `AGENT_USES`; `--dtype` defaults to `Settings.adapter_dtype`; prints
  `created adapter <id>: name=... role=... rank=... alpha=... d_model=...
  target_modules=... agents=... nsi_version=... dtype=...` and `file: <path> (<size> B)`;
* `list [--with-scores] [--query TEXT]` — without `--query`: adapters by name (`adapters: N`;
  empty → hint about seed/create), each line has id, name, role, rank/alpha/d_model, agents,
  `status`; `--with-scores` without `--query` prints a note that `--query` is required.
  With `--query TEXT` (Phase 5) — semantic search: the query is embedded by
  `repository.embedder`, `repository.find_similar_adapters(query_embedding,
  len(rows), min_score=None)` returns non-archived adapters best first; header
  `semantic search for '<query>': N adapter(s) (embedder=<backend>, dim=<embedder.dim>)`,
  each line has `score=<cosine:.4f>`, archived ones are not shown and are reported on a separate
  line `archived adapters skipped: K`; empty/whitespace `--query` → error (exit code 1);
* `show <id|prefix>` — index row (including `dtype=float32|float16|bfloat16`), agents,
  `content_hash`, `nsi_version`, `content_status`, `access_count`,
  `created_at`/`last_accessed_at`, ADPT header (`version`, `comp_id`) and `A`/`B` chunks
  from `CHUNK_TABLE` (offset, lengths, CRC);
* `delete <id|prefix>` — `AdapterBank.delete`: row, `AGENT_USES`, file, cache entry;
  prints `deleted adapter <id> (<name>); AGENT_USES edges and file removed`.

Id is a full UUID or a unique prefix (`resolve_adapter_id`: no matches / several
→ `error: ...`, exit code 1). Values in artifacts are fake; `--dtype` is an optional
Typer enum (`float32`/`float16`/`bfloat16`, default from Settings); an invalid value is rejected by
the enum with exit code 2. `adapter list` output is unchanged (no `dtype` column added).

### `embedding` CLI

`python -m capsule_memory.cli embedding rebuild [--capsules-only | --chunks-only |
--adapters-only | --all] [--data-dir DIR]` (Phase 6; the flags are mutually exclusive, a
combination → `error:` and exit code 1; no flags = `--all`). Opens `SqliteIndexRepository.from_settings`
(the embedder owner; with `fastembed` and no package → `error:` with a hint and exit code 1), calls
`repository.rebuild_embeddings(capsules=..., chunks=..., adapters=...)` and prints
`embedding rebuild (<scopes>): capsules=<n> (skipped <s>), chunks=<n> (skipped <s>),
adapters=<n> (skipped <s>)`; if everything already matches — additionally
`nothing to rebuild (selected scope already matches expected dims)`. A repeated run is a
strict no-op (all counters `0`). Direct invocation `python -m capsule_memory.cli.embedding
rebuild ...` works (a callback group in Typer so that the single command is not collapsed).

### `llm` CLI

`python -m capsule_memory.cli llm status [--data-dir DIR]` prints `llm backend`, `model`
(and `base_url` for Ollama) and `status: available`; unavailable → `error:` with a hint
(`ollama serve` / `ollama pull <model>`) and exit code 1, no traceback. `llm generate
TEXT [--data-dir DIR]` calls the configured backend directly (no `TurnExecutor`) and
prints the answer; errors → `error:` and exit code 1. The default `fake` backend prints a
deterministic mock answer; `CAPSULE_MEMORY_LLM_BACKEND=ollama` selects Ollama.

### Configuration and demo

* New `Settings` fields (Phase 3): `adapter_rank=8`, `adapter_alpha=8.0`, `adapter_d_model=64`,
  `adapter_target_modules=("q_proj","v_proj")`, `adapter_dtype=float32` (allowed:
  `float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_ADAPTER_DTYPE`),
  `adapter_cache_max_adapters=32`, `adapter_seed_path=config/adapter_seed.yaml`; property
  `adapters_dir = data_dir / "adapters"`. Package version — `0.3.0`.
* Demo (`cli/demo.py`, Phase 5): creates 3 adapters (A0 `code-helper`, A1 `code-reviewer`,
  A2 `math-reasoner`), shows `AGENT_USES`; a separate semantic routing block in an
  isolated session `demo-semantic` (a second `TurnExecutor` on the same `data_dir`, one
  turn, without rotation; with hash, the query `"code-reviewer code-review"` → cosine 1.0 and an honest
  warning in stdout about the approximate semantics of hash; with fastembed — the English phrase
  `"review code changes"`); turns 3 (`A1, A0` explicitly), 4 (`agent_id=code-agent` → stack `A0,
  A1` by name), 5 (`math-agent` → `A2`), 6 (explicitly `A0` + `agent_id=math-agent` — explicit
  wins, the agent is recorded as context), 8 (`code-agent`), 10 (`A2, A0` explicitly); prints
  the `routing_source` of each turn, capsule metadata from the `.capsule` files (`adapter_ids`,
  `agent_id`), and `AdapterCache` counters. In the demo, `prefetch_skip_outcomes=("failed",)`:
  targets with a finalized `failed` are not prefetched (scheduled 23→20, PrefetchCache
  16/5→15/6, entries 7→5, 330098→185714 B; hit rate 76.2%→71.4%); `delete-capsule D0
  --cascade archive` archives D1 and deletes D0. Summary: `AdapterCache: 7 hit / 3 miss, hit
  rate 70.0%, записей 3/32`; the slice cache and the rest of the Phase 2 statistics are unchanged.
* Demo (`cli/demo.py`, Phase 6, prototype final): header `Capsule Memory — Phase 6 demo
  (финал прототипа; ...)`; **all Phase 5 numbers above are preserved** (Prefetcher 20/20,
  PrefetchCache 15/6 = 71.4%, 5 entries, 185714 B, 30 `.kvpt`, 9 capsules, `AdapterCache`
  7/3, etc.). After the main summary — isolated Phase 6 blocks:
  1) outcome detector: `detect('спасибо, всё верно')` → heuristic/confirmed,
     `detect('хорошо')`/`detect('заново')` → semantic confirmed/failed (hash exact anchor),
     `detect('как сварить борщ')` → None/None;
  2) transitive `strict`: a separate session `demo-strict`, chain T0←T1←T2 (without files,
     rows are deleted after the demonstration) → `gc delete-capsule T0 --cascade strict:
     GcTransitionError` lists T1 and T2 (both active), T0 is untouched; session cleanup;
  3) `embedding rebuild` on a separate mini-DB `<data_dir>/embedding-rebuild-demo`
     (hash, `embedding_dim` 32 → 64): on open — warnings
     `capsule_embeddings_dim_mismatch` (count=1) / `chunk_embeddings_dim_mismatch` (count=2)
     + automatic adapter recalculation (Phase 5); `rebuild --all`: capsules=1, chunks=2, adapters=0,
     dims capsule/chunks/adapter=64, ANN rebuilt; a repeated run is a no-op (0/0/0).
     In non-verbose mode, logs from `capsule_memory.index.repository` are suppressed for the
     duration of the mini-block (stdout determinism), warnings are printed as a summary; in
     `--verbose`, the structlog events `capsule_embeddings_dim_mismatch`,
     `chunk_embeddings_dim_mismatch`, `adapter_embeddings_rebuilt`, `embeddings_rebuilt` are visible.
     The mini-DB does not affect the files/summary of the main session.
## KV checkpoints and prefetch (Phase 4)

This section describes the default Phase 4 fake KV model. The opt-in KVPT v2 real state
for `llama_cpp` (`kv_real_state`, same-prefix) is described in "KVPT v2 — real state" in
the KVPT format section above.

### Domain and fake layers (`core/kv_checkpoint.py`)

* `KvCheckpointDtype` — `float32` (default) or `float16` (IEEE 754 binary16 via `struct`
  `'e'`, packed/unpacked in bounded blocks) or `bfloat16` (two-byte LE,
  direct nearest-even rounding); any other value (`int8`, `float64`, ...) →
  error (`CorruptDataError` when decoding meta).
* `generate_fake_kv_layer(capsule_id, chunk_id, layer_idx, token_range, d_kv, *,
  dtype=FLOAT32) -> LayerMatrix`: SHAKE-256 over the canonical JSON
  `(capsule_id, chunk_id, layer_idx, token_range, d_kv)` (domain prefix
  `capsule-memory/kv/v1\0layer\0`); a `(n_tokens × d_kv)` matrix, values uniform in
  `[-1/√d_kv, +1/√d_kv]`, quantized to `dtype`. The seed does not include `dtype`, so
  float32 values are byte-for-byte unchanged and float16/bfloat16 use the same stream
  rounded to their respective types. Identical inputs → identical layers.
* `make_kv_checkpoint(capsule_id, chunk_id, token_range, created_at, n_layers=2, n_heads=4,
  d_kv=64, dtype=FLOAT32, checkpoint_id=None) -> KvCheckpoint` — assembles `KvCheckpointMeta`
  (UUIDv7 `checkpoint_id`, `content_hash`) and the layers (passing `dtype` to the generator).
  Validation: `n_layers/n_heads/d_kv >= 1`, `token_range` a non-empty `TokenRange`,
  `capsule_id/checkpoint_id` UUIDv7, `created_at` aware, `chunk_id >= 0`, `dtype` supported,
  shapes/finiteness of the layers; explicit layers are coerced to `meta.dtype` (finite values
  that overflow the target dtype → `ValueError`).
* **`content_hash`** = SHA-256 of `capsule-memory/kv/v1\0` + canonical JSON
  `(capsule_id, chunk_id, token_range, n_layers, n_heads, d_kv, dtype)` + `\0` + packed
  layers in the target dtype (`pack_layer`: float32/float16/bfloat16 LE row-major).
  `checkpoint_id` and `created_at` are not included. `KvCheckpointMeta` stores
  `content_hash`; `KvCheckpoint.content_hash` is a computed property;
  `KvCheckpointReader.read_all` verifies `content_hash` against the **raw decompressed layer
  bytes** before unpacking. Float32 hashes/bytes are unchanged.
* `pack_layer` / `unpack_layer` — float32/float16/bfloat16 LE row-major, length validation.

### Files, index and policy (`runtime/kv_checkpoint_bank.py`)

* **One `.kvpt` per (capsule, chunk) pair**: `<data_dir>/kv/<capsule_id>.<chunk_id>.kvpt`
  (decision Q1-A; the KVPT format stores exactly one `chunk_id`). The path for a chunk is built by
  `KvCheckpointBank.path_for`; the writer/reader are `KvCheckpointWriter/Reader` from
  `format/kv_checkpoint.py` (dictionary from `zstd_dict_path`; `comp_id=0x01/0x02`).
* **The source of truth for the association** is the index: `chunks.kv_checkpoint_path` +
  `chunks.kv_checkpoint_created_at` (columns added by the Phase 3 → 4 migration). Capsule metadata
  and the capsule format have not changed; `kv_checkpoint_ref` in `CHUNK_TABLE` remains null
  (`TODO(Post-prototype): embed checkpoint ref in capsule file when format v2 is introduced`).
* `KvCheckpointBank(repository, *, kv_dir, writer, reader, clock, default_n_layers,
  default_n_heads, default_d_kv, default_dtype)` / `from_settings(repository, settings,
  clock=...)`:
  * `create(capsule_id, chunk_id, token_range, *, n_layers=None, n_heads=None, d_kv=None,
    dtype=None, now=None) -> KvCheckpoint` — `dtype=None` uses `Settings.kv_dtype`
    (`float32`/`float16`/`bfloat16`), an explicit value overrides it; invalid dtype fails before any
    file/link is written. Generates fake layers, writes `.kvpt` atomically
    (`atomic_write_bytes`) and updates the index (`set_kv_checkpoint`); if the chunk is not
    in the index, the file is deleted and `KvCheckpointNotFoundError` is raised (no orphaned files are left).
    A repeated call for the same chunk overwrites the artifact and the reference (the CLI `kv create`
    itself rejects an existing checkpoint with the "already exists" error).
  * `load(capsule_id, chunk_id) -> KvCheckpoint` — `pread` + CRC + `content_hash` +
    validation of `capsule_id/chunk_id` against the requested ones; `load_layer(capsule_id, chunk_id,
    layer_idx) -> LayerMatrix` — `pread` of a single layer.
  * **Fallback when the file is lost:** if the reference exists in the index but the `.kvpt` is missing —
    warning `kv_checkpoint_file_missing`, `clear_kv_checkpoint` (the reference is reset to
    NULL) and `KvCheckpointNotFoundError`, so that the caller performs prefill + create.
    A corrupted/mismatched artifact — `FormatError`/`CorruptDataError` (the reference is not reset
    automatically; demand load treats this as a load error → prefill + create with
    atomic overwrite).
  * `exists(capsule_id, chunk_id) -> bool` — by index (without checking the file).
  * `delete(capsule_id, chunk_id=None) -> int` — removes references and deletes files (of a single
    chunk or all chunks of the capsule), and also cleans up orphaned `<capsule_id>.*.kvpt`;
    returns the number of index references removed; an `unlink` error → warning
    `kv_checkpoint_unlink_failed`.
  * `KvCheckpointLoader` (Protocol: `exists`, `load`, `create`) — the dependency
    `TurnExecutor → KvCheckpointBank` via the protocol (no cyclic imports).
* **Creation policy — demand load** (in `TurnExecutor`, `_demand_load_kv`): for each
  chunk whose tokens are actually read by the selected slices (overlap of `token_range` with
  the slices), in order:
  1. **PrefetchCache**: if the entry for the capsule has an unpacked `KvCheckpoint` of this
     chunk → use it (no `pread`);
  2. **index**: `exists` → `KvCheckpointBank.load` (`pread` of `.kvpt`); `kv_checkpoint_used
     = True`. Load error (lost file → reference reset; corrupted/mismatched
     artifact) → warning `kv_checkpoint_load_failed` → step 3;
  3. **fake prefill**: log `kv_prefill` → `KvCheckpointBank.create` (`.kvpt` + reference in
     the index) → `kv_checkpoint_created = True`.
  `kv_checkpoint_used` and `kv_checkpoint_created` are independent and both may be `True` in a single
  turn (some chunks loaded from existing checkpoints, some created for the first time).
  `TurnOutput.kv_checkpoint_used`, `TurnOutput.kv_checkpoint_created` reflect this; the log
  `turn_completed` does too. With `kv_checkpoints_enabled=False` (or `kv_checkpoint_bank=None`)
  the KV steps are skipped. Slice tokens are still read from the capsule (or from the
  prefetched capsule in RAM); loaded checkpoints are the working set of the turn (there is no
  persistent KV-RAM cache in Phase 4; preloaded ones live in `PrefetchCache`).
* Settings: `kv_checkpoints_enabled=True`, `kv_n_layers=2`, `kv_n_heads=4`, `kv_d_kv=64`,
  `kv_dtype=float32` (allowed: `float32`/`float16`/`bfloat16`; env override
  `CAPSULE_MEMORY_KV_DTYPE`), `kv_dir = data_dir / "kv"`.
* CLI `kv`: `python -m capsule_memory.cli kv create <capsule_id|prefix> <chunk_id>
  [--dtype float32|float16|bfloat16]` (finds the chunk's `token_range` in the capsule file's
  `CHUNK_TABLE`; `--dtype` optional, default from `Settings.kv_dtype`; an existing
  checkpoint → error, a lost file with a live reference → recreated; prints `dtype=...`),
  `kv show <capsule_id|prefix> <chunk_id>` (index reference, header/meta including
  `dtype=...`, `content_hash`, file, layer table;
  lost/corrupted file → `error:` exit code 1), `kv delete <capsule_id|prefix>` (all checkpoints
  of the capsule: references + `.kvpt` files), `kv delete-chunk <capsule_id|prefix>
  <chunk_id>` (one chunk's reference + `.kvpt` file). `TODO(Post-prototype)`: real KV values.

### Prefetch: `Prefetcher` and `PrefetchCache` (`runtime/prefetch.py`, `cache/prefetch_cache.py`)

Replacement of the Phase 1–2 stub with a real trigger-based background prefetch.

* **`PrefetchCache`** — separate from `SliceCache`, thread-safe (internal `RLock`) LRU
  by `capsule_id`, bounded by `max_bytes` (`prefetch_cache_max_bytes`, default 256 MiB).
  Stores `PrefetchedEntry(capsule_id, capsule: Capsule | None, kv_checkpoints:
  tuple[KvCheckpoint, ...], size_bytes)` — **unpacked objects**, not `SlicePayload` and not
  raw bytes; `size_bytes` is the estimate from `estimate_prefetched_size` (tokens / matrix
  bytes in the checkpoint's dtype — 4 B float32, 2 B float16/bfloat16 — + metadata; the same
  function is used for `put` and `stats`). Methods: `get` (a hit promotes to MRU and
  updates `last_access`), `put(entry) -> tuple[UUID, ...]` (evicted ids; an entry
  larger than `max_bytes` is not cached — warning `prefetch_entry_too_large`, without evictions),
  `peek`, `invalidate`, `clear` (counters survive), `keys` (LRU → MRU), `last_access`,
  `stats() -> PrefetchCacheStats(entries, bytes, max_bytes, hits, misses, puts, evictions,
  lookups, hit_rate)`; injectable clock; `__len__`/`__contains__`/`__iter__`.
* **`Prefetcher(repository, prefetch_cache, *, reader=None, kv_reader=None, sync=False,
  clock=time.monotonic, max_queue=128)`** / `from_settings(repository, prefetch_cache,
  settings, *, sync=False, clock=...)`:
  * `schedule(capsule_ids: UUID | Iterable[UUID]) -> tuple[UUID, ...]` — returns the ids actually
    queued. Called in the executor thread: here too (via the repository)
    the immutable `_PrefetchJob` is resolved: if the capsule has KV references in the
    index — read all of its `.kvpt`; otherwise — read `.capsule`; for a missing/archived
    capsule / one without `file_path`, no job is created (`prefetch_skipped`); a capsule already in
    `PrefetchCache` is skipped (`stats().skipped_cached`); a duplicate in the
    queue/in progress is ignored; an overflowed queue → warning `prefetch_queue_full`,
    the `scheduled` counter is rolled back.
  * **Worker thread** (`threading.Thread(daemon=True, name="capsule-prefetcher")`) never
    touches SQLite (the repository connection is single-threaded): only `pread` + unpacking
    (`CapsuleReader.read_all` / `KvCheckpointReader.read_all`) and `PrefetchCache.put`
    (thread-safe). Errors (missing file, corrupted artifact, id mismatch) → warning
    `prefetch_file_failed` / `prefetch_failed`, the job is skipped, the thread does not crash.
    Prefetch **never does prefill** — only reading from disk into RAM.
  * `drain(timeout=None)` — wait for the queue to be processed (`TimeoutError` on timeout);
    `close(timeout=5.0)` — idempotent, first finishes the jobs already standing in the queue
    (sentinel at the end of the FIFO), then stops the thread; `scheduled_count`,
    `is_closed`, `prefetch_cache`, `sync`, `max_queue`, context manager.
  * `stats() -> PrefetcherStats(scheduled, completed, failed, skipped_cached,
    total_latency_seconds)`; properties `processed`, `avg_latency_seconds`.
  * **`sync=True`** — no thread: the job is executed immediately inside `schedule()`;
    fully deterministic (tests, integration scenario), `drain()` is a no-op. In asynchronous
    mode latency is wall-clock (`time.monotonic`), so in the deterministic demo
    only `scheduled/completed/failed` are printed.
* **What gets prefetched** (`TurnExecutor._prefetch_candidates`, called **after the turn**,
  after rotation and index update): anchors are the capsules touched by the turn (demand-loaded,
  `telemetry.touched`). Candidates:
  1. `SEQ_NEXT` — the next neighbor of the anchor (limit 1) — comes **first**;
  2. `SEMANTIC_KNN` — top-`prefetch_semantic_top_k` (default 2) outgoing edges
     `SEMANTIC_KNN` of the anchor with weight (cosine) `>= prefetch_min_score` (default 0.5), in
     descending weight order. Existing edges are used (no fresh ANN search is done; no
     edges — no candidates from KNN).
  The list is merged and deduplicated preserving order (SEQ_NEXT first).
  **There is no default outcome filter** (a change from Phase 1 behavior): in Phases 1–2
  only `confirmed`/`inferred` were prefetched, but then fresh `draft` capsules (the main
  target is the next capsule of the session) were not prefetched; prefetch is speculative loading into
  RAM, it is cheap. Only `archived` and missing capsules are excluded by default.
  **Phase 5 — `prefetch_skip_outcomes: tuple[str, ...] = ()`:** the setting is validated in
  `Settings` (only the 5 `Outcome` values, an unknown one → `ValueError`, duplicates
  are removed preserving order). The filter is applied to the **outcome of the target candidate** in
  `_prefetch_candidates` after the archived/missing check and **before** incrementing the
  `prefetch_semantic_top_k` counter (KNN slots are not spent on skipped targets; SEQ_NEXT is also
  filtered). **Anchors are not filtered**: a capsule with an outcome from the list may remain
  an anchor and produce candidates for neighbors. `prefetch_requested` logs
  `skipped_by_outcome` — the number of distinct targets skipped by the filter (if after filtering
  no candidates remain but there were skips, the log is written with `candidates=0, scheduled=[]`).
  The empty tuple (default) preserves Phase 4 behavior. `TurnOutput.prefetched` — the ids actually
  queued in this turn (already cached ones are skipped).
* **Demand load and PrefetchCache** (`TurnExecutor`): before slice plans for a routed capsule,
  `_consume_prefetched(capsule_id)` is called: `PrefetchCache.get` → on a hit the entry is
  **invalidated** (not to occupy twice) and `prefetch_hit=True` (turn flag
  `TurnOutput.prefetch_hit`, log `prefetch_consumed`). If the entry contains an unpacked
  `Capsule` — slice tokens are read from it (`_load_slice(prefetched_capsule=...)`, log
  `slice_from_prefetch`, without `mock_prefill`/`read_chunk_tokens`/`read_chunk_table`); if
  `KvCheckpoint`s are present — they are used by step 1 of the KV policy above (log
  `kv_checkpoint_from_prefetch`). An entry with KV checkpoints contains no capsule tokens:
  on a SliceCache miss, slices are read as usual (chunk table + tokens), KV layers — from RAM.
* Config: `prefetch_enabled=True`, `prefetch_queue_size=128`, `prefetch_min_score=0.5`,
  `prefetch_semantic_top_k=2`, `prefetch_cache_max_bytes=268435456` (256 MiB),
  `prefetch_skip_outcomes=()` (Phase 5).
  `TurnExecutor(..., prefetcher=None, prefetch_cache=None, kv_checkpoint_bank=None)`:
  `prefetch_cache` is created by the executor itself (if not passed), `prefetcher` — from settings when
  `prefetch_enabled` (or injected; an injected one belongs to the caller and is not
  closed by the executor), `kv_checkpoint_bank` — `KvCheckpointBank.from_settings` when
  `kv_checkpoints_enabled` (or injected). Executor properties: `prefetch_cache`,
  `kv_checkpoint_bank`, `prefetcher`. `TODO(Post-prototype)`: smarter prefetch scheduling
  (priorities/aging, predictive triggers).

## Sliding buffer (`buffer/sliding.py`) — unchanged in Phase 4

`SlidingBuffer(max_tokens)` — a list of `Segment(kind, tokens, text, provenance)`
(`USER`/`ANSWER`/`SLICE`, `SegmentProvenance(source_capsule_id, slice_range, reason)`).
`should_rotate()` when `total_tokens >= max_tokens`. `rotate(capsule_id)` returns
`RotationResult(rotated, retained, retention, rotated_ranges)`: all content goes into
the capsule, exactly one last turn remains in the buffer with provenance
`reason="rotation_carry"` onto the new capsule: `LAST_TURN` (the last `USER` and everything after
it, if the sum is below the threshold), `LAST_USER_ONLY` (only the last `USER`, if the turn is still
≥ the threshold), `EMPTY` (no `USER`). Slice provenance reasons are now `ann_chunk` /
`fallback_tail`, carried segments — `rotation_carry`.
`TODO(Post-prototype)`: smarter capsule boundary semantics (currently only a token threshold).

## Single-turn pipeline (`runtime/executor.py`)

```
TurnInput(text, group_id=None, adapter_ids=(), agent_id=None)
  ├─ group_id validation (if set): resolve_nsi_entry -> active entry_id; error -> turn
  │  is not executed (state unchanged)
  ├─ AdapterRouter.route_decision: explicit adapter_ids (list order, dedup, validation
  │  against the DB) > agent_id (resolve active agent) > semantics (embedder.embed(text) ->
  │  find_similar_adapters(top_k, min_score); scores) > none; error -> turn not executed
  ├─ Outcome (observation): tick of expired windows -> observe(text): +1 turn for open windows,
  │  signal -> confirmed/inferred/unknown/failed; persist to SQLite
  ├─ user tokens (FakeEncoder.encode) -> USER segment into the buffer
  ├─ adapters (fake): _apply_adapters -> record_adapter_access + log adapter_applied;
  │     trace += adapter_applied (after user); TurnOutput.applied_adapters, routing_source
  ├─ 1. Router: last capsule of the session (1.0, "history") + ANN top-k ("ann", text
  │     space) + neighbors of hits by SEMANTIC_KNN ("semantic_knn", 0.5*score); archived
  │     excluded; stale and draft are visible; top router_top_k; with
  │     outcome_aware_routing=True failed capsules are excluded on all paths and
  │     confirmed/inferred win score ties over draft/unknown (then capsule_id)
  ├─ 2. Demand load (for each routed capsule): PrefetchCache.get -> on a hit the entry
  │     is invalidated and prefetch_hit=True (slice tokens are taken from the unpacked
  │     Capsule in the entry, if present); KV checkpoints for chunks actually read
  │     by the slices: from a prefetched KvCheckpoint -> index + pread .kvpt -> fake prefill +
  │     create (.kvpt + reference), flags kv_checkpoint_used / kv_checkpoint_created;
  │     chunk-ANN for this capsule (top_k, min_score) with hash query
  │     embed_tokens(encode(text)) -> slice chunks; otherwise fallback tail; mock prefill
  │     (log) + reading only the needed chunks from disk (partial read; the chunk table
  │     is read once per demand load)
  ├─ 3. Provenance: each slice -> SLICE segment with SegmentProvenance(..., reason
  │     ann_chunk|fallback_tail); PROVENANCE edges persisted at rotation
  ├─ 4. Cache: get -> HIT/miss; miss -> put; pin; _sync_pins keeps only slices pinned
  │     that the buffer references
  ├─ 6. Inference step (FakeLLMBackend default; Ollama opt-in): generate(text, context=
  │     history/retrieved capsule text, context_tokens=buffer tokens, warnings=only for
  │     real backend with include_provenance_in_context=True and non-empty) -> ANSWER segment;
  │     answer_tokens = FakeEncoder.encode(answer) (configured tokenizer: hash by default,
  │     real tokenizer opt-in #16; chunk ANN vectors still stay hash-space);
  │     trace += user + adapter_applied + tool_call(memory.demand_load, with selection)
  │     + [llm_generated for real backend] + assistant
  ├─ 7. Rotation: when should_rotate() — draft capsule: one chunk per segment, payload (query,
  │     trace, answer), provenance_edges, adapter_ids (the applied stack), agent_id
  │     (resolved agent or None); nsi_version = nsi_current_version();
  │     create_capsule(group_id=...) (IN_GROUP -> active group or misc); file + index;
  │     register_draft in OutcomeTracker; the last turn remains in the buffer (rotation_carry)
  ├─ 8. Outcome: until the end of the window — draft; closure in step 0 of the next turn or in tick()
  ├─ 9. Index update: record_access for each routed capsule (access_count,
  │     attention_ema — real attention mass per slice when attention_backend != proxy,
  │     else proxy; capsule mean of slice masses; last_accessed_at, stale -> active ->
  │     TurnOutput.reactivated);
  │     edges are written in create_capsule (SEQ_NEXT/PREV, SEMANTIC_KNN, PROVENANCE,
  │     CHUNK_OF, IN_GROUP); after rotation — _sync_pins + evict_if_needed
  ├─ after the turn. Prefetch: anchors = touched capsules (not filtered by outcome); candidates =
  │     SEQ_NEXT (1) + SEMANTIC_KNN top-k (weight >= prefetch_min_score), SEQ_NEXT first,
  │     dedup; archived/missing excluded; targets with an outcome from
  │     prefetch_skip_outcomes are skipped before collecting top_k; prefetcher.schedule(...) ->
  │     prefetched; background thread (or sync=True) reads .kvpt / .capsule into PrefetchCache;
  │     log prefetch_requested(candidates, scheduled, skipped_by_outcome)
  └─ TurnOutput(..., slice_uses, evicted_keys, rotated_capsule_id, finalized, prefetched,
     reactivated, buffer_tokens, applied_adapters, kv_checkpoint_used,
     kv_checkpoint_created, prefetch_hit, routing_source="none", llm_backend="fake",
     llm_model=None, attention_source="proxy", attention_fallbacks=0)
```

`TurnExecutor.__init__` creates the writer/reader (dictionary validation), the repository (migration,
backfill of chunk/adapter embeddings, dim-mismatch check of capsules/chunks with a warning, ANN rebuild,
ownership of `Embedder`), checks `nsi_current_version()` — `NsiNotSeededError` when the DB is
empty; `FakeEncoder`, `AdapterRouter` and `OutcomeDetector` receive
`repository.embedder` (one embedder instance per executor); `OutcomeDetector` is built from
`Settings.outcome_anchors_path` / `outcome_semantic_min_score` / heuristic keywords (broken
YAML → `ValueError`, the repository is closed; missing file → warning
`outcome_anchors_unavailable`, heuristic only); creates `PrefetchCache`
(`prefetch_cache_max_bytes`, the executor's clock), with `prefetch_enabled` —
`Prefetcher.from_settings` (or takes the injected one, in which case it does not own it and does not close it),
with `kv_checkpoints_enabled` — `KvCheckpointBank.from_settings` (or an injected
`KvCheckpointLoader`). The answer backend is `FakeLLMBackend` by default; with
`llm_backend="ollama"` `create_llm_backend` builds `OllamaBackend` (`Settings.llm_*`) and
`check_available()` runs fail-fast (repository closed on error; no silent fake fallback);
an injected `llm_backend` is used as-is. `close()` stops its own prefetcher and closes the
repository.

## Outcome model (`runtime/outcome.py`, `runtime/outcome_detector.py`)

The observation window starts when a draft capsule is created and closes at the first of:
`outcome_window_turns` subsequent user turns **or** `outcome_window_seconds`
(3 turns / 300 s; in the demo 2 / 30 s). Until closure — `draft`. On closure: negative → `failed`;
otherwise positive → `confirmed`; otherwise, if there was at least one observed turn → `inferred`; otherwise
`unknown`. A turn after the window expires is not counted as an observation; the finalized outcome
is immutable, the final one is stored in SQLite (the capsule file keeps `draft`). The router sees `draft`.
Since issue #28, opt-in outcome-aware routing (`outcome_aware_routing=False` by default) makes
outcome visible to `_route()`: `failed` capsules are excluded from history, ANN hits and
`SEMANTIC_KNN` neighbors; `confirmed`/`inferred` win only score ties over `draft`/`unknown`
(sort key `(-score, outcome_priority, capsule_id)`); there is no numeric boost or band
priority, so a lower-score confirmed capsule does not outrank a more relevant draft. With the
flag enabled the ANN fetch window is widened to `max(top_k * 4, 16)` before filtering, so
failed hits do not starve the top-k. `archived` capsules are never routed. The default `False`
preserves the historical routing and demo numbers.
Since Phase 4, prefetch does not filter by outcome by default (see "Prefetch"): `draft` capsules are
the main targets of speculative loading; `archived`/missing are excluded; since Phase 5,
the target outcome filter is enabled by the `prefetch_skip_outcomes` setting (empty by default).

**Phase 6 + 0.8.0 — `OutcomeDetector` (`runtime/outcome_detector.py`) + `config/outcome_anchors.yaml`:**
* `OutcomeSignal = Literal["confirmed", "failed"]`, `SignalSource = Literal["heuristic",
  "semantic"] | None`; `OutcomeAnchors` (pydantic model: `positive: list[str]`,
  `negative: list[str]`, `min_score: float ∈ [-1, 1]` default 0.55, `min_margin >= 0`
  default 0.05; empty/whitespace-only strings and extra keys are forbidden).
* `load_outcome_anchors(path, *, default_min_score=0.55, default_min_margin=0.05) ->
  OutcomeAnchors | None`: file missing / `path=None` → `None` (the caller writes a warning);
  YAML `min_score` / `min_margin` take priority over `Settings.outcome_semantic_min_score` /
  `Settings.outcome_semantic_min_margin`, otherwise the Settings defaults apply; broken YAML,
  non-mapping, unknown keys, wrong types/values → `ValueError` (fail fast, no silent fallback).
* `OutcomeDetector(embedder, anchors, *, fallback_to_heuristic=True,
  positive_keywords=DEFAULT_POSITIVE_KEYWORDS, negative_keywords=DEFAULT_NEGATIVE_KEYWORDS)`:
  anchor embeddings are computed once in `__init__` (in memory); `detect(text) ->
  "confirmed"|"failed"|None` and `detect_with_source(text) -> (signal, source)`:
  1. **heuristic first** (if `fallback_to_heuristic`): `detect_signal` (substring keyword
     detector, case-insensitive, negative wins) → `confirmed`/`failed` with
     `source="heuristic"`; `Settings.outcome_positive_keywords`/`negative_keywords` are passed
     by the executor (custom lists work as before); heuristic keywords are unchanged;
  2. otherwise, if `embedder is None`, the text is empty, or there are no anchors →
     `(None, None)`;
  3. **question/request guard** (`looks_like_question_or_request(text)`, constants
     `QUESTION_START_WORDS` / `QUESTION_PREFIXES` in code): guarded if stripped text ends
     with `?` / `？`, OR starts (case-insensitive, first word) with RU question words (`как`,
     `что`, `почему`, `зачем`, `где`, `когда`, `кто`, `какой`, `какая`, `какое`, `какие`,
     `сколько`), RU request imperatives (`расскажи`, `объясни`, `напиши`, `помоги`, `покажи`,
     `сделай`, `найди`, `переведи`, `посчитай`, `сравни`), EN question words (`how`, `what`,
     `why`, `where`, `when`, `who`, `which`, `can`, `could`, `is`, `are`, `do`, `does`, `did`,
     `will`, `would`, `should`), EN request imperatives (`tell`, `explain`, `write`, `help`,
     `show`, `make`, `find`, `translate`, `calculate`, `compare`), or the prefixes `можно ли`
     / `есть ли`. Guarded text → `(None, None)`; the query is not embedded. The heuristic runs
     before the guard, so «спасибо, всё верно?» stays `confirmed/heuristic` and
     «переделай, как в прошлый раз» stays `failed/heuristic`. `TODO(Post-prototype)`: move
     guard lists to YAML / calibrate them per model and domain;
  4. `query = embedder.embed(text)`, cosine with every positive/negative anchor (vector
     lengths must match), `max_pos` / `max_neg`; a missing side counts as `-1.0`;
  5. **margin-based semantic decision**: `confirmed` iff `max_pos >= min_score` and
     `max_pos - max_neg >= min_margin`; `failed` iff `max_neg >= min_score` and
     `max_neg - max_pos >= min_margin`; otherwise `(None, None)`. `source="semantic"` only
     when a signal is returned. Negative wins an exact tie only when `min_margin == 0`
     (backward compatibility); with the default 0.05 near-ties are `None`.
  `last_source` — source of the last call; on hash, an exact anchor phrase gives cosine 1.0
  (reproducible), irrelevant text ≈ 0.
* **Intentional behavior change (0.8.0):** semantic conflicts/near-ties now return `None`
  instead of `failed`/`confirmed`, and questions/new requests bypass the semantic path after
  the heuristic. Rationale: a false outcome is worse than a miss because outcomes drive
  prefetch and capsule metadata. `min_score` default 0.55 and heuristic keywords are unchanged.
  Known limitation: anchors/thresholds/guard lists are generic; real models can still yield
  false positives on unusual non-question text. `TODO(Post-prototype)`: calibrate anchors,
  `min_score`, `min_margin` and guard lists per model/domain (optionally configurable in YAML).
* `OutcomeTracker.__init__(..., outcome_detector=None)`: `None` — the previous behavior
  (only `detect_signal`); with the detector, `signal_for` calls `detect_with_source`, maps
  `confirmed → Signal.POSITIVE`, `failed → Signal.NEGATIVE`; property `last_signal_source`
  (`"heuristic"`/`"semantic"`/`None`). `TurnExecutor` always creates the detector
  (`OutcomeDetector(repository.embedder, anchors, fallback_to_heuristic=True,
  positive_keywords=..., negative_keywords=...)`) and passes it to the tracker;
  `turn_completed` logs `outcome_signal_source=self._tracker.last_signal_source`.
  `Missing anchors file` → warning `outcome_anchors_unavailable` (`path`, `min_score`,
  `min_margin`, `fallback="heuristic"`), empty anchors (semantics disabled), the heuristic
  works; with `embedder=None` and empty anchors, `detect` → `None` (window yields
  `inferred`/`unknown`).
* The Phase 6 demo shows `detect_with_source` on «спасибо, всё верно» (heuristic),
  «хорошо»/«заново» (semantic on hash anchors), «как сварить борщ» (None; guard).
## Configuration (`config.py`)

`Settings(BaseSettings)`, prefix `CAPSULE_MEMORY_`, `.env`. Key parameters:
`data_dir`, `zstd_dict_path` + `zstd_level`, `model_id`/`tokenizer_id`/`nsi_version`
(legacy value for manual capsules)/`vocab_size`/`embedding_dim`/`tokenizer_backend`
(`hash` default, `llama_cpp`, `transformers`)/`tokenizer_model` (optional real tokenizer
model or GGUF path), `ann_backend` + HNSW
parameters, `router_top_k`, `semantic_knn_k` (≤ 6), `slice_top_k=3`, `slice_min_score=0.5`,
`slice_fallback_tokens=512`, `buffer_max_tokens`, `cache_capacity_bytes`,
`cache_high_watermark=0.9`, `cache_low_watermark=0.7`, `eviction_w_recency=0.4`,
`eviction_w_access=0.3`, `eviction_w_attn=0.3`, `eviction_tau_seconds=3600`,
`attention_ema_alpha=0.3`, `attention_backend` (`proxy` default, `transformers`,
`llama_cpp` TODO)/`attention_model` (optional Hugging Face causal-LM id; must match
`tokenizer_model` with `tokenizer_backend="transformers"`), `outcome_window_turns=3`,
`outcome_window_seconds=300`,
`outcome_positive_keywords`/`outcome_negative_keywords`, `stale_after_days=30.0`,
`nsi_seed_path=config/nsi_seed.yaml`, `prefetch_enabled`, `prefetch_queue_size`,
`log_level`, `log_json`. The Phase 1 `slice_max_tokens` field has been removed. Phase 3:
`adapter_rank=8`, `adapter_alpha=8.0`, `adapter_d_model=64`,
`adapter_target_modules=("q_proj","v_proj")`, `adapter_dtype=float32` (allowed:
`float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_ADAPTER_DTYPE`),
`adapter_cache_max_adapters=32`, `adapter_seed_path=config/adapter_seed.yaml`,
the `adapters_dir` property (`data_dir/adapters`). Phase 4: `adapter_stale_after_days=30.0`,
`kv_checkpoints_enabled=True`, `kv_d_kv=64`, `kv_n_layers=2`, `kv_n_heads=4`,
`kv_dtype=float32` (allowed: `float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_KV_DTYPE`),
`kv_dir = data_dir/"kv"`, `prefetch_min_score=0.5`,
`prefetch_semantic_top_k=2`, `prefetch_cache_max_bytes=268435456` (256 MiB).
Phase 5: `embed_backend: Literal["hash", "fastembed"] = "hash"`,
`fastembed_model="BAAI/bge-small-en-v1.5"` (non-empty string), `adapter_router_top_k=2`
(≥ 1), `adapter_router_min_score=0.5` (∈ [-1, 1]), `prefetch_skip_outcomes: tuple[str,
...] = ()` (validator: only `Outcome` values, unknown ones → error, duplicates
are removed preserving order; `SKIPPABLE_OUTCOMES` is a frozenset of values).
The `fastembed>=0.3` package is an optional extra only (`uv sync --extra fastembed`);
no mandatory dependencies were added in Phase 5. `MULTILINGUAL_FASTEMBED_MODEL` is the
recommended RU + EN value for `fastembed_model` (the default above stays unchanged).
`embedding_dim` is the dimension of the
chunk/hash space; `embedder.dim` is that of the text space. Phase 6:
`outcome_anchors_path = Path("config/
outcome_anchors.yaml")`, `outcome_semantic_min_score: float = 0.55` (∈ [-1, 1]),
`outcome_semantic_min_margin: float = 0.05` (≥ 0); no mandatory dependencies were added
(PyYAML is already present). 0.8.0 adds the embedding metadata columns `embedding_model`
(capsules/chunks/adapters, nullable), `OutcomeAnchors.min_margin` and YAML
`min_margin` (YAML priority over Settings). 0.10.0 allows `float16` in
`adapter_dtype`/`kv_dtype` (defaults remain `float32`; unsupported values are rejected
by Pydantic enum validation); no new Settings keys were added. 0.11.0 adds opt-in LLM
generation settings: `llm_backend: Literal["fake", "ollama"] = "fake"`,
`llm_model="qwen2.5:1.5b-instruct"` (non-blank), `llm_base_url="http://localhost:11434"`
(http/https URL), `llm_n_ctx=4096` (≥ 1), `llm_max_tokens=512` (≥ 1),
`llm_temperature=0.0` (∈ [0, 2]), `llm_timeout_seconds=60.0` (> 0); existing defaults
are unchanged; env overrides use the `CAPSULE_MEMORY_*` prefix. `llama_cpp` adds
`llm_backend="llama_cpp"`, `llm_model_path: Path | None = None` (env
`CAPSULE_MEMORY_LLM_MODEL_PATH`), `llm_n_gpu_layers: int = 0` (`ge=-1`; env
`CAPSULE_MEMORY_LLM_N_GPU_LAYERS`) and optional extra `llama-cpp` (`llama-cpp-python>=0.3.0`;
no mandatory dependency). OpenCode Go adds
`llm_backend="opencode_go"`, `llm_opencode_base_url="https://opencode.ai/inference/go"`
(http/https URL; separate from Ollama's `llm_base_url` default), and reads the key from
`OPENCODE_API_KEY` only. Issue #28 adds
`outcome_aware_routing: bool = False` (env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`); the
default keeps historical routing. Issue #29 adds
`include_provenance_in_context: bool = False` (env
`CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`); the default keeps prompts byte-for-byte
identical and fake behavior unchanged.

## Closed phases (brief)

| Milestone | Status |
|---|---|
| Phase 1: core/format (capsule v1), SQLite+ANN, SliceCache, buffer, mock pipeline, CLI/demo | **closed** |
| Phase 2: NSI (append-only versions, resolver, seed, IN_GROUP), GC TTL/archive/restore, provenance-dangling, chunk-ANN + fallback, CLI nsi/gc | **closed** |
| Phase 3: ADPT/LoRA bank, NSI agents, AGENT_USES, explicit > agent routing, AdapterCache, capsule meta | **closed** |
| Phase 4: KVPT/checkpoints (linked via the index), background prefetch + PrefetchCache, adapter GC, checked delete_capsule, CLI kv | **closed** |
| Phase 5: Embedder (hash/fastembed), two vector spaces, adapter ANN + semantic routing, `adapters.embedding` + migration 4→5, dangling/archive/strict cascades (direct), `prefetch_skip_outcomes`, CLI --cascade / adapter list --query, demo-semantic | **closed** |
| Phase 6: transitive `strict` (active/stale at any depth; archived is not a blocker — breaking change vs Phase 5), `embedding rebuild` + startup warnings, `OutcomeDetector` (heuristic → anchor semantic) + `config/outcome_anchors.yaml`, demo blocks, final TODO cleanup | **closed (v0.6.0, prototype closed)** |

### TODO(Post-prototype): intentionally outside the prototype (with justifications)

All phase-numbered markers in code/docs have been cleaned up (grep by the phase-number
pattern in `src`, `tests`, `scripts`, `*.md` → **0**); only `TODO(Post-prototype)` markers
with the justifications below remain.

| Item | Justification (why not in the prototype) | Where |
|---|---|---|
| Semantic capsule boundary detector | Capsule boundaries are the token threshold of `SlidingBuffer`; semantic segmentation requires a real LLM/trainable classifier and noticeably complicates determinism; `rotate_on_confirmed` was not added | `buffer/sliding.py`, `runtime/executor.py::_rotate` |
| NSI auto-clustering | NSI is a manual append-only dictionary with seed/CLI/resolver; auto-clustering requires an ML model and merge/rename policies, not needed to validate the mechanics of groups/agents | `nsi/` (TODO in docs) |
| `transformers` and native state files | Optional `llama_cpp` GGUF backend is implemented (#20); `transformers` remains post-prototype. Persistent native llama.cpp state (`state_save_file`/`state_load_file`, versioned model/context checks) is tracked in [#38](https://github.com/AL0R0T0M/capsule-memory/issues/38) | `runtime/llm.py`, `runtime/llm_llama_cpp.py` |
| Reproducible Ollama generation (`llm_seed`) ([#33](https://github.com/AL0R0T0M/capsule-memory/issues/33)) | `OllamaBackend` does not expose a seed option; repeats estimate sampling variability but cannot be reproduced exactly. Needs an optional `llm_seed` setting, `/api/generate` plumbing and benchmark/CLI flags; default behavior stays unchanged | `config.py`, `runtime/llm_ollama.py`, `runtime/llm.py`, `benchmarks2/run.py` |
| MoE | Not related to capsule memory mechanics; requires a real MoE model and expert router | — |
| Real attention for `attention_ema` ([#14](https://github.com/AL0R0T0M/capsule-memory/issues/14)) | Post-prototype: opt-in `AttentionProvider` (`proxy` default, `transformers` with `output_attentions=True` + matching real tokenizer) updates slice/capsule `attention_ema` from attention mass; `llama_cpp` attention is TODO (API exposes no attention weights); API models (`opencode_go`/`ollama`) stay on proxy; raw last-token attention, not rollout (issue #14 stays open until promotion) | `core/attention.py`, `cache/slice_cache.py`, `cache/eviction.py`, `runtime/executor.py` |
| Real KV for other backends / per-layer K/V ([#13](https://github.com/AL0R0T0M/capsule-memory/issues/13)) | Opt-in KVPT v2 real state for `llama_cpp` is implemented on the `post-prototype` branch (`2.0.0.dev0`; same-prefix only, in-memory state; v1 fake remains the default). Real per-layer K/V for `transformers`, native llama.cpp state files (#38) and promotion to `main` remain post-prototype | `core/kv_checkpoint.py`, `format/kv_checkpoint.py`, `runtime/llm_llama_cpp.py`, `runtime/kv_checkpoint_bank.py`, `runtime/executor.py` |
| `kv_checkpoint_ref` in `CHUNK_TABLE` (capsule format v2) | The "chunk → KV checkpoint" link works fully through the index (`chunks.kv_checkpoint_path`, source of truth); changing capsule format v1 was not required | `format/kv_checkpoint.py`, `format/header.py` |
| HTTP/API, Docker, k8s, distribution, Postgres/Redis/Celery/Kafka | The prototype is single-process SQLite + files; operational plumbing/scaling is outside the prototype's task | — |
| Encryption (`enc_id=0x00` reserved) | Removed in Phase 1 as out of scope; any other value → `UnsupportedFeatureError` | `format/header.py` |
| JWT passports | Removed in Phase 1 as out of scope | — |
| Real LoRA composition (`W + Σ (alpha_i/rank_i)·B_i·A_i`), real adapter training/weights ([#15](https://github.com/AL0R0T0M/capsule-memory/issues/15)) | In the prototype, the ADPT structure/bank/routing/GC are validated on fake matrices; real weights and composition require a real model and trainer | `core/adapter.py`, `runtime/executor.py::_apply_adapters` |
| Real LLM tokenizer/encoder for the chunk/hash space ([#16](https://github.com/AL0R0T0M/capsule-memory/issues/16)) | Post-prototype: opt-in `TokenizerBackend` (`hash` default, `llama_cpp`, `transformers`) is implemented for `encode`/`decode`/`answer_tokens`/`tokenizer_id`/`tokenizer_backend` META; chunk embeddings/chunk ANN still use feature-hashed token ids (`embed_tokens`, `embedding_dim`) and real chunk ANN/encoder remains a separate follow-up (issue #16 stays open until promotion) | `core/tokenizer.py`, `runtime/executor.py`, `core/embedding.py`, `index/ann.py` |
| Model weights/revision not tracked in embedding metadata | 0.8.0 stores only the configured `model_name` string; a changed model under the same name, a custom embedder with an inaccurate name, or a model updated in place is not detected | `index/sqlite_store.py`, `core/embedding.py` |
| Per-model/domain calibration of outcome anchors and thresholds | 0.8.0 adds the question/request guard and margin-based semantics, but `min_score=0.55`, `min_margin=0.05`, anchors and guard lists are generic; real models still need tuning per model/domain (guard lists could move to YAML) | `runtime/outcome_detector.py`, `config/outcome_anchors.yaml` |
| Chunks without a `.capsule` file | The DB stores only `token_start/token_end` and the BLOB, tokens are in `.capsule`; without the file the chunk cannot be recomputed (skip + warning) | `index/repository.py` (`rebuild_embeddings`) |
| Smarter prefetch planning (priorities/aging, predictive triggers) | Triggered SEQ_NEXT + SEMANTIC_KNN top-k with `prefetch_skip_outcomes` is sufficient to validate background prefetch/PrefetchCache | `runtime/prefetch.py` |
| Adapter `rename` | `name` is part of `content_hash` and `adapters.embedding`; renaming = a new artifact, not needed for the prototype | `runtime/adapter_bank.py` |
| Background GC run | Clocks are injected, GC is launched explicitly (`gc run` / `run()`); a background scheduler/threading is not needed for TTL/transition mechanics | `gc/gc.py` |
| Migration of Phase 1 capsules to the current NSI group | Fallback to `misc` + audit works; an explicit migration script was not required | `nsi/resolver.py` |
| Richer semantic outcome detector (LLM judgments) | Phase 6 provides heuristic + anchor-based cosine (hash/fastembed) with a threshold and negative priority; an LLM judge is outside the prototype | `runtime/outcome_detector.py` |
| Multi-signal outcome with provenance and temporal validity ([#17](https://github.com/AL0R0T0M/capsule-memory/issues/17)) | One `Outcome` enum from one signal does not record per-signal provenance/confidence (`task_success`, `answer_quality`, `evidence_quality`, `reproducibility`, `confidence`) or `last_verified_at` / `valid_until`; stale facts can look fresh | `runtime/outcome.py`, `runtime/outcome_detector.py`, `core/capsule.py`, `core/status.py`, `format/codec.py`, `index/schema.sql` |
| Trust boundary: provenance is not trust ([#18](https://github.com/AL0R0T0M/capsule-memory/issues/18)) | Provenance says where content came from, not that it is safe to follow; untrusted memory can carry prompt injection, stale instructions or cross-agent content; there is no trust label/filtering policy yet | `core/capsule.py`, `runtime/router.py`, `runtime/executor.py`, `runtime/prefetch.py`, new trust policy/audit module |
| Standalone core library extraction ([#21](https://github.com/AL0R0T0M/capsule-memory/issues/21)) | Capsules/format/graph/NSI/GC currently ship inside the full runtime/CLI/optional-embedding package; extraction is packaging/reuse work beyond the prototype | `core/`, `format/`, `index/`, `nsi/`, `gc/`, `pyproject.toml` |

Notes: `hnswlib` is an optional extra (no wheel for Windows/cp312), default is `faiss-cpu`,
`BruteForceIndex` is always available, auto-fallback `hnswlib → faiss → brute` (`index/ann.py`).

## What is intentionally not included in Phases 1–6 (prototype closed)

See the `TODO(Post-prototype)` table above: MoE, other real LLM backends, real
prefill/attention/KV, real LoRA weights/training/composition, real LLM
tokenizer/encoder for the chunk space, semantic capsule boundary detector, NSI auto-clustering, transitive
archival, background GC service, HTTP/API, Docker, k8s, distribution,
Postgres/Redis/Celery/Kafka, encryption, JWT passports.

## Testing

* `tests/unit/`:
  * `test_config.py`, `test_core.py`, `test_embedding.py` (feature hashing, round-trip
    `encode(decode(t)) == t`, partial overlap, empty bag), `embedding/test_embedder.py`
    (Phase 5: `HashEmbedder`, `FastEmbedder` with a fake `fastembed` module in `sys.modules`,
    `EmbedderUnavailableError` with hints for the missing package and wrapped model-load
    errors, `create_embedder`, `adapter_embedding_text`, `MULTILINGUAL_FASTEMBED_MODEL`, slow
    real-package test), `embedding/test_multilingual_fastembed.py` (slow: real multilingual
    model, RU/EN dim consistency and relative cross-lingual cosine; skipped without fastembed
    or a loadable model), `test_format.py` (unit +
    hypothesis: writer→reader roundtrip, partial read with corrupted other sections,
    broken CRCs, unknown version, empty chunks, truncated, varint, msgpack),
    `test_ann.py` (all backends + `ChunkAnnIndex` + fake hnswlib), `test_index_store.py`,
    `test_repository.py`, `test_cache.py` (invariants under random operations),
    `test_buffer.py`, `test_outcome.py`, `test_demo.py` (Phase 5/6 demos: NSI with agents,
    LoRA bank, routing and a stack of 2, `AdapterCache` 7 hits / 3 misses, capsule meta from
    files, `routing_source` per turn, semantic block `demo-semantic` (hash warning,
    score 1.0, fastembed branch with a fake module), KV checkpoints `checkpoint_used/created` per
    turn, `PrefetchCache` 15 hits / 6 misses (71.4%, 5 entries, 185714 B) and `Prefetcher`
    scheduled/completed=20 due to `prefetch_skip_outcomes=("failed",)`, adapter GC,
    `delete-capsule --cascade archive` on D0/D1, determinism; Phase 6 blocks:
    outcome detector, strict chain, embedding rebuild on a mini-DB + no-op, fastembed branch
    with a fake module and `outcome_signal_source`);
  * `adapter/` (Phase 3): `test_adapter_core.py` (deterministic generation of fake matrices,
    shapes/ranges/float32, `content_hash` includes `name` and does not include id/created_at/
    agents/nsi_version, model validation; 0.10.0: float16 generation/quantization/overflow,
    pack/unpack widths, hardcoded float32/float16 content-hash regressions),
    `test_adapter_format.py` (ADPT: header, roundtrip hypothesis with all three dtypes,
    layout/offsets, partial read with corrupted other sections, CRC, truncated, corrupted
    chunks/table, dictionary, meta codec, atomic write; 0.10.0: float16 widths/raw-hash
    before unpack/legacy float32 roundtrip),
    `test_adapter_cache.py` (LRU, eviction, replacement, invariants under random
    operations);
  * `test_bfloat16.py`: exact double-to-bfloat16 rounding, all finite encodings, overflow,
    signed zeros, subnormals, raw hash regressions; compact-dtype format and CLI tests
    also cover bfloat16.
  * `kv_checkpoint/` (Phase 4): `test_kv_core.py` (deterministic fake layers
    `(n_tokens × d_kv)`, float32/range, `content_hash` without id/created_at and with
    hyperparameters/layers, validation of `KvCheckpointMeta`/`KvCheckpoint`, pack/unpack;
    0.10.0: float16 generation/coercion/overflow, unchanged float32 seed/hash regression),
    `test_kv_format.py` (KVPT: 40 B header, roundtrip hypothesis plain/dict with all three
    dtypes, layout/offsets, `read_layer` without reading other layers, CRC,
    magic/version/truncated, corrupted table/layers, count vs `n_layers`, `content_hash`
    mismatch, meta codec, atomic write, `from_dict_path`; 0.10.0: float16 widths/raw-hash
    before unpack/legacy float32 roundtrip);
  * `cache/` (Phase 4): `test_prefetch_cache.py` — LRU by bytes, `max_bytes`, replacement,
    oversized entry not cached, `invalidate`/`clear` (counters live on), injectable
    clocks, invariants under random operations (hypothesis), thread safety
    (multiple threads);
  * `nsi/`: models, store (append-only, immutability of old snapshots, rename/merge/split/
    deprecate, conflicts), resolver (chains, `split`/`deprecated` terminals, fallback on
    a string/unknown version, missing record, `A->B->A` cycle, chain > 32,
    `merged` to a nonexistent record / to split, `misc` missing/corrupted, audit logs,
    `resolve_for_assignment`), seed (file validation, idempotency, does not overwrite
    changes, adds only missing ids, script `seed_nsi.py`); `test_nsi_agents.py`
    (Phase 3: `entry_kind`, agents, `NsiKindMismatchError`, merge/split of one kind only,
    `resolve_for_assignment(expected_kind=...)`, migration of the Phase 2 NSI table);
  * `index/`: `IN_GROUP` and default `misc`, `nsi_current_version`, `resolve_group` with
    a redirect chain and fallback, chunk embeddings and `find_similar_chunks` (top-k,
    `capsule_id`, `min_score`, archived, batches), `dangling_provenance` (active/stale/
    archived/missing/corrupted metadata), `record_access` (`stale->active`, archived does not
    resurrect, `last_accessed_at`), Phase 1 DB migration (columns, rebuilding `edges`,
    backfilling chunk embeddings from files and searching old chunks; skipping backfill
    without a dictionary/file); `test_index_phase3.py` (Phase 3: adapter CRUD, `AGENT_USES`,
    `record_adapter_access`, `adapter_ids`/`agent_id` mirror, agent rejection in
    `resolve_group`, Phase 2 → 3 DB migration and the Phase 1 → 3 chain); `test_index_phase4.py`
    (Phase 4: `set/get/clear_chunk_kv_checkpoint`, `list_kv_checkpoints`,
    `record_adapter_access` `stale → active`/archived does not resurrect, `live_provenance_sources`,
    `delete_capsule` preserving archived PROVENANCE and dangling on missing source, ANN
    cleanup, Phase 3 → 4 DB migration and the Phase 1 → 4 chain); `test_index_phase5.py` (Phase 5:
    migration 4→5, adapter backfill/rebuild, adapter ANN, skipping incompatible vectors,
    dangling/archive/strict cascades, updated for Phase 6 strict);
    `test_embedding_metadata.py` (0.8.0: `embedding_model` schema/migration from 0.7.0,
    NULL-model warnings, same-dim model switch A/B + hash→fastembed, ANN exclusion, rebuild
    fills metadata, chunks always `"hash"`, store validation),
    `test_index_archive_transitive.py` (0.9.0: `archive_transitive` — all-active chain,
    archived on the path untouched with the same `updated_at`, active above archived,
    branching + stale, cycle, no dependents, missing target, unknown cascade,
    `keep_provenance_sources`, `dangling`/`archive`/`strict` regression, rollback on
    delete failure),
    `test_index_phase6.py` (Phase 6: `provenance_dependents(recursive=True)` /
    `provenance_dependents_transitive` — chain, branching, cycle, empty result; strict
    transitively blocks active/stale and passes archived-only; dangling/archive are
    direct; startup warning for capsules/chunks against `embedder.dim`/`embedding_dim`,
    absence of auto-recomputation; rebuild --all/by scope, ANN after rebuild, idempotency (0/0/0),
    fallback summary→query, skips without file/text, adapters auto-healed → 0,
    `adapters-only` fixes a corrupted BLOB with the repository open);
  * `gc/`: TTL and boundary, `mark_stale`/`archive`/`restore`, `stale -> active` on access,
    archival audit with a list of edges, absence of cascade, transition errors; `test_gc_phase4.py`
    (Phase 4: `run()` over capsules and adapters, independent `adapter_stale_after_days`,
    `mark_adapter_stale`/`archive_adapter`/`restore_adapter`, `GcAdapterNotFoundError`,
    `delete_capsule`: live/`stale` dependents block (`GcTransitionError` with id),
    archived dependents do not block and remain dangling with `source_content_status=None`,
    `.kvpt` files/glob orphans, `PrefetchCache.invalidate`, unlink error → warning);
    `test_gc_phase5.py` (Phase 5: `dangling`/`archive`/`strict` cascades,
    `ProvenanceDependentsError` → `GcTransitionError`, `gc_cascade_archive` with
    `archived_ids`/`count`, invalidation of the target `PrefetchCache` and archived dependents,
    returning the list of archived, `now` by GC clocks, atomicity on delete failure,
    transitive dependents do not follow); `test_gc_phase6.py` (Phase 6: strict on the chain
    A←B←C — reports all active; B archived/C active → blocks C; B active/C archived →
    blocks B; all archived → strict passes and leaves dangling; mixed statuses on the
    chain; audit `gc_delete_strict_blocked`; dangling/archive remain direct and
    do not touch the PrefetchCache of transitive ones); `test_gc_archive_transitive.py`
    (0.9.0: chain, archived on the path traversed but untouched, active above archived,
    branching + stale, cycle, no dependents/archived-only, missing target, audit
    `gc_cascade_archive` with the full list, PrefetchCache invalidation for target and
    all reachable dependents, `keep_provenance_sources` preserves edges without
    exempting archiving);
  * `runtime/`: `FakeEncoder.decode/embed`, fail-fast without NSI, ANN slices by chunks
    (`slice_top_k`, `slice_min_score`, partial token overlap), fallback tail,
    isolation of chunks from different capsules, cache hits of ANN slices, `nsi_version` + `IN_GROUP` on
    rotation, `group_id` with merge resolution, `group_id` without rotation (log), rejection of
    an invalid group without side effects, `stale -> active` (`reactivated`), archived
    is not routed; `test_adapter_router.py` (routing: explicit ids preserving order
    and dedup, `agent_id` by name, explicit + `agent_id` context, errors/validation order,
    `AdapterBank` create/load/delete), `test_executor_phase3.py` (fake stack,
    trace/logs/`applied_adapters`, capsule meta, turn rollback without side effects,
    adapter deletion, cache eviction), `test_adapter_seed.py` (seed file, idempotency,
    `scripts/seed_adapters.py`); Phase 4: `test_kv_checkpoint_bank.py` (create/load/
    load_layer/delete/exists, overwrite, unknown chunk without an orphan file, lost file →
    warning + link reset + `KvCheckpointNotFoundError`, corrupt → `FormatError`,
    identity mismatch), `test_prefetcher.py` (`sync=True` and background thread, `schedule`
    UUID/iterable, dedupe, `drain`/timeout, `close` with queue draining and idempotency,
    `prefetch_queue_full`, skipping archived/missing/cached, file errors → warning + skip,
    oversized → failed, `PrefetcherStats`/latency with injectable clocks),
    `test_executor_phase4.py` (KV: creation → repeated loading → lost/corrupted file
    (both flags independent); prefetch-hit of the capsule and KV from RAM without reading chunks;
    prefetch candidates: SEQ_NEXT first, SEMANTIC_KNN top-2 by weight ≥ threshold, dedup,
    archived/missing/below-threshold excluded), `test_adapter_router.py` (Phase 4: archived explicitly →
    `AdapterArchivedError`, agent routing skips with `adapter_archived_skipped`, stale
    is routed and comes alive on access); Phase 5: `test_adapter_bank_phase5.py`
    (embedding `name role` via `repository.embedder`, one call per create, embedder failure
    leaves no artifact/row, deletion from ANN, text dim ≠ chunk dim),
    `test_adapter_router_phase5.py` (semantics on hash: exact match → score 1.0,
    irrelevant query → `source="none"` without random hits, empty query without calling the
    embedder, priority explicit > agent > semantic > none, scores, top_k/min_score,
    archived skip in ANN, stale participates, `semantic_routing_no_hits` with query truncation,
    `embedder=None` disables semantics, constructor validation),
    `test_executor_phase5.py` (`FakeEncoder` with an injectable embedder and hash
    `embed_tokens`, fastembed-like backend: capsules in the text space, slices
    `ANN_CHUNK`/`FALLBACK` in the hash space; `routing_source` for semantic/explicit/
    agent/none + capsule meta; `prefetch_skip_outcomes` filters targets before `top_k`, the anchor is not
    filtered, `skipped_by_outcome` in the log, empty list = Phase 4 behavior); Phase 6:
    `test_outcome_detector.py` (heuristic-first, question/request guard RU+EN with helper and
    heuristic priority, margin-based positive/negative/none, conflict → None with margin 0.05
    and negative-wins at min_margin=0, threshold/min_score/margin boundaries, one-sided/empty
    anchors, `fallback_to_heuristic=False`, `embedder=None` → heuristic-only, hash exact anchor
    reproducible, fastembed via `importorskip`, `detect_with_source`/`last_source`,
    `OutcomeAnchors` validation, YAML loader: `min_score`/`min_margin` priority, Settings
    defaults, missing file → None, broken YAML/wrong types/unknown keys → `ValueError`;
    tracker with/without detector, signal mapping, `last_signal_source`),
    `test_executor_phase6.py` (executor creates the
    detector from anchors YAML, semantic confirms the draft on «хорошо», negative
    «заново» → failed, heuristic «спасибо» → confirmed, `turn_completed.outcome_signal_source`;
    missing file → warning `outcome_anchors_unavailable` and
    heuristic; broken YAML → `ValueError` + repository closed; custom keywords from
    Settings);
  * `cli/`: `nsi list/history/add/rename/merge/split/deprecate/resolve` (including chains,
    split terminal, fallback, id prefixes, errors, `--kind`), `gc run/mark-stale/archive/
    restore` (including dangling output and errors), `gc delete-capsule` (Phase 5:
    `--cascade dangling|archive|archive_transitive|strict`, printing the list of
    archived, errors, wrong enum; `archive_transitive` chain + empty case),
    `gc mark-adapter-stale/archive-adapter/restore-adapter`, `adapter create/list/
    show/delete` (including id prefixes, errors, missing file; Phase 5:
    `list --with-scores --query TEXT` — ranking, scores, `archived adapters skipped`,
    empty query, empty index, help), `kv create/show/delete` (`test_kv_cli.py`:
    creation with `token_range` lookup in `CHUNK_TABLE`, repeat → error, lost file →
    shows "missing" and re-creation, corrupt/missing capsule file → errors),
    `embedding rebuild` (`test_embedding_cli.py`: `--all` by default after a dim change,
    capsules/chunks/adapters counters + skipped, `--capsules-only`/`--chunks-only`/
    `--adapters-only` (adapters auto-healed on open → 0), repeated run — no-op and
    `nothing to rebuild`, empty DB, conflicting flags → exit 1, `fastembed` without the package →
    exit 1 with a hint, help), `python -m capsule_memory.cli
    [.nsi|.gc|.adapter|.kv|.embedding] --help`; 0.10.0: `adapter create --dtype float16`,
    `kv create --dtype float16`, `show` prints dtype, invalid dtype enum → exit 2, env
    defaults; bank/index float16 tests (`test_adapter_router.py`,
    `test_kv_checkpoint_bank.py`, `test_index_phase3.py`); `test_prefetch_cache.py`
    dtype-aware KV size; `test_config.py` float16 validation/env override; 0.11.0:
    `test_llm.py` (FakeLLMBackend == FakeEncoder.generate, prompt builder, factory),
    `test_llm_ollama.py` (HTTP `/api/generate`/`/api/tags`, errors/hints, default urllib
    transport), `test_llm_meta.py` (optional `llm_model` META round-trip/old docs/bad
    types), `test_executor_llm.py` (fake regression, mock real backend answer/trace/meta/
    hash tokens/context, fail-fast + no fallback), `test_llm_cli.py` (`llm status`/
    `generate`, env, errors); slow Ollama tests in `tests/integration/test_llm_slow.py`.
* `tests/integration/test_turn_executor.py` — Phase 1 end-to-end on a mock model with real
  SQLite/files/zstd (the scenario was recalculated for chunk-ANN slices: `ann_chunk` 1.0 on
  a repeated query, fallback where there is no match).
* `tests/integration/test_phase2_scenario.py` — scenario "capsules with groups → merge →
  resolve with chain → archive source → dangling at dependents (no cascade) → restore →
  active again"; plus TTL GC (31 days → all stale → a turn reactivates loaded
  capsules), legacy of Phase 1 capsules (fallback `misc`), archive → restore as the only
  resurrection path.
* `tests/integration/test_phase3_scenario.py` — Phase 3 scenario: `nsi add --kind agent` →
  `adapter create --agent` (AGENT_USES) → turns with `agent_id` (stack by name), explicit
  `adapter_ids` (list order) and explicit + `agent_id` context → capsule meta from
  `.capsule` files → `adapter list/show` → `adapter delete` → an explicit turn with the deleted
  adapter fails with `AdapterNotFoundError`, the agent turn rolls back to the remaining/empty
  stack.
* `tests/integration/test_phase4_scenario.py` — Phase 4 scenario (real SQLite/files/
  zstd, synchronous prefetcher): turn 1 → first demand load of the capsule → fake prefill →
  creation of `.kvpt` (`kv_checkpoint_created`) → turn 2 with the same capsule → loading from
  `.kvpt` (`kv_checkpoint_used`, no create) → turn 3 (rotation C0, prefetch by KNN) → turn 4
  (C0 from `PrefetchCache` → `prefetch_hit`, its KV is created; SEQ_NEXT C0 → C1 as the first
  candidate) → turn 5 (C1, prefetched by SEQ_NEXT, in routed → `prefetch_hit`) → adapter GC
  (`mark_adapter_stale` → `archive_adapter` → `AdapterArchivedError`/skip in
  agent routing → `record_adapter_access` does not resurrect → `restore_adapter` → applied again) →
  `delete_capsule(C0)` with live PROVENANCE → `GcTransitionError` (nothing
  deleted) → archive live dependents → `delete_capsule` OK (`.capsule`, `.kvpt`, links,
  PrefetchCache; archived dependents remain with dangling edges
  `dangling=True, source_content_status=None`).
* `tests/integration/test_phase5_scenario.py` — Phase 5 scenario: adapters with embeddings →
  a semantic query finds `code-reviewer` (score 1.0) → turn `routing_source="semantic"`
  + `applied_adapters` + `adapter_ids` in the row and meta of the `.capsule` file →
  `prefetch_skip_outcomes=("failed",)` (failed targets are skipped before `top_k`, the anchor with
  failed is not filtered) → `delete_capsule(cascade="archive")` archives the direct
  dependent, deletes the target, cleans `PrefetchCache`, leaves dangling PROVENANCE at
  archived dependents and does not touch the transitive grandchild.
* `tests/integration/test_phase6_scenario.py` — Phase 6 scenario: A←B←C active →
  `delete_capsule(A, strict)` → `GcTransitionError` with the list of B and C (audit
  `gc_delete_strict_blocked`), dangling reports only B, archive archives B and deletes
  A, C remains active with dangling PROVENANCE to B; `embedding_dim` change 8→16 → warnings
  on open (2 capsules, 4 chunks), adapter auto-healed, `rebuild_embeddings()` → 2/4/0,
  dims match, ANN finds C/chunks/adapter, repeated rebuild — 0/0/0; semantic
  outcome scenario (hash, dim=64): «хорошо» → confirmed, «заново» → failed,
  `turn_completed.outcome_signal_source="semantic"`; fastembed check with
  `pytest.importorskip("fastembed")`.
* Optional slow tests: tests marked `pytest.mark.slow` load real fastembed models (the
  multilingual RU + EN tests and real-package checks); baseline CI runs
  `pytest -m "not slow"`, manual runs use `uv run pytest -m slow` (or `make test-slow`)
  after `uv sync --extra fastembed`. `scripts/check_multilingual_fastembed.py` is the
  standalone smoke check; tests skip with a clear reason when fastembed or the model is
  unavailable.
* Threshold: `pytest --cov=capsule_memory --cov-fail-under=80`; actual coverage — see the
  final report (nsi, gc, index, runtime, adapter, kv_checkpoint, prefetch — each
  substantially above 80%).
