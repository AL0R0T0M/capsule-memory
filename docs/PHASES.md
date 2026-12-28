# Phases 1–6: how we got here

**English** | [Русский](PHASES.ru.md)

This document is the decision history of the Capsule Memory reference prototype. It records
what each phase tried to prove, which decisions were made, what was deferred, and what was
rejected. It is not a second architecture manual; see [ARCHITECTURE.md](ARCHITECTURE.md) for
the final design and [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md) for the Russian original.

## Phase 1 — Capsule format, index, sliding buffer

**Goal:** prove that an LLM conversation can be stored as binary capsules on disk, indexed
by SQLite + ANN, and demand-loaded through an LRU slice cache instead of keeping one flat
token stream in memory.

**Decisions:** CPSL v1 binary capsule (40-byte header, zstd + msgpack + varint, chunk table,
payload, per-chunk compression), UUIDv7 ids, content hash over chunks + payload; SQLite as
source of truth with in-memory ANN backends (`hnswlib` primary target, `faiss-cpu` default
fallback, pure-Python `BruteForceIndex` always available); `SliceCache` with byte capacity and
high/low watermarks; `SlidingBuffer` with rotation; `FakeEncoder` as a deterministic mock
model; 9-step turn pipeline; CLI + deterministic demo.

**Deferred:** versioned dictionary, content-status GC, adapters, KV checkpoints, real model.

**Outcome:** end-to-end prototype working: capsules are written, indexed, routed, sliced,
cached and rotated; deterministic demo and first unit/integration tests are in place.

## Phase 2 — NSI, GC, provenance-dangling, semantics of slice

**Goal:** give capsules a live taxonomy, a lifecycle, an audit trail between derived
capsules, and a better way to choose slices.

**Decisions:** append-only NSI dictionary versions with full snapshots per version, redirect
chains (`merge`, `split`, `deprecate`), resolver with fallback to `misc` and NSI seed in the
database; `IN_GROUP` edges; `content_status` lifecycle (`active`/`stale`/`archived`) with
TTL-driven `stale` and explicit `archive`/`restore`/`mark_stale`; dangling `PROVENANCE`
computed on the fly from the source status (never stored on the edge); slice selection via
chunk-ANN with cosine threshold and trailing-window `fallback_tail`; CLI `nsi`/`gc`; in-place
Phase 1 → 2 migration.

**Deferred:** adapters and agents, KV checkpoints, prefetch cache, semantic routing, deletion
cascades.

**Outcome:** capsules resolve through versioned NSI groups, GC transitions are auditable,
provenance can be inspected as live or dangling, and slices are selected semantically
(feature hashing) with a deterministic fallback. Randomized cache invariant tests were
stabilized during this phase.

## Phase 3 — LoRA bank, agents as NSI entity

**Goal:** make adapters first-class artifacts that can be registered, routed, cached and
recorded in capsule metadata.

**Decisions:** ADPT format with 40-byte header, metadata, chunk table and real A/B LoRA matrix
layout (deterministic fake values); `AdapterBank` create/load/delete with SHA-256 content
hash including `name`; agents as NSI entries (`entry_kind: group | agent`); `AGENT_USES`
edges as the source of truth for agent → adapter links; `AdapterRouter` priority
`explicit > agent`; plain LRU `AdapterCache`; capsule meta `adapter_ids` / `agent_id` plus
SQLite mirror columns; `adapter_seed.yaml` + idempotent seed script; CLI `adapter`; in-place
Phase 2 → 3 migration.

**Deferred:** semantic adapter routing, adapter GC, real LoRA training/composition, KV.

**Outcome:** explicit and agent-routed adapter stacks are selected, loaded through a cache,
fake-applied in order, and recorded in logs/trace/capsule meta; `AdapterBank` lifecycle is
covered end-to-end.

## Phase 4 — KV checkpoints, prefetch, GC for adapters

**Goal:** give the demand-loading policy a real checkpoint artifact and a real background
prefetcher, and complete adapter lifecycle.

**Decisions:** KVPT checkpoint per capsule+chunk (`kv/<capsule_id>.<chunk_id>.kvpt`, fake
SHAKE-256 layers), linked from the index via `chunks.kv_checkpoint_path` so capsule format v1
stays unchanged; demand-load order `PrefetchCache → index + pread → fake prefill + create`
with `kv_checkpoint_used` / `kv_checkpoint_created`; real triggered `Prefetcher` (worker
thread or `sync=True`) and byte-bounded `PrefetchCache`; prefetch targets `SEQ_NEXT` (1) +
`SEMANTIC_KNN` top-k, deliberately **without an outcome filter** (drafts are useful targets);
adapter TTL GC and explicit `mark_adapter_stale` / `archive_adapter` / `restore_adapter`;
checked `delete_capsule` (live PROVENANCE blocks, archived dependents stay dangling); CLI
`kv` and `gc delete-capsule` / `gc *-adapter`; in-place Phase 3 → 4 migration.

**Deferred:** cascade delete modes, semantic adapter routing, embeddings beyond hash.

**Outcome:** checkpoints are created lazily, reused across turns, recovered after a lost or
corrupt file, and prefetched together with capsules; adapter archive policy is enforced in
routing and access; deletion safety is explicit.

## Phase 5 — Embedder, semantic routing, cascades

**Goal:** replace the assumption that every embedding is the same hash space, add real
embedding capability without breaking chunk/slice behaviour, and make adapter selection
semantic.

**Decisions:** `Embedder` Protocol with `HashEmbedder` (default) and optional `FastEmbedder`
(`uv sync --extra fastembed`, lazy import, `EmbedderUnavailableError`, probe-discovered dim,
default `BAAI/bge-small-en-v1.5`); two vector spaces that are never compared — text space
(`embedder.dim`: capsules, capsule queries, adapters, semantic routing query) and chunk/hash
space (`embedding_dim`: chunks and slice-selection query, always hash even under fastembed);
repository owns the single embedder (`from_settings(settings, embedder=None)`);
`adapters.embedding` with Phase 4 → 5 migration (NULL backfill and dim-mismatch recompute from
`name` + `role`, `adapter_embeddings_rebuilt`; capsule/chunk incompatible vectors skipped with
`ann_vectors_skipped` and kept in SQLite); `AdapterAnnIndex`, `find_similar_adapters` (archived
skipped inside growing batches with `adapter_archived_skipped` `source="semantic"`);
semantic router priority `explicit > agent > semantic > none`, `AdapterRouting.scores`,
`semantic_routing_no_hits`, `TurnOutput.routing_source`; `delete_capsule` cascade modes
`dangling` / `archive` / `strict` (strict then blocked any direct dependent, including
archived); `prefetch_skip_outcomes` (target filter before top-k, anchors not filtered,
`skipped_by_outcome`); CLI `gc delete-capsule --cascade` and
`adapter list --with-scores --query`; demo session `demo-semantic` and honest hash-semantics
warning.

**Deferred:** transitive strict check, embedding rebuild CLI, semantic outcome detector,
transitive cascade archive.

**Outcome (confirmed metrics):** 895 passed, 2 skipped, 96.78% coverage; 6 phases earlier
metrics are qualitative only (exact historical numbers are not preserved in git history).
Demo prefetch numbers changed intentionally because `prefetch_skip_outcomes=("failed",)`:
scheduled 23 → 20, PrefetchCache 16/5 → 15/6 (71.4%), entries 7 → 5, bytes 330098 → 185714.

## Phase 6 — Transitive strict, embedding rebuild, semantic outcome

**Goal:** close the prototype: make `strict` deletion actually transitive, make embedding
backend changes recoverable from the CLI, add an anchor-based semantic outcome detector with
heuristic fallback, and make the hand-off documentation complete.

**Decisions:** `provenance_dependents(recursive=True)` /
`provenance_dependents_transitive` (iterative reverse-PROVENANCE DFS, `seen` set, no loops);
`delete_capsule(cascade="strict")` checks all reachable dependents at any depth and blocks
only `active`/`stale` — archived reachable dependents are **not** blockers (**breaking
change** vs Phase 5); GC audit `gc_delete_strict_blocked`; startup warnings
`capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` with flags (no
auto-recompute for capsules/chunks; adapters remain auto-healed on open);
`EmbeddingRebuildReport` and `rebuild_embeddings` (capsules/adapters against `embedder.dim`,
chunks against `embedding_dim` from `.capsule` tokens, one transaction, ANN rebuild, strict
no-op on repeat); CLI `embedding rebuild [--capsules-only|--chunks-only|--adapters-only|
--all]`; `OutcomeDetector` (`OutcomeAnchors`, heuristic first, anchor cosine fallback,
negative wins conflicts/ties, `outcome_signal_source`) with `config/outcome_anchors.yaml`
and `Settings.outcome_anchors_path` / `outcome_semantic_min_score`; `OutcomeTracker(
outcome_detector=...)`; demo Phase 6 isolated blocks; final TODO cleanup → 
`TODO(Post-prototype)`.

**Deferred / rejected:** real model, real attention/KV/LoRA weights, MoE, HTTP/API and
deployment infrastructure, encryption, JWT, NSI autoclustering, semantic capsule boundary
detector, transitive cascade archive, multilingual embedding model. See the
`TODO(Post-prototype)` table in [ARCHITECTURE.md](ARCHITECTURE.md).

**Outcome (confirmed metrics):** 955 passed, 4 skipped, 96.66% coverage; 57 files under
`mypy --strict`; version 0.6.0; prototype closed.

## Breaking changes history

- **Phase 4:** prefetch stopped filtering targets by confirmed/inferred outcome; draft
  capsules are prefetched by default (explicit `prefetch_skip_outcomes` was added later in
  Phase 5, empty by default).
- **Phase 5:** `strict` cascade mode was introduced and blocked any direct existing dependent
  (including archived ones); `AdapterRouter` priority became
  `explicit > agent > semantic > none` (embedder is optional; default disabled for old
  callers); `FakeEncoder.embed` now delegates to the repository text embedder (hash backend
  keeps the old values).
- **Phase 6:** **Breaking:** `strict` now blocks only reachable `active`/`stale` dependents;
  archived dependents are not blockers (all-archived chain passes). This aligns `strict` with
  the dangling-provenance model.

## What was rejected and why

- **MoE** — a dense model is not modular in the way this prototype needs; mixture-of-experts
  is a model-architecture choice, not a capsule-memory mechanism.
- **Encryption** — dropped in Phase 1; `enc_id` is reserved and any non-zero value raises
  `UnsupportedFeatureError`.
- **JWT passports** — dropped in Phase 1; replaced by `nsi_version` + `IN_GROUP` and the
  append-only NSI resolver.
- **NSI autoclustering** — contradicts the "small, explicit, manageable dictionary" principle;
  NSI is curated through seed/CLI with redirects.
- **Semantic capsule boundary detector** — the token threshold of `SlidingBuffer` is
  predictable and reproducible; semantic boundaries need a real model and would make the
  prototype non-deterministic.
- **Transitive cascade archive** — dangerous: "one capsule pulls half the graph". Phase 6
  adds only a transitive live-dependency check for `strict`; archive stays direct.
- **Real attention / real KV values / real LoRA weights** — require a real model and GPU
  runtime; the prototype validates formats, lifecycle, routing, caching and GC without them.
- **Real model (FakeEncoder replacement)** — intentionally left for a post-prototype project;
  this repository closes the infrastructure prototype.
