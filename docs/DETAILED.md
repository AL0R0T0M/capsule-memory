# capsule-memory — финальный прототип (Phases 1–6, v0.6.0) — прототип закрыт

> Archive note: this is the detailed technical README preserved from the earlier root
> README (the original was mostly in Russian with English technical terms; content is
> unchanged). For the showcase overview see [../README.md](../README.md) or
> [../README.ru.md](../README.ru.md); for the complete design see
> [ARCHITECTURE.md](ARCHITECTURE.md) / [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md).

**Прототип завершён (Фаза 6 — финальная).** Прототип системы «капсульной памяти» для
LLM: binary capsules on disk, SQLite + ANN index (capsules, adapters and chunks),
append-only NSI dictionary with a group/agent resolver, content-status GC for capsules and
adapters (with checked and cascading `delete_capsule`), on-the-fly provenance dangling,
watermark-evicting slice cache, sliding buffer, LoRA adapter bank (real LoRA structure,
deterministic fake values), KV checkpoints (`.kvpt`, real KVPT structure, deterministic
fake layer values), real triggered background prefetch with its own `PrefetchCache`,
semantic adapter routing over text embeddings (hash by default or optional `fastembed`),
semantic outcome detector (heuristic → anchor-based cosine, hash/fastembed), embedding
rebuild CLI and a mock turn pipeline. There is no real inference: `FakeEncoder` is
deterministic (hash → tokens); adapters are fake-applied (order/meta/logs only) and KV
layers are hash-generated. Everything intentionally out of the prototype is listed with
rationales in the `TODO(Post-prototype)` table of [ARCHITECTURE.md](ARCHITECTURE.md).

Phase 3 added: `ADPT` adapter artifacts (`A`: `d_model × rank`, `B`: `rank × d_model`,
float32), NSI agents (`entry_kind: group | agent`), `AGENT_USES` edges, adapter routing
(explicit `adapter_ids` > `agent_id`, stack of 2), an LRU `AdapterCache`, capsule meta
`adapter_ids` / `agent_id`, CLI `adapter`, seed `config/adapter_seed.yaml` +
`scripts/seed_adapters.py`, and an in-place Phase 2 → Phase 3 database migration.

Phase 4 adds: `KVPT` KV checkpoint artifacts (`kv/<capsule_id>.<chunk_id>.kvpt`, one file
per capsule+chunk, fake layers `2 × (n_tokens × 64)` float32), the index link
`chunks.kv_checkpoint_path` / `kv_checkpoint_created_at` (the capsule format v1 is
**unchanged**: `CHUNK_TABLE` has no new fields and `kv_checkpoint_ref` stays null), demand
load KV policy (PrefetchCache → index+`pread` → fake prefill + create; flags
`kv_checkpoint_used` / `kv_checkpoint_created`), a real background `Prefetcher` (worker
thread or `sync=True`, `schedule`/`drain`/`close`) with a thread-safe byte-bounded LRU
`PrefetchCache` (`prefetch_hit`), prefetch candidates = `SEQ_NEXT` (1) + `SEMANTIC_KNN`
top-2 by weight ≥ `prefetch_min_score` with **no outcome filter** (drafts are prefetched;
archived/missing are excluded), adapter GC (TTL in `gc run`, `mark_adapter_stale` /
`archive_adapter` / `restore_adapter`, `AdapterArchivedError` for explicit archived
requests, `adapter_archived_skipped` in agent routing, `record_adapter_access`
`stale → active`), checked `gc delete-capsule` (live `PROVENANCE` blocks; archived
dependents keep dangling `PROVENANCE` edges), CLI `kv` and `gc delete-capsule` /
`gc *-adapter`, and an in-place Phase 3 → Phase 4 database migration.

Phase 5 adds: pluggable text `Embedder` (`HashEmbedder` default + optional `FastEmbedder`
via `uv sync --extra fastembed`, lazy import, `EmbedderUnavailableError` with install hint,
`fastembed_model="BAAI/bge-small-en-v1.5"`); **two separate vector spaces that are never
compared** — text (`embedder.dim`: capsule `embedding_text`, capsule ANN queries, adapters
`adapter_embedding_text(name, role) = "<name> <role>"`, semantic routing query) and
chunk/hash (`embedding_dim`: chunk embeddings and the slice-selection query
`embed_tokens(hash_tokens(text))`, which stay hash even under `fastembed`); `adapters.embedding BLOB`
with Phase 4 → 5 migration (NULL backfill and dimension-mismatch recompute from stored
`name`/`role`, warning `adapter_embeddings_rebuilt`; capsule/chunk vectors of a foreign
length are skipped with `ann_vectors_skipped`, old BLOBs stay); `AdapterAnnIndex`,
`find_similar_adapters` (archived skipped in growing batches, warning
`adapter_archived_skipped` with `source="semantic"`, stale participates), `rebuild_adapter_ann`;
semantic adapter routing with priority `explicit > agent > semantic > none`,
`AdapterRouting.scores`, `semantic_routing_no_hits` and `TurnOutput.routing_source`;
cascading `delete_capsule(cascade="dangling"|"archive"|"strict")` with
`ProvenanceDependentsError` and `gc_cascade_archive`; `prefetch_skip_outcomes` (target
outcome filter before top-k, anchors not filtered, `skipped_by_outcome` in
`prefetch_requested`); CLI `gc delete-capsule --cascade` and
`adapter list --with-scores --query TEXT`; Phase 5 demo section `demo-semantic`.

Phase 6 (final) adds: **transitive `strict`** delete — `provenance_dependents(
recursive=True)` / `provenance_dependents_transitive` (iterative DFS over reverse
`PROVENANCE`, cycle-safe); `delete_capsule(cascade="strict")` in repository and GC checks
all reachable dependents at any depth and blocks only `active`/`stale` (archived reachable
dependents are **not** blockers — **breaking change vs Phase 5**, where `strict` blocked any
direct dependent including archived); GC logs `gc_delete_strict_blocked`; `dangling` and
`archive` stay direct-only; **`embedding rebuild`** — at repository open, capsule/chunk
vectors with a foreign dimension trigger warnings `capsule_embeddings_dim_mismatch` /
`chunk_embeddings_dim_mismatch` (`count`, `expected`, `hint`) and the flags
`capsule_embeddings_need_rebuild` / `chunk_embeddings_need_rebuild` (no auto-recompute for
capsules/chunks; adapters stay auto-healed on open — Phase 5 `_backfill_adapter_embeddings`);
`embedding rebuild [--capsules-only|--chunks-only|--adapters-only|--all]` rebuilds NULL or
wrong-dimension BLOBs in one transaction, rebuilds ANN indexes and is a strict no-op on a
second run (capsules/adapters in text space `embedder.dim`; chunks in hash space
`embedding_dim` with tokens read from `.capsule` files); **semantic outcome detector** —
`runtime/outcome_detector.py` (`OutcomeAnchors`, `OutcomeDetector`: heuristic first, then
cosine against cached anchor embeddings from `config/outcome_anchors.yaml`, negative wins
conflicts/ties, `min_score` from YAML or `Settings.outcome_semantic_min_score=0.55`,
`outcome_signal_source="heuristic"|"semantic"|None`, malformed YAML → `ValueError`,
missing file → warning `outcome_anchors_unavailable` + heuristic only);
`OutcomeTracker(outcome_detector=...)`, `turn_completed.outcome_signal_source`; demo Phase 6
isolated blocks (outcome detector, `strict` chain T0←T1←T2, embedding rebuild mini-DB);
all phase-numbered TODO markers cleaned to `TODO(Post-prototype)`; package version `0.6.0`.

**Important limitation:** changing `embed_backend`/`embedding_dim` on an existing database
means old capsules/chunks are not searchable in the new vector space until rebuilt:
run `uv run python -m capsule_memory.cli embedding rebuild --all` (capsules use `summary` or
`payload.query` from `.capsule`; chunks are recomputed in the hash space from `.capsule`
tokens; adapters are auto-healed on open; `--capsules-only`/`--chunks-only`/
`--adapters-only` are also available; repeated run is a no-op). Returning to the previous
backend makes the kept BLOBs searchable again. Chunks whose `.capsule` file is missing
cannot be rebuilt (skipped with a warning); rebuilding only compares BLOB length (`dim`), so
a backend/model change with the **same** dim is not detected (`TODO(Post-prototype)`).

## Requirements

- [uv](https://docs.astral.sh/uv/) — Python 3.12 is pinned in `.python-version`; uv downloads it
- `make` is optional: on Windows without `make` run the `uv run ...` commands below directly

## Quick start

```bash
uv sync                                    # install dependencies (incl. dev group)
# optional real semantic text embeddings (NOT installed by default):
#   uv sync --extra fastembed            # + CAPSULE_MEMORY_EMBED_BACKEND=fastembed
uv run python scripts/train_zstd_dict.py   # train zstd dictionary -> tests/fixtures/zstd.dict
uv run python scripts/seed_nsi.py          # load config/nsi_seed.yaml (4 groups + 2 agents)
uv run python scripts/seed_adapters.py     # load config/adapter_seed.yaml (3 adapters; needs NSI)
uv run python -m capsule_memory.cli.demo   # deterministic 10-turn Phase 6 demo (финал прототипа)
```

The seeded NSI dictionary is the source of truth after `seed_nsi.py`; the script is
idempotent (a repeated run is a no-op) and `misc` is always present. `seed_adapters.py`
requires the seeded NSI (agents are validated with `entry_kind=agent`) and is idempotent by
adapter `name` (existing adapters are skipped, never overwritten). `TurnExecutor` fails
fast with `NsiNotSeededError` if the NSI dictionary is empty. There is no new seed script in
Phase 4: KV checkpoints are created lazily on demand load (or explicitly by `kv create`).

`python -m capsule_memory.cli.demo` is deterministic: virtual clock (1 s per turn, 31 s
pause for the outcome window, 31-day jump for the GC TTL; the background prefetcher is
drained after every turn and its wall-clock latency is not printed). It shows:

- NSI: seed (4 groups: `misc`, `general`, `code`, `math` + 2 agents: `code-agent`,
  `math-agent`), `add` (`borsch`, `soup`), `merge borsch -> soup`, resolution with a
  redirect chain (`C1: nsi_version=3 IN_GROUP=borsch => soup ... chain=borsch->soup(merged)`);
- LoRA adapter bank: 3 adapters created with fake hash-generated values (`A0 code-helper`,
  `A1 code-reviewer` -> `code-agent`, `A2 math-reasoner` -> `math-agent`), `AGENT_USES`
  edges; `.adpt` files under `demo_data/adapters/`;
- adapter routing (`explicit > agent > semantic > none`; every turn prints
  `routing : explicit|agent|none`): explicit `adapter_ids` keep the given order and win over
  `agent_id` (turn 3: stack `A1, A0`; turn 6: explicit `A0` + `agent_id=math-agent` -> `A0`
  applied, `math-agent` recorded as context); agent routing sorts its stack by adapter name
  (turn 4: `code-agent` -> `A0, A1`; turn 5: `math-agent` -> `A2`); turn 10: `A2, A0`;
- semantic adapter routing demo in a separate `demo-semantic` session (second
  `TurnExecutor` on the same `data_dir`, one turn, no rotation; the main demo numbers do
  not shift): on `embed_backend=hash` the query is the exact adapter text
  `"code-reviewer code-review"` -> cosine `1.0000`, `routing_source=semantic`, adapter `A1`,
  and stdout prints the honest warning `embed_backend=hash: семантика приближённая
  (совпадение токенов, не смысла); для реальной семантики — uv sync --extra fastembed +
  embed_backend=fastembed`. With `CAPSULE_MEMORY_EMBED_BACKEND=fastembed` (and the optional
  extra installed) the same block uses the close English phrase `"review code changes"`
  (the default `BAAI/bge-small-en-v1.5` model is English) and prints the model name instead
  of the hash warning;
- `AdapterCache` (plain LRU, 32): after turn 9 `5 hit / 3 miss (62.5%)`, final
  `7 hit / 3 miss, hit rate 70.0%, записей 3/32`;
- KV checkpoints: every turn prints `KV : checkpoint_used=... checkpoint_created=...
  prefetch_hit=... | PrefetchCache: +H hit / +M miss (...)`; the first demand load of a
  capsule creates `.kvpt` via fake prefill (`checkpoint_created=1`), the following turns
  load the existing checkpoints (`checkpoint_used=1`); by the end there are 30 index links
  and 30 `.kvpt` files under `demo_data/kv/` (each one chunk checkpoint:
  `2 слоя x 4 голов x d_kv=64, float32`, e.g. `C0: chunk 0 (8 ток., ...)`);
- prefetch: the demo sets `prefetch_skip_outcomes=("failed",)` (Phase 5), so targets
  finalized as `failed` are skipped before the KNN `top_k` is filled (anchors are never
  filtered): `Prefetcher: scheduled=20, completed=20, failed=0`;
  `PrefetchCache: 15 hit / 6 miss (hit rate 71.4%), записей 5, 185714 B, вытеснений 0`
  (Phase 4 without the filter was `scheduled=23`, `16 hit / 5 miss (76.2%)`, 7 entries,
  330098 B); `prefetch_hit=1` from turn 4 on (draft capsules are still prefetched);
- capsule meta read back from the `.capsule` files: `adapter_ids` (applied stack, e.g.
  `C1: adapter_ids=[A1(code-reviewer), A0(code-helper)] agent_id=—`,
  `C2: adapter_ids=[A0(code-helper), A1(code-reviewer)] agent_id=code-agent`,
  `C4: adapter_ids=[A0(code-helper)] agent_id=math-agent`);
- capsule creation (draft) with `nsi_version` and `IN_GROUP` (explicit group or `misc`);
- chunk-ANN slices (`ANN 1.00`) and trailing-window fallback (`FALLBACK`);
- slice cache (unchanged Phase 2 numbers): `5 hit / 24 miss`, `12` watermark evictions,
  final size `3384/4000 B`;
- provenance dangling: `gc archive C0` -> 5 dependent capsules have dangling edges ->
  `gc restore C0` -> 0 dangling;
- GC TTL: 31 days later `gc.run()` marks 8 capsules AND 3 adapters stale
  (`adapters: scanned=3, marked stale=3 (A0, A1, A2)`); the next turn reactivates the
  loaded capsules (`reactiv.: C7, C1, C3 (stale -> active)`) and the applied adapters
  A2/A0; A1 stays stale; `мета C8` shows the stack of turn 10;
- adapter GC: `gc archive-adapter A1` (stale -> archived; agent routing skips it, explicit
  request -> `AdapterArchivedError`), `gc mark-adapter-stale A0` (active -> stale, manual),
  `gc restore-adapter A1` (archived -> active) -> `A0=stale, A1=active, A2=active`;
- `delete-capsule`: two demo capsules D0/D1 (D1 has `PROVENANCE -> D0`, D0 has 2 `.kvpt`);
  the default `delete-capsule D0` (cascade `dangling`) is rejected with `GcTransitionError`
  naming D1 -> `delete-capsule D0 --cascade archive` archives D1 and deletes D0 in one
  transaction (row/chunks/edges/`.capsule`/2 `.kvpt` removed, archived D1's PROVENANCE stays
  dangling) -> `dangling provenance: 1 (D1)` -> `delete-capsule D1` (archived) OK -> `0`;
- outcomes: `confirmed=4, inferred=1, unknown=1, failed=2, draft=1`; 9 capsules in total
  (the D0/D1 demo pair is deleted and not counted); 9 `.capsule` files, 3 `.adpt` files and
  30 `.kvpt` files remain on disk.
- **Phase 6 isolated blocks after the main summary** (the Phase 5 numbers above do not
  change): (a) outcome detector `detect_with_source` demo — `спасибо, всё верно` →
  `confirmed`/`heuristic`, `хорошо` → `confirmed`/`semantic`, `заново` →
  `failed`/`semantic`, `как сварить борщ` → `None`/`None`; (b) transitive `strict` on a
  separate `demo-strict` chain T0←T1←T2 → `GcTransitionError` lists both T1 and T2 (all
  active), T0 remains, chain cleaned up afterwards; (c) `embedding rebuild` on an isolated
  mini-DB `<data_dir>/embedding-rebuild-demo` (hash, `embedding_dim` 32→64): startup
  warnings `capsule_embeddings_dim_mismatch` (count=1) and `chunk_embeddings_dim_mismatch`
  (count=2), adapter auto-healed on open (Phase 5), `rebuild --all` → capsules=1, chunks=2,
  adapters=0, all dims 64, ANN rebuilt; second run → no-op `0/0/0`. In non-verbose mode
  repository warnings of the mini-block are summarized deterministically; `--verbose`
  prints the structlog events.

Options: `--data-dir DIR` (default `demo_data`, wiped before each run), `--dict-path PATH`,
`--seed-path PATH`, `--verbose` (also print structlog pipeline events, incl.
`adapter_created`, `adapter_loaded`, `adapter_routing`, `adapter_applied`, `kv_prefill`,
`kv_checkpoint_created`, `kv_checkpoint_loaded`, `kv_checkpoint_from_prefetch`,
`prefetch_scheduled`, `prefetch_completed`, `prefetch_consumed`, `prefetch_requested`,
`slice_from_prefetch`, `gc_adapter_marked_stale`, `gc_adapter_archived`,
`gc_adapter_restored`, `gc_capsule_deleted`, `gc_cascade_archive`,
`semantic_routing_no_hits`, `gc_delete_strict_blocked`,
`capsule_embeddings_dim_mismatch`, `chunk_embeddings_dim_mismatch`,
`adapter_embeddings_rebuilt`, `embeddings_rebuilt`).

## CLI

Root CLI: `uv run python -m capsule_memory.cli <command>` (also installed as the
`capsule-memory` console script after `uv sync`). `python -m capsule_memory.cli.demo`,
`python -m capsule_memory.cli.nsi`, `python -m capsule_memory.cli.gc`,
`python -m capsule_memory.cli.adapter`, `python -m capsule_memory.cli.kv` and
`python -m capsule_memory.cli.embedding` work directly too. Every command accepts
`--data-dir DIR` (default: `CAPSULE_MEMORY_DATA_DIR` or
`./data`); capsule and adapter ids may be full UUIDs or unique prefixes.

```bash
# NSI dictionary (append-only versions; old versions are never modified)
uv run python -m capsule_memory.cli nsi list
uv run python -m capsule_memory.cli nsi list --kind agent            # only agents (or --kind group)
uv run python -m capsule_memory.cli nsi history
uv run python -m capsule_memory.cli nsi add борщ --alias borscht --alias свекольный
uv run python -m capsule_memory.cli nsi add review-agent --kind agent --alias ревьюер
uv run python -m capsule_memory.cli nsi rename <entry_id> "борщ красный"
uv run python -m capsule_memory.cli nsi merge <from_entry_id> <into_entry_id>
uv run python -m capsule_memory.cli nsi split <entry_id> <into_id> [<into_id> ...]
uv run python -m capsule_memory.cli nsi deprecate <entry_id>
uv run python -m capsule_memory.cli nsi resolve <capsule_id|prefix>   # chain / fallback / dangling

# GC of content_status: capsules AND adapters (TTL active -> stale; explicit transitions)
uv run python -m capsule_memory.cli gc run                          # capsules + adapters, prints both
uv run python -m capsule_memory.cli gc mark-stale <capsule_id|prefix>
uv run python -m capsule_memory.cli gc archive <capsule_id|prefix>  # audit log lists dangling edges
uv run python -m capsule_memory.cli gc restore <capsule_id|prefix>  # refreshes the TTL anchor
uv run python -m capsule_memory.cli gc delete-capsule <capsule_id|prefix>  # --cascade dangling|archive|strict
uv run python -m capsule_memory.cli gc mark-adapter-stale <adapter_id|prefix>
uv run python -m capsule_memory.cli gc archive-adapter <adapter_id|prefix>
uv run python -m capsule_memory.cli gc restore-adapter <adapter_id|prefix>

# LoRA adapter bank (fake hash values, real LoRA structure; AGENT_USES from --agent)
uv run python -m capsule_memory.cli adapter create --name code-helper --role code-assistant --agent code-agent
uv run python -m capsule_memory.cli adapter create --name math-reasoner --role math-reasoning \
    --agent math-agent --rank 8 --alpha 8 --d-model 64 --target-module q_proj --target-module v_proj
uv run python -m capsule_memory.cli adapter list
uv run python -m capsule_memory.cli adapter list --with-scores --query "code-reviewer code-review"
uv run python -m capsule_memory.cli adapter show <adapter_id|prefix>  # row + AGENT_USES + ADPT chunks A/B
uv run python -m capsule_memory.cli adapter delete <adapter_id|prefix>  # row, AGENT_USES, .adpt file, cache

# KV checkpoints (one .kvpt per capsule+chunk: kv/<capsule_id>.<chunk_id>.kvpt)
uv run python -m capsule_memory.cli kv create <capsule_id|prefix> <chunk_id>  # fake layers + index link
uv run python -m capsule_memory.cli kv show <capsule_id|prefix> <chunk_id>    # link, header/meta, layers
uv run python -m capsule_memory.cli kv delete <capsule_id|prefix>             # all links + .kvpt files

# Embedding rebuild after changing embed_backend / embedding_dim (Phase 6)
uv run python -m capsule_memory.cli embedding rebuild                 # all scopes (same as --all)
uv run python -m capsule_memory.cli embedding rebuild --capsules-only
uv run python -m capsule_memory.cli embedding rebuild --chunks-only
uv run python -m capsule_memory.cli embedding rebuild --adapters-only
# output: embedding rebuild (capsules,chunks,adapters): capsules=N (skipped S), ...
# repeated run: all zeros + "nothing to rebuild (selected scope already matches expected dims)"
```

`adapter create` validates every `--agent` as an active NSI entry of kind `agent`
(unknown/group -> error), writes `<data_dir>/adapters/<adapter_id>.adpt`, records the
current `nsi_version` and stores the text embedding of `"<name> <role>"` in
`adapters.embedding` + the adapter ANN. Adapter names are unique. Turn-level routing:
explicit `TurnInput.adapter_ids` (order kept) > `TurnInput.agent_id` (all adapters of the
agent via `AGENT_USES`, sorted by name) > semantic ANN routing over the turn text
(`repository.find_similar_adapters`, `adapter_router_top_k`/`adapter_router_min_score`)
> none; `agent_id` is always validated and stored in the capsule meta as context.
`TurnOutput.routing_source` reports the source (`explicit`/`agent`/`semantic`/`none`).
Archived adapters: explicit `adapter_ids` -> `AdapterArchivedError`; agent routing and
semantic search skip them with a warning (`adapter_archived_skipped`); `stale` adapters
participate and are revived by access. An empty semantic query or no hit above the
threshold logs `semantic_routing_no_hits` with a truncated query.

`adapter list [--with-scores] [--query TEXT]`: with `--query TEXT` it embeds the query
with `repository.embedder` and prints non-archived adapters ranked by cosine (`score=...`,
header `semantic search for '...': N adapter(s) (embedder=hash|fastembed, dim=...)`), with
`archived adapters skipped: K` when some are hidden; `--with-scores` alone (without
`--query`) prints a note that a query is required.

`gc delete-capsule [--cascade dangling|archive|strict]` (default `dangling`) removes the
row, chunks, touching edges, the `.capsule` file, all `.kvpt` files of the capsule, its
in-memory ANN vectors and its `PrefetchCache` entry. `dangling` refuses (exit 1, `error:`
with the referencing capsule ids) while any direct `active`/`stale` capsule references the
target via `PROVENANCE`; archived dependents keep their `PROVENANCE` edges as dangling
audit records (`dangling=True`, `source_content_status=None`). `archive` archives direct
`active`/`stale` dependents in the same transaction (`updated_at=now`), prints the archived
ids (`cascade archive: archived N direct dependent(s): ...`), logs `gc_cascade_archive` and
invalidates `PrefetchCache` for the target and archived dependents. `strict` (Phase 6,
**breaking change** vs Phase 5) checks all PROVENANCE dependents reachable at any depth and
refuses if any reachable capsule is `active`/`stale` (the error lists all of them); archived
reachable dependents are not blockers. Transitive dependents are never archived or deleted
by any cascade (`TODO(Post-prototype)`).

`embedding rebuild [--capsules-only | --chunks-only | --adapters-only | --all]` (default
`--all`; flags are mutually exclusive, a combination exits 1) rebuilds only BLOBs that are
NULL or have the wrong dimension: capsules/adapters in text space (`embedder.dim * 4`),
chunks in hash space (`embedding_dim * 4`, tokens read from `.capsule` files via
`CapsuleReader`). Capsules use `summary`, or `payload.query` from the capsule file when
`summary` is empty; missing file/text is skipped with a warning (`capsules_skipped` /
`chunks_skipped` in the report). Repository open logs
`capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` warnings with a hint
(`capsule-memory embedding rebuild --capsules-only` / `--chunks-only`) — no auto-recompute
for capsules/chunks; adapters are auto-recomputed on open (Phase 5), so `adapters_rebuilt`
is usually 0 and `--adapters-only` fixes only NULL/corrupt BLOBs (e.g. manual DB edits).
The rebuild commits in one transaction, rebuilds the in-memory ANN indexes, and a second
run is a strict no-op.

Outcome signals: `config/outcome_anchors.yaml` defines positive/negative anchor phrases and
`min_score` (YAML overrides `Settings.outcome_semantic_min_score`; missing YAML → warning
`outcome_anchors_unavailable`, heuristic only). `OutcomeDetector` checks the keyword
heuristic first (negative wins), then cosine similarity of the text embedding against cached
anchor embeddings; `outcome_signal_source` reports `"heuristic"`, `"semantic"` or `None`
(e.g. `turn_completed.outcome_signal_source`; malformed YAML fails fast with `ValueError`).

`kv create` takes the chunk's token range from the capsule file's `CHUNK_TABLE`, writes
the artifact atomically and updates the index; an existing checkpoint is an error
(`already exists`), while a lost file with a live index link is rebuilt. `kv show` reads
the index link, KVPT header/meta and layer table (missing/corrupt file -> error);
`kv delete` removes all index links and `.kvpt` files of the capsule.

`stale -> active` happens automatically when a turn demand-loads the capsule (or applies
an adapter); `archived` capsules/adapters never come back through access (only `gc restore`
/ `gc restore-adapter`). Archived capsules are excluded from routing and both ANN searches;
`delete_capsule` cascades only on direct PROVENANCE dependents when asked via
`--cascade archive` (otherwise archived dependents simply stay with dangling edges).

## Checks

```bash
uv run ruff check src tests scripts                 # lint (Makefile: lint -> src tests)
uv run mypy --strict src                            # typecheck
uv run pytest -q --cov=capsule_memory --cov-fail-under=80   # tests + coverage gate
```

With `make`: `make lint`, `make typecheck`, `make test`, `make demo`, `make all`.

## Dependencies

Runtime: `zstandard`, `msgpack`, `pydantic-settings`, `structlog`, `typer`, `faiss-cpu`,
`pyyaml` (new in Phase 2, now also parses `config/adapter_seed.yaml` and
`config/outcome_anchors.yaml`; Phases 3–6 add no new mandatory dependencies: the prefetcher
uses stdlib `threading`/`queue`, and Phase 5's `fastembed` is an optional extra only).
Dev: `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`. Everything else (header
`struct`, CRC32, unsigned LEB128 varint, UUIDv7, SHAKE-256/SHA-256, SQLite) is stdlib.

`hnswlib` is the primary ANN target, but it has no Windows/cp312 wheel and cannot be built
without MSVC, so it is an optional extra (`uv sync --extra hnswlib`). The default ANN
backend is `faiss-cpu` (`ann_backend="faiss"`); `BruteForceIndex` is always available; the
factory falls back `hnswlib → faiss → brute force` with a warning.

Optional real semantic text embeddings: `uv sync --extra fastembed` (ONNX, CPU) and
`embed_backend="fastembed"` / `CAPSULE_MEMORY_EMBED_BACKEND=fastembed` (+
`fastembed_model`, default `BAAI/bge-small-en-v1.5`). Without the package the `hash`
default works and `fastembed` raises `EmbedderUnavailableError` with the install hint —
there is no silent fallback. `uv lock` includes the extra's dependencies.

## Layout

```
config/nsi_seed.yaml          starter NSI dictionary (4 groups + code-agent/math-agent)
config/adapter_seed.yaml      starter adapter bank (code-helper, code-reviewer, math-reasoner)
config/outcome_anchors.yaml   outcome detector anchors (positive/negative phrases, min_score)
src/capsule_memory/
  config.py, logging.py
  core/      domain models (no I/O): capsule, chunk, statuses, UUIDv7;
             embedding.py — mock tokenizer + feature hashing + Embedder Protocol
             (HashEmbedder / FastEmbedder, create_embedder, adapter_embedding_text);
             adapter.py — LoRA adapter models, fake matrix generation, content_hash;
             kv_checkpoint.py — KV checkpoint models, fake layer generation, content_hash
  format/    binary capsule format: header (40 B struct), codec (zstd+msgpack+varint),
             writer (atomic write), reader (pread-based partial chunk reads)  [unchanged];
             adapter.py — ADPT format (header 40 B, META, CHUNK_TABLE, A_FRAME, B_FRAME);
             kv_checkpoint.py — KVPT format (header 40 B, META, CHUNK_TABLE, LAYER_DATA);
             fileio.py — shared pread/open_fd
  index/     schema.sql, sqlite_store.py (migration 1->5, dangling SQL, chunk embeddings,
             adapters + adapters.embedding, AGENT_USES, chunk KV links, delete_capsule),
             ann.py (hnswlib/faiss/brute + ChunkAnnIndex + AdapterAnnIndex),
             repository.py (Protocol + impl: embedder ownership, IN_GROUP, resolve_group,
             find_similar_chunks, find_similar_adapters, dangling_provenance, adapter CRUD,
             kv links, live_provenance_sources, provenance_dependents(+transitive),
             cascade/transitive strict delete_capsule, embedding rebuild + mismatch warnings)
  nsi/       models.py (entry_kind group|agent, ResolvedEntry), store.py (append-only
             full-snapshot versions), resolver.py, seed.py
  gc/        models.py (GcReport/GcTransition/AdapterGcTransition), gc.py (GarbageCollector:
             capsules + adapters TTL/archive/restore, delete_capsule)
  cache/     slice_cache.py (watermark eviction), eviction.py (policy), metrics.py,
             adapter_cache.py (plain LRU for loaded adapters),
             prefetch_cache.py (thread-safe byte-bounded LRU of unpacked capsules/KV)
  buffer/    sliding.py (segments with provenance, rotation)
  runtime/   executor.py (9-step pipeline + FakeEncoder text/hash + chunk-ANN slices +
             fake adapter stack + KV demand load + PrefetchCache consumption +
             routing_source/prefetch_skip_outcomes + OutcomeDetector wiring),
             router.py (AdapterRouter: explicit adapter_ids > agent_id > semantic ANN >
             none, archived policy), adapter_bank.py, adapter_seed.py (idempotent seed),
             kv_checkpoint_bank.py (create/load/delete .kvpt),
             prefetch.py (Prefetcher: background thread or sync=True), outcome.py
             (OutcomeTracker + optional detector), outcome_detector.py (OutcomeAnchors,
             OutcomeDetector: heuristic -> anchor cosine, YAML loader)
  cli/       app.py (root), __main__.py, nsi.py, gc.py, adapter.py, kv.py, embedding.py,
             demo.py, common.py
scripts/     train_zstd_dict.py, seed_nsi.py, seed_adapters.py
tests/       unit/ (incl. adapter/, kv_checkpoint/, cache/, nsi/, gc/, index/, runtime/,
             cli/), integration/, fixtures/
```

## Notes

* Data lives under `data_dir` (default `data/`): `capsules/<uuid7>.capsule`,
  `adapters/<uuid7>.adpt`, `kv/<capsule_id>.<chunk_id>.kvpt` and `index.db`.
* `scripts/train_zstd_dict.py` → `tests/fixtures/zstd.dict`; `zstd_dict_path` defaults to it.
  A missing configured dictionary is a hard error; set `CAPSULE_MEMORY_ZSTD_DICT_PATH=`
  (empty) or `zstd_dict_path=None` to write plain zstd capsules/adapters/KV checkpoints
  (`comp_id = 0x02`).
* Phase 1 databases are migrated in place on open: `capsules.last_accessed_at` (backfilled
  from `updated_at`), `chunks.embedding` (backfilled from the capsule files, so old chunks
  become searchable), `edges` rebuilt with `IN_GROUP`; old `nsi_entries` stub table is ignored.
  Phase 2 → Phase 3 migration is in-place and idempotent too: `capsules.adapter_ids` /
  `capsules.agent_id` (defaults `'[]'` / NULL), `nsi_entries_versioned.entry_kind`
  (default `'group'`), `edges` rebuilt to accept `AGENT_USES` and `'adapter'` nodes, the
  `adapters` table is created. Phase 3 → Phase 4 migration adds `chunks.kv_checkpoint_path`
  and `chunks.kv_checkpoint_created_at` (both NULL by default). Phase 4 → 5 migration adds
  `adapters.embedding BLOB` (NULL default): on open the repository backfills NULL rows and
  recomputes rows whose BLOB length does not match the current embedder from the stored
  `adapters.name` + `adapters.role` (warning `adapter_embeddings_rebuilt`; the adapter ANN
  is always consistent). Capsule/chunk vectors of an incompatible length are skipped with
  warning `ann_vectors_skipped`; their BLOBs stay in SQLite. **Changing `embed_backend` /
  `embedding_dim` on an existing DB therefore makes old capsules/chunks unsearchable in the
  new space until `embedding rebuild --all` (Фаза 6) or recreating the DB; switching back
  restores them.** At open, mismatch warnings `capsule_embeddings_dim_mismatch` /
  `chunk_embeddings_dim_mismatch` appear (no auto-recompute for capsules/chunks; adapters
  auto-healed in Phase 5). `embedding rebuild` recomputes capsules from `summary` (or
  `payload.query` from `.capsule` if summary empty), chunks in hash space from `.capsule`
  tokens (`embed_tokens(tokens, embedding_dim)`), adapters from `name + role`; caps/chunks
  without a readable capsule file are skipped and counted (`capsules_skipped` /
  `chunks_skipped`). Same-dim backend/model change is not detected (comparison is by BLOB
  length, `TODO(Post-prototype)`). The whole Phase 1 → 5 chain is covered by tests. File
  formats never need migration.
* `slice_max_tokens` from Phase 1 was replaced by `slice_fallback_tokens` (default 512);
  new settings: `slice_top_k=3`, `slice_min_score=0.5`, `stale_after_days=30.0`,
  `nsi_seed_path=config/nsi_seed.yaml`; Phase 3: `adapter_rank=8`, `adapter_alpha=8.0`,
  `adapter_d_model=64`, `adapter_target_modules=("q_proj","v_proj")`,
  `adapter_dtype=float32`, `adapter_cache_max_adapters=32`,
  `adapter_seed_path=config/adapter_seed.yaml` (`adapters_dir = data_dir/adapters`);
  Phase 4: `adapter_stale_after_days=30.0`, `kv_checkpoints_enabled=True`, `kv_d_kv=64`,
  `kv_n_layers=2`, `kv_n_heads=4`, `kv_dtype=float32` (`kv_dir = data_dir/kv`),
  `prefetch_enabled=True`, `prefetch_queue_size=128`, `prefetch_min_score=0.5`,
  `prefetch_semantic_top_k=2`, `prefetch_cache_max_bytes=268435456` (256 MiB).
  Phase 5: `embed_backend="hash"`, `fastembed_model="BAAI/bge-small-en-v1.5"`,
  `adapter_router_top_k=2`, `adapter_router_min_score=0.5`,
  `prefetch_skip_outcomes=()` (target outcome filter; unknown outcome values are rejected
  and duplicates are dropped preserving order). Phase 6: `outcome_anchors_path=
  "config/outcome_anchors.yaml"`, `outcome_semantic_min_score=0.55` (Settings default used
  when YAML has no `min_score`; YAML wins if present).
* Phase 3 adapter values are fake (SHAKE-256 from the adapter spec, quantized to float32);
  the LoRA structure (`A`, `B`, `rank`, `alpha`, `target_modules`, `dtype`) and ADPT
  format are real. `content_hash` is SHA-256 over the hyperparameters (including `name`,
  so a rename would change the hash) plus packed `A`/`B`; `adapter_id`, `created_at`,
  `agent_ids`, `nsi_version` are not hashed. Capsule `adapter_ids` / `agent_id` are meta
  context (not part of the capsule `content_hash`) mirrored into SQLite columns.
* Phase 4 KV layer values are fake too: SHAKE-256 from `(capsule_id, chunk_id, layer_idx,
  token_range, d_kv)`, uniform in `±1/√d_kv`, float32; `content_hash` is SHA-256 over
  `(capsule_id, chunk_id, token_range, n_layers, n_heads, d_kv, dtype)` + packed layers
  (`checkpoint_id`/`created_at` excluded). `chunks.kv_checkpoint_path` in the index is the
  source of truth for the link: a `.kvpt` file without an index link is never used, and a
  lost file resets the link with a warning (fallback to fake prefill + create). The capsule
  format v1 is unchanged (`kv_checkpoint_ref` stays null).
* Prefetch is triggered after each turn for the touched capsules: `SEQ_NEXT` (1) first,
  then `SEMANTIC_KNN` top-k (default 2) by edge weight ≥ `prefetch_min_score`. The Phase 1-2
  confirmed/inferred outcome filter was deliberately removed in Phase 4 (fresh draft
  capsules are the useful targets; prefetch is speculative and cheap) — archived and
  missing capsules are excluded. Phase 5 adds `prefetch_skip_outcomes`: target candidates
  whose current outcome is listed are skipped after archived/missing and before the KNN
  `top_k` count is filled; anchors (touched capsules) are not filtered; `prefetch_requested`
  logs `skipped_by_outcome` (distinct targets skipped). Empty default keeps Phase 4
  behavior. Prefetch never prefills: it only `pread`s + decompresses the capsule (or its KV
  checkpoints) into `PrefetchCache`; the worker thread never touches SQLite.
  `Prefetcher(sync=True)` runs jobs inside `schedule()` for deterministic tests; the demo
  drains the real worker after every turn.
* `gc delete-capsule` keeps incoming `PROVENANCE` edges from archived dependents as dangling
  audit records (missing source → `dangling=True`, `source_content_status=None`); it
  removes all other touching edges. Phase 5/6 cascade: `dangling` (default) blocks on
  live direct dependents, `archive` archives direct active/stale dependents in the same
  transaction (GC logs `gc_cascade_archive` and invalidates their `PrefetchCache` entries),
  `strict` (Phase 6) checks transitively and blocks only active/stale reachable dependents
  (archived are not blockers; **breaking change vs Phase 5**; audit
  `gc_delete_strict_blocked`). Transitive dependents are not archived/deleted
  (`TODO(Post-prototype)`). `release`/`restore` semantics for adapters mirror capsules.
* Outcome detection (`runtime/outcome_detector.py`, Phase 6): `config/outcome_anchors.yaml`
  holds positive/negative anchors and `min_score=0.55`. `OutcomeDetector.detect(text)` checks
  the heuristic keyword detector first (negative wins), then cosine similarity between the
  text embedding (repository embedder, hash or fastembed) and cached anchor embeddings;
  conflict/tie resolves to `failed`; below threshold or no embedder/anchors → `None`.
  `outcome_signal_source` = `heuristic` | `semantic` | `None` (logged in
  `turn_completed`, shown by the demo). Missing anchors file → warning
  `outcome_anchors_unavailable` + heuristic only; malformed YAML → `ValueError` fail fast.
* Two vector spaces are never mixed: text (`embedder.dim` — capsules, capsule queries,
  adapters, semantic routing query, outcome anchors) and chunk/hash (`embedding_dim` —
  chunk embeddings and slice-selection query, always hash even under
  `embed_backend="fastembed"`). Under hash the "semantics" is approximate token matching
  (identical text → cosine 1.0, unrelated → ~0 noise, hence no random hits at
  `min_score=0.5` with `dim=64`); the demo says this explicitly in stdout.
* Python package version is `0.6.0` (`pyproject.toml`, `capsule_memory.__version__`),
  final prototype — **прототип закрыт**; осознанно не входящие в прототип пункты и их
  обоснования — в таблице `TODO(Post-prototype)` в [ARCHITECTURE.md](ARCHITECTURE.md).
* On consoles with a legacy code page (e.g. cp1251) the demo replaces unencodable
  characters instead of failing; set `PYTHONUTF8=1` for clean UTF-8 output.
* All settings can be overridden via `CAPSULE_MEMORY_*` environment variables or `.env`.
