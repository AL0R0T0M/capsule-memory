# Examples

**English** | [Русский](README.ru.md)

Runnable, dependency-free examples built on the public Capsule Memory API. They use the
deterministic mock model (`FakeEncoder`) and do not need a GPU, network or optional extras.

## Quickstart

```bash
uv sync
uv run python examples/quickstart.py
```

`quickstart.py` seeds the NSI dictionary itself (so `scripts/seed_nsi.py` is not required)
and runs four turns in a fresh `data_dir/quickstart/` directory (gitignored, recreated on
every run). It exercises the real `TurnExecutor` pipeline: capsule rotation, slice cache,
KV checkpoints, prefetch and outcome finalization.

Expected output (IDs and hashes vary by run; structure is stable):

```text
data dir: .../data_dir/quickstart
turn 1: routed=0 slices=0 cache_hits=0 rotated=- routing_source=none prefetch_hit=False kv_created=False kv_used=False
         finalized=[-] prefetched=0 buffer_tokens=37
turn 2: routed=0 slices=0 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=False kv_created=False kv_used=False
         finalized=[-] prefetched=0 buffer_tokens=43
turn 3: routed=1 slices=1 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=False kv_created=True kv_used=False
         finalized=[01a2be6b=confirmed] prefetched=1 buffer_tokens=7
turn 4: routed=2 slices=2 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=True kv_created=True kv_used=False
         finalized=[01a2be6b=inferred] prefetched=2 buffer_tokens=6
capsules created: 3
  ...
```

What the fields mean:

* `routed` / `slices` — capsules selected by the router and slices attached to the buffer.
* `cache_hits` — slices served from `SliceCache` (they stay pinned while active).
* `rotated` — id prefix of the draft `.capsule` created when the sliding buffer reached
  `buffer_max_tokens=48`; `-` means no rotation on that turn.
* `routing_source` — adapter routing path: `explicit`, `agent`, `semantic` or `none`. With no
  adapters seeded/created it is `none`; see the demo for adapter stacks.
* `prefetch_hit` — a routed capsule was consumed from `PrefetchCache` (warmed by the
  background prefetcher after the previous turn).
* `kv_created` / `kv_used` — a KV checkpoint was created by fake prefill on demand load;
  `kv_used` becomes true once an existing `.kvpt` file is read.
* `finalized` — outcomes of earlier drafts closed by the observation window
  (`outcome_window_turns=1` here): "Thanks, that was correct." confirms the draft, an
  ordinary follow-up turn infers it.
* `capsules created` — rows in the session after four turns: two earlier drafts plus the
  current draft (still open, so `outcome=draft`).

The script writes only to `data_dir/quickstart/` (`capsules/`, `kv/`, `index.db`); delete
that directory to start clean. Note that it is a prototype with a mock model: "capsules"
contain the mock answer and hash-space embeddings, not real LLM KV values.

## Where to go next

* [Main README](../README.md) — idea, storage tiers, quick start and honest limitations.
* [`docs/DETAILED.md`](../docs/DETAILED.md) — full technical tour of formats, CLI and phases.
* [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — complete design (also available in
  [Russian](../docs/ARCHITECTURE.ru.md)).
* Full deterministic demo with NSI merges, adapters, routing, GC and cascades:
  `uv run python -m capsule_memory.cli.demo` (data in `demo_data/`).
* Run the test suite: `uv run pytest -q`.

If you add an example, keep it self-contained (seed NSI if it uses `TurnExecutor`), runnable
with plain `uv run python examples/<name>.py`, and document it here in both languages.
