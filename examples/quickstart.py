"""Minimal Capsule Memory quickstart: seed NSI, run a few turns, print what happened.

Run from the repository root after ``uv sync``::

    uv run python examples/quickstart.py

Uses only public APIs and a deterministic mock model (``FakeEncoder``). Data is written to
``data_dir/quickstart`` (gitignored) and recreated on each run.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from capsule_memory.config import Settings
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

ROOT = Path(__file__).resolve().parents[1]
TURNS: tuple[str, ...] = (
    "How do I cook borscht?",
    "What ingredients does borscht need?",
    "Thanks, that was correct.",
    "How do I cook borscht?",
)


def build_settings() -> Settings:
    """Small threshold so rotation, prefetch and outcome transitions show up quickly."""
    data_dir = ROOT / "data_dir" / "quickstart"
    dictionary = ROOT / "tests" / "fixtures" / "zstd.dict"
    return Settings(  # type: ignore[call-arg]  # _env_file is a pydantic-settings runtime kwarg
        _env_file=None,
        data_dir=data_dir,
        zstd_dict_path=dictionary if dictionary.is_file() else None,
        nsi_seed_path=ROOT / "config" / "nsi_seed.yaml",
        outcome_anchors_path=ROOT / "config" / "outcome_anchors.yaml",
        ann_backend="faiss",
        embedding_dim=64,
        buffer_max_tokens=48,
        slice_fallback_tokens=48,
        outcome_window_turns=1,
        outcome_window_seconds=60.0,
        prefetch_enabled=True,
        prefetch_semantic_top_k=1,
        prefetch_skip_outcomes=("failed",),
        kv_checkpoints_enabled=True,
        log_level="WARNING",
    )


def main() -> None:
    configure_logging(level="WARNING", json=False)
    settings = build_settings()
    if settings.data_dir.exists():
        shutil.rmtree(settings.data_dir)
    settings.data_dir.mkdir(parents=True)

    # TurnExecutor requires a seeded NSI dictionary; seed it once into the same index DB.
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, settings.nsi_seed_path)

    print(f"data dir: {settings.data_dir}")
    with TurnExecutor(settings, session_id="quickstart") as executor:
        for number, text in enumerate(TURNS, start=1):
            output = executor.execute(TurnInput(text))
            if executor.prefetcher is not None:
                executor.prefetcher.drain()  # synchronous for a reproducible quickstart
            rotated = (
                str(output.rotated_capsule_id)[:8] if output.rotated_capsule_id else "-"
            )
            finalized = ", ".join(
                f"{str(item.capsule_id)[:8]}={item.outcome.value}" for item in output.finalized
            )
            print(
                f"turn {number}: routed={len(output.routed)} slices={len(output.slice_uses)} "
                f"cache_hits={output.cache_hits} rotated={rotated} "
                f"routing_source={output.routing_source} prefetch_hit={output.prefetch_hit} "
                f"kv_created={output.kv_checkpoint_created} kv_used={output.kv_checkpoint_used}"
            )
            print(
                f"         finalized=[{finalized or '-'}] "
                f"prefetched={len(output.prefetched)} buffer_tokens={output.buffer_tokens}"
            )
        rows = executor.repository.list_session("quickstart")
    print(f"capsules created: {len(rows)}")
    for row in sorted(rows, key=lambda item: item.seq):
        print(
            f"  {str(row.capsule_id)[:8]} seq={row.seq} tokens={row.token_count} "
            f"outcome={row.outcome.value} content={row.content_status.value}"
        )


if __name__ == "__main__":
    main()
