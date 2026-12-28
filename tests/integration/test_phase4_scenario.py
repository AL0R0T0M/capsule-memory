"""End-to-end Phase 4 scenario (real SQLite / files / zstd, synchronous prefetcher).

Turn 1: first demand load of a capsule -> fake prefill -> .kvpt created (kv_checkpoint_created).
Turn 2: the same capsule again -> checkpoints loaded from .kvpt (kv_checkpoint_used, no create).
Turn 3: rotation creates C0; C0 is prefetched (KNN to the identical seed summary).
Turn 4: C0 is consumed from the PrefetchCache (prefetch_hit), its KV checkpoints are created;
        SEQ_NEXT C0 -> C1 is the first prefetch candidate for the next turn.
Turn 5: C1 (prefetched via SEQ_NEXT) is routed as history -> prefetch_hit.
Then: adapter GC (stale -> archive -> restore, archived skipped by agent routing and rejected
for explicit requests, access does not resurrect archived); checked delete_capsule (blocked by
live PROVENANCE, allowed after archiving the dependents, their PROVENANCE edges stay dangling).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import (
    AdapterGcTransition,
    CapsuleNotFoundError,
    GcTransitionError,
)
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput, TurnOutput
from capsule_memory.runtime.prefetch import Prefetcher
from capsule_memory.runtime.router import AdapterArchivedError

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
QUERY = "уникальный запрос про борщ"
SEED_CHUNKS = (
    Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
    Chunk(chunk_id=1, token_range=TokenRange(3, 5), tokens=(4, 5)),
)


def _settings(make_settings: Callable[..., Settings], **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "buffer_max_tokens": 130,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 100_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 2,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,  # the scenario injects a synchronous prefetcher
        "prefetch_min_score": 0.5,
        "prefetch_semantic_top_k": 2,
        "kv_checkpoints_enabled": True,
        "kv_n_layers": 2,
        "kv_n_heads": 2,
        "kv_d_kv": 8,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _turn(executor: TurnExecutor, clock, text: str, **kwargs: Any) -> TurnOutput:
    clock.advance(1.0)
    return executor.execute(TurnInput(text, **kwargs))


def test_phase4_end_to_end_scenario(
    make_settings: Callable[..., Settings],
    fake_clock,
    capsule_factory: Callable[..., Capsule],
) -> None:
    settings = _settings(make_settings)
    cache = PrefetchCache(
        settings.prefetch_cache_max_bytes, clock=lambda: fake_clock().timestamp()
    )
    prefetch_repo = SqliteIndexRepository.from_settings(settings)
    prefetcher = Prefetcher.from_settings(
        prefetch_repo, cache, settings, sync=True, clock=lambda: 0.0
    )
    try:
        with TurnExecutor(
            settings,
            clock=fake_clock,
            session_id="p4-it",
            prefetcher=prefetcher,
            prefetch_cache=cache,
        ) as executor:
            assert executor.prefetch_cache is cache
            repo = executor.repository
            gc = GarbageCollector.from_settings(
                repo, settings, clock=fake_clock, prefetch_cache=cache
            )

            # Seed capsule from another session; summary == QUERY so it is routed via ANN.
            seed = capsule_factory(
                session_id="seed-session", seq=0, summary=QUERY, chunks=SEED_CHUNKS
            )
            seed_path = settings.capsules_dir / f"{seed.capsule_id}.capsule"
            CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(seed, seed_path)
            repo.create_capsule(seed, file_path=seed_path)
            sid = seed.capsule_id

            # --- turn 1: demand load -> fake prefill -> .kvpt created ---------------------
            out1 = _turn(executor, fake_clock, QUERY)
            assert [c.capsule_id for c in out1.routed] == [sid]
            assert out1.cache_misses == 1 and out1.cache_hits == 0
            assert out1.kv_checkpoint_created is True
            assert out1.kv_checkpoint_used is False
            assert out1.prefetch_hit is False
            seed_links = repo.list_kv_checkpoints(sid)
            assert [chunk_id for chunk_id, _p, _c in seed_links] == [0, 1]
            for chunk_id, kv_path, created in seed_links:
                assert kv_path == settings.kv_dir / f"{sid}.{chunk_id}.kvpt"
                assert kv_path.exists()
                assert created == fake_clock()
            assert out1.rotated_capsule_id is None

            # --- turn 2: the same capsule again -> checkpoints loaded from .kvpt ---------
            out2 = _turn(executor, fake_clock, QUERY)
            assert [c.capsule_id for c in out2.routed] == [sid]
            assert out2.cache_hits == 1 and out2.cache_misses == 0  # slice from SliceCache
            assert out2.kv_checkpoint_used is True
            assert out2.kv_checkpoint_created is False
            assert out2.prefetch_hit is False
            # the index links were not rewritten by the load
            assert repo.list_kv_checkpoints(sid) == seed_links
            assert out2.rotated_capsule_id is None

            # --- turn 3: rotation creates C0; prefetch picks it up via SEMANTIC_KNN ------
            out3 = _turn(executor, fake_clock, QUERY)
            c0 = out3.rotated_capsule_id
            assert c0 is not None
            # no KV links for C0 yet -> the prefetch job unpacks the capsule file itself
            assert out3.prefetched == (c0,)
            c0_entry = cache.peek(c0)
            assert c0_entry is not None and c0_entry.capsule is not None
            assert c0_entry.kv_checkpoints == ()
            assert out3.prefetch_hit is False

            # --- turn 4: C0 consumed from PrefetchCache (prefetch_hit), its KV created ---
            c0_entry_before = cache.peek(c0)
            assert c0_entry_before is not None and c0_entry_before.capsule is not None
            out4 = _turn(executor, fake_clock, QUERY)
            c1 = out4.rotated_capsule_id
            assert c1 is not None and c1 != c0
            assert out4.prefetch_hit is True
            # the prefetched capsule entry was consumed and invalidated; the end-of-turn
            # prefetch then cached a fresh entry for C0 (now with KV checkpoints)
            assert cache.peek(c0) is not c0_entry_before
            assert cache.peek(c0) is not None and cache.peek(c0).kv_checkpoints  # type: ignore[union-attr]
            # C0 was prefetched as a capsule without checkpoints -> its first demand load
            # creates the KV checkpoints now; the seed capsule's checkpoints are reused.
            assert out4.kv_checkpoint_created is True
            assert out4.kv_checkpoint_used is True
            c0_links = repo.list_kv_checkpoints(c0)
            assert c0_links and all(path.exists() for _ch, path, _t in c0_links)
            # next-turn prefetch: SEQ_NEXT C0 -> C1 comes first, then KNN neighbours.
            assert out4.prefetched[0] == c1
            assert set(out4.prefetched) == {c1, sid, c0}
            # C1 had no KV links at prefetch time -> unpacked capsule; c0/sid -> kv entries
            c1_entry = cache.peek(c1)
            assert c1_entry is not None and c1_entry.capsule is not None
            assert cache.peek(sid) is not None and cache.peek(sid).kv_checkpoints  # type: ignore[union-attr]
            assert cache.peek(c0) is not None and cache.peek(c0).kv_checkpoints  # type: ignore[union-attr]

            # --- turn 5: C1 (prefetched via SEQ_NEXT) is routed as history -> hit --------
            c1_entry_before = cache.peek(c1)
            assert c1_entry_before is not None and c1_entry_before.capsule is not None
            out5 = _turn(executor, fake_clock, QUERY)
            c2 = out5.rotated_capsule_id
            assert c2 is not None and c2 not in {c0, c1}
            routed5 = {candidate.capsule_id: candidate for candidate in out5.routed}
            assert c1 in routed5
            # c1 is both the session history and an ANN hit (identical summaries): either
            # source may win depending on tiny float differences in the cosine score
            assert routed5[c1].source in {"history", "ann"}
            assert out5.prefetch_hit is True
            # C1's prefetched capsule entry was consumed (a new entry may have been cached
            # by the end-of-turn prefetch, but never the consumed object)
            assert cache.peek(c1) is not c1_entry_before
            assert out5.kv_checkpoint_created is True  # C1's first demand load
            assert out5.kv_checkpoint_used is True  # second routed capsule (prefetched kv/links)

            # --- adapter GC: stale -> archive -> restore ---------------------------------
            adapter = executor.adapter_bank.create(
                name="code-helper",
                role="assistant",
                agent_ids=("code-agent",),
                now=fake_clock(),
            )
            aid = adapter.adapter_id
            stale_report = gc.mark_adapter_stale(aid)
            assert stale_report.adapter_transitions == (
                AdapterGcTransition(aid, ContentStatus.ACTIVE, ContentStatus.STALE, "manual"),
            )
            # stale adapters are still routed (and would be revived by executor access)
            stale_decision = executor.adapter_router.route_decision(
                TurnInput("вопрос", agent_id="code-agent")
            )
            assert [item.adapter_id for item in stale_decision.adapters] == [aid]
            archived_report = gc.archive_adapter(aid)
            assert archived_report.adapter_transitions == (
                AdapterGcTransition(aid, ContentStatus.STALE, ContentStatus.ARCHIVED, "archive"),
            )
            assert archived_report.adapters_archived == (aid,)
            # explicit request for an archived adapter is a hard error ...
            with pytest.raises(AdapterArchivedError, match="archived"):
                executor.adapter_router.route_decision(
                    TurnInput("вопрос", adapter_ids=(str(aid),))
                )
            # ... while agent routing skips it (soft) and yields an empty stack
            skipped = executor.adapter_router.route_decision(
                TurnInput("вопрос", agent_id="code-agent")
            )
            assert skipped.adapters == () and skipped.agent_id == "code-agent"
            # access does not resurrect an archived adapter
            assert repo.record_adapter_access(aid, now=fake_clock()) is True
            row = repo.get_adapter(aid)
            assert row is not None and row.content_status is ContentStatus.ARCHIVED
            restored = gc.restore_adapter(aid)
            assert restored.adapter_transitions == (
                AdapterGcTransition(aid, ContentStatus.ARCHIVED, ContentStatus.ACTIVE, "restore"),
            )
            active_decision = executor.adapter_router.route_decision(
                TurnInput("вопрос", agent_id="code-agent")
            )
            assert [item.adapter_id for item in active_decision.adapters] == [aid]
            # a turn with the restored adapter applies it again (fake)
            out6 = _turn(executor, fake_clock, "спасибо, всё верно", agent_id="code-agent")
            c3 = out6.rotated_capsule_id
            assert out6.applied_adapters == (str(aid),)
            assert c3 is not None

            # --- delete_capsule: live PROVENANCE blocks, archived dependents stay dangling
            live = repo.live_provenance_sources(c0)
            assert str(c1) in live
            assert set(live) <= {str(c1), str(c2), str(c3)}
            c0_file = settings.capsules_dir / f"{c0}.capsule"
            c0_kv_paths = [path for _ch, path, _t in repo.list_kv_checkpoints(c0)]
            assert c0_file.exists() and c0_kv_paths and all(p.exists() for p in c0_kv_paths)
            cache.put(PrefetchedEntry(capsule_id=c0, size_bytes=1))

            with pytest.raises(GcTransitionError, match="live PROVENANCE") as excinfo:
                gc.delete_capsule(c0)
            assert str(c1) in str(excinfo.value)
            # nothing was deleted or unlinked by the refused call
            assert repo.get_capsule(c0) is not None
            assert c0_file.exists() and all(p.exists() for p in c0_kv_paths)
            assert c0 in cache

            # archive every live dependent -> delete_capsule succeeds
            for dependent_id in repo.live_provenance_sources(c0):
                gc.archive(UUID(dependent_id))
            assert repo.live_provenance_sources(c0) == []
            gc.delete_capsule(c0)
            assert repo.get_capsule(c0) is None
            assert repo.store.list_chunks(c0) == []
            assert repo.list_kv_checkpoints(c0) == []
            assert not c0_file.exists()
            assert all(not path.exists() for path in c0_kv_paths)
            assert c0 not in cache
            # archived dependents keep their PROVENANCE edge to the deleted capsule: dangling
            dangling = repo.dangling_provenance(c1)
            to_c0 = [edge for edge in dangling if edge.source_capsule_id == c0]
            assert to_c0  # all PROVENANCE records C1 -> C0 survive as dangling audit edges
            assert all(edge.dangling is True for edge in to_c0)
            assert all(edge.source_content_status is None for edge in to_c0)
            assert str(c1) in repo.capsules_with_dangling_provenance()
            # no cascade: dependents themselves are kept
            assert repo.get_capsule(c1) is not None and repo.get_capsule(c2) is not None
            # deleting again reports a missing capsule
            with pytest.raises(CapsuleNotFoundError):
                gc.delete_capsule(c0)

            # prefetcher metrics: all sync jobs completed, nothing failed
            stats = prefetcher.stats()
            assert stats.scheduled == stats.completed and stats.failed == 0
    finally:
        prefetcher.close()
        prefetch_repo.close()
