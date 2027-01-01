"""End-to-end Phase 5 scenario (real SQLite / capsule files / zstd, sync prefetcher).

Covers the Phase 5 chain: adapter bank embeddings -> semantic adapter query finds
``code-reviewer`` (score 1.0) -> a turn with ``routing_source="semantic"`` applies it and
stores ``adapter_ids`` in the capsule meta (read back from the .capsule file) ->
``prefetch_skip_outcomes=("failed",)`` skips failed targets before filling top-k ->
``delete_capsule(cascade="archive")`` archives direct PROVENANCE dependents in one
transaction, deletes the target, invalidates PrefetchCache and leaves dangling PROVENANCE
at the archived dependents."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcTransitionError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput, TurnOutput
from capsule_memory.runtime.prefetch import Prefetcher

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
SEMANTIC_QUERY = "code-reviewer code-review"
ANCHOR_QUERY = "уникальный якорный запрос про суп"


def _settings(make_settings: Callable[..., Settings], **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "buffer_max_tokens": 10,  # rotate on every scenario turn (meta is persisted)
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 100_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 1,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,  # the scenario injects a synchronous prefetcher
        "prefetch_min_score": 0.5,
        "prefetch_semantic_top_k": 1,  # skip failed before filling top-k
        "prefetch_skip_outcomes": ("failed",),
        "kv_checkpoints_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
        "adapter_router_top_k": 2,
        "adapter_router_min_score": 0.5,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _turn(executor: TurnExecutor, clock, text: str, **kwargs: Any) -> TurnOutput:
    clock.advance(1.0)
    return executor.execute(TurnInput(text, **kwargs))


def _put_capsule(executor: TurnExecutor, capsule: Capsule) -> Path:
    settings = executor.settings
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return path


def _prov(source_id: Any) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source_id, slice_range=TokenRange(0, 2), reason="ann_chunk"
    )


def test_phase5_end_to_end_scenario(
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
            session_id="p5-it",
            prefetcher=prefetcher,
            prefetch_cache=cache,
        ) as executor:
            repo = executor.repository
            gc = GarbageCollector.from_settings(
                repo, settings, clock=fake_clock, prefetch_cache=cache
            )

            # --- adapters: embeddings are stored and searchable in the text space ---------
            review = executor.adapter_bank.create(
                name="code-reviewer",
                role="code-review",
                agent_ids=("code-agent",),
                now=fake_clock(),
            )
            helper = executor.adapter_bank.create(
                name="code-helper",
                role="code-assistant",
                agent_ids=("code-agent",),
                now=fake_clock(),
            )
            assert review.name == "code-reviewer"
            review_row = repo.get_adapter(review.adapter_id)
            assert review_row is not None and review_row.embedding is not None
            assert len(review_row.embedding) == repo.embedder.dim * 4
            query_embedding = repo.embedder.embed(SEMANTIC_QUERY)
            hits = repo.find_similar_adapters(
                query_embedding, 2, min_score=settings.adapter_router_min_score
            )
            assert [hit.name for hit in hits] == ["code-reviewer"]
            assert hits[0].adapter_id == review.adapter_id
            assert hits[0].score == pytest.approx(1.0, abs=1e-5)

            # --- semantic turn: routing_source="semantic", applied adapter in capsule meta -
            out1 = _turn(executor, fake_clock, SEMANTIC_QUERY)
            assert out1.turn_index == 1
            assert out1.routing_source == "semantic"
            assert out1.applied_adapters == (str(review.adapter_id),)
            assert out1.rotated_capsule_id is not None
            rotated = out1.rotated_capsule_id
            capsule_row = repo.get_capsule(rotated)
            assert capsule_row is not None
            assert capsule_row.adapter_ids == (str(review.adapter_id),)
            assert capsule_row.agent_id is None
            # the same meta is stored in the .capsule file itself
            meta = CapsuleReader.from_dict_path(settings.zstd_dict_path).read_meta(
                settings.capsules_dir / f"{rotated}.capsule"
            )
            assert meta.adapter_ids == (str(review.adapter_id),)
            assert meta.agent_id is None
            # the semantic hit recorded access on the applied adapter
            review_after = repo.get_adapter(review.adapter_id)
            assert review_after is not None and review_after.access_count == 1
            helper_row = repo.get_adapter(helper.adapter_id)
            assert helper_row is not None and helper_row.access_count == 0

            # --- prefetch_skip_outcomes: failed targets are skipped before top-k ----------
            anchor = capsule_factory(
                session_id="anchor-session",
                seq=0,
                summary=ANCHOR_QUERY,
                outcome=Outcome.FAILED,  # anchors themselves are not filtered by outcome
            )
            _put_capsule(executor, anchor)
            seq_failed = capsule_factory(
                session_id="n-seq", seq=0, summary="seq failed", outcome=Outcome.FAILED
            )
            k_failed = capsule_factory(
                session_id="n-kf", seq=0, summary="knn failed", outcome=Outcome.FAILED
            )
            k_draft = capsule_factory(
                session_id="n-kd", seq=0, summary="knn draft", outcome=Outcome.DRAFT
            )
            for capsule in (seq_failed, k_failed, k_draft):
                _put_capsule(executor, capsule)
            for edge in repo.list_edges(
                src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN
            ):
                repo.remove_edge(
                    str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN
                )
            repo.add_edge(
                str(anchor.capsule_id),
                NodeType.CAPSULE,
                str(seq_failed.capsule_id),
                NodeType.CAPSULE,
                EdgeKind.SEQ_NEXT,
            )
            # failed edge has the higher weight: skipping must happen BEFORE top_k=1,
            # otherwise the only top-1 slot would be wasted on the failed capsule.
            repo.add_edge(
                str(anchor.capsule_id),
                NodeType.CAPSULE,
                str(k_failed.capsule_id),
                NodeType.CAPSULE,
                EdgeKind.SEMANTIC_KNN,
                weight=0.95,
            )
            repo.add_edge(
                str(anchor.capsule_id),
                NodeType.CAPSULE,
                str(k_draft.capsule_id),
                NodeType.CAPSULE,
                EdgeKind.SEMANTIC_KNN,
                weight=0.90,
            )
            # A second executor on the same data_dir with a large buffer (no rotation) runs
            # the anchor turn in its own session, so no fresh rotated capsule competes for
            # prefetch slots in this check.
            anchor_settings = settings.model_copy(update={"buffer_max_tokens": 10_000})
            with TurnExecutor(
                anchor_settings,
                clock=fake_clock,
                session_id="p5-anchor",
                prefetcher=prefetcher,
                prefetch_cache=cache,
            ) as anchor_executor:
                out2 = _turn(anchor_executor, fake_clock, ANCHOR_QUERY)
                assert [c.capsule_id for c in out2.routed] == [anchor.capsule_id]
                assert out2.rotated_capsule_id is None
                assert out2.routing_source == "none"
                assert out2.prefetched == (k_draft.capsule_id,)
            entry = cache.peek(k_draft.capsule_id)
            assert entry is not None and entry.capsule is not None
            for not_prefetched in (
                anchor.capsule_id,
                seq_failed.capsule_id,
                k_failed.capsule_id,
            ):
                assert cache.peek(not_prefetched) is None
            stats = prefetcher.stats()
            assert (stats.scheduled, stats.completed, stats.failed) == (1, 1, 0)

            # --- delete_capsule cascade: dangling blocks; archive archives deps; deleted ---
            source = capsule_factory(session_id="del-src", seq=0, summary="delete source")
            source_path = _put_capsule(executor, source)
            active_dep = capsule_factory(
                session_id="del-a",
                seq=0,
                summary="delete active dep",
                provenance_edges=(_prov(source.capsule_id),),
            )
            active_path = _put_capsule(executor, active_dep)
            archived_dep = capsule_factory(
                session_id="del-arch",
                seq=0,
                summary="delete archived dep",
                content_status=ContentStatus.ARCHIVED,
                provenance_edges=(_prov(source.capsule_id),),
            )
            archived_path = _put_capsule(executor, archived_dep)
            grandchild = capsule_factory(
                session_id="del-gc",
                seq=0,
                summary="delete grandchild",
                provenance_edges=(_prov(active_dep.capsule_id),),
            )
            _put_capsule(executor, grandchild)
            for capsule in (source, active_dep, archived_dep, grandchild):
                cache.put(PrefetchedEntry(capsule_id=capsule.capsule_id, size_bytes=1))

            with pytest.raises(GcTransitionError, match="live PROVENANCE") as excinfo:
                gc.delete_capsule(source.capsule_id)
            assert str(active_dep.capsule_id) in str(excinfo.value)
            assert str(archived_dep.capsule_id) not in str(excinfo.value)
            assert repo.get_capsule(source.capsule_id) is not None
            assert source_path.exists()

            with pytest.raises(GcTransitionError, match="strict") as strict_exc:
                gc.delete_capsule(source.capsule_id, cascade="strict")
            # Phase 6 strict: only active/stale dependents block (archived is not a blocker)
            assert str(active_dep.capsule_id) in str(strict_exc.value)
            assert str(archived_dep.capsule_id) not in str(strict_exc.value)
            assert repo.get_capsule(source.capsule_id) is not None

            archived = gc.delete_capsule(source.capsule_id, cascade="archive")
            assert archived == (active_dep.capsule_id,)
            assert repo.get_capsule(source.capsule_id) is None
            assert repo.store.list_chunks(source.capsule_id) == []
            assert not source_path.exists()
            assert active_path.exists() and archived_path.exists()

            # direct active dependent archived at the GC clock; archived one untouched
            active_row = repo.get_capsule(active_dep.capsule_id)
            assert active_row is not None
            assert active_row.content_status is ContentStatus.ARCHIVED
            assert active_row.updated_at == fake_clock()
            archived_row = repo.get_capsule(archived_dep.capsule_id)
            assert archived_row is not None
            assert archived_row.content_status is ContentStatus.ARCHIVED
            # direct-only cascade: transitive dependents are not followed (Phase 6 adds
            # archive_transitive/strict)
            grandchild_row = repo.get_capsule(grandchild.capsule_id)
            assert grandchild_row is not None
            assert grandchild_row.content_status is ContentStatus.ACTIVE

            # archived dependents keep dangling PROVENANCE edges to the deleted target
            for dep in (active_dep, archived_dep):
                dangling = repo.dangling_provenance(dep.capsule_id)
                assert [
                    (e.source_capsule_id, e.dangling, e.source_content_status)
                    for e in dangling
                ] == [(source.capsule_id, True, None)]
            # the grandchild's edge to the now archived dependent became dangling too
            grandchild_dangling = repo.dangling_provenance(grandchild.capsule_id)
            assert [
                (e.source_capsule_id, e.dangling, e.source_content_status)
                for e in grandchild_dangling
            ] == [(active_dep.capsule_id, True, ContentStatus.ARCHIVED)]
            dangling_ids = set(repo.capsules_with_dangling_provenance())
            assert {
                str(active_dep.capsule_id),
                str(archived_dep.capsule_id),
                str(grandchild.capsule_id),
            } <= dangling_ids

            # PrefetchCache: target + archived dependents invalidated; grandchild kept
            for capsule in (source, active_dep, archived_dep):
                assert capsule.capsule_id not in cache
            assert grandchild.capsule_id in cache
            assert cache.peek(k_draft.capsule_id) is not None
    finally:
        prefetcher.close()
        prefetch_repo.close()
