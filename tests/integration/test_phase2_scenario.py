"""End-to-end Phase 2 scenario.

capsules created with NSI groups -> group merged -> resolution with redirect chain ->
source capsule archived -> PROVENANCE edges become dangling -> source restored -> edges
are live again; then TTL GC marks capsules stale and a turn reactivates the ones it loads.
Also covers chunk-ANN slice selection across the scenario.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsulePayload, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcTransitionError
from capsule_memory.index.sqlite_store import EdgeKind
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import SliceSelection, TurnExecutor, TurnInput

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DAY = 24 * 3600.0
QUERY_A = "рецепт борща"
QUERY_B = "погода на завтра"


def _settings(make_settings: Callable[..., Settings]) -> Settings:
    return make_settings(
        ann_backend="brute",
        embedding_dim=64,
        buffer_max_tokens=80,
        slice_fallback_tokens=64,
        cache_capacity_bytes=10_000,
        outcome_window_turns=2,
        outcome_window_seconds=30.0,
        router_top_k=3,
        semantic_knn_k=2,
        slice_top_k=3,
        slice_min_score=0.5,
        stale_after_days=30.0,
        prefetch_enabled=False,
    )


def _status(executor: TurnExecutor, capsule_id: Any) -> ContentStatus:
    row = executor.repository.get_capsule(capsule_id)
    assert row is not None
    return row.content_status


def test_phase2_end_to_end_scenario(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    settings = _settings(make_settings)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)  # version 1: misc/general/code/math

    with TurnExecutor(settings, clock=fake_clock, session_id="p2-it") as executor:
        repository = executor.repository
        gc = GarbageCollector.from_settings(repository, settings, clock=fake_clock)
        nsi = executor.repository.nsi_store
        nsi.add_entry("борщ", aliases=["borscht"], entry_id="borsch", now=T0)  # v2
        nsi.add_entry("суп", entry_id="soup", now=T0)  # v3

        def turn(text: str, group_id: str | None = None) -> Any:
            fake_clock.advance(1.0)
            return executor.execute(TurnInput(text, group_id=group_id))

        # -- capsules: C0 in group borsch, C1/C2 default misc ------------------------------
        out1 = turn(QUERY_A)
        out2 = turn(QUERY_B)
        out3 = turn(QUERY_A, group_id="borsch")
        c0 = out3.rotated_capsule_id
        assert out1.rotated_capsule_id is None and out2.rotated_capsule_id is None
        assert c0 is not None
        row_c0 = repository.get_capsule(c0)
        assert row_c0 is not None and row_c0.nsi_version == 3
        assert repository.capsule_group_entry_id(c0) == "borsch"

        out4 = turn("спасибо, всё верно")
        c1 = out4.rotated_capsule_id
        assert c1 is not None
        assert repository.capsule_group_entry_id(c1) == "misc"

        out5 = turn("ок, продолжай")
        c2 = out5.rotated_capsule_id
        assert c2 is not None
        assert repository.capsule_group_entry_id(c2) == "misc"

        # C1 references C0 via PROVENANCE (carried last turn + pasted fallback slice);
        # C2 references both C1 and C0.
        assert {e.dst_id for e in repository.list_edges(str(c1), kind=EdgeKind.PROVENANCE)} == {
            str(c0)
        }
        assert {
            e.dst_id for e in repository.list_edges(str(c2), kind=EdgeKind.PROVENANCE)
        } == {str(c0), str(c1)}
        assert repository.capsules_with_dangling_provenance() == []

        # -- merge the group, resolve, and create a capsule with the merged reference ------
        nsi.merge_entries("borsch", "soup", now=fake_clock())  # v4
        resolved_c0 = repository.resolve_group(c0)
        assert resolved_c0.entry_id == "soup"
        assert resolved_c0.canonical_name == "суп"
        assert resolved_c0.dangling is False and resolved_c0.fallback_used is False
        assert resolved_c0.nsi_version == 3  # capsule's anchor version is kept
        assert resolved_c0.origin_entry_id == "borsch"
        assert [(hop.from_id, hop.to_id, hop.reason) for hop in resolved_c0.redirect_chain] == [
            ("borsch", "soup", "merged")
        ]
        resolved_c1 = repository.resolve_group(c1)
        assert resolved_c1.entry_id == "misc" and resolved_c1.redirect_chain == ()
        assert resolved_c1.nsi_version == 3 and resolved_c1.dangling is False

        out6 = turn(QUERY_A, group_id="borsch")  # merged reference resolves to "soup"
        c3 = out6.rotated_capsule_id
        assert c3 is not None
        row_c3 = repository.get_capsule(c3)
        assert row_c3 is not None and row_c3.nsi_version == 4
        assert repository.capsule_group_entry_id(c3) == "soup"  # stored as the active target
        resolved_c3 = repository.resolve_group(c3)
        assert resolved_c3.entry_id == "soup" and resolved_c3.redirect_chain == ()
        assert resolved_c3.dangling is False and resolved_c3.origin_entry_id == "soup"
        assert repository.resolve_group(c2).entry_id == "misc"

        # t6 repeated QUERY_A verbatim: chunk ANN picks the user chunks with exactly those
        # tokens across the routed capsules (C0 chunk 0/4, C1 chunk 0) and C2 falls back.
        ann_uses = [u for u in out6.slice_uses if u.selection is SliceSelection.ANN_CHUNK]
        assert {(u.capsule_id, u.chunk_id) for u in ann_uses} == {(c0, 0), (c0, 4), (c1, 0)}
        assert all(
            u.score is not None and u.score == pytest.approx(1.0, abs=1e-5) for u in ann_uses
        )
        assert any(
            u.capsule_id == c2 and u.selection is SliceSelection.FALLBACK_TAIL
            for u in out6.slice_uses
        )
        c3_provenance = repository.list_edges(str(c3), kind=EdgeKind.PROVENANCE)
        c3_reasons = sorted(e.metadata["reason"] for e in c3_provenance if e.metadata)
        assert c3_reasons == [
            "ann_chunk",
            "ann_chunk",
            "ann_chunk",
            "fallback_tail",
            "rotation_carry",
        ]
        assert all(not edge.dangling for edge in repository.dangling_provenance(c3))

        # -- archive the source capsule: dependents stay, their provenance turns dangling --
        archive_report = gc.archive(c0)
        assert archive_report.archived == (c0,)
        assert _status(executor, c0) is ContentStatus.ARCHIVED
        for dependent in (c1, c2, c3):
            assert _status(executor, dependent) is ContentStatus.ACTIVE  # no cascade
        dangling_sources = set(repository.capsules_with_dangling_provenance())
        assert dangling_sources == {str(c1), str(c2), str(c3)}
        c1_edges = repository.dangling_provenance(c1)
        assert c1_edges and all(edge.dangling for edge in c1_edges)
        assert all(
            edge.source_content_status is ContentStatus.ARCHIVED for edge in c1_edges
        )
        c3_edges = repository.dangling_provenance(c3)
        dangling_c3 = [edge for edge in c3_edges if edge.source_capsule_id == c0]
        assert len(dangling_c3) == 2 and all(edge.dangling for edge in dangling_c3)
        assert [edge.reason for edge in dangling_c3] == ["ann_chunk", "ann_chunk"]
        # the archived capsule is not returned by ANN searches any more ...
        assert c0 not in {hit.capsule_id for hit in repository.find_similar(QUERY_A, 5)}
        assert c0 not in {
            hit.capsule_id
            for hit in repository.find_similar_chunks(executor.encoder.embed(QUERY_A), 10)
        }
        # ... while group resolution is independent of content_status
        assert repository.resolve_group(c0).entry_id == "soup"

        # -- restore: capsule active again, provenance edges live again --------------------
        restore_report = gc.restore(c0)
        assert restore_report.restored == (c0,)
        assert _status(executor, c0) is ContentStatus.ACTIVE
        assert repository.capsules_with_dangling_provenance() == []
        assert all(not edge.dangling for edge in repository.dangling_provenance(c1))
        assert all(not edge.dangling for edge in repository.dangling_provenance(c3))
        assert c0 in {hit.capsule_id for hit in repository.find_similar(QUERY_A, 5)}
        assert c0 in {
            hit.capsule_id
            for hit in repository.find_similar_chunks(executor.encoder.embed(QUERY_A), 10)
        }

        # -- TTL GC: 31 days later everything is stale; a turn reactivates what it loads ----
        fake_clock.advance(31 * DAY)
        ttl_report = gc.run()
        assert set(ttl_report.marked_stale) == {c0, c1, c2, c3}
        assert ttl_report.scanned == 4
        assert all(
            _status(executor, cid) is ContentStatus.STALE for cid in (c0, c1, c2, c3)
        )
        assert gc.run().transitions == ()  # nothing left active -> nothing to mark

        out7 = turn(QUERY_A)
        routed_ids = {c.capsule_id for c in out7.routed}
        # history (C3) and the capsule-ANN match (C0) are loaded; demand load reactivates
        # exactly the routed capsules that actually got slices
        assert {c0, c3} <= routed_ids
        assert set(out7.reactivated) == routed_ids
        for cid in (c0, c1, c2, c3):
            expected = ContentStatus.ACTIVE if cid in routed_ids else ContentStatus.STALE
            assert _status(executor, cid) is expected
            row = repository.get_capsule(cid)
            assert row is not None
            if cid in routed_ids:
                assert row.last_accessed_at == fake_clock()  # TTL anchor refreshed
                assert row.access_count >= 1
        assert all(
            slice_use.capsule_id in routed_ids for slice_use in out7.slice_uses
        )
        # the ANN slices of the reactivated capsules are real chunk selections again
        assert any(
            use.selection is SliceSelection.ANN_CHUNK and use.capsule_id == c0
            for use in out7.slice_uses
        )
        # turns after the TTL jump happened at "now": the reactivated capsules are not stale
        assert gc.run().marked_stale == ()
        still_stale = {
            cid for cid in (c0, c1, c2, c3) if _status(executor, cid) is ContentStatus.STALE
        }
        assert still_stale == {c0, c1, c2, c3} - routed_ids


def test_phase1_style_capsule_without_group_resolves_to_misc(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    """A capsule written before Phase 2 (string nsi_version, no IN_GROUP) falls back to misc."""
    settings = _settings(make_settings)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    with TurnExecutor(settings, clock=fake_clock, session_id="legacy-session") as executor:
        # legacy-style capsule: string nsi_version, no IN_GROUP edge
        capsule = Capsule(
            capsule_id=uuid7(),
            timestamp=T0,
            session_id="legacy-session",
            seq=0,
            tokenizer_id=settings.tokenizer_id,
            model_id=settings.model_id,
            nsi_version="nsi-0.1",
            payload=CapsulePayload(query="старая капсула", answer="ответ"),
            chunks=(Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),),
            summary="старая капсула",
        )
        path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
        CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
        executor.repository.create_capsule(capsule, file_path=path)
        executor.repository.remove_edge(
            str(capsule.capsule_id), "misc", EdgeKind.IN_GROUP
        )
        assert executor.repository.capsule_group_entry_id(capsule.capsule_id) is None
        resolved = executor.repository.resolve_group(capsule.capsule_id)
        assert resolved.entry_id == "misc" and resolved.canonical_name == "misc"
        assert resolved.dangling is True and resolved.fallback_used is True
        assert resolved.origin_entry_id is None and resolved.nsi_version is None
        # the legacy capsule is still routable and gets slices (fallback tail via history)
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput("что-то новое"))
        assert out.routed and out.routed[0].capsule_id == capsule.capsule_id
        assert out.slice_uses and out.slice_uses[0].capsule_id == capsule.capsule_id
        # newly created capsules use the current NSI version and misc by default
        out2 = executor.execute(TurnInput("ещё один вопрос про старую капсулу"))
        created = out.rotated_capsule_id or out2.rotated_capsule_id
        assert created is not None
        row = executor.repository.get_capsule(created)
        assert row is not None and row.nsi_version == 1


def test_archived_capsule_stays_archived_until_explicit_restore(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    """Archived capsules never come back through access; only gc.restore revives them."""
    settings = _settings(make_settings)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    with TurnExecutor(settings, clock=fake_clock, session_id="gc-it") as executor:
        gc = GarbageCollector.from_settings(executor.repository, settings, clock=fake_clock)
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            fake_clock.advance(1.0)
            out = executor.execute(TurnInput(text))
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        gc.archive(c0)
        with pytest.raises(GcTransitionError, match="archived"):
            gc.mark_stale(c0)

        # turns cannot revive it: archived capsules are excluded from routing and ANN
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput(QUERY_A))
        assert c0 not in {c.capsule_id for c in out.routed}
        assert out.reactivated == ()
        row = executor.repository.get_capsule(c0)
        assert row is not None and row.content_status is ContentStatus.ARCHIVED

        # restore is the only way back; a second restore is rejected as not archived
        assert gc.restore(c0).restored == (c0,)
        assert executor.repository.get_capsule(c0).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
        with pytest.raises(GcTransitionError, match="not archived"):
            gc.restore(c0)
        with pytest.raises(GcTransitionError, match="not archived"):
            gc.restore(c0)
