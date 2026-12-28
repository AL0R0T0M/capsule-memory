"""Tests for the GC package: TTL, mark_stale, archive (+ audit), restore, stale -> active."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import (
    CapsuleNotFoundError,
    GcError,
    GcReport,
    GcTransition,
    GcTransitionError,
)
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DIM = 8


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[SqliteIndexRepository]:
    repository = SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute"
    )
    try:
        yield repository
    finally:
        repository.close()


@pytest.fixture
def gc(repo: SqliteIndexRepository, fake_clock) -> GarbageCollector:
    return GarbageCollector(repo, stale_after_days=30.0, clock=fake_clock)


def status_of(repo: SqliteIndexRepository, capsule: Capsule) -> ContentStatus:
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    return row.content_status


# --- models ------------------------------------------------------------------------------


def test_transition_and_report_models() -> None:
    capsule_id = uuid7()
    stale = GcTransition(capsule_id, ContentStatus.ACTIVE, ContentStatus.STALE, "ttl")
    archived = GcTransition(
        capsule_id, ContentStatus.STALE, ContentStatus.ARCHIVED, "archive"
    )
    restored = GcTransition(capsule_id, ContentStatus.ARCHIVED, ContentStatus.ACTIVE, "restore")
    report = GcReport(scanned=5, transitions=(stale, archived, restored))
    assert report.changed == 3
    assert report.capsule_ids == (capsule_id, capsule_id, capsule_id)
    assert report.marked_stale == (capsule_id,)
    assert report.archived == (capsule_id,)
    assert report.restored == (capsule_id,)
    empty = GcReport()
    assert empty.scanned == 0 and empty.changed == 0 and empty.transitions == ()
    assert GcReport(transitions=[stale]).transitions == (stale,)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="from_status"):
        GcTransition(capsule_id, "active", ContentStatus.STALE, "ttl")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="to_status"):
        GcTransition(capsule_id, ContentStatus.ACTIVE, "stale", "ttl")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="change the status"):
        GcTransition(capsule_id, ContentStatus.ACTIVE, ContentStatus.ACTIVE, "noop")
    with pytest.raises(ValueError, match="reason"):
        GcTransition(capsule_id, ContentStatus.ACTIVE, ContentStatus.STALE, " ")
    with pytest.raises(ValueError, match="scanned"):
        GcReport(scanned=-1)
    with pytest.raises(ValueError, match="scanned"):
        GcReport(scanned=True)  # type: ignore[arg-type]
    assert issubclass(GcTransitionError, GcError)
    assert issubclass(CapsuleNotFoundError, LookupError)


def test_constructor_validation(repo: SqliteIndexRepository, fake_clock) -> None:
    for bad in (0.0, -1.0, False):
        with pytest.raises(ValueError, match="stale_after_days"):
            GarbageCollector(repo, stale_after_days=bad)  # type: ignore[arg-type]
    collector = GarbageCollector(repo, stale_after_days=1.5, clock=fake_clock)
    assert collector.stale_after_days == 1.5


def test_from_settings_uses_stale_after_days(
    repo: SqliteIndexRepository, make_settings: Callable[..., Any], fake_clock
) -> None:
    settings = make_settings(stale_after_days=12.5)
    collector = GarbageCollector.from_settings(repo, settings, clock=fake_clock)
    assert collector.stale_after_days == 12.5


def test_naive_clock_is_rejected(repo: SqliteIndexRepository) -> None:
    collector = GarbageCollector(repo, clock=lambda: datetime(2026, 1, 1, 12, 0, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        collector.run()


# --- TTL run -----------------------------------------------------------------------------


def test_run_marks_only_expired_active_capsules_stale(
    repo: SqliteIndexRepository,
    gc: GarbageCollector,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    old = capsule_factory(summary="старая", seq=0, timestamp=T0 - timedelta(days=31))
    repo.create_capsule(old)
    fresh = capsule_factory(
        summary="свежая", seq=1, timestamp=T0 - timedelta(days=10)
    )
    repo.create_capsule(fresh)
    fake_clock.advance(0.0)

    report = gc.run()
    assert isinstance(report, GcReport)
    assert report.scanned == 2
    assert report.marked_stale == (old.capsule_id,)
    assert report.changed == 1
    transition = report.transitions[0]
    assert transition.from_status is ContentStatus.ACTIVE
    assert transition.to_status is ContentStatus.STALE
    assert transition.reason == "ttl"
    assert status_of(repo, old) is ContentStatus.STALE
    assert status_of(repo, fresh) is ContentStatus.ACTIVE

    # a second run only scans the remaining active capsule and changes nothing
    again = gc.run()
    assert again.scanned == 1
    assert again.transitions == ()
    assert status_of(repo, old) is ContentStatus.STALE  # stale is not re-staled


def test_ttl_boundary_is_strict(repo: SqliteIndexRepository, capsule_factory, fake_clock) -> None:
    collector = GarbageCollector(repo, stale_after_days=30.0, clock=fake_clock)
    exactly = capsule_factory(
        summary="ровно на границе", seq=0, timestamp=T0 - timedelta(days=30)
    )
    expired = capsule_factory(
        summary="чуть старее", seq=1, timestamp=T0 - timedelta(days=30, seconds=1)
    )
    repo.create_capsule(exactly)
    repo.create_capsule(expired)

    report = collector.run()
    assert report.marked_stale == (expired.capsule_id,)
    assert status_of(repo, exactly) is ContentStatus.ACTIVE


def test_run_ignores_stale_and_archived_capsules(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory
) -> None:
    archived = capsule_factory(summary="архив", seq=0, timestamp=T0 - timedelta(days=100))
    stale = capsule_factory(summary="уже stale", seq=1, timestamp=T0 - timedelta(days=100))
    repo.create_capsule(archived)
    repo.create_capsule(stale)
    assert repo.update_content_status(archived.capsule_id, ContentStatus.ARCHIVED, now=T0)
    assert repo.update_content_status(stale.capsule_id, ContentStatus.STALE, now=T0)

    report = gc.run()
    assert report.scanned == 0
    assert report.transitions == ()
    assert status_of(repo, archived) is ContentStatus.ARCHIVED
    assert status_of(repo, stale) is ContentStatus.STALE


def test_run_never_archives(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory
) -> None:
    very_old = capsule_factory(
        summary="очень старая", seq=0, timestamp=T0 - timedelta(days=3650)
    )
    repo.create_capsule(very_old)
    gc.run()
    gc.run()
    assert status_of(repo, very_old) is ContentStatus.STALE


def test_access_refreshes_ttl_anchor(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, fake_clock
) -> None:
    capsule = capsule_factory(summary="доступ", seq=0, timestamp=T0 - timedelta(days=20))
    repo.create_capsule(capsule)
    fake_clock.advance(15 * 24 * 3600)  # 35 days since creation, 15 since... access below
    assert repo.record_access(capsule.capsule_id, now=fake_clock())  # refreshes anchor
    assert gc.run().transitions == ()  # accessed just now
    fake_clock.advance(29 * 24 * 3600)
    assert gc.run().transitions == ()
    fake_clock.advance(2 * 24 * 3600)  # 31 days since the access
    report = gc.run()
    assert report.marked_stale == (capsule.capsule_id,)
    assert status_of(repo, capsule) is ContentStatus.STALE


# --- mark_stale / archive / restore ------------------------------------------------------


def test_mark_stale_transitions(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, fake_clock
) -> None:
    capsule = capsule_factory(summary="ручной stale", seq=0)
    repo.create_capsule(capsule)
    fake_clock.advance(5.0)
    report = gc.mark_stale(capsule.capsule_id)
    assert report.scanned == 1
    assert [(t.from_status, t.to_status, t.reason) for t in report.transitions] == [
        (ContentStatus.ACTIVE, ContentStatus.STALE, "manual")
    ]
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.content_status is ContentStatus.STALE
    assert row.last_accessed_at == T0  # mark_stale does not pretend to be an access
    assert row.updated_at == fake_clock()

    # already stale -> no-op report
    second = gc.mark_stale(capsule.capsule_id)
    assert second == GcReport(scanned=1, transitions=())

    # archived -> not allowed
    gc.archive(capsule.capsule_id)
    with pytest.raises(GcTransitionError, match="archived"):
        gc.mark_stale(capsule.capsule_id)
    with pytest.raises(CapsuleNotFoundError):
        gc.mark_stale(uuid7())


def test_stale_becomes_active_on_access(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, fake_clock
) -> None:
    capsule = capsule_factory(summary="вернётся при обращении", seq=0)
    repo.create_capsule(capsule)
    gc.mark_stale(capsule.capsule_id)
    fake_clock.advance(100.0)
    assert repo.record_access(capsule.capsule_id, now=fake_clock()) is True
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.content_status is ContentStatus.ACTIVE
    assert row.last_accessed_at == fake_clock()
    assert row.access_count == 1
    # TTL counts from the new access again
    assert gc.run().transitions == ()


def test_archive_from_active_and_from_stale(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, fake_clock
) -> None:
    active = capsule_factory(summary="активная", seq=0)
    stale = capsule_factory(summary="stale", seq=1)
    repo.create_capsule(active)
    repo.create_capsule(stale)
    gc.mark_stale(stale.capsule_id)
    fake_clock.advance(3.0)

    report_active = gc.archive(active.capsule_id)
    assert [
        (t.from_status, t.to_status, t.reason) for t in report_active.transitions
    ] == [(ContentStatus.ACTIVE, ContentStatus.ARCHIVED, "archive")]
    report_stale = gc.archive(stale.capsule_id)
    assert [
        (t.from_status, t.to_status, t.reason) for t in report_stale.transitions
    ] == [(ContentStatus.STALE, ContentStatus.ARCHIVED, "archive")]
    assert status_of(repo, active) is ContentStatus.ARCHIVED
    assert status_of(repo, stale) is ContentStatus.ARCHIVED

    # already archived -> idempotent no-op
    assert gc.archive(active.capsule_id) == GcReport(scanned=1, transitions=())
    with pytest.raises(CapsuleNotFoundError):
        gc.archive(uuid7())


def test_restore_transitions_and_refreshes_anchor(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, fake_clock
) -> None:
    capsule = capsule_factory(summary="восстановить", seq=0, timestamp=T0 - timedelta(days=100))
    repo.create_capsule(capsule)
    # active or stale cannot be restored explicitly
    with pytest.raises(GcTransitionError, match="not archived"):
        gc.restore(capsule.capsule_id)
    gc.mark_stale(capsule.capsule_id)
    with pytest.raises(GcTransitionError, match="not archived"):
        gc.restore(capsule.capsule_id)

    gc.archive(capsule.capsule_id)
    fake_clock.advance(10.0)
    report = gc.restore(capsule.capsule_id)
    assert report.restored == (capsule.capsule_id,)
    assert [(t.from_status, t.to_status, t.reason) for t in report.transitions] == [
        (ContentStatus.ARCHIVED, ContentStatus.ACTIVE, "restore")
    ]
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.content_status is ContentStatus.ACTIVE
    assert row.last_accessed_at == fake_clock()  # refreshed, otherwise it would stale at once
    assert row.updated_at == fake_clock()
    # the restored capsule is not immediately stale despite being 100 days "old"
    assert gc.run().transitions == ()
    with pytest.raises(CapsuleNotFoundError):
        gc.restore(uuid7())


def test_record_access_does_not_revive_archived_via_gc_paths(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory
) -> None:
    capsule = capsule_factory(summary="архив не воскресает", seq=0)
    repo.create_capsule(capsule)
    gc.archive(capsule.capsule_id)
    assert repo.record_access(capsule.capsule_id, now=T0 + timedelta(hours=1))
    assert status_of(repo, capsule) is ContentStatus.ARCHIVED
    assert gc.run().transitions == ()
    assert status_of(repo, capsule) is ContentStatus.ARCHIVED


# --- audit log and provenance ------------------------------------------------------------


def test_archive_audit_log_lists_affected_provenance_edges(
    repo: SqliteIndexRepository,
    gc: GarbageCollector,
    capsule_factory: Callable[..., Capsule],
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    source = capsule_factory(summary="источник", seq=0)
    dependent_one = capsule_factory(
        summary="зависимый 1",
        seq=1,
        provenance_edges=(
            ProvenanceEdge(source.capsule_id, TokenRange(0, 2), "rotation_carry"),
            ProvenanceEdge(source.capsule_id, TokenRange(2, 4), "ann_chunk"),
        ),
    )
    dependent_two = capsule_factory(
        summary="зависимый 2",
        seq=2,
        provenance_edges=(ProvenanceEdge(source.capsule_id, TokenRange(0, 1), "fallback_tail"),),
    )
    for capsule in (source, dependent_one, dependent_two):
        repo.create_capsule(capsule)
    capsys.readouterr()

    report = gc.archive(source.capsule_id)
    assert report.archived == (source.capsule_id,)
    out = capsys.readouterr().out
    assert '"event": "gc_capsule_archived"' in out
    assert '"affected_count": 3' in out
    assert str(dependent_one.capsule_id) in out
    assert str(dependent_two.capsule_id) in out
    assert '"reason": "rotation_carry"' in out
    assert '"reason": "ann_chunk"' in out
    assert '"reason": "fallback_tail"' in out
    assert str(source.capsule_id) in out

    # no cascade: dependents stay active, their provenance edges just become dangling
    assert status_of(repo, dependent_one) is ContentStatus.ACTIVE
    assert status_of(repo, dependent_two) is ContentStatus.ACTIVE
    edges_one = repo.dangling_provenance(dependent_one.capsule_id)
    assert len(edges_one) == 2 and all(edge.dangling for edge in edges_one)
    edges_two = repo.dangling_provenance(dependent_two.capsule_id)
    assert len(edges_two) == 1 and edges_two[0].dangling is True
    assert set(repo.capsules_with_dangling_provenance()) == {
        str(dependent_one.capsule_id),
        str(dependent_two.capsule_id),
    }

    # restore makes the edges non-dangling again
    gc.restore(source.capsule_id)
    assert repo.capsules_with_dangling_provenance() == []
    assert all(
        not edge.dangling for edge in repo.dangling_provenance(dependent_one.capsule_id)
    )
    assert status_of(repo, source) is ContentStatus.ACTIVE


def test_archive_audit_log_without_dependents(
    repo: SqliteIndexRepository,
    gc: GarbageCollector,
    capsule_factory: Callable[..., Capsule],
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    lonely = capsule_factory(summary="без зависимых", seq=0)
    repo.create_capsule(lonely)
    capsys.readouterr()
    gc.archive(lonely.capsule_id)
    out = capsys.readouterr().out
    assert '"event": "gc_capsule_archived"' in out
    assert '"affected_provenance_edges": []' in out
    assert '"affected_count": 0' in out
    assert repo.capsules_with_dangling_provenance() == []


def test_run_logs_ttl_transitions(
    repo: SqliteIndexRepository, gc: GarbageCollector, capsule_factory, capsys
) -> None:
    configure_logging(level="INFO", json=True)
    old = capsule_factory(summary="старая", seq=0, timestamp=T0 - timedelta(days=40))
    repo.create_capsule(old)
    capsys.readouterr()
    gc.run()
    out = capsys.readouterr().out
    assert '"event": "gc_marked_stale"' in out
    assert '"reason": "ttl"' in out
    assert '"event": "gc_run"' in out
    assert str(old.capsule_id) in out
