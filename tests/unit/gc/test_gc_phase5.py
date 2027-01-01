"""Phase 5 GC tests: cascading ``delete_capsule`` (dangling / archive / strict),
``gc_cascade_archive`` logging, PrefetchCache invalidation for target + archived
dependents, mapping of ``ProvenanceDependentsError`` to ``GcTransitionError``."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import CapsuleNotFoundError, GcTransitionError
from capsule_memory.index.repository import (
    ProvenanceDependentsError,
    SqliteIndexRepository,
)
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import KvCheckpointBank

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
DIM = 8


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    kv_bank: KvCheckpointBank
    cache: PrefetchCache


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


@pytest.fixture
def env(make_settings: Callable[..., Settings], tmp_path: Path) -> Iterator[_Env]:
    settings = make_settings(
        data_dir=tmp_path / "data",
        ann_backend="brute",
        embedding_dim=DIM,
        zstd_dict_path=None,
        kv_n_layers=2,
        kv_n_heads=2,
        kv_d_kv=4,
    )
    repository = SqliteIndexRepository.from_settings(settings)
    try:
        yield _Env(
            settings=settings,
            repository=repository,
            kv_bank=KvCheckpointBank.from_settings(repository, settings),
            cache=PrefetchCache(10_000),
        )
    finally:
        repository.close()


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for record in caplog.records:
        try:
            data = json.loads(record.getMessage())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and data.get("event") == name:
            events.append(data)
    return events


def _prov(source: Capsule) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source.capsule_id,
        slice_range=TokenRange(0, 3),
        reason="ann_chunk",
    )


def _add_capsule(
    env: _Env, capsule_factory: Callable[..., Capsule], **overrides: Any
) -> tuple[Capsule, Path]:
    capsule: Capsule = capsule_factory(**overrides)
    path = env.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"capsule-file-placeholder")
    env.repository.create_capsule(capsule, file_path=path)
    return capsule, path


def _prefetch_entry(capsule_id: UUID) -> PrefetchedEntry:
    return PrefetchedEntry(capsule_id=capsule_id, size_bytes=1)


# --- dangling ----------------------------------------------------------------------------


def test_gc_delete_dangling_blocks_live_and_maps_error(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    source, source_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="src")
    active_dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="active-dep",
        provenance_edges=(_prov(source),),
    )
    archived_dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s3",
        seq=0,
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source),),
    )
    env.kv_bank.create(source.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_path = repo.kv_checkpoint_path(source.capsule_id, 0)
    assert kv_path is not None
    env.cache.put(_prefetch_entry(source.capsule_id))
    env.cache.put(_prefetch_entry(active_dep.capsule_id))
    gc = GarbageCollector.from_settings(
        repo, env.settings, clock=fake_clock, prefetch_cache=env.cache
    )

    for kwargs in ({}, {"cascade": "dangling"}):
        with pytest.raises(GcTransitionError, match="live PROVENANCE") as excinfo:
            gc.delete_capsule(source.capsule_id, **kwargs)  # type: ignore[arg-type]
        assert str(active_dep.capsule_id) in str(excinfo.value)
        assert str(archived_dep.capsule_id) not in str(excinfo.value)
        assert "(archive them first)" in str(excinfo.value)
    # nothing changed on a refused delete
    assert repo.get_capsule(source.capsule_id) is not None
    assert source_path.exists() and kv_path.exists()
    assert source.capsule_id in env.cache
    assert _events(caplog, "gc_cascade_archive") == []
    assert _events(caplog, "gc_capsule_deleted") == []


def test_gc_delete_dangling_allows_only_archived_dependents(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    source, source_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="src")
    archived_dep, dep_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source),),
    )
    gc = GarbageCollector.from_settings(repo, env.settings, clock=fake_clock)
    archived = gc.delete_capsule(source.capsule_id)
    assert archived == ()
    assert repo.get_capsule(source.capsule_id) is None
    assert not source_path.exists()
    assert repo.get_capsule(archived_dep.capsule_id) is not None
    assert dep_path.exists()
    dangling = repo.dangling_provenance(archived_dep.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling] == [
        (source.capsule_id, True)
    ]
    assert _events(caplog, "gc_cascade_archive") == []


# --- archive -----------------------------------------------------------------------------


def test_gc_delete_archive_archives_dependents_logs_and_invalidates_cache(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    source, source_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="src")
    active_dep, active_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="active-dep",
        provenance_edges=(_prov(source),),
    )
    stale_dep, stale_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s3",
        seq=0,
        summary="stale-dep",
        provenance_edges=(_prov(source),),
    )
    archived_dep, archived_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s4",
        seq=0,
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source),),
    )
    grandchild, grandchild_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s5",
        seq=0,
        summary="grandchild",
        provenance_edges=(_prov(active_dep),),
    )
    unrelated, unrelated_path = _add_capsule(
        env, capsule_factory, session_id="s6", seq=0, summary="unrelated"
    )
    gc = GarbageCollector.from_settings(
        repo, env.settings, clock=fake_clock, prefetch_cache=env.cache
    )
    gc.mark_stale(stale_dep.capsule_id)  # T0
    env.kv_bank.create(source.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_path = repo.kv_checkpoint_path(source.capsule_id, 0)
    assert kv_path is not None
    for capsule in (source, active_dep, stale_dep, archived_dep, grandchild, unrelated):
        env.cache.put(_prefetch_entry(capsule.capsule_id))
    fake_clock.advance(3600)  # T1: the cascade must stamp updated_at with the GC clock
    caplog.clear()

    archived = gc.delete_capsule(source.capsule_id, cascade="archive")
    expected_ids = tuple(sorted([active_dep.capsule_id, stale_dep.capsule_id], key=str))
    assert archived == expected_ids

    # target deleted; direct active/stale dependents archived at T1; already archived untouched
    assert repo.get_capsule(source.capsule_id) is None
    assert repo.store.list_chunks(source.capsule_id) == []
    for dep in (active_dep, stale_dep):
        row = repo.get_capsule(dep.capsule_id)
        assert row is not None
        assert row.content_status is ContentStatus.ARCHIVED
        assert row.updated_at == T1
    archived_row = repo.get_capsule(archived_dep.capsule_id)
    assert archived_row is not None
    assert archived_row.content_status is ContentStatus.ARCHIVED
    assert archived_row.updated_at == T0
    # direct-only cascade: the transitive dependent is NOT archived (Phase 6 adds
    # archive_transitive/strict)
    grandchild_row = repo.get_capsule(grandchild.capsule_id)
    assert grandchild_row is not None and grandchild_row.content_status is ContentStatus.ACTIVE
    unrelated_row = repo.get_capsule(unrelated.capsule_id)
    assert unrelated_row is not None and unrelated_row.content_status is ContentStatus.ACTIVE

    # files: target unlinked, dependents' files stay
    assert not source_path.exists() and not kv_path.exists()
    for path in (active_path, stale_path, archived_path, grandchild_path, unrelated_path):
        assert path.exists()

    # all direct dependents' PROVENANCE edges stay as dangling audit records
    for dep in (active_dep, stale_dep, archived_dep):
        dangling = repo.dangling_provenance(dep.capsule_id)
        assert [(e.source_capsule_id, e.dangling) for e in dangling] == [
            (source.capsule_id, True)
        ]

    # PrefetchCache: target + archived dependents invalidated; unrelated stays
    for capsule in (source, active_dep, stale_dep, archived_dep):
        assert capsule.capsule_id not in env.cache
    assert grandchild.capsule_id in env.cache
    assert unrelated.capsule_id in env.cache

    # audit log: archived ids of the direct dependents archived by the cascade + count
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["capsule_id"] == str(source.capsule_id)
    assert cascade_events[0]["archived_ids"] == sorted(str(item) for item in expected_ids)
    assert cascade_events[0]["count"] == 2
    deleted_events = _events(caplog, "gc_capsule_deleted")
    assert len(deleted_events) == 1


def test_gc_delete_archive_without_dependents_returns_empty_and_no_cascade_log(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    solo, solo_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="solo")
    env.cache.put(_prefetch_entry(solo.capsule_id))
    repo = env.repository
    gc = GarbageCollector.from_settings(
        repo, env.settings, clock=fake_clock, prefetch_cache=env.cache
    )
    caplog.clear()
    assert gc.delete_capsule(solo.capsule_id, cascade="archive") == ()
    assert repo.get_capsule(solo.capsule_id) is None
    assert not solo_path.exists()
    assert solo.capsule_id not in env.cache
    assert _events(caplog, "gc_cascade_archive") == []


def test_gc_delete_archive_maps_repository_dependents_error(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    source, source_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="src")
    dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="dep",
        provenance_edges=(_prov(source),),
    )
    env.cache.put(_prefetch_entry(source.capsule_id))
    env.cache.put(_prefetch_entry(dep.capsule_id))
    gc = GarbageCollector.from_settings(
        repo, env.settings, clock=fake_clock, prefetch_cache=env.cache
    )

    def refuse(capsule_id: UUID, **kwargs: Any) -> bool:
        raise ProvenanceDependentsError(capsule_id, [str(dep.capsule_id)], "archive")

    monkeypatch.setattr(repo, "delete_capsule", refuse)
    with pytest.raises(GcTransitionError, match="still referenced by PROVENANCE") as excinfo:
        gc.delete_capsule(source.capsule_id, cascade="archive")
    assert str(dep.capsule_id) in str(excinfo.value)
    assert "archive" in str(excinfo.value)
    # the repository refused before any change: target/file/cache untouched
    assert repo.get_capsule(source.capsule_id) is not None
    assert source_path.exists()
    assert source.capsule_id in env.cache and dep.capsule_id in env.cache
    assert _events(caplog, "gc_cascade_archive") == []


# --- strict + validation -----------------------------------------------------------------


def test_gc_delete_strict_blocks_live_and_allows_archived_only(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    source, source_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="src")
    active_dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="active-dep",
        provenance_edges=(_prov(source),),
    )
    gc = GarbageCollector.from_settings(repo, env.settings, clock=fake_clock)
    caplog.clear()
    with pytest.raises(GcTransitionError, match="strict") as excinfo:
        gc.delete_capsule(source.capsule_id, cascade="strict")
    assert str(active_dep.capsule_id) in str(excinfo.value)
    assert repo.get_capsule(source.capsule_id) is not None
    assert source_path.exists()
    strict_blocked = _events(caplog, "gc_delete_strict_blocked")
    assert len(strict_blocked) == 1
    assert strict_blocked[0]["dependent_ids"] == [str(active_dep.capsule_id)]

    # archived-only dependent: strict passes in Phase 6 (breaking change vs Phase 5)
    archived_source, archived_path = _add_capsule(
        env, capsule_factory, session_id="s4", seq=0, summary="archived-src"
    )
    archived_dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s5",
        seq=0,
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(archived_source),),
    )
    assert gc.delete_capsule(archived_source.capsule_id, cascade="strict") == ()
    assert repo.get_capsule(archived_source.capsule_id) is None
    assert not archived_path.exists()
    assert repo.get_capsule(archived_dep.capsule_id) is not None

    # the same target without dependents is deleted by strict
    lonely, lonely_path = _add_capsule(
        env, capsule_factory, session_id="s3", seq=0, summary="lonely"
    )
    assert gc.delete_capsule(lonely.capsule_id, cascade="strict") == ()
    assert repo.get_capsule(lonely.capsule_id) is None
    assert not lonely_path.exists()


def test_gc_delete_validation_unknown_cascade_and_missing_capsule(
    env: _Env, capsule_factory: Callable[..., Capsule], fake_clock
) -> None:
    gc = GarbageCollector.from_settings(env.repository, env.settings, clock=fake_clock)
    with pytest.raises(ValueError, match="unknown cascade"):
        gc.delete_capsule(UUID(int=0), cascade="explode")  # type: ignore[arg-type]
    for cascade in ("dangling", "archive", "strict"):
        with pytest.raises(CapsuleNotFoundError, match="capsule not found"):
            gc.delete_capsule(UUID(int=0), cascade=cascade)  # type: ignore[arg-type]
    # unknown cascade on an existing capsule also fails before touching it
    solo, _ = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="solo")
    with pytest.raises(ValueError, match="unknown cascade"):
        gc.delete_capsule(solo.capsule_id, cascade="explode")  # type: ignore[arg-type]
    assert env.repository.get_capsule(solo.capsule_id) is not None
