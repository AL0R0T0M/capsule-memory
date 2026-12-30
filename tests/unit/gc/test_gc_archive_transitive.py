"""0.9.0 GC tests: opt-in transitive archive cascade (``cascade="archive_transitive"``).

Covers: chain, archived on the path (traversed, not modified), active above archived,
branching + stale, cycle, no dependents, missing target, PrefetchCache invalidation,
``gc_cascade_archive`` audit with the full list and ``keep_provenance_sources``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import CapsuleNotFoundError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.logging import configure_logging

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DIM = 8


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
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


def _add(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    name: str,
    *,
    depends_on: tuple[Capsule, ...] = (),
    status: ContentStatus = ContentStatus.ACTIVE,
    capsule_id: UUID | None = None,
) -> tuple[Capsule, Path]:
    capsule: Capsule = capsule_factory(
        capsule_id=capsule_id if capsule_id is not None else uuid7(),
        session_id=f"gc-at-{name}",
        seq=0,
        summary=f"capsule {name}",
        content_status=status,
        provenance_edges=tuple(_prov(source) for source in depends_on),
    )
    path = env.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"capsule-file-placeholder")
    env.repository.create_capsule(capsule, file_path=path)
    env.cache.put(PrefetchedEntry(capsule_id=capsule.capsule_id, size_bytes=1))
    return capsule, path


def _gc(env: _Env, clock) -> GarbageCollector:
    return GarbageCollector.from_settings(
        env.repository, env.settings, clock=clock, prefetch_cache=env.cache
    )


def _sorted_ids(*capsules: Capsule) -> list[str]:
    return sorted(str(capsule.capsule_id) for capsule in capsules)


def test_gc_archive_transitive_chain_archives_all_logs_and_invalidates_cache(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    a, a_path = _add(env, capsule_factory, "a")
    b, b_path = _add(env, capsule_factory, "b", depends_on=(a,))
    c, c_path = _add(env, capsule_factory, "c", depends_on=(b,))
    unrelated, unrelated_path = _add(env, capsule_factory, "unrelated")
    gc = _gc(env, fake_clock)

    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()
    archived = gc.delete_capsule(a.capsule_id, cascade="archive_transitive")

    assert archived == tuple(
        UUID(item) for item in _sorted_ids(b, c)
    )
    assert repo.get_capsule(a.capsule_id) is None
    assert not a_path.exists()
    assert b_path.exists() and c_path.exists() and unrelated_path.exists()
    for dep in (b, c):
        row = repo.get_capsule(dep.capsule_id)
        assert row is not None and row.content_status is ContentStatus.ARCHIVED
        assert row.updated_at == now
    unrelated_row = repo.get_capsule(unrelated.capsule_id)
    assert unrelated_row is not None
    assert unrelated_row.content_status is ContentStatus.ACTIVE
    # PrefetchCache: target + all reachable dependents invalidated, unrelated stays.
    for invalidated in (a, b, c):
        assert invalidated.capsule_id not in env.cache
    assert unrelated.capsule_id in env.cache

    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["capsule_id"] == str(a.capsule_id)
    assert cascade_events[0]["cascade"] == "archive_transitive"
    assert cascade_events[0]["archived_ids"] == _sorted_ids(b, c)
    assert cascade_events[0]["count"] == 2
    deleted_events = _events(caplog, "gc_capsule_deleted")
    assert len(deleted_events) == 1
    assert deleted_events[0]["capsule_id"] == str(a.capsule_id)
    assert _events(caplog, "gc_delete_strict_blocked") == []


def test_gc_archive_transitive_traverses_archived_on_path_without_touching_it(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    # A <- B(archived) <- C(active): B is traversed but stays untouched; only C archived.
    a, a_path = _add(env, capsule_factory, "a")
    b, b_path = _add(env, capsule_factory, "b", depends_on=(a,))
    assert repo.update_content_status(b.capsule_id, ContentStatus.ARCHIVED, now=T0)
    before_b = repo.get_capsule(b.capsule_id)
    assert before_b is not None and before_b.updated_at == T0
    c, c_path = _add(env, capsule_factory, "c", depends_on=(b,))
    gc = _gc(env, fake_clock)

    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()
    archived = gc.delete_capsule(a.capsule_id, cascade="archive_transitive")

    assert archived == (c.capsule_id,)
    assert repo.get_capsule(a.capsule_id) is None
    assert not a_path.exists() and b_path.exists() and c_path.exists()
    assert repo.get_capsule(b.capsule_id) == before_b
    c_row = repo.get_capsule(c.capsule_id)
    assert c_row is not None and c_row.content_status is ContentStatus.ARCHIVED
    assert c_row.updated_at == now
    for invalidated in (a, b, c):
        assert invalidated.capsule_id not in env.cache
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["cascade"] == "archive_transitive"
    assert cascade_events[0]["archived_ids"] == [str(c.capsule_id)]
    assert cascade_events[0]["count"] == 1


def test_gc_archive_transitive_archives_active_above_archived_dependent(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    # A <- B(active) <- C(archived): B is archived, C stays untouched.
    a, _a_path = _add(env, capsule_factory, "a")
    b, _b_path = _add(env, capsule_factory, "b", depends_on=(a,))
    c, _c_path = _add(env, capsule_factory, "c", depends_on=(b,))
    assert repo.update_content_status(c.capsule_id, ContentStatus.ARCHIVED, now=T0)
    before_c = repo.get_capsule(c.capsule_id)
    assert before_c is not None and before_c.updated_at == T0
    gc = _gc(env, fake_clock)

    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()
    archived = gc.delete_capsule(a.capsule_id, cascade="archive_transitive")

    assert archived == (b.capsule_id,)
    assert repo.get_capsule(a.capsule_id) is None
    b_row = repo.get_capsule(b.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == now
    assert repo.get_capsule(c.capsule_id) == before_c
    for invalidated in (a, b, c):
        assert invalidated.capsule_id not in env.cache
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["archived_ids"] == [str(b.capsule_id)]
    assert cascade_events[0]["count"] == 1


def test_gc_archive_transitive_branching_including_stale(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    # A <- B, A <- C(stale), B <- D: B, C, D archived.
    a, _ = _add(env, capsule_factory, "a")
    b, _ = _add(env, capsule_factory, "b", depends_on=(a,))
    c, _ = _add(env, capsule_factory, "c", depends_on=(a,))
    assert repo.update_content_status(c.capsule_id, ContentStatus.STALE, now=T0)
    d, _ = _add(env, capsule_factory, "d", depends_on=(b,))
    gc = _gc(env, fake_clock)

    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()
    archived = gc.delete_capsule(a.capsule_id, cascade="archive_transitive")

    expected_ids = _sorted_ids(b, c, d)
    assert archived == tuple(UUID(item) for item in expected_ids)
    assert repo.get_capsule(a.capsule_id) is None
    for dep in (b, c, d):
        row = repo.get_capsule(dep.capsule_id)
        assert row is not None and row.content_status is ContentStatus.ARCHIVED
        assert row.updated_at == now
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["archived_ids"] == expected_ids
    assert cascade_events[0]["count"] == 3


def test_gc_archive_transitive_cycle(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    x_id, y_id = uuid7(), uuid7()
    x, x_path = _add(env, capsule_factory, "x", capsule_id=x_id)
    y, y_path = _add(env, capsule_factory, "y", capsule_id=y_id)
    # Create the A <-> B PROVENANCE cycle: X depends on Y and Y depends on X.
    repo.add_edge(
        str(x.capsule_id),
        NodeType.CAPSULE,
        str(y.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    repo.add_edge(
        str(y.capsule_id),
        NodeType.CAPSULE,
        str(x.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    gc = _gc(env, fake_clock)

    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()
    archived = gc.delete_capsule(x.capsule_id, cascade="archive_transitive")

    assert archived == (y.capsule_id,)
    assert repo.get_capsule(x.capsule_id) is None
    assert not x_path.exists() and y_path.exists()
    y_row = repo.get_capsule(y.capsule_id)
    assert y_row is not None and y_row.content_status is ContentStatus.ARCHIVED
    assert y_row.updated_at == now
    assert x.capsule_id not in env.cache and y.capsule_id not in env.cache
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["archived_ids"] == [str(y.capsule_id)]
    assert cascade_events[0]["count"] == 1


def test_gc_archive_transitive_no_dependents_and_archived_only(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    solo, solo_path = _add(env, capsule_factory, "solo")
    source, source_path = _add(env, capsule_factory, "source")
    archived_child, archived_path = _add(
        env, capsule_factory, "archived-child", depends_on=(source,)
    )
    assert repo.update_content_status(
        archived_child.capsule_id, ContentStatus.ARCHIVED, now=T0
    )
    before_child = repo.get_capsule(archived_child.capsule_id)
    gc = _gc(env, fake_clock)
    caplog.clear()

    fake_clock.advance(3600)
    # No dependents at all: equivalent to archive (only A removed, no cascade audit).
    assert gc.delete_capsule(solo.capsule_id, cascade="archive_transitive") == ()
    assert repo.get_capsule(solo.capsule_id) is None
    assert not solo_path.exists()
    assert solo.capsule_id not in env.cache
    assert _events(caplog, "gc_cascade_archive") == []
    assert len(_events(caplog, "gc_capsule_deleted")) == 1

    # Only an archived dependent on the path: nothing newly archived, no cascade audit;
    # the target and the archived reachable dependent are still cache-invalidated.
    caplog.clear()
    assert gc.delete_capsule(source.capsule_id, cascade="archive_transitive") == ()
    assert repo.get_capsule(source.capsule_id) is None
    assert not source_path.exists() and archived_path.exists()
    assert repo.get_capsule(archived_child.capsule_id) == before_child
    assert source.capsule_id not in env.cache
    assert archived_child.capsule_id not in env.cache
    assert _events(caplog, "gc_cascade_archive") == []
    assert len(_events(caplog, "gc_capsule_deleted")) == 1


def test_gc_archive_transitive_missing_target_and_unknown_cascade(
    env: _Env, fake_clock
) -> None:
    gc = _gc(env, fake_clock)
    with pytest.raises(CapsuleNotFoundError):
        gc.delete_capsule(uuid4(), cascade="archive_transitive")
    with pytest.raises(ValueError, match="unknown cascade"):
        gc.delete_capsule(uuid4(), cascade="explode")  # type: ignore[arg-type]


def test_gc_archive_transitive_keep_provenance_sources(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    a, a_path = _add(env, capsule_factory, "a")
    b, b_path = _add(env, capsule_factory, "b", depends_on=(a,))
    kept_id = "0195b7a0-0000-7000-8000-0000000000aa"
    repo.add_edge(
        kept_id,
        NodeType.CAPSULE,
        str(a.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    gc = _gc(env, fake_clock)
    fake_clock.advance(3600)
    now = fake_clock()
    caplog.clear()

    # B is reachable active and listed in keep_provenance_sources: it is still archived
    # (the parameter only preserves incoming dangling edges, it is not an exemption).
    archived = gc.delete_capsule(
        a.capsule_id,
        cascade="archive_transitive",
        keep_provenance_sources=[kept_id, str(b.capsule_id)],
    )

    assert archived == (b.capsule_id,)
    assert repo.get_capsule(a.capsule_id) is None
    assert not a_path.exists() and b_path.exists()
    b_row = repo.get_capsule(b.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == now
    remaining = repo.list_edges(dst_id=str(a.capsule_id), kind=EdgeKind.PROVENANCE)
    assert sorted(edge.src_id for edge in remaining) == sorted(
        [kept_id, str(b.capsule_id)]
    )
    deleted_events = _events(caplog, "gc_capsule_deleted")
    assert len(deleted_events) == 1
    assert deleted_events[0]["kept_dangling_provenance_from"] == sorted(
        [kept_id, str(b.capsule_id)]
    )
