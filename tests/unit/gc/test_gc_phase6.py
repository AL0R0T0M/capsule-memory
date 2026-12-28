"""Phase 6 GC tests: transitive ``strict`` delete_capsule (all reachable active/stale
dependents block; archived reachable dependents are not blockers; dangling/archive stay
direct-only)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcTransitionError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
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
) -> tuple[Capsule, Path]:
    capsule: Capsule = capsule_factory(
        session_id=f"gc6-{name}",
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


def test_gc_strict_transitive_chain_all_active_reports_all_reachable(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    a, a_path = _add(env, capsule_factory, "a")
    b, _ = _add(env, capsule_factory, "b", depends_on=(a,))
    c, _ = _add(env, capsule_factory, "c", depends_on=(b,))
    gc = _gc(env, fake_clock)
    caplog.clear()

    with pytest.raises(GcTransitionError, match="strict") as excinfo:
        gc.delete_capsule(a.capsule_id, cascade="strict")
    message = str(excinfo.value)
    assert str(b.capsule_id) in message and str(c.capsule_id) in message
    # nothing changed on a refused strict delete
    for capsule, path in ((a, a_path),):
        assert repo.get_capsule(capsule.capsule_id) is not None
        assert path.exists()
        assert capsule.capsule_id in env.cache
    for capsule in (b, c):
        assert repo.get_capsule(capsule.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    blocked = _events(caplog, "gc_delete_strict_blocked")
    assert len(blocked) == 1
    assert blocked[0]["cascade"] == "strict"
    assert blocked[0]["count"] == 2
    assert blocked[0]["dependent_ids"] == sorted(
        [str(b.capsule_id), str(c.capsule_id)]
    )
    assert _events(caplog, "gc_capsule_deleted") == []


def test_gc_strict_transitive_b_archived_c_active(
    env: _Env, capsule_factory: Callable[..., Capsule], fake_clock
) -> None:
    repo = env.repository
    a, _ = _add(env, capsule_factory, "a")
    b, _ = _add(env, capsule_factory, "b", depends_on=(a,), status=ContentStatus.ARCHIVED)
    c, _ = _add(env, capsule_factory, "c", depends_on=(b,))
    gc = _gc(env, fake_clock)
    with pytest.raises(GcTransitionError, match="strict") as excinfo:
        gc.delete_capsule(a.capsule_id, cascade="strict")
    message = str(excinfo.value)
    assert str(c.capsule_id) in message
    assert str(b.capsule_id) not in message  # archived B is not a blocker
    assert repo.get_capsule(a.capsule_id) is not None
    assert repo.get_capsule(c.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert repo.get_capsule(b.capsule_id).content_status is ContentStatus.ARCHIVED  # type: ignore[union-attr]


def test_gc_strict_transitive_b_active_c_archived(
    env: _Env, capsule_factory: Callable[..., Capsule], fake_clock
) -> None:
    repo = env.repository
    a, _ = _add(env, capsule_factory, "a")
    b, _ = _add(env, capsule_factory, "b", depends_on=(a,))
    c, _ = _add(env, capsule_factory, "c", depends_on=(b,), status=ContentStatus.ARCHIVED)
    gc = _gc(env, fake_clock)
    with pytest.raises(GcTransitionError, match="strict") as excinfo:
        gc.delete_capsule(a.capsule_id, cascade="strict")
    message = str(excinfo.value)
    assert str(b.capsule_id) in message
    assert str(c.capsule_id) not in message
    assert repo.get_capsule(a.capsule_id) is not None


def test_gc_strict_transitive_all_archived_passes_and_keeps_dangling(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    a, a_path = _add(env, capsule_factory, "a")
    b, b_path = _add(env, capsule_factory, "b", depends_on=(a,), status=ContentStatus.ARCHIVED)
    c, c_path = _add(env, capsule_factory, "c", depends_on=(b,), status=ContentStatus.ARCHIVED)
    gc = _gc(env, fake_clock)
    caplog.clear()
    assert gc.delete_capsule(a.capsule_id, cascade="strict") == ()
    assert repo.get_capsule(a.capsule_id) is None
    assert not a_path.exists()
    assert b_path.exists() and c_path.exists()
    assert repo.get_capsule(b.capsule_id).content_status is ContentStatus.ARCHIVED  # type: ignore[union-attr]
    assert repo.get_capsule(c.capsule_id).content_status is ContentStatus.ARCHIVED  # type: ignore[union-attr]
    # direct archived B keeps its PROVENANCE edge to deleted A as dangling audit
    dangling_b = repo.dangling_provenance(b.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_b] == [
        (a.capsule_id, True)
    ]
    # transitive archived C keeps its edge to B (B is archived -> dangling on the fly)
    dangling_c = repo.dangling_provenance(c.capsule_id)
    assert [
        (e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling_c
    ] == [(b.capsule_id, True, ContentStatus.ARCHIVED)]
    assert _events(caplog, "gc_delete_strict_blocked") == []
    assert _events(caplog, "gc_capsule_deleted")


def test_gc_strict_status_is_checked_on_chain_with_mixed_states(
    env: _Env, capsule_factory: Callable[..., Capsule], fake_clock
) -> None:
    repo = env.repository
    a, _ = _add(env, capsule_factory, "a")
    b, _ = _add(env, capsule_factory, "b", depends_on=(a,))
    c, _ = _add(env, capsule_factory, "c", depends_on=(b,), status=ContentStatus.ARCHIVED)
    d, _ = _add(env, capsule_factory, "d", depends_on=(c,))
    e, _ = _add(env, capsule_factory, "e", depends_on=(b,), status=ContentStatus.STALE)
    gc = _gc(env, fake_clock)
    with pytest.raises(GcTransitionError, match="strict") as excinfo:
        gc.delete_capsule(a.capsule_id, cascade="strict")
    # reachable non-archived: B (active), E (stale), D (active via archived C);
    # archived C is not a blocker and archived status of C does not hide D
    message = str(excinfo.value)
    for capsule in (b, d, e):
        assert str(capsule.capsule_id) in message
    assert str(c.capsule_id) not in message
    assert repo.get_capsule(a.capsule_id) is not None


def test_gc_dangling_and_archive_stay_direct_only_on_chain(
    env: _Env,
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = env.repository
    a, a_path = _add(env, capsule_factory, "a")
    b, b_path = _add(env, capsule_factory, "b", depends_on=(a,))
    c, c_path = _add(env, capsule_factory, "c", depends_on=(b,))
    gc = _gc(env, fake_clock)

    # dangling: direct active B blocks; transitive C is not reported and not checked
    with pytest.raises(GcTransitionError, match="live PROVENANCE") as dangling_exc:
        gc.delete_capsule(a.capsule_id, cascade="dangling")
    assert str(b.capsule_id) in str(dangling_exc.value)
    assert str(c.capsule_id) not in str(dangling_exc.value)

    # archive: only direct B is archived; C remains active, A is deleted; C's edge to
    # archived B becomes dangling on the fly; PrefetchCache invalidates A and B only
    fake_clock.advance(3600)
    caplog.clear()
    archived = gc.delete_capsule(a.capsule_id, cascade="archive")
    assert archived == (b.capsule_id,)
    assert repo.get_capsule(a.capsule_id) is None
    assert not a_path.exists()
    assert b_path.exists() and c_path.exists()
    b_row = repo.get_capsule(b.capsule_id)
    c_row = repo.get_capsule(c.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == fake_clock()
    assert c_row is not None and c_row.content_status is ContentStatus.ACTIVE
    assert a.capsule_id not in env.cache and b.capsule_id not in env.cache
    assert c.capsule_id in env.cache
    cascade_events = _events(caplog, "gc_cascade_archive")
    assert len(cascade_events) == 1
    assert cascade_events[0]["archived_ids"] == [str(b.capsule_id)]
    assert cascade_events[0]["count"] == 1
