"""Phase 4 GC tests: adapter TTL + explicit transitions, checked delete_capsule (live
PROVENANCE), dangling audit edges from archived dependents, KV files and PrefetchCache."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter, make_adapter
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import (
    AdapterGcTransition,
    CapsuleNotFoundError,
    GcAdapterNotFoundError,
    GcReport,
    GcTransition,
    GcTransitionError,
)
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import KvCheckpointBank

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
DAY_SECONDS = 24 * 3600.0
DIM = 8


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    kv_bank: KvCheckpointBank
    cache: PrefetchCache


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


def _adapter(name: str = "helper") -> Adapter:
    return make_adapter(
        name=name,
        role="assistant",
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=T0,
        nsi_version=1,
    )


def _register_adapter(repo: SqliteIndexRepository, name: str = "helper") -> Adapter:
    adapter = _adapter(name)
    repo.create_adapter(adapter, file_path=Path(f"{adapter.adapter_id}.adpt"))
    return adapter


def _add_capsule(
    env: _Env, capsule_factory: Callable[..., Capsule], **overrides: Any
) -> tuple[Capsule, Path]:
    capsule: Capsule = capsule_factory(**overrides)
    path = env.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"capsule-file-placeholder")  # GC only unlinks the file
    env.repository.create_capsule(capsule, file_path=path)
    return capsule, path


def _prov(source: Capsule, start: int = 0, end: int = 3) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source.capsule_id,
        slice_range=TokenRange(start, end),
        reason="ann_chunk",
    )


# --- constructor / from_settings ---------------------------------------------------------


def test_constructor_validation_and_from_settings(env: _Env, tmp_path: Path) -> None:
    repo = env.repository
    for bad in (0.0, -1.0, True, "30"):
        with pytest.raises(ValueError, match="stale_after_days"):
            GarbageCollector(repo, stale_after_days=bad)  # type: ignore[arg-type]
    for bad in (0.0, -1.0, True, "10"):
        with pytest.raises(ValueError, match="adapter_stale_after_days"):
            GarbageCollector(
                repo, stale_after_days=30.0, adapter_stale_after_days=bad  # type: ignore[arg-type]
            )
    default = GarbageCollector(repo, stale_after_days=12.0)
    assert default.stale_after_days == 12.0
    assert default.adapter_stale_after_days == 12.0  # falls back to stale_after_days
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "cfg",
        stale_after_days=30.0,
        adapter_stale_after_days=7.5,
        zstd_dict_path=None,
    )
    from_settings = GarbageCollector.from_settings(
        repo, settings, prefetch_cache=env.cache
    )
    assert from_settings.stale_after_days == 30.0
    assert from_settings.adapter_stale_after_days == 7.5
    assert from_settings._prefetch_cache is env.cache  # type: ignore[attr-defined]
    assert from_settings._kv_dir == settings.kv_dir  # type: ignore[attr-defined]


# --- run(): TTL for capsules AND adapters -------------------------------------------------


def test_run_marks_stale_capsules_and_adapters(env: _Env, capsule_factory, fake_clock) -> None:
    capsule, _ = _add_capsule(env, capsule_factory, seq=0, session_id="s")
    adapter = _register_adapter(env.repository)
    gc = GarbageCollector(env.repository, clock=fake_clock)
    assert gc.stale_after_days == 30.0 and gc.adapter_stale_after_days == 30.0

    # Before the TTL expires nothing changes (exactly 30 days is not "> TTL").
    fake_clock.advance(30 * DAY_SECONDS)
    report = gc.run()
    assert report.scanned == 1 and report.adapters_scanned == 1
    assert report.transitions == () and report.adapter_transitions == ()
    assert report.changed == 0
    assert env.repository.get_capsule(capsule.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert env.repository.get_adapter(adapter.adapter_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]

    # One second later both the capsule and the adapter become stale by TTL.
    fake_clock.advance(1.0)
    report = gc.run()
    assert report.scanned == 1 and report.adapters_scanned == 1
    assert report.transitions == (
        GcTransition(capsule.capsule_id, ContentStatus.ACTIVE, ContentStatus.STALE, "ttl"),
    )
    assert report.adapter_transitions == (
        AdapterGcTransition(adapter.adapter_id, ContentStatus.ACTIVE, ContentStatus.STALE, "ttl"),
    )
    assert report.marked_stale == (capsule.capsule_id,)
    assert report.adapters_marked_stale == (adapter.adapter_id,)
    assert report.capsule_ids == (capsule.capsule_id,) and report.adapter_ids == (
        adapter.adapter_id,
    )
    assert report.changed == 2
    assert env.repository.get_capsule(capsule.capsule_id).content_status is ContentStatus.STALE  # type: ignore[union-attr]
    assert env.repository.get_adapter(adapter.adapter_id).content_status is ContentStatus.STALE  # type: ignore[union-attr]

    # Second run: nothing active is left -> nothing scanned/changed.
    again = gc.run()
    assert (again.scanned, again.adapters_scanned, again.changed) == (0, 0, 0)
    assert again.transitions == () and again.adapter_transitions == ()

    # Access revives both stale -> active; the TTL anchor is refreshed.
    assert env.repository.record_access(capsule.capsule_id, now=fake_clock()) is True
    assert env.repository.record_adapter_access(adapter.adapter_id, now=fake_clock()) is True
    assert env.repository.get_capsule(capsule.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert env.repository.get_adapter(adapter.adapter_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert gc.run().changed == 0


def test_adapter_ttl_is_independent_from_capsule_ttl(
    env: _Env, capsule_factory, fake_clock
) -> None:
    capsule, _ = _add_capsule(env, capsule_factory, seq=0, session_id="s")
    adapter = _register_adapter(env.repository)
    gc = GarbageCollector(
        env.repository, stale_after_days=30.0, adapter_stale_after_days=10.0, clock=fake_clock
    )
    assert gc.stale_after_days == 30.0 and gc.adapter_stale_after_days == 10.0

    fake_clock.advance(15 * DAY_SECONDS)
    report = gc.run()
    # adapter TTL (10 days) expired, capsule TTL (30 days) has not
    assert report.scanned == 1 and report.adapters_scanned == 1
    assert report.transitions == ()
    assert report.adapter_transitions == (
        AdapterGcTransition(adapter.adapter_id, ContentStatus.ACTIVE, ContentStatus.STALE, "ttl"),
    )
    assert env.repository.get_capsule(capsule.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert env.repository.get_adapter(adapter.adapter_id).content_status is ContentStatus.STALE  # type: ignore[union-attr]

    fake_clock.advance(15 * DAY_SECONDS + 1.0)  # 30 days + 1 s after T0
    report = gc.run()
    assert [item.capsule_id for item in report.transitions] == [capsule.capsule_id]
    assert report.adapter_transitions == ()  # the adapter is already stale, not scanned
    assert report.adapters_scanned == 0


# --- explicit adapter transitions --------------------------------------------------------


def test_mark_archive_restore_adapter(env: _Env, fake_clock) -> None:
    repo = env.repository
    adapter = _register_adapter(env.repository)
    aid = adapter.adapter_id
    gc = GarbageCollector(repo, clock=fake_clock)

    # mark_adapter_stale: active -> stale ("manual"), second call is a no-op
    report = gc.mark_adapter_stale(aid)
    assert report.adapter_transitions == (
        AdapterGcTransition(aid, ContentStatus.ACTIVE, ContentStatus.STALE, "manual"),
    )
    assert report.transitions == () and report.adapters_scanned == 1
    assert repo.get_adapter(aid).content_status is ContentStatus.STALE  # type: ignore[union-attr]
    assert gc.mark_adapter_stale(aid) == GcReport(adapters_scanned=1)

    # archive_adapter: stale -> archived (also allowed directly from active)
    fake_clock.advance(5.0)
    report = gc.archive_adapter(aid)
    assert report.adapter_transitions == (
        AdapterGcTransition(aid, ContentStatus.STALE, ContentStatus.ARCHIVED, "archive"),
    )
    assert report.adapters_archived == (aid,)
    row = repo.get_adapter(aid)
    assert row is not None and row.content_status is ContentStatus.ARCHIVED
    assert gc.archive_adapter(aid) == GcReport(adapters_scanned=1)  # no-op

    # archived adapter: no access resurrection, no stale marking, no restore twice
    assert repo.record_adapter_access(aid, now=fake_clock()) is True
    row = repo.get_adapter(aid)
    assert row is not None and row.content_status is ContentStatus.ARCHIVED
    assert row.access_count == 1  # stats are updated even for archived
    with pytest.raises(GcTransitionError, match="cannot mark archived adapter"):
        gc.mark_adapter_stale(aid)

    # restore_adapter: archived -> active, refreshes last_accessed_at (TTL anchor)
    fake_clock.advance(100.0)
    now = fake_clock()
    report = gc.restore_adapter(aid)
    assert report.adapter_transitions == (
        AdapterGcTransition(aid, ContentStatus.ARCHIVED, ContentStatus.ACTIVE, "restore"),
    )
    assert report.adapters_restored == (aid,)
    restored = repo.get_adapter(aid)
    assert restored is not None
    assert restored.content_status is ContentStatus.ACTIVE
    assert restored.last_accessed_at == now and restored.updated_at == now
    with pytest.raises(GcTransitionError, match="current status is active, not archived"):
        gc.restore_adapter(aid)

    # archiving directly from active works too
    other = _register_adapter(env.repository, "other")
    report = gc.archive_adapter(other.adapter_id)
    assert report.adapter_transitions == (
        AdapterGcTransition(
            other.adapter_id, ContentStatus.ACTIVE, ContentStatus.ARCHIVED, "archive"
        ),
    )
    assert report.adapters_archived == (other.adapter_id,)


def test_adapter_gc_unknown_adapter_and_validation(env: _Env, fake_clock) -> None:
    gc = GarbageCollector(env.repository, clock=fake_clock)
    missing = UUID("0195b7a0-0000-7000-8000-0000000000ee")
    for call in (gc.mark_adapter_stale, gc.archive_adapter, gc.restore_adapter):
        with pytest.raises(GcAdapterNotFoundError, match="adapter not found"):
            call(missing)
    assert isinstance(GcAdapterNotFoundError("x"), Exception)
    for bad_kwargs in (
        {"from_status": "active", "to_status": ContentStatus.STALE, "reason": "ttl"},
        {"from_status": ContentStatus.ACTIVE, "to_status": ContentStatus.STALE, "reason": " "},
        {
            "from_status": ContentStatus.ACTIVE,
            "to_status": ContentStatus.ACTIVE,
            "reason": "ttl",
        },
    ):
        with pytest.raises(ValueError):
            AdapterGcTransition(adapter_id=UUID(int=1), **bad_kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adapter_id"):
        AdapterGcTransition("x", ContentStatus.ACTIVE, ContentStatus.STALE, "ttl")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adapters_scanned"):
        GcReport(adapters_scanned=-1)
    with pytest.raises(ValueError, match="scanned"):
        GcReport(scanned=-1)


# --- checked delete_capsule (Q8) ---------------------------------------------------------


def test_delete_capsule_blocked_by_live_provenance_then_allowed(
    env: _Env, capsule_factory, fake_clock
) -> None:
    repo = env.repository
    # A (source), C (archived dependent, same session -> SEQ_PREV C->A), B (active dependent)
    a, a_path = _add_capsule(env, capsule_factory, session_id="s1", seq=0, summary="A")
    c, c_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s1",
        seq=1,
        summary="C",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(a),),
    )
    b, b_path = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="B",
        provenance_edges=(_prov(a),),
    )
    kv_a = env.kv_bank.create(a.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_c = env.kv_bank.create(c.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_a_path = env.repository.kv_checkpoint_path(a.capsule_id, 0)
    kv_c_path = env.repository.kv_checkpoint_path(c.capsule_id, 0)
    assert kv_a_path is not None and kv_c_path is not None
    assert kv_a.capsule_id == a.capsule_id and kv_c.capsule_id == c.capsule_id

    cache = env.cache
    cache.put(PrefetchedEntry(capsule_id=a.capsule_id, size_bytes=1))
    cache.put(PrefetchedEntry(capsule_id=b.capsule_id, size_bytes=1))
    gc = GarbageCollector.from_settings(repo, env.settings, clock=fake_clock, prefetch_cache=cache)

    # Active dependent B blocks the deletion; the error names the referencing capsule.
    with pytest.raises(GcTransitionError, match="live PROVENANCE") as excinfo:
        gc.delete_capsule(a.capsule_id)
    assert str(b.capsule_id) in str(excinfo.value)
    assert str(c.capsule_id) not in str(excinfo.value)  # archived dependents do not block
    # nothing was deleted or unlinked
    assert repo.get_capsule(a.capsule_id) is not None
    assert a_path.exists() and kv_a_path.exists()
    assert cache.peek(a.capsule_id) is not None
    assert repo.live_provenance_sources(a.capsule_id) == [str(b.capsule_id)]

    # Archiving B removes the live reference -> deletion is allowed.
    gc.archive(b.capsule_id)
    gc.delete_capsule(a.capsule_id)

    # DB: capsule row/chunks gone, KV links gone, edges touching A removed EXCEPT the
    # incoming PROVENANCE edges from the archived dependents B and C (dangling audit
    # records; B was archived right before the deletion, so both are archived now).
    assert repo.get_capsule(a.capsule_id) is None
    assert repo.store.list_chunks(a.capsule_id) == []
    assert repo.list_kv_checkpoints(a.capsule_id) == []
    touching = [
        edge
        for edge in repo.list_edges()
        if edge.src_id in {str(a.capsule_id), f"{a.capsule_id}#0", f"{a.capsule_id}#1"}
        or edge.dst_id in {str(a.capsule_id), f"{a.capsule_id}#0", f"{a.capsule_id}#1"}
    ]
    assert {(edge.src_id, edge.dst_id, edge.kind.value) for edge in touching} == {
        (str(c.capsule_id), str(a.capsule_id), "PROVENANCE"),
        (str(b.capsule_id), str(a.capsule_id), "PROVENANCE"),
    }
    # archived C's operational SEQ_PREV edge to A was removed (audit PROVENANCE survives)
    assert not any(
        edge.src_id == str(c.capsule_id)
        and edge.dst_id == str(a.capsule_id)
        and edge.kind.value != "PROVENANCE"
        for edge in repo.list_edges()
    )

    # Both archived dependents now reference a missing capsule: dangling_provenance
    # reports the edge as dangling with source_content_status=None (missing source).
    for dependent in (b, c):
        dangling = repo.dangling_provenance(dependent.capsule_id)
        assert [
            (edge.source_capsule_id, edge.dangling, edge.source_content_status)
            for edge in dangling
        ] == [(a.capsule_id, True, None)]
        assert str(dependent.capsule_id) in repo.capsules_with_dangling_provenance()

    # Files: A's .capsule and .kvpt files are unlinked; C's and B's stay; no cascade.
    assert not a_path.exists()
    assert kv_a_path is not None and not kv_a_path.exists()
    assert c_path.exists() and kv_c_path.exists() and b_path.exists()
    assert repo.get_capsule(b.capsule_id) is not None and repo.get_capsule(c.capsule_id) is not None

    # PrefetchCache: only A's entry is invalidated.
    assert a.capsule_id not in cache
    assert b.capsule_id in cache

    # ANN: the deleted capsule is no longer returned by search.
    assert all(
        hit.capsule_id != a.capsule_id
        for hit in repo.find_similar("A", 10, exclude_archived=False)
    )

    # Deleting again reports a missing capsule.
    with pytest.raises(CapsuleNotFoundError, match="capsule not found"):
        gc.delete_capsule(a.capsule_id)


def test_delete_capsule_without_dependents_cleans_orphan_kv_files(
    env: _Env, capsule_factory, fake_clock
) -> None:
    repo = env.repository
    solo, solo_path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="solo")
    env.kv_bank.create(solo.capsule_id, 0, TokenRange(0, 3), now=T0)
    env.kv_bank.create(solo.capsule_id, 1, TokenRange(3, 5), now=T0)
    orphan = env.settings.kv_dir / f"{solo.capsule_id}.5.kvpt"
    orphan.write_bytes(b"orphan kv file")
    other, other_path = _add_capsule(env, capsule_factory, session_id="s", seq=1, summary="other")
    gc = GarbageCollector.from_settings(repo, env.settings, clock=fake_clock)

    gc.delete_capsule(solo.capsule_id)
    assert repo.get_capsule(solo.capsule_id) is None
    assert not solo_path.exists()
    assert list(env.settings.kv_dir.glob(f"{solo.capsule_id}.*.kvpt")) == []
    assert repo.list_kv_checkpoints(solo.capsule_id) == []
    # other capsule's file with the same prefix pattern is not touched
    assert other_path.exists() and repo.get_capsule(other.capsule_id) is not None
    # a capsule without any file_path can be deleted too (no unlink attempted)
    no_file = capsule_factory(session_id="s", seq=2, summary="no-file")
    repo.create_capsule(no_file, file_path=None)
    gc.delete_capsule(no_file.capsule_id)
    assert repo.get_capsule(no_file.capsule_id) is None


def test_delete_capsule_without_kv_dir_only_unlinks_indexed_kv_files(
    env: _Env, capsule_factory, fake_clock
) -> None:
    # kv_dir not given: indexed KV paths are still read from the repository and unlinked
    repo = env.repository
    capsule, path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="x")
    env.kv_bank.create(capsule.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_path = repo.kv_checkpoint_path(capsule.capsule_id, 0)
    assert kv_path is not None and kv_path.exists()
    gc = GarbageCollector(repo, clock=fake_clock)
    gc.delete_capsule(capsule.capsule_id)
    assert not kv_path.exists() and not path.exists()


def test_delete_capsule_unlink_failure_is_warning(
    env: _Env,
    capsule_factory,
    fake_clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    repo = env.repository
    capsule, path = _add_capsule(env, capsule_factory, session_id="s", seq=0, summary="x")
    env.kv_bank.create(capsule.capsule_id, 0, TokenRange(0, 3), now=T0)
    kv_path = repo.kv_checkpoint_path(capsule.capsule_id, 0)
    assert kv_path is not None
    original_unlink = Path.unlink

    def failing_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == path:
            raise OSError("file is locked")
        original_unlink(self, *args, **kwargs)

    gc = GarbageCollector.from_settings(repo, env.settings, clock=fake_clock)
    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", failing_unlink)
        gc.delete_capsule(capsule.capsule_id)
    # the DB row is gone and the other file was still unlinked; the failure is a warning
    assert repo.get_capsule(capsule.capsule_id) is None
    assert path.exists()  # unlink failed
    assert not kv_path.exists()
    out = capsys.readouterr().out
    assert "gc_unlink_failed" in out
    assert "file is locked" in out
    assert "gc_capsule_deleted" in out


def test_delete_capsule_blocked_by_stale_dependent(
    env: _Env, capsule_factory, fake_clock
) -> None:
    repo = env.repository
    source, _ = _add_capsule(env, capsule_factory, session_id="s1", seq=0, summary="src")
    stale_dep, _ = _add_capsule(
        env,
        capsule_factory,
        session_id="s2",
        seq=0,
        summary="stale-dep",
        provenance_edges=(_prov(source),),
    )
    gc = GarbageCollector(repo, clock=fake_clock)
    gc.mark_stale(stale_dep.capsule_id)
    # stale is still live: deletion is refused until the dependent is archived
    with pytest.raises(GcTransitionError, match=str(stale_dep.capsule_id)):
        gc.delete_capsule(source.capsule_id)
    gc.archive(stale_dep.capsule_id)
    gc.delete_capsule(source.capsule_id)
    assert repo.get_capsule(source.capsule_id) is None
    dangling = repo.dangling_provenance(stale_dep.capsule_id)
    assert [(e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling] == [
        (source.capsule_id, True, None)
    ]


def test_delete_capsule_missing_reports_not_found(env: _Env, fake_clock) -> None:
    gc = GarbageCollector(env.repository, clock=fake_clock)
    with pytest.raises(CapsuleNotFoundError, match="capsule not found"):
        gc.delete_capsule(UUID("0195b7a0-0000-7000-8000-0000000000dd"))
