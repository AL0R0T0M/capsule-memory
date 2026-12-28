"""Tests for the Phase 4 Prefetcher: sync mode, background thread (schedule/drain/close),
PrefetchCache population (capsule or KV checkpoints), error handling and metrics."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache, estimate_prefetched_size
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import KvCheckpoint
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.kv_checkpoint import KvCheckpointReader
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import KvCheckpointBank
from capsule_memory.runtime.prefetch import Prefetcher, PrefetcherStats

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    writer: CapsuleWriter
    cache: PrefetchCache
    capsule_factory: Callable[..., Capsule]
    created: list[Prefetcher] = field(default_factory=list)

    def readers(self) -> tuple[CapsuleReader, KvCheckpointReader]:
        return (
            CapsuleReader.from_dict_path(self.settings.zstd_dict_path),
            KvCheckpointReader.from_dict_path(self.settings.zstd_dict_path),
        )

    def make_prefetcher(
        self,
        *,
        sync: bool = True,
        clock: Callable[[], float] | None = None,
        max_queue: int | None = None,
        cache: PrefetchCache | None = None,
        **overrides: Any,
    ) -> Prefetcher:
        reader, kv_reader = self.readers()
        params: dict[str, Any] = {
            "reader": reader,
            "kv_reader": kv_reader,
            "sync": sync,
            "max_queue": max_queue if max_queue is not None else self.settings.prefetch_queue_size,
        }
        if clock is not None:
            params["clock"] = clock
        params.update(overrides)
        prefetcher = Prefetcher(self.repository, cache or self.cache, **params)
        self.created.append(prefetcher)
        return prefetcher

    def close(self) -> None:
        for prefetcher in self.created:
            prefetcher.close()


@pytest.fixture
def make_env(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> Iterator[Callable[..., _Env]]:
    created_repos: list[SqliteIndexRepository] = []
    envs: list[_Env] = []

    def _factory(*, cache_max_bytes: int = 10_000_000, **overrides: Any) -> _Env:
        params: dict[str, Any] = {
            "data_dir": tmp_path / f"env-{len(created_repos)}",
            "ann_backend": "brute",
            "embedding_dim": 8,
            "prefetch_queue_size": 16,
            "prefetch_semantic_top_k": 2,
            "prefetch_min_score": 0.5,
            "kv_n_layers": 2,
            "kv_n_heads": 4,
            "kv_d_kv": 8,
        }
        params.update(overrides)
        settings = make_settings(**params)
        repository = SqliteIndexRepository.from_settings(settings)
        created_repos.append(repository)
        env = _Env(
            settings=settings,
            repository=repository,
            writer=CapsuleWriter.from_dict_path(settings.zstd_dict_path),
            cache=PrefetchCache(cache_max_bytes),
            capsule_factory=capsule_factory,
        )
        envs.append(env)
        return env

    try:
        yield _factory
    finally:
        for env in envs:
            env.close()
        for repository in created_repos:
            repository.close()


def _add_capsule(
    env: _Env,
    *,
    session: str = "s",
    seq: int = 0,
    summary: str = "summary",
    write_file: bool = True,
    content_status: ContentStatus = ContentStatus.ACTIVE,
    provenance: tuple[ProvenanceEdge, ...] = (),
    file_path_override: Path | None = None,
) -> tuple[Capsule, Path]:
    capsule: Capsule = env.capsule_factory(
        session_id=session,
        seq=seq,
        summary=summary,
        content_status=content_status,
        provenance_edges=provenance,
    )
    path = file_path_override or env.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    if write_file:
        env.writer.write(capsule, path)
    env.repository.create_capsule(capsule, file_path=path)
    return capsule, path


def _add_kv(env: _Env, capsule: Capsule, chunk_id: int = 0) -> KvCheckpoint:
    token_range = TokenRange(0, 3) if chunk_id == 0 else TokenRange(3, 5)
    bank = KvCheckpointBank.from_settings(env.repository, env.settings)
    return bank.create(capsule.capsule_id, chunk_id, token_range, now=T0)


# --- constructor / from_settings ---------------------------------------------------------


def test_constructor_validation_and_from_settings(make_env) -> None:
    env = make_env()
    reader, kv_reader = env.readers()
    for bad in (0, -3, True, 1.5, "5"):
        with pytest.raises(ValueError, match="max_queue"):
            Prefetcher(
                env.repository,
                env.cache,
                reader=reader,
                kv_reader=kv_reader,
                sync=True,
                max_queue=bad,  # type: ignore[arg-type]
            )
    # default readers (no dictionary) work for plain zstd artifacts; sync=True starts no thread
    prefetcher = Prefetcher(env.repository, env.cache, sync=True)
    assert prefetcher.sync is True
    assert prefetcher.prefetch_cache is env.cache
    assert prefetcher.scheduled_count == 0
    assert prefetcher.is_closed is False
    assert prefetcher.max_queue == 128
    assert prefetcher.stats() == PrefetcherStats()
    prefetcher.close()
    prefetcher.close()  # idempotent
    assert prefetcher.is_closed is True

    from_settings = Prefetcher.from_settings(env.repository, env.cache, env.settings, sync=True)
    env.created.append(from_settings)
    assert from_settings.max_queue == 16
    assert from_settings.stats().avg_latency_seconds == 0.0
    assert from_settings.stats().processed == 0


# --- sync mode ----------------------------------------------------------------------------


def test_sync_schedule_prefetches_unpacked_capsule(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    capsule, _path = _add_capsule(env, summary="alpha")
    prefetcher = env.make_prefetcher(sync=True, clock=lambda: 0.0)
    capsys.readouterr()

    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    entry = env.cache.peek(capsule.capsule_id)
    assert entry is not None
    assert entry.capsule == capsule  # unpacked Capsule object, not raw bytes
    assert entry.kv_checkpoints == ()
    assert entry.capsule_id == capsule.capsule_id
    assert entry.size_bytes == estimate_prefetched_size(capsule=capsule)
    assert prefetcher.scheduled_count == 0
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed, stats.skipped_cached) == (1, 1, 0, 0)
    assert stats.processed == 1 and stats.avg_latency_seconds == 0.0
    out = capsys.readouterr().out
    assert "prefetch_scheduled" in out and "prefetch_completed" in out
    assert 'kind": "capsule"' in out

    # scheduling an already cached capsule is skipped (and counted)
    assert prefetcher.schedule([capsule.capsule_id]) == ()
    assert prefetcher.stats().skipped_cached == 1
    assert prefetcher.stats().scheduled == 1

    # after the entry is consumed (invalidated), the capsule can be scheduled again;
    # iterables of ids are accepted too
    env.cache.invalidate(capsule.capsule_id)
    assert prefetcher.schedule(iter([capsule.capsule_id])) == (capsule.capsule_id,)
    assert prefetcher.stats().completed == 2
    assert prefetcher.schedule([]) == ()


def test_sync_schedule_prefetches_kv_checkpoints_when_linked(make_env) -> None:
    env = make_env()
    capsule, _ = _add_capsule(env, summary="kv-capsule")
    first = _add_kv(env, capsule, 0)
    second = _add_kv(env, capsule, 1)
    prefetcher = env.make_prefetcher(sync=True)

    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    entry = env.cache.peek(capsule.capsule_id)
    assert entry is not None
    assert entry.capsule is None  # KV artifacts were prefetched instead of the capsule file
    assert entry.kv_checkpoints == (first, second)  # chunk_id order
    assert entry.size_bytes == estimate_prefetched_size(kv_checkpoints=(first, second))
    assert isinstance(entry.kv_checkpoints[0], KvCheckpoint)
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed) == (1, 1, 0)


def test_sync_skips_archived_missing_and_file_less_capsules(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    archived, _ = _add_capsule(
        env, summary="arch", content_status=ContentStatus.ARCHIVED
    )
    missing = UUID("0195b7a0-0000-7000-8000-0000000000cc")
    no_file = env.capsule_factory(session_id="s", seq=1, summary="no-file")
    env.repository.create_capsule(no_file, file_path=None)
    prefetcher = env.make_prefetcher(sync=True)
    capsys.readouterr()

    # none of these is accepted as a job: nothing is scheduled, counted or cached
    assert prefetcher.schedule([archived.capsule_id, missing, no_file.capsule_id]) == ()
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed) == (0, 0, 0)
    assert len(env.cache) == 0
    out = capsys.readouterr().out
    assert '"reason": "archived"' in out
    assert '"reason": "capsule_not_found"' in out
    assert '"reason": "capsule_file_missing"' in out


def test_sync_invalid_ids_and_tuple_inputs(make_env) -> None:
    env = make_env()
    prefetcher = env.make_prefetcher(sync=True)
    with pytest.raises(ValueError, match="capsule_id must be a UUID"):
        prefetcher.schedule("not-a-uuid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capsule_id must be a UUID"):
        prefetcher.schedule([UUID(int=0), "x"])  # type: ignore[list-item]


def test_sync_missing_or_corrupt_capsule_file_is_warning_and_skip(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    missing_file, _missing_path = _add_capsule(env, session="s", seq=0, write_file=False)
    corrupt, corrupt_path = _add_capsule(env, session="s", seq=1, summary="corrupt")
    corrupt_path.write_bytes(b"not a capsule file" * 4)  # long enough for the header, bad magic
    prefetcher = env.make_prefetcher(sync=True)
    capsys.readouterr()

    assert prefetcher.schedule([missing_file.capsule_id, corrupt.capsule_id]) == (
        missing_file.capsule_id,
        corrupt.capsule_id,
    )
    assert len(env.cache) == 0
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed) == (2, 0, 2)
    assert stats.processed == 2
    out = capsys.readouterr().out
    assert out.count('"event": "prefetch_failed"') == 2
    assert '"kind": "capsule"' in out
    assert "bad magic" in out  # corrupt file -> FormatError, skipped with a warning


def test_sync_capsule_artifact_identity_mismatch(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    _first, first_path = _add_capsule(env, session="s", seq=0, summary="first")
    second, second_path = _add_capsule(env, session="s", seq=1, summary="second")
    # copy first capsule's artifact over the second capsule's path
    second_path.write_bytes(first_path.read_bytes())
    prefetcher = env.make_prefetcher(sync=True)
    capsys.readouterr()
    assert prefetcher.schedule(second.capsule_id) == (second.capsule_id,)
    assert len(env.cache) == 0
    stats = prefetcher.stats()
    assert (stats.completed, stats.failed) == (0, 1)
    out = capsys.readouterr().out
    assert "prefetch_failed" in out and "contains" in out


def test_sync_kv_partial_missing_and_mismatch(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    capsule, _ = _add_capsule(env, summary="kv-partial")
    kv0 = _add_kv(env, capsule, 0)
    kv1 = _add_kv(env, capsule, 1)
    path0 = env.settings.kv_dir / f"{capsule.capsule_id}.0.kvpt"
    path1 = env.settings.kv_dir / f"{capsule.capsule_id}.1.kvpt"
    prefetcher = env.make_prefetcher(sync=True)

    # one of two artifacts is missing: the other checkpoint is still prefetched + warning
    original0 = path0.read_bytes()
    path0.write_bytes(b"corrupted kv checkpoint")
    capsys.readouterr()
    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    entry = env.cache.peek(capsule.capsule_id)
    assert entry is not None and entry.kv_checkpoints == (kv1,)
    assert "prefetch_file_failed" in capsys.readouterr().out
    assert prefetcher.stats().completed == 1

    # both artifacts unreadable -> job fails (warning), nothing cached
    env.cache.invalidate(capsule.capsule_id)
    path1.write_bytes(b"corrupted too")
    capsys.readouterr()
    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    assert len(env.cache) == 0
    stats = prefetcher.stats()
    assert (stats.completed, stats.failed) == (1, 1)
    out = capsys.readouterr().out
    assert out.count('"event": "prefetch_file_failed"') == 2
    assert "prefetch_failed" in out

    # identity mismatch: another capsule's valid kv artifact under this capsule's link
    path0.write_bytes(original0)
    other, _ = _add_capsule(env, session="other", seq=0, summary="other")
    other_kv = _add_kv(env, other, 0)
    path1.write_bytes(env.settings.kv_dir.joinpath(f"{other.capsule_id}.0.kvpt").read_bytes())
    capsys.readouterr()
    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    entry = env.cache.peek(capsule.capsule_id)
    assert entry is not None and entry.kv_checkpoints == (kv0,)
    assert other_kv.chunk_id == 0
    out = capsys.readouterr().out
    assert "artifact identity mismatch" in out


def test_sync_oversized_entry_is_failed(make_env, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env(cache_max_bytes=10)
    capsule, _ = _add_capsule(env, summary="too big to cache")
    prefetcher = env.make_prefetcher(sync=True)
    capsys.readouterr()
    assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
    assert len(env.cache) == 0
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed) == (1, 0, 1)
    assert "entry too large" in capsys.readouterr().out


def test_sync_latency_metrics_with_injected_clock(make_env) -> None:
    env = make_env()
    first, _ = _add_capsule(env, session="s", seq=0, summary="one")
    second, _ = _add_capsule(env, session="s", seq=1, summary="two")

    class TickClock:
        def __init__(self) -> None:
            self.value = 0.0

        def __call__(self) -> float:
            current = self.value
            self.value += 1.0
            return current

    prefetcher = env.make_prefetcher(sync=True, clock=TickClock())
    assert prefetcher.schedule([first.capsule_id, second.capsule_id]) == (
        first.capsule_id,
        second.capsule_id,
    )
    stats = prefetcher.stats()
    assert stats.completed == 2
    assert stats.total_latency_seconds == pytest.approx(2.0)  # 1.0 per job
    assert stats.avg_latency_seconds == pytest.approx(1.0)


# --- async (background thread) mode ------------------------------------------------------


def test_async_schedule_drain_and_cache(make_env) -> None:
    env = make_env()
    capsule, _ = _add_capsule(env, summary="async")
    prefetcher = env.make_prefetcher(sync=False)
    try:
        scheduled = prefetcher.schedule([capsule.capsule_id])
        assert scheduled == (capsule.capsule_id,)
        prefetcher.drain(timeout=5.0)
        assert prefetcher.scheduled_count == 0
        entry = env.cache.peek(capsule.capsule_id)
        assert entry is not None and entry.capsule == capsule
        stats = prefetcher.stats()
        assert (stats.scheduled, stats.completed, stats.failed) == (1, 1, 0)
        # draining an empty queue returns immediately; cached capsules are skipped
        prefetcher.drain(timeout=1.0)
        assert prefetcher.schedule(capsule.capsule_id) == ()
        assert prefetcher.stats().skipped_cached == 1
    finally:
        prefetcher.close()
    assert prefetcher.is_closed is True


def test_async_drain_timeout_raises_and_recovers(make_env) -> None:
    env = make_env()
    capsule, _ = _add_capsule(env, summary="slow")
    prefetcher = env.make_prefetcher(sync=False)
    gate = threading.Event()
    original = prefetcher._process_job  # type: ignore[attr-defined]

    def slow(job: Any) -> None:
        gate.wait(5.0)
        original(job)

    prefetcher._process_job = slow  # type: ignore[method-assign]
    try:
        assert prefetcher.schedule(capsule.capsule_id) == (capsule.capsule_id,)
        with pytest.raises(TimeoutError, match="did not drain"):
            prefetcher.drain(timeout=0.01)
        gate.set()
        prefetcher.drain(timeout=5.0)
        entry = env.cache.peek(capsule.capsule_id)
        assert entry is not None and entry.capsule == capsule
        stats = prefetcher.stats()
        assert (stats.completed, stats.failed) == (1, 0)
    finally:
        gate.set()
        prefetcher.close()


def test_async_close_finishes_pending_jobs_and_rejects_new_ones(make_env) -> None:
    env = make_env()
    first, _ = _add_capsule(env, session="s", seq=0, summary="first")
    second, _ = _add_capsule(env, session="s", seq=1, summary="second")
    prefetcher = env.make_prefetcher(sync=False)
    gate = threading.Event()
    original = prefetcher._process_job  # type: ignore[attr-defined]

    def slow(job: Any) -> None:
        gate.wait(5.0)
        original(job)

    prefetcher._process_job = slow  # type: ignore[method-assign]
    assert prefetcher.schedule([first.capsule_id, second.capsule_id]) == (
        first.capsule_id,
        second.capsule_id,
    )
    threading.Timer(0.05, gate.set).start()
    prefetcher.close(timeout=5.0)  # waits for pending jobs, then stops the worker
    prefetcher.close()  # idempotent
    assert prefetcher.is_closed is True
    assert env.cache.peek(first.capsule_id) is not None
    assert env.cache.peek(second.capsule_id) is not None
    stats = prefetcher.stats()
    assert (stats.scheduled, stats.completed, stats.failed) == (2, 2, 0)
    # scheduling after close is rejected silently
    third, _ = _add_capsule(env, session="s", seq=2, summary="third")
    assert prefetcher.schedule(third.capsule_id) == ()
    assert prefetcher.stats().scheduled == 2


def test_async_duplicate_and_queue_full(make_env, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    first, _ = _add_capsule(env, session="s", seq=0, summary="first")
    second, _ = _add_capsule(env, session="s", seq=1, summary="second")
    third, _ = _add_capsule(env, session="s", seq=2, summary="third")
    prefetcher = env.make_prefetcher(sync=False, max_queue=1)
    gate = threading.Event()
    started = threading.Event()
    original = prefetcher._process_job  # type: ignore[attr-defined]

    def slow(job: Any) -> None:
        started.set()
        gate.wait(5.0)
        original(job)

    prefetcher._process_job = slow  # type: ignore[method-assign]
    try:
        # first job is picked up by the worker and blocks; the queue holds the second job
        assert prefetcher.schedule(first.capsule_id) == (first.capsule_id,)
        assert started.wait(5.0), "worker did not start the first job"
        # duplicate of the in-flight id is ignored; second job fills the single queue slot
        assert prefetcher.schedule([first.capsule_id, second.capsule_id]) == (
            second.capsule_id,
        )
        # queue is full now -> third job is rejected (warning, no counter change)
        capsys.readouterr()
        assert prefetcher.schedule(third.capsule_id) == ()
        out = capsys.readouterr().out
        assert "prefetch_queue_full" in out
        assert prefetcher.stats().scheduled == 2
        gate.set()
        prefetcher.drain(timeout=5.0)
        assert env.cache.peek(first.capsule_id) is not None
        assert env.cache.peek(second.capsule_id) is not None
        assert env.cache.peek(third.capsule_id) is None
        assert prefetcher.stats().completed == 2
        # after the queue drained the third capsule can be scheduled normally
        assert prefetcher.schedule(third.capsule_id) == (third.capsule_id,)
        prefetcher.drain(timeout=5.0)
        assert env.cache.peek(third.capsule_id) is not None
        assert prefetcher.stats().completed == 3
    finally:
        gate.set()
        prefetcher.close()
