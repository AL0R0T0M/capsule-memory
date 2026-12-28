"""Prefetcher: real triggered background prefetch (Phase 4).

Replaces the Phase 1-2 stub. Triggering is done by :class:`TurnExecutor` after a turn:
the touched capsules give ``SEQ_NEXT`` (1) and ``SEMANTIC_KNN`` (top-k above
``prefetch_min_score``) candidates; the prefetcher reads them ahead of demand into its
own :class:`~capsule_memory.cache.prefetch_cache.PrefetchCache` (separate from the slice
cache). Prefetch never prefills: it only does ``pread`` + decompression.

For each scheduled ``capsule_id``:

* if the index already links KV checkpoints for the capsule — read all linked ``.kvpt``
  files and cache the unpacked :class:`~capsule_memory.core.kv_checkpoint.KvCheckpoint`
  objects;
* otherwise — read the ``.capsule`` file (``CapsuleReader.read_all``) and cache the
  unpacked :class:`~capsule_memory.core.capsule.Capsule`.

Errors (missing file, corrupt artifact, vanished row) are logged as warnings and the job
is skipped — a prefetch failure never fails a turn or kills the worker thread.

Concurrency: the caller thread (executor) runs ``schedule()``, which resolves the job
(paths + FK links) through the repository and only then enqueues an immutable job; the
worker thread never touches SQLite (the repository connection is single-threaded) and only
does file I/O + ``PrefetchCache.put`` (the cache is thread-safe).

``sync=True`` runs each job immediately inside ``schedule()`` (no worker thread, fully
deterministic for tests). The clock is injectable for latency metrics.

TODO(Post-prototype): smarter scheduling (priority/aging, predictive triggers).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from capsule_memory.cache.prefetch_cache import (
    PrefetchCache,
    PrefetchedEntry,
    estimate_prefetched_size,
)
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.kv_checkpoint import KvCheckpoint
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.header import FormatError
from capsule_memory.format.kv_checkpoint import KvCheckpointReader
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.index.repository import IndexRepository
from capsule_memory.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PrefetcherStats:
    """Lifetime counters of a :class:`Prefetcher`."""

    scheduled: int = 0  # jobs accepted (enqueued or run synchronously)
    completed: int = 0  # jobs whose entry was put into the prefetch cache
    failed: int = 0  # jobs skipped because of an error / oversized entry / no data
    skipped_cached: int = 0  # schedule() calls skipped because the capsule was cached
    total_latency_seconds: float = 0.0

    @property
    def processed(self) -> int:
        """Jobs that finished (completed + failed)."""
        return self.completed + self.failed

    @property
    def avg_latency_seconds(self) -> float:
        """Average wall time per processed job (0.0 when nothing was processed)."""
        if self.processed == 0:
            return 0.0
        return self.total_latency_seconds / self.processed


@dataclass(frozen=True, slots=True)
class _PrefetchJob:
    """Immutable job resolved in the caller thread; safe to hand to the worker thread."""

    capsule_id: UUID
    kind: str  # "capsule" | "kv"
    capsule_path: Path | None = None
    kv_links: tuple[tuple[int, Path], ...] = ()


class Prefetcher:
    """Triggered prefetcher with a background worker thread (or ``sync=True`` mode)."""

    def __init__(
        self,
        repository: IndexRepository,
        prefetch_cache: PrefetchCache,
        *,
        reader: CapsuleReader | None = None,
        kv_reader: KvCheckpointReader | None = None,
        sync: bool = False,
        clock: Callable[[], float] = time.monotonic,
        max_queue: int = 128,
    ) -> None:
        if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue <= 0:
            raise ValueError(f"max_queue must be positive, got {max_queue!r}")
        self._repository = repository
        self._cache = prefetch_cache
        self._reader = reader if reader is not None else CapsuleReader(None)
        self._kv_reader = kv_reader if kv_reader is not None else KvCheckpointReader(None)
        self._sync = bool(sync)
        self._clock = clock
        self._max_queue = max_queue
        self._lock = threading.Lock()
        self._scheduled: set[UUID] = set()
        self._closed = False
        self._scheduled_total = 0
        self._completed = 0
        self._failed = 0
        self._skipped_cached = 0
        self._total_latency = 0.0
        self._queue: queue.Queue[_PrefetchJob | None] | None = None
        self._worker: threading.Thread | None = None
        if not self._sync:
            self._queue = queue.Queue(maxsize=max_queue)
            self._worker = threading.Thread(
                target=self._run, name="capsule-prefetcher", daemon=True
            )
            self._worker.start()

    @classmethod
    def from_settings(
        cls,
        repository: IndexRepository,
        prefetch_cache: PrefetchCache,
        settings: Settings,
        *,
        sync: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> Prefetcher:
        """Build a prefetcher whose readers use ``settings.zstd_dict_path``."""
        return cls(
            repository,
            prefetch_cache,
            reader=CapsuleReader.from_dict_path(settings.zstd_dict_path),
            kv_reader=KvCheckpointReader.from_dict_path(settings.zstd_dict_path),
            sync=sync,
            clock=clock,
            max_queue=settings.prefetch_queue_size,
        )

    # --- properties / stats ---------------------------------------------------------------

    @property
    def prefetch_cache(self) -> PrefetchCache:
        """The prefetch cache this prefetcher fills."""
        return self._cache

    @property
    def sync(self) -> bool:
        """True when jobs are executed inside ``schedule()`` (no worker thread)."""
        return self._sync

    @property
    def max_queue(self) -> int:
        """Maximum number of queued jobs (async mode)."""
        return self._max_queue

    @property
    def scheduled_count(self) -> int:
        """Number of jobs queued or currently being processed."""
        with self._lock:
            return len(self._scheduled)

    @property
    def is_closed(self) -> bool:
        """True once :meth:`close` was called."""
        with self._lock:
            return self._closed

    def stats(self) -> PrefetcherStats:
        """Snapshot of lifetime counters."""
        with self._lock:
            return PrefetcherStats(
                scheduled=self._scheduled_total,
                completed=self._completed,
                failed=self._failed,
                skipped_cached=self._skipped_cached,
                total_latency_seconds=self._total_latency,
            )

    # --- scheduling ------------------------------------------------------------------------

    def _prepare_job(self, capsule_id: UUID) -> _PrefetchJob | None:
        """Resolve a job (paths, KV links) in the caller thread, or skip it."""
        if capsule_id in self._cache:
            with self._lock:
                self._skipped_cached += 1
            return None
        row = self._repository.get_capsule(capsule_id)
        if row is None:
            _log.warning("prefetch_skipped", capsule_id=str(capsule_id), reason="capsule_not_found")
            return None
        if row.content_status is ContentStatus.ARCHIVED:
            _log.info("prefetch_skipped", capsule_id=str(capsule_id), reason="archived")
            return None
        links = tuple(
            (chunk_id, path)
            for chunk_id, path, _created in self._repository.list_kv_checkpoints(capsule_id)
        )
        if links:
            return _PrefetchJob(capsule_id=capsule_id, kind="kv", kv_links=links)
        if row.file_path is None:
            _log.warning(
                "prefetch_skipped", capsule_id=str(capsule_id), reason="capsule_file_missing"
            )
            return None
        return _PrefetchJob(capsule_id=capsule_id, kind="capsule", capsule_path=row.file_path)

    def schedule(self, capsule_ids: UUID | Iterable[UUID]) -> tuple[UUID, ...]:
        """Schedule prefetch for one or more capsules; returns the newly scheduled ids.

        Already cached capsules are skipped (``stats().skipped_cached``), as are ids that
        are already queued/in-flight, closed prefetchers, archived/missing capsules and
        jobs rejected by a full queue. With ``sync=True`` each accepted job runs
        immediately inside this call.
        """
        ids: list[UUID] = (
            [capsule_ids] if isinstance(capsule_ids, UUID) else list(capsule_ids)
        )
        scheduled: list[UUID] = []
        for capsule_id in ids:
            if not isinstance(capsule_id, UUID):
                raise ValueError(f"capsule_id must be a UUID, got {capsule_id!r}")
            job = self._prepare_job(capsule_id)
            if job is None:
                continue
            with self._lock:
                if self._closed or capsule_id in self._scheduled:
                    continue
                self._scheduled.add(capsule_id)
                self._scheduled_total += 1
            if self._sync:
                _log.info(
                    "prefetch_scheduled", capsule_id=str(capsule_id), kind=job.kind, mode="sync"
                )
                try:
                    self._process_job(job)
                finally:
                    with self._lock:
                        self._scheduled.discard(capsule_id)
                scheduled.append(capsule_id)
                continue
            assert self._queue is not None  # created for async mode
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                with self._lock:
                    self._scheduled.discard(capsule_id)
                    self._scheduled_total -= 1
                _log.warning("prefetch_queue_full", capsule_id=str(capsule_id))
                continue
            _log.info("prefetch_scheduled", capsule_id=str(capsule_id), kind=job.kind)
            scheduled.append(capsule_id)
        return tuple(scheduled)

    # --- worker ----------------------------------------------------------------------------

    def _run(self) -> None:
        queue_ = self._queue
        assert queue_ is not None
        while True:
            item = queue_.get()
            try:
                if item is None:
                    return
                try:
                    self._process_job(item)
                except Exception as exc:
                    _log.warning(
                        "prefetch_failed", capsule_id=str(item.capsule_id), error=str(exc)
                    )
            finally:
                if item is not None:
                    with self._lock:
                        self._scheduled.discard(item.capsule_id)
                queue_.task_done()

    def _build_entry(self, job: _PrefetchJob) -> PrefetchedEntry:
        if job.kind == "capsule":
            assert job.capsule_path is not None
            capsule: Capsule = self._reader.read_all(job.capsule_path)
            if capsule.capsule_id != job.capsule_id:
                raise ValueError(
                    f"capsule artifact {job.capsule_path.name} contains {capsule.capsule_id}, "
                    f"expected {job.capsule_id}"
                )
            size = estimate_prefetched_size(capsule=capsule)
            return PrefetchedEntry(capsule_id=job.capsule_id, capsule=capsule, size_bytes=size)

        checkpoints: list[KvCheckpoint] = []
        for chunk_id, path in job.kv_links:
            try:
                checkpoint = self._kv_reader.read_all(path)
            except (OSError, FormatError, ValueError) as exc:
                _log.warning(
                    "prefetch_file_failed",
                    capsule_id=str(job.capsule_id),
                    chunk_id=chunk_id,
                    path=str(path),
                    error=str(exc),
                )
                continue
            if checkpoint.capsule_id != job.capsule_id or checkpoint.chunk_id != chunk_id:
                _log.warning(
                    "prefetch_file_failed",
                    capsule_id=str(job.capsule_id),
                    chunk_id=chunk_id,
                    path=str(path),
                    error="artifact identity mismatch",
                )
                continue
            checkpoints.append(checkpoint)
        if not checkpoints:
            raise ValueError("no kv checkpoint file could be read")
        packed = tuple(checkpoints)
        return PrefetchedEntry(
            capsule_id=job.capsule_id,
            kv_checkpoints=packed,
            size_bytes=estimate_prefetched_size(kv_checkpoints=packed),
        )

    def _process_job(self, job: _PrefetchJob) -> None:
        started = self._clock()
        entry: PrefetchedEntry | None
        try:
            entry = self._build_entry(job)
        except Exception as exc:
            entry = None
            _log.warning(
                "prefetch_failed",
                capsule_id=str(job.capsule_id),
                kind=job.kind,
                error=str(exc),
            )
        if entry is not None and entry.size_bytes > self._cache.max_bytes:
            _log.warning(
                "prefetch_failed",
                capsule_id=str(job.capsule_id),
                kind=job.kind,
                error="entry too large for prefetch cache",
                size_bytes=entry.size_bytes,
            )
            entry = None
        if entry is not None:
            evicted = self._cache.put(entry)
            _log.info(
                "prefetch_completed",
                capsule_id=str(job.capsule_id),
                kind=job.kind,
                bytes=entry.size_bytes,
                kv_chunks=len(entry.kv_checkpoints),
                cache_entries=len(self._cache),
                evicted=[str(item) for item in evicted],
            )
        latency = max(0.0, self._clock() - started)
        with self._lock:
            if entry is not None:
                self._completed += 1
            else:
                self._failed += 1
            self._total_latency += latency

    # --- lifecycle -------------------------------------------------------------------------

    def drain(self, timeout: float | None = None) -> None:
        """Wait until all queued jobs are processed; raises ``TimeoutError`` on timeout.

        In ``sync=True`` mode there is never anything queued, so this returns immediately.
        """
        if self._sync or self._queue is None:
            return
        done = threading.Event()

        def _wait() -> None:
            assert self._queue is not None
            self._queue.join()
            done.set()

        helper = threading.Thread(target=_wait, name="capsule-prefetcher-drain", daemon=True)
        helper.start()
        if not done.wait(timeout):
            raise TimeoutError("prefetch queue did not drain in time")

    def close(self, timeout: float = 5.0) -> None:
        """Stop the worker thread (idempotent). Pending jobs are finished first."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._sync:
            return
        assert self._queue is not None and self._worker is not None
        self._queue.put(None)
        self._worker.join(timeout)

    def __enter__(self) -> Prefetcher:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
