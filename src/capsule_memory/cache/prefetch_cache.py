"""PrefetchCache: thread-safe byte-bounded LRU of unpacked capsules / KV checkpoints (Phase 4).

Separate from :class:`~capsule_memory.cache.slice_cache.SliceCache`: the slice cache holds
evictable scored slices (watermark + pin), while this cache holds whole *unpacked* objects
produced by the background :class:`~capsule_memory.runtime.prefetch.Prefetcher`
(``PrefetchedEntry``: a parsed ``Capsule`` or its parsed ``KvCheckpoint`` objects, never a
structured ``SlicePayload``). The key is ``capsule_id``; the bound is ``max_bytes`` (an
estimate of matrix bytes + metadata, see :func:`estimate_prefetched_size`).

Eviction is plain LRU: an entry that does not fit (``size_bytes > max_bytes``) is not
cached. The cache is safe to share between the prefetcher worker thread (``put``) and the
executor thread (``get`` / ``invalidate``): every public method holds an internal lock.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from uuid import UUID

from capsule_memory.core.capsule import Capsule
from capsule_memory.core.kv_checkpoint import KvCheckpoint, KvCheckpointDtype
from capsule_memory.logging import get_logger

_log = get_logger(__name__)

DEFAULT_MAX_PREFETCH_BYTES = 256 * 1024 * 1024
_KV_DTYPE_BYTES: dict[KvCheckpointDtype, int] = {
    KvCheckpointDtype.FLOAT32: 4,
    KvCheckpointDtype.FLOAT16: 2,
    KvCheckpointDtype.BFLOAT16: 2,
}


def estimate_prefetched_size(
    capsule: Capsule | None = None, kv_checkpoints: tuple[KvCheckpoint, ...] = ()
) -> int:
    """Estimate the RAM footprint of a prefetched capsule or its KV checkpoints.

    Not exact on purpose: packed token bytes + metadata overhead for a capsule, matrix
    bytes in the checkpoint's dtype (4 B float32 / 2 B float16 or bfloat16) + metadata
    for checkpoints.
    The same function is used for ``put`` and for ``stats`` accounting, so byte counters
    are always consistent with stored entries.
    """
    size = 0
    if capsule is not None:
        token_bytes = 8 * sum(len(chunk.tokens) for chunk in capsule.chunks)
        payload_bytes = len(capsule.payload.answer.encode("utf-8")) + len(
            capsule.payload.query.encode("utf-8")
        )
        size += token_bytes + payload_bytes + 256 * (1 + len(capsule.provenance_edges))
    for checkpoint in kv_checkpoints:
        meta = checkpoint.meta
        n_tokens = meta.token_range.length
        size += meta.n_layers * n_tokens * meta.d_kv * _KV_DTYPE_BYTES[meta.dtype] + 256
    return size


@dataclass(frozen=True, slots=True)
class PrefetchedEntry:
    """What the prefetcher put into :class:`PrefetchCache` for one capsule.

    Either the unpacked capsule (``capsule`` set, no checkpoints) or the unpacked KV
    checkpoints of its chunks (``kv_checkpoints`` set), or both.
    """

    capsule_id: UUID
    capsule: Capsule | None = None
    kv_checkpoints: tuple[KvCheckpoint, ...] = ()
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.capsule_id, UUID):
            raise ValueError("capsule_id must be a UUID")
        if self.capsule is not None and not isinstance(self.capsule, Capsule):
            raise ValueError("capsule must be a Capsule or None")
        if self.capsule is not None and self.capsule.capsule_id != self.capsule_id:
            raise ValueError("capsule belongs to another capsule_id")
        checkpoints = tuple(self.kv_checkpoints)
        for checkpoint in checkpoints:
            if not isinstance(checkpoint, KvCheckpoint):
                raise ValueError("kv_checkpoints must contain KvCheckpoint items")
            if checkpoint.capsule_id != self.capsule_id:
                raise ValueError("kv checkpoint belongs to another capsule_id")
        object.__setattr__(self, "kv_checkpoints", checkpoints)
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ValueError(f"size_bytes must be an integer >= 0, got {self.size_bytes!r}")


@dataclass(frozen=True, slots=True)
class PrefetchCacheStats:
    """Point-in-time snapshot of the prefetch cache counters."""

    entries: int
    bytes: int
    max_bytes: int
    hits: int
    misses: int
    puts: int
    evictions: int

    @property
    def lookups(self) -> int:
        """Total number of ``get`` calls."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Share of lookups served from the cache (0.0 when there were no lookups)."""
        if self.lookups == 0:
            return 0.0
        return self.hits / self.lookups


class PrefetchCache:
    """Thread-safe LRU cache bounded by ``max_bytes`` (keys are ``capsule_id``)."""

    def __init__(
        self,
        max_bytes: int = DEFAULT_MAX_PREFETCH_BYTES,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ValueError(f"max_bytes must be an integer, got {max_bytes!r}")
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
        self._max_bytes = max_bytes
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: OrderedDict[UUID, PrefetchedEntry] = OrderedDict()
        self._last_access: dict[UUID, float] = {}
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0

    @property
    def max_bytes(self) -> int:
        """Maximum number of bytes kept in the cache."""
        return self._max_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, capsule_id: object) -> bool:
        with self._lock:
            return capsule_id in self._entries

    def __iter__(self) -> Iterator[UUID]:
        """Iterate cached capsule ids from least to most recently used."""
        return iter(self.keys())

    def keys(self) -> list[UUID]:
        """Cached capsule ids from least to most recently used."""
        with self._lock:
            return list(self._entries)

    def peek(self, capsule_id: UUID) -> PrefetchedEntry | None:
        """Return an entry without touching LRU order, timestamps or counters."""
        with self._lock:
            return self._entries.get(capsule_id)

    def last_access(self, capsule_id: UUID) -> float | None:
        """Clock timestamp of the last ``put``/``get`` hit for ``capsule_id``."""
        with self._lock:
            return self._last_access.get(capsule_id)

    def get(self, capsule_id: UUID) -> PrefetchedEntry | None:
        """Look up an entry; a hit promotes it to most recently used."""
        with self._lock:
            entry = self._entries.get(capsule_id)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(capsule_id)
            self._last_access[capsule_id] = self._clock()
            self._hits += 1
            return entry

    def put(self, entry: PrefetchedEntry) -> tuple[UUID, ...]:
        """Insert or replace an entry; returns the ids evicted to make room.

        Replacing an existing key refreshes it as most recently used. An entry larger than
        ``max_bytes`` is not cached at all (no eviction happens, nothing is stored).
        """
        if not isinstance(entry, PrefetchedEntry):
            raise ValueError("entry must be a PrefetchedEntry")
        with self._lock:
            if entry.size_bytes > self._max_bytes:
                _log.warning(
                    "prefetch_entry_too_large",
                    capsule_id=str(entry.capsule_id),
                    size_bytes=entry.size_bytes,
                    max_bytes=self._max_bytes,
                )
                return ()
            old = self._entries.pop(entry.capsule_id, None)
            if old is not None:
                self._bytes -= old.size_bytes
            self._entries[entry.capsule_id] = entry
            self._last_access[entry.capsule_id] = self._clock()
            self._bytes += entry.size_bytes
            self._puts += 1
            evicted: list[UUID] = []
            while self._bytes > self._max_bytes:
                evicted_id, evicted_entry = self._entries.popitem(last=False)
                self._last_access.pop(evicted_id, None)
                self._bytes -= evicted_entry.size_bytes
                self._evictions += 1
                evicted.append(evicted_id)
            if evicted:
                _log.info(
                    "prefetch_cache_evicted",
                    evicted=[str(item) for item in evicted],
                    bytes=self._bytes,
                    max_bytes=self._max_bytes,
                )
            return tuple(evicted)

    def invalidate(self, capsule_id: UUID) -> bool:
        """Drop one entry (e.g. after it was consumed or deleted); False if absent."""
        with self._lock:
            entry = self._entries.pop(capsule_id, None)
            if entry is None:
                return False
            self._last_access.pop(capsule_id, None)
            self._bytes -= entry.size_bytes
            return True

    def clear(self) -> None:
        """Drop all entries. Counters are kept (they describe the cache lifetime)."""
        with self._lock:
            self._entries.clear()
            self._last_access.clear()
            self._bytes = 0

    def stats(self) -> PrefetchCacheStats:
        """Snapshot of size and counters."""
        with self._lock:
            return PrefetchCacheStats(
                entries=len(self._entries),
                bytes=self._bytes,
                max_bytes=self._max_bytes,
                hits=self._hits,
                misses=self._misses,
                puts=self._puts,
                evictions=self._evictions,
            )
