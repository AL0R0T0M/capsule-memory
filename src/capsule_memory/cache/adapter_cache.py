"""AdapterCache: plain LRU cache of loaded adapters (no watermark, no pin).

Key: ``adapter_id`` (UUID). Value: the loaded :class:`~capsule_memory.core.adapter.Adapter`
(meta + matrices). A miss in the executor path is followed by ``pread`` + decompression via
:mod:`capsule_memory.format.adapter` and ``put``. On overflow the least recently used
adapter is evicted (``put`` returns its id). Not thread-safe: owned by the runtime thread.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import UUID

from capsule_memory.core.adapter import Adapter


@dataclass(frozen=True, slots=True)
class AdapterCacheStats:
    """Point-in-time snapshot of the adapter cache counters."""

    entries: int
    max_adapters: int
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


class AdapterCache:
    """LRU cache bounded by ``max_adapters`` entries."""

    def __init__(self, max_adapters: int = 32) -> None:
        if isinstance(max_adapters, bool) or not isinstance(max_adapters, int):
            raise ValueError(f"max_adapters must be an integer, got {max_adapters!r}")
        if max_adapters < 1:
            raise ValueError(f"max_adapters must be >= 1, got {max_adapters}")
        self._max_adapters = max_adapters
        self._entries: OrderedDict[UUID, Adapter] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0

    @property
    def max_adapters(self) -> int:
        """Maximum number of cached adapters."""
        return self._max_adapters

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, adapter_id: object) -> bool:
        return adapter_id in self._entries

    def __iter__(self) -> Iterator[UUID]:
        """Iterate cached adapter ids from least to most recently used."""
        return iter(self._entries)

    def keys(self) -> list[UUID]:
        """Cached adapter ids from least to most recently used."""
        return list(self._entries)

    def peek(self, adapter_id: UUID) -> Adapter | None:
        """Return an entry without touching LRU order or counters."""
        return self._entries.get(adapter_id)

    def get(self, adapter_id: UUID) -> Adapter | None:
        """Look up an adapter. A hit promotes it to most recently used."""
        adapter = self._entries.get(adapter_id)
        if adapter is None:
            self._misses += 1
            return None
        self._entries.move_to_end(adapter_id)
        self._hits += 1
        return adapter

    def put(self, adapter_id: UUID, adapter: Adapter) -> UUID | None:
        """Insert or replace an adapter; returns the evicted adapter id, if any.

        Replacing an existing key refreshes it as most recently used and does not evict.
        """
        self._entries.pop(adapter_id, None)
        self._entries[adapter_id] = adapter
        self._puts += 1
        if len(self._entries) > self._max_adapters:
            evicted_id, _ = self._entries.popitem(last=False)
            self._evictions += 1
            return evicted_id
        return None

    def invalidate(self, adapter_id: UUID) -> bool:
        """Drop one entry (e.g. after delete); returns False if it was not cached."""
        return self._entries.pop(adapter_id, None) is not None

    def clear(self) -> None:
        """Drop all entries. Counters are kept (they describe the cache lifetime)."""
        self._entries.clear()

    def stats(self) -> AdapterCacheStats:
        """Snapshot of size and counters."""
        return AdapterCacheStats(
            entries=len(self._entries),
            max_adapters=self._max_adapters,
            hits=self._hits,
            misses=self._misses,
            puts=self._puts,
            evictions=self._evictions,
        )
