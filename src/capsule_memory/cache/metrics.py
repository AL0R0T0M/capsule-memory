"""Cache counters and immutable stats snapshots."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class CacheMetrics:
    """Mutable counters owned by :class:`SliceCache`."""

    hits: int = 0
    misses: int = 0
    puts: int = 0
    evictions: int = 0
    evicted_bytes: int = 0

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

    def record_hit(self) -> None:
        """Count a cache hit."""
        self.hits += 1

    def record_miss(self) -> None:
        """Count a cache miss."""
        self.misses += 1

    def record_put(self) -> None:
        """Count a stored (or replaced) entry."""
        self.puts += 1

    def record_eviction(self, nbytes: int) -> None:
        """Count an evicted entry and the bytes it freed."""
        self.evictions += 1
        self.evicted_bytes += nbytes


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Point-in-time cache state: size vs watermarks plus counters."""

    entries: int
    pinned_entries: int
    size_bytes: int
    capacity_bytes: int
    high_watermark_bytes: int
    low_watermark_bytes: int
    hits: int
    misses: int
    hit_rate: float
    puts: int
    evictions: int
    evicted_bytes: int
