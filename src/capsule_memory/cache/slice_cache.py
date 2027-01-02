"""SliceCache: RAM cache of capsule slices with LRU + access_count + attention_ema eviction.

Only slices are cached; there is no separate capsule cache. A slice coinciding with a whole
chunk is the same kind of entry, keyed by ``(capsule_id, (chunk_start, chunk_end))``.

Watermarks: when ``size_bytes > capacity * high_watermark`` eviction starts and evicts the
lowest-scored non-pinned slices until ``size_bytes <= capacity * low_watermark``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from capsule_memory.cache.eviction import (
    EvictionCandidate,
    EvictionPolicy,
    SliceKey,
    select_victims,
)
from capsule_memory.cache.metrics import CacheMetrics, CacheStats
from capsule_memory.core.attention import validate_attention_value
from capsule_memory.core.status import CacheStatus
from capsule_memory.logging import get_logger

_log = get_logger(__name__)

BYTES_PER_TOKEN = 8  # varint is usually smaller; 8 bytes per token is a safe estimate
FIXED_SLICE_OVERHEAD_BYTES = 64  # rough fixed metadata overhead per entry


@dataclass(slots=True)
class SlicePayload:
    """Cached slice value: token ids + metadata. No prefill needed in Phases 1-2."""

    tokens: tuple[int, ...]
    source_capsule_id: UUID
    slice_range: tuple[int, int]
    reason: str = "slice_extracted"
    attention_ema: float = 0.0
    access_count: int = 0
    pinned: bool = False
    last_access: float = 0.0
    created_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, tuple):
            object.__setattr__(self, "tokens", tuple(self.tokens))
        if not isinstance(self.source_capsule_id, UUID):
            raise ValueError("source_capsule_id must be a UUID")
        if len(self.slice_range) != 2 or not 0 <= self.slice_range[0] <= self.slice_range[1]:
            raise ValueError(f"invalid slice_range: {self.slice_range!r}")
        if len(self.tokens) != self.slice_range[1] - self.slice_range[0]:
            raise ValueError(
                f"{len(self.tokens)} tokens do not match slice_range {self.slice_range}"
            )

    def estimated_size(self) -> int:
        """Estimated RAM footprint: 8 bytes per token + ~64 bytes of fixed metadata."""
        return len(self.tokens) * BYTES_PER_TOKEN + FIXED_SLICE_OVERHEAD_BYTES


class SliceCache:
    """Watermark-evicted cache of slices. Not thread-safe (owned by the runtime thread)."""

    def __init__(
        self,
        capacity_bytes: int,
        *,
        high_watermark: float = 0.9,
        low_watermark: float = 0.7,
        policy: EvictionPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be positive, got {capacity_bytes}")
        if not 0.0 < low_watermark < high_watermark <= 1.0:
            raise ValueError("watermarks must satisfy 0 < low < high <= 1")
        self._capacity_bytes = capacity_bytes
        self._high_watermark = high_watermark
        self._low_watermark = low_watermark
        self._high_bytes = int(capacity_bytes * high_watermark)
        self._low_bytes = int(capacity_bytes * low_watermark)
        self._policy = policy if policy is not None else EvictionPolicy()
        self._clock = clock
        self._entries: dict[SliceKey, SlicePayload] = {}
        self._size_bytes = 0
        self._metrics = CacheMetrics()

    # --- introspection -------------------------------------------------------------------

    @property
    def capacity_bytes(self) -> int:
        """Configured capacity in bytes."""
        return self._capacity_bytes

    @property
    def high_watermark_bytes(self) -> int:
        """Size that triggers eviction."""
        return self._high_bytes

    @property
    def low_watermark_bytes(self) -> int:
        """Size that stops eviction."""
        return self._low_bytes

    @property
    def size_bytes(self) -> int:
        """Current estimated size of all entries."""
        return self._size_bytes

    @property
    def policy(self) -> EvictionPolicy:
        """Active eviction policy."""
        return self._policy

    @property
    def metrics(self) -> CacheMetrics:
        """Live counters."""
        return self._metrics

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[SliceKey]:
        return iter(self._entries)

    def keys(self) -> list[SliceKey]:
        """Keys of all cached slices."""
        return list(self._entries)

    def peek(self, key: SliceKey) -> SlicePayload | None:
        """Return an entry without updating access statistics."""
        return self._entries.get(key)

    # --- entry operations ----------------------------------------------------------------

    def record_access(
        self, key: SliceKey, *, attention_value: float | None = None
    ) -> SlicePayload | None:
        """Update LRU/access_count/attention_ema for an existing slice.

        ``attention_value`` is a validated scalar in ``[0, 1]`` from a real attention
        provider; ``None`` keeps the historical proxy (every access counts as ``1.0``).
        Invalid values raise ``ValueError`` before the entry is mutated. Returns the
        updated entry, or ``None`` when the key is absent.
        """
        value = 1.0 if attention_value is None else validate_attention_value(attention_value)
        entry = self._entries.get(key)
        if entry is None:
            return None
        now = self._clock()
        alpha = self._policy.attention_alpha
        entry.access_count += 1
        entry.attention_ema = alpha * value + (1.0 - alpha) * entry.attention_ema
        entry.last_access = now
        return entry

    def get(self, key: SliceKey, *, attention_value: float | None = None) -> SlicePayload | None:
        """Look up a slice. A hit updates LRU, access_count and attention_ema."""
        entry = self._entries.get(key)
        if entry is None:
            self._metrics.record_miss()
            return None
        updated = self.record_access(key, attention_value=attention_value)
        if updated is None:  # pragma: no cover - entries cannot disappear between lookups
            self._metrics.record_miss()
            return None
        self._metrics.record_hit()
        return updated

    def put(self, key: SliceKey, payload: SlicePayload) -> list[SliceKey]:
        """Insert or replace a slice and run watermark eviction if needed.

        Returns keys evicted during this call. The newly stored key is protected from
        eviction during this call. On replacement usage statistics are preserved.
        """
        now = self._clock()
        old = self._entries.get(key)
        if old is not None:
            self._size_bytes -= old.estimated_size()
            payload.access_count = max(payload.access_count, old.access_count)
            payload.attention_ema = max(payload.attention_ema, old.attention_ema)
            payload.pinned = old.pinned
        payload.created_at = now
        payload.last_access = now
        self._entries[key] = payload
        self._size_bytes += payload.estimated_size()
        self._metrics.record_put()
        return self.evict_if_needed(protect={key})

    def pin(self, key: SliceKey) -> bool:
        """Pin an entry so eviction skips it. Returns False if the key is absent."""
        entry = self._entries.get(key)
        if entry is None:
            return False
        entry.pinned = True
        return True

    def unpin(self, key: SliceKey) -> bool:
        """Unpin an entry. Returns False if the key is absent."""
        entry = self._entries.get(key)
        if entry is None:
            return False
        entry.pinned = False
        return True

    def remove(self, key: SliceKey) -> bool:
        """Remove an entry explicitly (pin is ignored on explicit removal)."""
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._size_bytes -= entry.estimated_size()
        return True

    def evict_if_needed(self, *, protect: Collection[SliceKey] = ()) -> list[SliceKey]:
        """Evict non-pinned entries until size <= low watermark if size > high watermark."""
        if self._size_bytes <= self._high_bytes:
            return []
        now = self._clock()
        candidates = [
            EvictionCandidate(
                key=key,
                estimated_size=entry.estimated_size(),
                pinned=entry.pinned,
                access_count=entry.access_count,
                attention_ema=entry.attention_ema,
                last_access=entry.last_access,
            )
            for key, entry in self._entries.items()
        ]
        victims = select_victims(
            candidates,
            now=now,
            current_size=self._size_bytes,
            target_size=self._low_bytes,
            policy=self._policy,
            exclude=protect,
        )
        evicted: list[SliceKey] = []
        for key in victims:
            entry = self._entries.pop(key)
            freed = entry.estimated_size()
            self._size_bytes -= freed
            self._metrics.record_eviction(freed)
            evicted.append(key)
            _log.info(
                "cache_evict",
                capsule_id=str(key[0]),
                slice_range=list(key[1]),
                freed_bytes=freed,
                size_bytes=self._size_bytes,
            )
        _log.info(
            "cache_watermark",
            evicted=len(evicted),
            size_bytes=self._size_bytes,
            high_watermark_bytes=self._high_bytes,
            low_watermark_bytes=self._low_bytes,
        )
        return evicted

    # --- capsule-level view --------------------------------------------------------------

    def status_of_capsule(self, capsule_id: UUID) -> CacheStatus:
        """Derived cache_status: hot (any pinned slice), warm (any slice), evicted (none)."""
        has_any = False
        for (entry_capsule_id, _), entry in self._entries.items():
            if entry_capsule_id != capsule_id:
                continue
            if entry.pinned:
                return CacheStatus.HOT
            has_any = True
        return CacheStatus.WARM if has_any else CacheStatus.EVICTED

    def stats(self) -> CacheStats:
        """Snapshot of size, watermarks and counters."""
        pinned = sum(1 for entry in self._entries.values() if entry.pinned)
        return CacheStats(
            entries=len(self._entries),
            pinned_entries=pinned,
            size_bytes=self._size_bytes,
            capacity_bytes=self._capacity_bytes,
            high_watermark_bytes=self._high_bytes,
            low_watermark_bytes=self._low_bytes,
            hits=self._metrics.hits,
            misses=self._metrics.misses,
            hit_rate=self._metrics.hit_rate,
            puts=self._metrics.puts,
            evictions=self._metrics.evictions,
            evicted_bytes=self._metrics.evicted_bytes,
        )
