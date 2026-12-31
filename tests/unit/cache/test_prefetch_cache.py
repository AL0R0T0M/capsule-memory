"""Tests for the thread-safe byte-bounded LRU PrefetchCache (Phase 4)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capsule_memory.cache.prefetch_cache import (
    DEFAULT_MAX_PREFETCH_BYTES,
    PrefetchCache,
    PrefetchCacheStats,
    PrefetchedEntry,
    estimate_prefetched_size,
)
from capsule_memory.core.capsule import Capsule, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import KvCheckpointDtype, make_kv_checkpoint

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


class FloatClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _entry(capsule_id: UUID, size: int) -> PrefetchedEntry:
    return PrefetchedEntry(capsule_id=capsule_id, size_bytes=size)


# --- constructor / basics ----------------------------------------------------------------


def test_constructor_validation() -> None:
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValueError, match="max_bytes"):
            PrefetchCache(bad)  # type: ignore[arg-type]
    assert PrefetchCache().max_bytes == DEFAULT_MAX_PREFETCH_BYTES == 256 * 1024 * 1024
    assert PrefetchCache(1).max_bytes == 1


def test_miss_put_hit_stats_and_invalidate() -> None:
    clock = FloatClock(100.0)
    cache = PrefetchCache(max_bytes=100, clock=clock)
    capsule_id = uuid7()
    entry = _entry(capsule_id, 40)

    assert cache.get(capsule_id) is None
    assert cache.stats() == PrefetchCacheStats(
        entries=0, bytes=0, max_bytes=100, hits=0, misses=1, puts=0, evictions=0
    )
    assert cache.put(entry) == ()
    assert len(cache) == 1
    assert capsule_id in cache
    assert list(cache) == [capsule_id]
    assert cache.last_access(capsule_id) == 100.0

    clock.advance(5.0)
    assert cache.peek(capsule_id) is entry
    assert cache.last_access(capsule_id) == 100.0  # peek does not touch timestamps
    assert cache.get(capsule_id) is entry
    assert cache.last_access(capsule_id) == 105.0  # hit refreshes the timestamp
    stats = cache.stats()
    assert (stats.entries, stats.bytes, stats.hits, stats.misses, stats.puts, stats.evictions) == (
        1,
        40,
        1,
        1,
        1,
        0,
    )
    assert stats.lookups == 2 and stats.hit_rate == 0.5

    # invalidate removes the entry and its timestamp; the next get is a miss
    assert cache.invalidate(capsule_id) is True
    assert cache.invalidate(capsule_id) is False
    assert len(cache) == 0 and cache.last_access(capsule_id) is None
    assert cache.get(capsule_id) is None
    stats = cache.stats()
    assert (stats.entries, stats.bytes, stats.hits, stats.misses) == (0, 0, 1, 2)


def test_empty_cache_hit_rate_is_zero() -> None:
    stats = PrefetchCache(8).stats()
    assert stats.lookups == 0 and stats.hit_rate == 0.0
    assert (stats.entries, stats.bytes, stats.max_bytes) == (0, 0, 8)


# --- LRU behaviour -----------------------------------------------------------------------


def test_lru_eviction_order_and_replacement() -> None:
    cache = PrefetchCache(max_bytes=100)
    a, b, c, d, e = (uuid7() for _ in range(5))
    assert cache.put(_entry(a, 40)) == ()
    assert cache.put(_entry(b, 40)) == ()
    assert cache.keys() == [a, b]  # LRU -> MRU

    # touching "a" makes it most recently used, so "b" is the victim for a new 40-byte item
    assert cache.get(a) is not None
    assert cache.keys() == [b, a]
    assert cache.put(_entry(c, 40)) == (b,)
    assert b not in cache
    assert cache.keys() == [a, c]
    assert cache.stats().bytes == 80

    # replacing an existing key frees its old bytes, moves it to MRU and does not evict
    # (old c=40 freed, new c=50 stored: 40 + 50 = 90 <= 100)
    assert cache.put(_entry(c, 50)) == ()
    assert cache.keys() == [a, c]
    stats = cache.stats()
    assert (stats.bytes, stats.entries, stats.puts, stats.evictions) == (90, 2, 4, 1)

    # growing the LRU key can push the cache over the bound: the other LRU key is evicted
    # (a was LRU; it is replaced as MRU, so c becomes the victim: 50 + 90 > 100)
    assert cache.put(_entry(a, 90)) == (c,)
    assert cache.keys() == [a]
    assert cache.stats().bytes == 90

    # a miss does not change LRU order
    assert cache.get(b) is None
    assert cache.put(_entry(d, 10)) == ()
    assert cache.keys() == [a, d]
    # 90 + 10 + 10 > 100 -> the LRU entry "a" (90 bytes) is evicted, "d" and "e" stay
    assert cache.put(_entry(e, 10)) == (a,)
    assert a not in cache
    assert cache.keys() == [d, e]
    assert cache.stats().bytes == 20


def test_eviction_loop_may_remove_several_entries() -> None:
    cache = PrefetchCache(max_bytes=100)
    a, b, c, d = (uuid7() for _ in range(4))
    for key, size in ((a, 30), (b, 30), (c, 30)):
        assert cache.put(_entry(key, size)) == ()
    # 90 in cache; a 95-byte entry evicts a, b and c (90 bytes) to fit 95 <= 100
    assert cache.put(_entry(d, 95)) == (a, b, c)
    assert cache.keys() == [d]
    assert cache.stats() == PrefetchCacheStats(
        entries=1, bytes=95, max_bytes=100, hits=0, misses=0, puts=4, evictions=3
    )


def test_oversized_entry_is_not_cached() -> None:
    cache = PrefetchCache(max_bytes=100)
    keep = uuid7()
    assert cache.put(_entry(keep, 60)) == ()

    too_big = uuid7()
    assert cache.put(_entry(too_big, 101)) == ()
    assert too_big not in cache
    assert cache.keys() == [keep]  # nothing was evicted for the rejected entry
    stats = cache.stats()
    assert (stats.entries, stats.bytes, stats.puts, stats.evictions) == (1, 60, 1, 0)

    # an entry exactly equal to max_bytes fits (and evicts everything else)
    exact = uuid7()
    assert cache.put(_entry(exact, 100)) == (keep,)
    assert cache.keys() == [exact]
    assert cache.stats().bytes == 100


def test_zero_size_entries_and_clear_keeps_counters() -> None:
    cache = PrefetchCache(max_bytes=10)
    ids = [uuid7() for _ in range(4)]
    # a real PrefetchedEntry with default size_bytes=0 is allowed
    for capsule_id in ids:
        assert cache.put(PrefetchedEntry(capsule_id=capsule_id)) == ()
    stats = cache.stats()
    assert (stats.entries, stats.bytes, stats.puts, stats.evictions) == (4, 0, 4, 0)
    assert cache.keys() == ids

    cache.clear()
    assert len(cache) == 0 and cache.keys() == []
    assert cache.invalidate(ids[0]) is False
    stats = cache.stats()
    # counters describe the cache lifetime and survive clear()
    assert (stats.entries, stats.bytes, stats.puts, stats.hits, stats.misses) == (0, 0, 4, 0, 0)


def test_entry_validation_and_size_estimate(
    capsule_factory: Any,
) -> None:
    capsule: Capsule = capsule_factory()
    capsule_id = capsule.capsule_id
    checkpoint = make_kv_checkpoint(
        capsule_id=capsule_id,
        chunk_id=0,
        token_range=TokenRange(0, 3),
        created_at=T0,
        n_layers=2,
        d_kv=4,
    )
    entry = PrefetchedEntry(
        capsule_id=capsule_id,
        capsule=capsule,
        kv_checkpoints=(checkpoint,),  # type: ignore[arg-type]
        size_bytes=estimate_prefetched_size(capsule, (checkpoint,)),
    )
    assert entry.kv_checkpoints == (checkpoint,)
    assert entry.size_bytes > 0
    # list inputs are normalised to a tuple
    as_list = PrefetchedEntry(
        capsule_id=capsule_id, kv_checkpoints=[checkpoint], size_bytes=1  # type: ignore[arg-type]
    )
    assert as_list.kv_checkpoints == (checkpoint,)

    # estimate: deterministic, positive, grows with content
    assert estimate_prefetched_size() == 0
    assert estimate_prefetched_size(capsule=capsule) > 0
    assert estimate_prefetched_size(kv_checkpoints=(checkpoint,)) == 2 * 3 * 4 * 4 + 256
    checkpoint16 = make_kv_checkpoint(
        capsule_id=capsule_id,
        chunk_id=0,
        token_range=TokenRange(0, 3),
        created_at=T0,
        n_layers=2,
        d_kv=4,
        dtype=KvCheckpointDtype.FLOAT16,
    )
    checkpoint_bf16 = make_kv_checkpoint(
        capsule_id=capsule_id, chunk_id=0, token_range=TokenRange(0, 3),
        created_at=T0, n_layers=2, d_kv=4, dtype=KvCheckpointDtype("bfloat16"),
    )
    assert estimate_prefetched_size(kv_checkpoints=(checkpoint_bf16,)) == 2 * 3 * 4 * 2 + 256
    size32 = estimate_prefetched_size(kv_checkpoints=(checkpoint,))
    size16 = estimate_prefetched_size(kv_checkpoints=(checkpoint16,))
    assert size16 == 2 * 3 * 4 * 2 + 256
    # float16 saves exactly n_layers * n_tokens * d_kv * 2 bytes vs float32
    assert size32 - size16 == 2 * 3 * 4 * 2
    bigger = make_kv_checkpoint(
        capsule_id=capsule_id,
        chunk_id=0,
        token_range=TokenRange(0, 6),
        created_at=T0,
        n_layers=2,
        d_kv=4,
    )
    assert estimate_prefetched_size(kv_checkpoints=(bigger,)) > estimate_prefetched_size(
        kv_checkpoints=(checkpoint,)
    )
    assert estimate_prefetched_size(capsule, (checkpoint,)) == (
        estimate_prefetched_size(capsule=capsule)
        + estimate_prefetched_size(kv_checkpoints=(checkpoint,))
    )

    other_id = uuid7()
    with pytest.raises(ValueError, match="capsule_id must be a UUID"):
        PrefetchedEntry(capsule_id="nope", size_bytes=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capsule must be a Capsule"):
        PrefetchedEntry(capsule_id=capsule_id, capsule="nope", size_bytes=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capsule belongs to another capsule_id"):
        PrefetchedEntry(capsule_id=other_id, capsule=capsule, size_bytes=0)
    with pytest.raises(ValueError, match="KvCheckpoint"):
        PrefetchedEntry(capsule_id=capsule_id, kv_checkpoints=("x",), size_bytes=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kv checkpoint belongs to another capsule_id"):
        PrefetchedEntry(
            capsule_id=other_id, kv_checkpoints=(checkpoint,), size_bytes=0
        )
    for bad_size in (-1, True, "5", 1.5):
        with pytest.raises(ValueError, match="size_bytes"):
            PrefetchedEntry(capsule_id=capsule_id, size_bytes=bad_size)  # type: ignore[arg-type]
    cache = PrefetchCache(10)
    with pytest.raises(ValueError, match="PrefetchedEntry"):
        cache.put("nope")  # type: ignore[arg-type]


def test_timestamps_with_injected_clock() -> None:
    clock = FloatClock(0.0)
    cache = PrefetchCache(100, clock=clock)
    a, b = uuid7(), uuid7()
    cache.put(_entry(a, 10))
    clock.advance(2.0)
    cache.put(_entry(b, 10))
    assert cache.last_access(a) == 0.0 and cache.last_access(b) == 2.0
    clock.advance(3.0)
    cache.get(a)  # hit -> MRU with a fresh timestamp
    assert cache.last_access(a) == 5.0
    assert cache.keys() == [b, a]
    cache.get(uuid7())  # miss: no timestamp recorded
    assert cache.last_access(uuid7()) is None
    cache.invalidate(a)
    assert cache.last_access(a) is None


# --- hypothesis: random operations -------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["get", "put", "invalidate", "peek", "clear"]),
            st.integers(min_value=0, max_value=4),
            st.integers(min_value=0, max_value=60),
        ),
        max_size=50,
    ),
    max_bytes=st.integers(min_value=1, max_value=120),
)
def test_cache_invariants_under_random_operations(
    ops: list[tuple[str, int, int]], max_bytes: int
) -> None:
    cache = PrefetchCache(max_bytes=max_bytes)
    pool = [uuid7() for _ in range(5)]
    get_calls = hits = misses = puts = evictions = 0
    for op, index, size in ops:
        capsule_id = pool[index % len(pool)]
        if op == "get":
            result = cache.get(capsule_id)
            get_calls += 1
            if result is None:
                misses += 1
            else:
                hits += 1
                assert result.capsule_id == capsule_id
                assert cache.keys()[-1] == capsule_id  # hit promotes to MRU
        elif op == "put":
            entry = _entry(capsule_id, size)
            evicted = cache.put(entry)
            if size <= max_bytes:
                puts += 1
                evictions += len(evicted)
                assert capsule_id in cache
                assert cache.keys()[-1] == capsule_id  # just put -> MRU
                assert capsule_id not in evicted
            else:
                assert evicted == ()
            assert evictions == cache.stats().evictions
        elif op == "invalidate":
            was_present = capsule_id in cache
            assert cache.invalidate(capsule_id) is was_present
            assert capsule_id not in cache
        elif op == "peek":
            peeked = cache.peek(capsule_id)
            assert (peeked is not None) == (capsule_id in cache)
        else:
            cache.clear()
        stats = cache.stats()
        keys = cache.keys()
        assert stats.entries == len(cache) == len(keys)
        assert stats.entries == len(set(keys))
        assert stats.bytes <= max_bytes
        assert stats.bytes == sum(
            entry.size_bytes for entry in (cache.peek(key) for key in keys) if entry
        )
        assert (stats.hits, stats.misses, stats.puts, stats.evictions) == (
            hits,
            misses,
            puts,
            evictions,
        )
        assert stats.lookups == get_calls
        assert 0.0 <= stats.hit_rate <= 1.0


# --- threading smoke ---------------------------------------------------------------------


def test_prefetch_cache_is_thread_safe() -> None:
    cache = PrefetchCache(max_bytes=200)
    pool = [uuid7() for _ in range(10)]
    errors: list[BaseException] = []

    def worker(seed: int) -> None:
        try:
            for step in range(200):
                key = pool[(seed + step) % len(pool)]
                action = (seed + step) % 3
                if action == 0:
                    cache.put(_entry(key, 20 + (step % 5) * 15))
                elif action == 1:
                    cache.get(key)
                else:
                    cache.invalidate(key)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    stats = cache.stats()
    assert stats.bytes <= 200
    keys = cache.keys()
    assert stats.entries == len(cache) == len(keys)
    assert stats.bytes == sum(
        entry.size_bytes for entry in (cache.peek(key) for key in keys) if entry
    )
    assert stats.puts + stats.misses + stats.hits + stats.evictions >= 0
