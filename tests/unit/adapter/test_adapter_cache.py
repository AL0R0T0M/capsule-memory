"""Tests for the plain LRU AdapterCache."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capsule_memory.cache.adapter_cache import AdapterCache, AdapterCacheStats
from capsule_memory.core.adapter import Adapter, make_adapter

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _adapter(name: str) -> Adapter:
    return make_adapter(
        name=name,
        role="test-role",
        rank=1,
        alpha=2.0,
        d_model=2,
        target_modules=("q_proj",),
        created_at=T0,
    )


def test_constructor_validation() -> None:
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValueError, match="max_adapters"):
            AdapterCache(bad)  # type: ignore[arg-type]
    cache = AdapterCache()
    assert cache.max_adapters == 32
    assert len(cache) == 0
    assert AdapterCache(1).max_adapters == 1


def test_miss_then_put_then_hit_updates_stats() -> None:
    cache = AdapterCache(max_adapters=4)
    adapter = _adapter("code-helper")
    key = adapter.adapter_id

    assert cache.get(key) is None
    assert cache.stats() == AdapterCacheStats(
        entries=0, max_adapters=4, hits=0, misses=1, puts=0, evictions=0
    )
    assert cache.put(key, adapter) is None  # no eviction below capacity
    assert len(cache) == 1
    assert key in cache

    assert cache.peek(key) is adapter
    assert cache.get(key) is adapter
    stats = cache.stats()
    assert (stats.entries, stats.hits, stats.misses, stats.puts, stats.evictions) == (
        1,
        1,
        1,
        1,
        0,
    )
    assert stats.lookups == 2
    assert stats.hit_rate == 0.5
    # peek does not change counters or LRU order
    assert cache.peek(key) is adapter
    assert cache.stats() == stats
    # invalidate removes the entry; the next get is a miss
    assert cache.invalidate(key) is True
    assert cache.invalidate(key) is False
    assert len(cache) == 0
    assert cache.get(key) is None
    assert cache.stats().misses == 2


def test_empty_cache_hit_rate_is_zero() -> None:
    stats = AdapterCache(8).stats()
    assert stats.lookups == 0
    assert stats.hit_rate == 0.0
    assert stats.entries == 0 and stats.max_adapters == 8


def test_lru_eviction_order() -> None:
    cache = AdapterCache(max_adapters=2)
    a, b, c, d = (_adapter(name) for name in ("alpha", "beta", "gamma", "delta"))
    assert cache.put(a.adapter_id, a) is None
    assert cache.put(b.adapter_id, b) is None
    assert cache.keys() == [a.adapter_id, b.adapter_id]  # LRU -> MRU

    # touching "a" makes it most recently used, so "b" becomes the victim
    assert cache.get(a.adapter_id) is a
    assert cache.keys() == [b.adapter_id, a.adapter_id]
    assert cache.put(c.adapter_id, c) == b.adapter_id
    assert b.adapter_id not in cache
    assert cache.keys() == [a.adapter_id, c.adapter_id]
    assert len(cache) == 2

    # inserting a new key without touching anything evicts the current LRU ("a")
    assert cache.put(d.adapter_id, d) == a.adapter_id
    assert cache.keys() == [c.adapter_id, d.adapter_id]
    stats = cache.stats()
    assert (stats.entries, stats.puts, stats.evictions, stats.hits, stats.misses) == (2, 4, 2, 1, 0)

    # a miss does not change LRU order
    assert cache.get(a.adapter_id) is None
    assert cache.keys() == [c.adapter_id, d.adapter_id]


def test_replacing_existing_key_does_not_evict_and_refreshes_recency() -> None:
    cache = AdapterCache(max_adapters=2)
    a, b, a2, c = (_adapter(name) for name in ("alpha", "beta", "alpha-v2", "gamma"))
    cache.put(a.adapter_id, a)
    cache.put(b.adapter_id, b)
    # replace "a" with another adapter object under the same key: moves to MRU, no eviction
    assert cache.put(a.adapter_id, a2) is None
    assert cache.keys() == [b.adapter_id, a.adapter_id]
    assert cache.peek(a.adapter_id) is a2
    assert cache.stats().evictions == 0
    # now "b" is the LRU victim
    assert cache.put(c.adapter_id, c) == b.adapter_id
    assert cache.keys() == [a.adapter_id, c.adapter_id]


def test_single_entry_cache_and_clear() -> None:
    cache = AdapterCache(max_adapters=1)
    a, b = _adapter("one"), _adapter("two")
    assert cache.put(a.adapter_id, a) is None
    assert cache.put(b.adapter_id, b) == a.adapter_id
    assert cache.keys() == [b.adapter_id]
    assert cache.put(b.adapter_id, _adapter("two-v2")) is None  # replacement fits in capacity 1
    assert cache.stats().evictions == 1

    cache.clear()
    assert len(cache) == 0
    assert cache.keys() == []
    stats = cache.stats()
    # counters describe the cache lifetime and survive clear()
    assert stats.entries == 0
    assert stats.puts == 3 and stats.evictions == 1


@settings(max_examples=60, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["get", "put", "invalidate", "peek", "clear"]),
            st.integers(min_value=0, max_value=4),
        ),
        max_size=50,
    ),
    max_adapters=st.integers(min_value=1, max_value=3),
)
def test_cache_invariants_under_random_operations(
    ops: list[tuple[str, int]], max_adapters: int
) -> None:
    cache = AdapterCache(max_adapters=max_adapters)
    pool = [_adapter(f"adapter-{index}") for index in range(5)]
    get_calls = 0
    hits = misses = 0
    for op, index in ops:
        adapter = pool[index % len(pool)]
        if op == "get":
            before = cache.stats()
            result = cache.get(adapter.adapter_id)
            get_calls += 1
            if result is None:
                misses += 1
            else:
                hits += 1
                assert result is adapter
            after = cache.stats()
            assert after.hits == before.hits + (1 if result is not None else 0)
            assert after.misses == before.misses + (1 if result is None else 0)
        elif op == "put":
            evicted = cache.put(adapter.adapter_id, adapter)
            if evicted is not None:
                assert evicted != adapter.adapter_id
                assert evicted not in cache
        elif op == "invalidate":
            was_present = adapter.adapter_id in cache
            removed = cache.invalidate(adapter.adapter_id)
            assert removed == was_present
            assert adapter.adapter_id not in cache
        elif op == "peek":
            peeked = cache.peek(adapter.adapter_id)
            if peeked is not None:
                assert peeked is adapter
        else:
            cache.clear()
        stats = cache.stats()
        assert 0 <= len(cache) <= max_adapters
        assert stats.entries == len(cache)
        assert stats.hits == hits and stats.misses == misses and stats.lookups == get_calls
        assert stats.hits + stats.misses == get_calls
        assert 0.0 <= stats.hit_rate <= 1.0
        assert len(cache.keys()) == len(cache)

    # after the run every cached id is unique and points at an adapter with that id
    cached = list(cache)
    assert len(set(cached)) == len(cached)
    for adapter_id in cached:
        found = cache.peek(adapter_id)
        assert found is not None and found.adapter_id == adapter_id
        assert isinstance(adapter_id, UUID)
