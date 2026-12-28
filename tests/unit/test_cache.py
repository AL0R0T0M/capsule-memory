"""Tests for the slice cache, eviction policy and cache metrics."""

from __future__ import annotations

import math
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capsule_memory.cache.eviction import (
    EvictionCandidate,
    EvictionPolicy,
    SliceKey,
    select_victims,
)
from capsule_memory.cache.metrics import CacheMetrics
from capsule_memory.cache.slice_cache import (
    BYTES_PER_TOKEN,
    FIXED_SLICE_OVERHEAD_BYTES,
    SliceCache,
    SlicePayload,
)
from capsule_memory.core.status import CacheStatus

CAP_A = UUID("0195b7a0-0000-7000-8000-00000000000a")
CAP_B = UUID("0195b7a0-0000-7000-8000-00000000000b")
CAP_C = UUID("0195b7a0-0000-7000-8000-00000000000c")


class FloatClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def make_payload(
    capsule_id: UUID = CAP_A,
    start: int = 0,
    n_tokens: int = 10,
    *,
    attention_ema: float = 0.0,
) -> SlicePayload:
    return SlicePayload(
        tokens=tuple(range(start, start + n_tokens)),
        source_capsule_id=capsule_id,
        slice_range=(start, start + n_tokens),
        attention_ema=attention_ema,
    )


def make_key(capsule_id: UUID = CAP_A, start: int = 0, n_tokens: int = 10) -> SliceKey:
    return (capsule_id, (start, start + n_tokens))


def candidate(
    key: SliceKey,
    *,
    size: int = 100,
    pinned: bool = False,
    access: int = 1,
    attention: float = 0.0,
    last_access: float = 0.0,
) -> EvictionCandidate:
    return EvictionCandidate(
        key=key,
        estimated_size=size,
        pinned=pinned,
        access_count=access,
        attention_ema=attention,
        last_access=last_access,
    )


# --- metrics ----------------------------------------------------------------------------


def test_cache_metrics_counters_and_hit_rate() -> None:
    metrics = CacheMetrics()
    assert metrics.lookups == 0
    assert metrics.hit_rate == 0.0
    metrics.record_miss()
    assert metrics.hit_rate == 0.0
    metrics.record_hit()
    metrics.record_put()
    metrics.record_eviction(120)
    metrics.record_eviction(80)
    assert metrics.lookups == 2
    assert metrics.hit_rate == 0.5
    assert metrics.puts == 1
    assert metrics.evictions == 2
    assert metrics.evicted_bytes == 200


# --- eviction policy --------------------------------------------------------------------


def test_policy_defaults_and_validation() -> None:
    policy = EvictionPolicy()
    assert (policy.w_recency, policy.w_access, policy.w_attn) == (0.4, 0.3, 0.3)
    assert policy.tau_seconds == 3600.0
    assert policy.attention_alpha == 0.3
    with pytest.raises(ValueError, match="non-negative"):
        EvictionPolicy(w_recency=-0.1)
    with pytest.raises(ValueError, match="at least one"):
        EvictionPolicy(w_recency=0.0, w_access=0.0, w_attn=0.0)
    with pytest.raises(ValueError, match="tau_seconds"):
        EvictionPolicy(tau_seconds=0.0)
    with pytest.raises(ValueError, match="attention_alpha"):
        EvictionPolicy(attention_alpha=0.0)
    with pytest.raises(ValueError, match="attention_alpha"):
        EvictionPolicy(attention_alpha=1.5)


def test_policy_score_formula() -> None:
    policy = EvictionPolicy()
    key = make_key()
    fresh = candidate(key, access=1, attention=1.0, last_access=100.0)
    # recency=1, access=1 (max=1), attention=1
    assert policy.score(fresh, now=100.0, max_access_count=1) == pytest.approx(1.0)

    aged = candidate(key, access=1, attention=1.0, last_access=100.0)
    score = policy.score(aged, now=100.0 + policy.tau_seconds, max_access_count=1)
    decay = math.exp(-1.0)
    assert score == pytest.approx(0.4 * decay + 0.3 * 1.0 + 0.3 * decay)

    # access component is normalized by log1p(max_access_count)
    medium = candidate(key, access=2, attention=0.0, last_access=50.0)
    score = policy.score(medium, now=50.0, max_access_count=4)
    assert score == pytest.approx(0.4 + 0.3 * math.log1p(2) / math.log1p(4))

    zero_access = candidate(key, access=0, attention=0.0, last_access=50.0)
    assert policy.score(zero_access, now=50.0, max_access_count=4) == pytest.approx(0.4)

    # future timestamps (clock skew) do not produce a bonus above 1.0
    future = candidate(key, access=1, attention=1.0, last_access=200.0)
    assert policy.score(future, now=100.0, max_access_count=1) == pytest.approx(1.0)


def test_policy_zero_access_max_is_handled() -> None:
    policy = EvictionPolicy()
    score = policy.score(
        candidate(make_key(), access=0, last_access=0.0), now=0.0, max_access_count=0
    )
    assert score == pytest.approx(0.4)


def test_policy_attention_decays_while_idle() -> None:
    policy = EvictionPolicy(w_recency=0.0, w_access=0.0, w_attn=1.0, tau_seconds=10.0)
    cand = candidate(make_key(), attention=0.8, last_access=0.0)
    assert policy.score(cand, now=0.0, max_access_count=1) == pytest.approx(0.8)
    assert policy.score(cand, now=10.0, max_access_count=1) == pytest.approx(0.8 * math.exp(-1))


def test_select_victims_noop_when_under_target() -> None:
    policy = EvictionPolicy()
    assert select_victims([], now=0.0, current_size=10, target_size=10, policy=policy) == []
    victims = select_victims(
        [candidate(make_key())], now=0.0, current_size=50, target_size=60, policy=policy
    )
    assert victims == []


def test_select_victims_prefers_lowest_score_and_stops_at_target() -> None:
    policy = EvictionPolicy()
    keys = [make_key(CAP_A, i * 10, 10) for i in range(3)]
    low, mid, high = keys
    candidates = [
        candidate(low, size=100, access=0, attention=0.0, last_access=0.0),
        candidate(mid, size=100, access=1, attention=0.5, last_access=50.0),
        candidate(high, size=100, access=5, attention=1.0, last_access=100.0),
    ]
    # current 300 -> target 150: two entries (200 bytes) must go, lowest score first.
    victims = select_victims(
        candidates, now=100.0, current_size=300, target_size=150, policy=policy
    )
    assert victims == [low, mid]
    # target 250: one eviction is enough.
    assert select_victims(
        candidates, now=100.0, current_size=300, target_size=250, policy=policy
    ) == [low]


def test_select_victims_skips_pinned_and_excluded() -> None:
    policy = EvictionPolicy()
    pinned_key, excluded_key, normal_key = (make_key(CAP_A, i * 10, 10) for i in range(3))
    candidates = [
        candidate(pinned_key, pinned=True, access=0, last_access=0.0),
        candidate(excluded_key, access=0, last_access=0.0),
        candidate(normal_key, access=1, last_access=0.0),
    ]
    victims = select_victims(
        candidates,
        now=0.0,
        current_size=300,
        target_size=0,
        policy=policy,
        exclude=[excluded_key],
    )
    assert victims == [normal_key]
    # Everything pinned/excluded -> nothing can be evicted.
    assert (
        select_victims(
            [candidate(pinned_key, pinned=True)],
            now=0.0,
            current_size=300,
            target_size=0,
            policy=policy,
        )
        == []
    )


def test_select_victims_tie_break_is_deterministic() -> None:
    policy = EvictionPolicy()
    earlier = make_key(CAP_A, 0, 10)
    later = make_key(CAP_B, 0, 10)
    candidates = [
        candidate(later, size=100, access=0, last_access=5.0),
        candidate(earlier, size=100, access=0, last_access=5.0),
    ]
    # same score and last_access: the key string decides ("0195...0a" < "0195...0b")
    assert select_victims(
        candidates, now=5.0, current_size=200, target_size=100, policy=policy
    ) == [earlier]
    # different last_access: the older one goes first even though its key sorts later
    older = candidate(later, size=100, access=0, last_access=1.0)
    newer = candidate(earlier, size=100, access=0, last_access=5.0)
    assert select_victims(
        [older, newer], now=5.0, current_size=200, target_size=100, policy=policy
    ) == [later]


# --- SlicePayload -----------------------------------------------------------------------


def test_slice_payload_size_and_validation() -> None:
    payload = make_payload(n_tokens=10)
    assert payload.estimated_size() == 10 * BYTES_PER_TOKEN + FIXED_SLICE_OVERHEAD_BYTES == 144
    assert payload.estimated_size() == 144
    assert make_payload(n_tokens=0).estimated_size() == 64  # empty slice
    coerced = SlicePayload(tokens=[1, 2], source_capsule_id=CAP_A, slice_range=(0, 2))  # type: ignore[arg-type]
    assert coerced.tokens == (1, 2)
    with pytest.raises(ValueError, match="tokens do not match"):
        SlicePayload(tokens=(1,), source_capsule_id=CAP_A, slice_range=(0, 2))
    with pytest.raises(ValueError, match="invalid slice_range"):
        SlicePayload(tokens=(), source_capsule_id=CAP_A, slice_range=(2, 1))
    with pytest.raises(ValueError, match="source_capsule_id"):
        SlicePayload(tokens=(), source_capsule_id="not-a-uuid", slice_range=(0, 0))  # type: ignore[arg-type]


# --- SliceCache -------------------------------------------------------------------------


def test_cache_constructor_validation() -> None:
    with pytest.raises(ValueError, match="capacity"):
        SliceCache(0)
    with pytest.raises(ValueError, match="watermarks"):
        SliceCache(1000, high_watermark=0.7, low_watermark=0.7)
    with pytest.raises(ValueError, match="watermarks"):
        SliceCache(1000, high_watermark=1.2, low_watermark=0.7)
    with pytest.raises(ValueError, match="watermarks"):
        SliceCache(1000, high_watermark=0.9, low_watermark=0.0)


def test_cache_watermark_bytes_and_properties() -> None:
    cache = SliceCache(1000)
    assert cache.capacity_bytes == 1000
    assert cache.high_watermark_bytes == 900
    assert cache.low_watermark_bytes == 700
    assert cache.size_bytes == 0
    assert cache.policy == EvictionPolicy()
    assert len(cache) == 0


def test_cache_miss_then_put_then_hit_updates_stats() -> None:
    clock = FloatClock(100.0)
    cache = SliceCache(10_000, clock=clock)
    key = make_key(n_tokens=10)
    assert cache.get(key) is None
    assert cache.metrics.misses == 1 and cache.metrics.hits == 0
    assert cache.metrics.hit_rate == 0.0
    assert key not in cache

    payload = make_payload(n_tokens=10, attention_ema=0.2)
    assert cache.put(key, payload) == []
    assert key in cache
    assert cache.size_bytes == 144
    assert cache.metrics.puts == 1
    assert payload.last_access == 100.0 and payload.created_at == 100.0

    clock.advance(50.0)
    hit = cache.get(key)
    assert hit is payload
    assert hit.access_count == 1
    assert hit.attention_ema == pytest.approx(0.3 * 1.0 + 0.7 * 0.2)
    assert hit.last_access == 150.0
    assert cache.metrics.hits == 1
    assert cache.metrics.hit_rate == 0.5

    # the second hit folds another 1.0 into the EMA with alpha=0.3
    previous = hit.attention_ema
    cache.get(key)
    assert hit.attention_ema == pytest.approx(0.3 + 0.7 * previous)
    assert hit.access_count == 2
    assert cache.metrics.hit_rate == pytest.approx(2 / 3)


def test_cache_get_miss_after_eviction_and_peek_is_side_effect_free() -> None:
    clock = FloatClock()
    cache = SliceCache(10_000, clock=clock)
    key = make_key()
    cache.put(key, make_payload())
    peeked = cache.peek(key)
    assert peeked is not None and peeked.access_count == 0
    assert cache.metrics.hits == 0 and cache.metrics.misses == 0
    assert cache.remove(key)
    assert not cache.remove(key)
    assert cache.size_bytes == 0
    assert cache.get(key) is None
    assert cache.metrics.misses == 1
    assert cache.pin(key) is False
    assert cache.unpin(key) is False
    assert set(cache.keys()) == set()


def test_cache_put_replacement_preserves_stats_and_size() -> None:
    clock = FloatClock()
    cache = SliceCache(10_000, clock=clock)
    key = make_key(n_tokens=10)
    first = make_payload(n_tokens=10)
    first.access_count = 4
    first.attention_ema = 0.5
    cache.put(key, first)
    assert cache.pin(key)

    clock.advance(10.0)
    replacement = make_payload(n_tokens=20)  # same capsule, different range -> key differs!
    key2 = make_key(n_tokens=20)
    assert cache.put(key2, replacement) == []
    assert cache.size_bytes == 144 + 224

    # same key, different size: old size is subtracted
    replaced = make_payload(CAP_A, start=0, n_tokens=5)
    assert cache.put(key, replaced) == []
    assert cache.size_bytes == 104 + 224
    assert replaced.access_count == 4
    assert replaced.attention_ema == 0.5
    assert replaced.pinned is True
    assert replaced.last_access == 1010.0
    assert cache.metrics.puts == 3


def test_cache_watermark_eviction_sequence() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)  # high = 900, low = 700
    key_a = make_key(CAP_A, 0, 60)  # 544 bytes
    key_b = make_key(CAP_B, 0, 10)  # 144 bytes
    key_c = make_key(CAP_C, 0, 10)  # 144 bytes
    key_d = make_key(CAP_A, 100, 20)  # 224 bytes
    cache.put(key_a, make_payload(CAP_A, 0, 60))
    clock.advance(1)
    cache.put(key_b, make_payload(CAP_B, 0, 10))
    clock.advance(1)
    cache.put(key_c, make_payload(CAP_C, 0, 10))
    clock.advance(1)
    assert cache.size_bytes == 832
    assert cache.metrics.evictions == 0

    # 832 + 224 = 1056 > 900 -> evict until <= 700. All scores tie (same access,
    # zero attention), so the oldest entry (A) goes first: 1056 - 544 = 512 <= 700.
    evicted = cache.put(key_d, make_payload(CAP_A, 100, 20))
    assert evicted == [key_a]
    assert cache.size_bytes == 512
    assert set(cache.keys()) == {key_b, key_c, key_d}
    assert cache.metrics.evictions == 1
    assert cache.metrics.evicted_bytes == 544
    assert cache.get(key_a) is None


def test_cache_eviction_cascades_until_low_watermark() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)  # high = 900, low = 700
    keys = [make_key(CAP_A, i * 30, 30) for i in range(3)]  # 304 bytes each
    for index, key in enumerate(keys):
        clock.advance(1)
        evicted = cache.put(key, make_payload(CAP_A, key[1][0], 30))
        if index < 2:
            assert evicted == []
        else:
            # 3 x 304 = 912 > 900 -> evict until <= 700: one eviction leaves 608.
            assert evicted == [keys[0]]
    assert cache.size_bytes == 608
    assert set(cache.keys()) == {keys[1], keys[2]}

    # Touch the remaining entries so they are equally recent, then add a 4th entry:
    # 608 + 304 = 912 > 900 -> one eviction (304) brings the size to 608 <= 700.
    for key in keys[1:]:
        cache.get(key)
    clock.advance(1)
    key4 = make_key(CAP_A, 500, 30)
    evicted = cache.put(key4, make_payload(CAP_A, 500, 30))
    assert evicted == [keys[1]]  # tied score -> deterministic key tie-break
    assert cache.size_bytes == 608 <= cache.low_watermark_bytes
    assert set(cache.keys()) == {keys[2], key4}
    assert cache.metrics.evictions == 2


def test_cache_pinned_entries_survive_eviction_and_drive_status() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)  # high = 900, low = 700
    keys = [make_key(CAP_A, i * 10, 10) for i in range(6)]  # 144 bytes each
    for index, key in enumerate(keys):
        clock.advance(1)
        assert cache.put(key, make_payload(CAP_A, index * 10, 10)) == []
    assert cache.size_bytes == 864
    assert cache.status_of_capsule(CAP_A) is CacheStatus.WARM
    assert cache.status_of_capsule(CAP_B) is CacheStatus.EVICTED

    # Pin the 4 oldest entries: 576 bytes pinned, 288 unpinned; next put forces eviction
    # down to <= 700, so at least 2 unpinned entries must go, pinned ones stay.
    for key in keys[:4]:
        assert cache.pin(key)
    assert cache.status_of_capsule(CAP_A) is CacheStatus.HOT
    clock.advance(1)
    key_new = make_key(CAP_A, 900, 10)
    evicted = cache.put(key_new, make_payload(CAP_A, 900, 10))
    assert len(evicted) == 2
    assert set(evicted) == {keys[4], keys[5]}
    assert set(keys[:4]) <= set(cache.keys())
    assert cache.size_bytes == 720
    assert cache.status_of_capsule(CAP_A) is CacheStatus.HOT

    # After unpinning, the next put evicts old entries down to the low watermark.
    for key in keys[:4]:
        assert cache.unpin(key)
    assert cache.status_of_capsule(CAP_A) is CacheStatus.WARM
    clock.advance(1)
    # 720 + 304 = 1024 > 900 -> free 324 bytes -> three 144-byte entries -> 592 <= 700.
    big_key = make_key(CAP_A, 700, 30)
    evicted = cache.put(big_key, make_payload(CAP_A, 700, 30))
    assert len(evicted) == 3
    assert cache.size_bytes == 592 <= cache.low_watermark_bytes
    assert cache.status_of_capsule(CAP_A) is CacheStatus.WARM


def test_cache_all_pinned_over_watermark_does_not_evict() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)
    keys = [make_key(CAP_A, i * 10, 10) for i in range(6)]  # 864 bytes <= 900
    for index, key in enumerate(keys):
        clock.advance(1)
        cache.put(key, make_payload(CAP_A, index * 10, 10))
    for key in keys:
        cache.pin(key)
    clock.advance(1)
    new_key = make_key(CAP_A, 100, 10)
    evicted = cache.put(new_key, make_payload(CAP_A, 100, 10))
    assert evicted == []  # only pinned entries could be evicted during put
    assert cache.size_bytes == 1008
    # An explicit eviction pass still skips all pinned entries and evicts only the new one.
    assert cache.evict_if_needed() == [new_key]
    assert cache.size_bytes == 864
    assert cache.metrics.evictions == 1
    assert cache.evict_if_needed() == []
    assert {cache.peek(key).pinned for key in cache} == {True}  # type: ignore[union-attr]


def test_cache_single_entry_larger_than_capacity() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)
    huge_key = make_key(CAP_A, 0, 200)  # 1664 bytes > high watermark
    assert cache.put(huge_key, make_payload(CAP_A, 0, 200)) == []  # protected during put
    assert cache.size_bytes == 1664
    assert cache.evict_if_needed() == [huge_key]
    assert cache.size_bytes == 0
    assert cache.metrics.evictions == 1


def test_cache_eviction_respects_access_count_and_attention() -> None:
    clock = FloatClock(0.0)
    # Recency is disabled so only access_count matters; entries are 144 bytes each.
    policy = EvictionPolicy(w_recency=0.0, w_access=1.0, w_attn=0.0)
    cache = SliceCache(1000, clock=clock, policy=policy)  # high 900, low 700
    plain_keys = [make_key(CAP_B, i * 10, 10) for i in range(5)]
    for index, key in enumerate(plain_keys):
        clock.advance(1)
        cache.put(key, make_payload(CAP_B, index * 10, 10))
    hot_key = make_key(CAP_A, 0, 10)
    clock.advance(1)
    cache.put(hot_key, make_payload(CAP_A, 0, 10))
    for _ in range(3):
        cache.get(hot_key)  # access_count = 3

    clock.advance(1)
    new_key = make_key(CAP_C, 0, 10)
    # 5 plain + hot = 6 * 144 = 864; + new 144 = 1008 > 900; free 308 bytes -> 3 entries.
    evicted = cache.put(new_key, make_payload(CAP_C, 0, 10))
    assert len(evicted) == 3
    assert hot_key not in evicted
    assert set(evicted) <= set(plain_keys)
    assert cache.size_bytes == 576
    assert hot_key in cache


def test_cache_stats_snapshot() -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)
    key = make_key()
    cache.get(key)  # miss
    cache.put(key, make_payload())
    cache.get(key)  # hit
    cache.pin(key)
    stats = cache.stats()
    assert stats.entries == 1
    assert stats.pinned_entries == 1
    assert stats.size_bytes == 144
    assert stats.capacity_bytes == 1000
    assert stats.high_watermark_bytes == 900
    assert stats.low_watermark_bytes == 700
    assert stats.hits == 1 and stats.misses == 1
    assert stats.hit_rate == 0.5
    assert stats.puts == 1
    assert stats.evictions == 0
    assert stats.evicted_bytes == 0


@settings(max_examples=50, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["put", "get", "pin", "unpin", "evict", "tick"]),
            st.integers(min_value=0, max_value=7),
        ),
        max_size=45,
    )
)
def test_cache_invariants_under_random_operations(
    ops: list[tuple[str, int]],
) -> None:
    clock = FloatClock(0.0)
    cache = SliceCache(1000, clock=clock)  # high 900, low 700
    pool: list[SliceKey] = []
    for capsule in (CAP_A, CAP_B, CAP_C):
        for index in range(3):
            start = index * 10
            pool.append((capsule, (start, start + 10)))

    def pinned_now() -> set[SliceKey]:
        result: set[SliceKey] = set()
        for cached_key in cache:
            entry = cache.peek(cached_key)
            assert entry is not None
            if entry.pinned:
                result.add(cached_key)
        return result

    for op, index in ops:
        key = pool[index % len(pool)]
        pinned_before = pinned_now()
        if op == "put":
            n_tokens = 5 + (index % 3) * 5  # 104 / 144 / 184 bytes
            capsule_id, (start, _end) = key
            payload = SlicePayload(
                tokens=tuple(range(start, start + n_tokens)),
                source_capsule_id=capsule_id,
                slice_range=(start, start + n_tokens),
            )
            evicted = cache.put(key, payload)
            # pinned entries are never evicted by put
            assert not (set(evicted) & pinned_before)
            # the just-put key is protected during its own put
            assert key not in evicted
            # eviction only runs when put leaves the cache above the *high* watermark;
            # then either we end at/below the low watermark or every remaining entry
            # except the protected key is pinned (nothing evictable was left)
            if cache.size_bytes > cache.high_watermark_bytes:
                assert pinned_now() >= set(cache) - {key}
        elif op == "get":
            before_hits = cache.metrics.hits
            hit = cache.get(key)
            assert (hit is not None) == (cache.metrics.hits == before_hits + 1)
        elif op == "pin":
            cache.pin(key)
        elif op == "unpin":
            cache.unpin(key)
        elif op == "evict":
            over_high = cache.size_bytes > cache.high_watermark_bytes
            victims = cache.evict_if_needed()
            if not over_high:
                assert victims == []
            assert not (set(victims) & pinned_before)
            # between the low and high watermarks eviction is a no-op; if the cache is
            # still above the high watermark, only pinned entries can be left
            if cache.size_bytes > cache.high_watermark_bytes:
                assert pinned_now() == set(cache)
        else:
            clock.advance(500.0)

        # structural invariants after every operation
        entries: dict[SliceKey, SlicePayload] = {}
        for cached_key in cache:
            entry = cache.peek(cached_key)
            assert entry is not None
            entries[cached_key] = entry
        assert cache.size_bytes == sum(entry.estimated_size() for entry in entries.values())
        stats = cache.stats()
        assert stats.entries == len(cache)
        assert stats.size_bytes == cache.size_bytes
        assert stats.hits == cache.metrics.hits
        assert stats.misses == cache.metrics.misses
        assert 0.0 <= stats.hit_rate <= 1.0
        assert stats.pinned_entries == len(pinned_now())
        # bytes freed by evictions never exceed bytes ever stored
        assert cache.metrics.evicted_bytes <= cache.metrics.puts * (200 * BYTES_PER_TOKEN)
