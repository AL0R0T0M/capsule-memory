"""Tests for attention_value updates in SliceCache and SqliteIndexRepository."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import pytest

from capsule_memory.cache.eviction import EvictionPolicy, SliceKey
from capsule_memory.cache.slice_cache import SliceCache, SlicePayload
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.status import Outcome
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _payload(capsule_id: UUID, start: int, tokens: int, attention: float = 0.0) -> SlicePayload:
    return SlicePayload(
        tokens=tuple(range(start, start + tokens)),
        source_capsule_id=capsule_id,
        slice_range=(start, start + tokens),
        attention_ema=attention,
    )


def test_record_access_with_attention_value_and_proxy_default() -> None:
    clock = _Clock()
    cache = SliceCache(1000, clock=clock)
    cap = UUID(int=1)
    key: SliceKey = (cap, (0, 10))
    cache.put(key, _payload(cap, 0, 10, attention=0.2))
    entry = cache.peek(key)
    assert entry is not None
    assert entry.access_count == 0

    # explicit real attention value: alpha * value + (1 - alpha) * ema
    clock.now = 110.0
    updated = cache.record_access(key, attention_value=0.7)
    assert updated is entry
    assert entry.access_count == 1
    assert entry.attention_ema == pytest.approx(0.3 * 0.7 + 0.7 * 0.2)
    assert entry.last_access == 110.0

    # get passes the value through record_access and records a hit
    clock.now = 120.0
    hit = cache.get(key, attention_value=0.1)
    assert hit is entry
    assert entry.access_count == 2
    assert entry.attention_ema == pytest.approx(0.3 * 0.1 + 0.7 * (0.3 * 0.7 + 0.7 * 0.2))
    assert cache.metrics.hits == 1

    # None = historical proxy (1.0), byte-for-byte old formula
    clock.now = 130.0
    previous = entry.attention_ema
    cache.record_access(key)
    assert entry.attention_ema == pytest.approx(0.3 * 1.0 + 0.7 * previous)
    assert entry.access_count == 3

    # missing key: returns None, does not create an entry or touch metrics
    missing: SliceKey = (cap, (50, 60))
    assert cache.record_access(missing, attention_value=0.5) is None
    assert cache.peek(missing) is None
    assert cache.metrics.hits == 1


def test_record_access_rejects_invalid_attention_without_mutating() -> None:
    clock = _Clock()
    cache = SliceCache(1000, clock=clock)
    cap = UUID(int=2)
    key: SliceKey = (cap, (0, 5))
    cache.put(key, _payload(cap, 0, 5, attention=0.4))
    entry = cache.peek(key)
    assert entry is not None
    before = (entry.access_count, entry.attention_ema, entry.last_access)
    for bad in (float("nan"), float("inf"), -0.01, 1.01, True, False, "0.5"):
        with pytest.raises(ValueError):
            cache.record_access(key, attention_value=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cache.get(key, attention_value=bad)  # type: ignore[arg-type]
        assert (entry.access_count, entry.attention_ema, entry.last_access) == before
    # direct get(key) proxy path still works
    assert cache.get(key) is entry
    assert entry.access_count == 1


def test_eviction_ordering_uses_real_attention_values() -> None:
    clock = _Clock()
    policy = EvictionPolicy(
        w_recency=0.0, w_access=0.0, w_attn=1.0, tau_seconds=10_000.0, attention_alpha=0.3
    )
    cache = SliceCache(1000, clock=clock, policy=policy)
    cap = UUID(int=3)
    key_a: SliceKey = (cap, (0, 30))
    key_b: SliceKey = (cap, (30, 60))
    key_c: SliceKey = (cap, (60, 90))
    cache.put(key_a, _payload(cap, 0, 30))
    cache.put(key_b, _payload(cap, 30, 30))
    cache.record_access(key_a, attention_value=0.9)
    cache.record_access(key_b, attention_value=0.1)
    # 3 x 304 = 912 > high watermark 900 -> evict one down to <= 700.
    evicted = cache.put(key_c, _payload(cap, 60, 30))
    assert evicted == [key_b]  # lower real attention mass is evicted first
    assert cache.peek(key_a) is not None


def test_repository_record_access_accepts_attention_value(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    settings = make_settings(data_dir=tmp_path / "data", ann_backend="brute")
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH)
    repository = SqliteIndexRepository.from_settings(settings)
    try:
        capsule = capsule_factory(seq=0, session_id="repo-attn")
        repository.create_capsule(capsule)
        assert repository.record_access(capsule.capsule_id, attention_value=0.8)
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None
        assert row.access_count == 1
        assert row.attention_ema == pytest.approx(0.3 * 0.8)
        assert row.outcome is Outcome.DRAFT

        # proxy default: 0.3 * 1.0 + 0.7 * previous
        previous = row.attention_ema
        assert repository.record_access(capsule.capsule_id)
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None and row.attention_ema == pytest.approx(
            0.3 + 0.7 * previous
        )

        before = row.attention_ema
        for bad in (float("nan"), float("inf"), -1.0, 1.5, True, "0.5", None):
            if bad is None:
                continue
            with pytest.raises(ValueError):
                repository.record_access(capsule.capsule_id, attention_value=bad)
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None and row.attention_ema == pytest.approx(before)
        assert row.access_count == 2
    finally:
        repository.close()
