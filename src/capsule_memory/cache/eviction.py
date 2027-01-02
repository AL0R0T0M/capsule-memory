"""Eviction policy: LRU recency + access_count + attention_ema with exponential decay.

score = w_recency * exp(-age / tau)
      + w_access  * log1p(access_count) / log1p(max_access_count)
      + w_attn    * attention_ema * exp(-age / tau)

The lowest scores are evicted first; pinned entries are never evicted.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from uuid import UUID

# Cache key: (source capsule id, (slice_start_token, slice_end_token)).
SliceKey = tuple[UUID, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class EvictionPolicy:
    """Weights and decay constants of the eviction score."""

    w_recency: float = 0.4
    w_access: float = 0.3
    w_attn: float = 0.3
    tau_seconds: float = 3600.0
    attention_alpha: float = 0.3

    def __post_init__(self) -> None:
        if self.w_recency < 0 or self.w_access < 0 or self.w_attn < 0:
            raise ValueError("eviction weights must be non-negative")
        if self.w_recency + self.w_access + self.w_attn <= 0:
            raise ValueError("at least one eviction weight must be positive")
        if self.tau_seconds <= 0:
            raise ValueError("tau_seconds must be positive")
        if not 0.0 < self.attention_alpha <= 1.0:
            raise ValueError("attention_alpha must be in (0, 1]")

    def score(self, candidate: EvictionCandidate, *, now: float, max_access_count: int) -> float:
        """Higher = more valuable = evicted later."""
        age = max(0.0, now - candidate.last_access)
        decay = math.exp(-age / self.tau_seconds)
        recency_norm = decay
        if max_access_count > 0:
            access_norm = math.log1p(max(0, candidate.access_count)) / math.log1p(
                max_access_count
            )
        else:  # pragma: no cover - there is always at least one candidate
            access_norm = 0.0
        # attention_ema comes from the proxy (1.0 per access) or an opt-in real attention
        # provider (post-prototype #14); it decays while the slice is idle.
        attention = candidate.attention_ema * decay
        return (
            self.w_recency * recency_norm
            + self.w_access * access_norm
            + self.w_attn * attention
        )


@dataclass(frozen=True, slots=True)
class EvictionCandidate:
    """Snapshot of an entry's eviction-relevant state."""

    key: SliceKey
    estimated_size: int
    pinned: bool
    access_count: int
    attention_ema: float
    last_access: float


def select_victims(
    candidates: Sequence[EvictionCandidate],
    *,
    now: float,
    current_size: int,
    target_size: int,
    policy: EvictionPolicy,
    exclude: Collection[SliceKey] = (),
) -> list[SliceKey]:
    """Pick keys to evict (lowest score first) until ``current_size - freed <= target_size``.

    Pinned and explicitly excluded keys are skipped. Ties are broken by ``last_access`` and
    then by the string form of the key, so the selection is deterministic.
    """
    if current_size <= target_size:
        return []
    excluded = set(exclude)
    live = [c for c in candidates if not c.pinned and c.key not in excluded]
    if not live:
        return []
    max_access = max(c.access_count for c in live)
    scored = [(policy.score(c, now=now, max_access_count=max_access), c) for c in live]
    scored.sort(key=lambda item: (item[0], item[1].last_access, str(item[1].key)))
    victims: list[SliceKey] = []
    remaining = current_size
    for _, candidate in scored:
        if remaining <= target_size:
            break
        victims.append(candidate.key)
        remaining -= candidate.estimated_size
    return victims
