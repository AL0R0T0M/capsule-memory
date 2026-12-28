"""Independent capsule statuses and outcome values.

``ContentStatus`` (on disk) and ``CacheStatus`` (in RAM) are deliberately separate:
a capsule can be ``active`` on disk and ``evicted`` from memory at the same time.
"""

from __future__ import annotations

from enum import StrEnum


class ContentStatus(StrEnum):
    """Where the capsule content stands on disk."""

    ACTIVE = "active"
    STALE = "stale"
    ARCHIVED = "archived"


class CacheStatus(StrEnum):
    """Where the capsule's slices stand in RAM/VRAM. Ephemeral, owned by the cache."""

    HOT = "hot"  # at least one pinned slice in the cache
    WARM = "warm"  # at least one (not pinned) slice in the cache
    EVICTED = "evicted"  # no slices in the cache


class Outcome(StrEnum):
    """Outcome of the answer stored in a capsule."""

    CONFIRMED = "confirmed"  # explicit "yes / correct / thanks"
    INFERRED = "inferred"  # window closed with at least one observation and no negation
    UNKNOWN = "unknown"  # window closed with no observations at all
    FAILED = "failed"  # explicit rework request / negation (has priority)
    DRAFT = "draft"  # observation window is still open
