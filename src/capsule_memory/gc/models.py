"""GC models and errors (no I/O)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from capsule_memory.core.status import ContentStatus
from capsule_memory.index.repository import CapsuleNotFoundError

__all__ = [
    "AdapterGcTransition",
    "CapsuleNotFoundError",
    "GcAdapterNotFoundError",
    "GcError",
    "GcReport",
    "GcTransition",
    "GcTransitionError",
]


class GcError(Exception):
    """Base class for GC errors."""


class GcTransitionError(GcError):
    """The requested content_status transition / deletion is not allowed."""


class GcAdapterNotFoundError(GcError):
    """The requested adapter is not present in the index."""


@dataclass(frozen=True, slots=True)
class GcTransition:
    """One capsule content_status transition performed by the GC."""

    capsule_id: UUID
    from_status: ContentStatus
    to_status: ContentStatus
    reason: str  # "ttl" | "manual" | "archive" | "restore"

    def __post_init__(self) -> None:
        if not isinstance(self.from_status, ContentStatus):
            raise ValueError("from_status must be a ContentStatus")
        if not isinstance(self.to_status, ContentStatus):
            raise ValueError("to_status must be a ContentStatus")
        if self.from_status is self.to_status:
            raise ValueError("a transition must change the status")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class AdapterGcTransition:
    """One adapter content_status transition performed by the GC (Phase 4)."""

    adapter_id: UUID
    from_status: ContentStatus
    to_status: ContentStatus
    reason: str  # "ttl" | "manual" | "archive" | "restore"

    def __post_init__(self) -> None:
        if not isinstance(self.adapter_id, UUID):
            raise ValueError("adapter_id must be a UUID")
        if not isinstance(self.from_status, ContentStatus):
            raise ValueError("from_status must be a ContentStatus")
        if not isinstance(self.to_status, ContentStatus):
            raise ValueError("to_status must be a ContentStatus")
        if self.from_status is self.to_status:
            raise ValueError("a transition must change the status")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class GcReport:
    """Result of a GC call: scanned entities and the transitions that happened.

    Capsule transitions live in ``transitions`` (Phases 1-3 API kept intact); adapter
    transitions (Phase 4) live in ``adapter_transitions``.
    """

    scanned: int = 0
    transitions: tuple[GcTransition, ...] = ()
    adapter_transitions: tuple[AdapterGcTransition, ...] = ()
    adapters_scanned: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.scanned, bool) or not isinstance(self.scanned, int) or self.scanned < 0:
            raise ValueError("scanned must be an integer >= 0")
        if (
            isinstance(self.adapters_scanned, bool)
            or not isinstance(self.adapters_scanned, int)
            or self.adapters_scanned < 0
        ):
            raise ValueError("adapters_scanned must be an integer >= 0")
        if not isinstance(self.transitions, tuple):
            object.__setattr__(self, "transitions", tuple(self.transitions))
        if not isinstance(self.adapter_transitions, tuple):
            object.__setattr__(
                self, "adapter_transitions", tuple(self.adapter_transitions)
            )

    @property
    def changed(self) -> int:
        """Number of transitions performed (capsules + adapters)."""
        return len(self.transitions) + len(self.adapter_transitions)

    @property
    def capsule_ids(self) -> tuple[UUID, ...]:
        """Ids of the capsules that changed status."""
        return tuple(item.capsule_id for item in self.transitions)

    @property
    def marked_stale(self) -> tuple[UUID, ...]:
        """Capsules moved to ``stale``."""
        return tuple(
            item.capsule_id
            for item in self.transitions
            if item.to_status is ContentStatus.STALE
        )

    @property
    def archived(self) -> tuple[UUID, ...]:
        """Capsules moved to ``archived``."""
        return tuple(
            item.capsule_id
            for item in self.transitions
            if item.to_status is ContentStatus.ARCHIVED
        )

    @property
    def restored(self) -> tuple[UUID, ...]:
        """Capsules moved back to ``active`` by an explicit restore."""
        return tuple(
            item.capsule_id
            for item in self.transitions
            if item.to_status is ContentStatus.ACTIVE
        )

    @property
    def adapter_ids(self) -> tuple[UUID, ...]:
        """Ids of the adapters that changed status."""
        return tuple(item.adapter_id for item in self.adapter_transitions)

    @property
    def adapters_marked_stale(self) -> tuple[UUID, ...]:
        """Adapters moved to ``stale``."""
        return tuple(
            item.adapter_id
            for item in self.adapter_transitions
            if item.to_status is ContentStatus.STALE
        )

    @property
    def adapters_archived(self) -> tuple[UUID, ...]:
        """Adapters moved to ``archived``."""
        return tuple(
            item.adapter_id
            for item in self.adapter_transitions
            if item.to_status is ContentStatus.ARCHIVED
        )

    @property
    def adapters_restored(self) -> tuple[UUID, ...]:
        """Adapters moved back to ``active`` by an explicit restore."""
        return tuple(
            item.adapter_id
            for item in self.adapter_transitions
            if item.to_status is ContentStatus.ACTIVE
        )
