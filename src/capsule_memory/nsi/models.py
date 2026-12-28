"""NSI domain models and errors (no I/O, no SQL).

Versions are full snapshots of the dictionary: every mutation publishes a new
``version_id`` that contains copies of all entries at that moment. Old versions are never
modified. ``entry_id`` is stable across versions; renames/merges change record fields only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

DEFAULT_GROUP_ID = "misc"
MAX_REDIRECT_HOPS = 32


# --- errors ------------------------------------------------------------------------------


class NsiError(Exception):
    """Base class for all NSI errors."""


class NsiNotSeededError(NsiError):
    """The NSI dictionary has no versions yet (run scripts/seed_nsi.py)."""


class NsiSeedError(NsiError):
    """The seed file is missing or malformed."""


class NsiEntryNotFoundError(NsiError):
    """The requested entry does not exist in the current NSI version."""


class NsiConflictError(NsiError):
    """An entry id or canonical name collides with an existing entry."""


class NsiResolutionError(NsiError):
    """A group/agent reference cannot be resolved to a usable active entry."""


class NsiKindMismatchError(NsiError):
    """The entry resolved fine, but its kind (group/agent) is not the expected one.

    Not a subclass of :class:`NsiResolutionError`: resolution succeeded, the kind is wrong
    (e.g. an agent used as a capsule group, or an agent merged into a group).
    """


# --- enums -------------------------------------------------------------------------------


class NsiStatus(StrEnum):
    """Lifecycle status of an NSI entry in a version snapshot."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    MERGED = "merged"
    SPLIT = "split"


class NsiEntryKind(StrEnum):
    """What an NSI entry denotes: a capsule group (``IN_GROUP``) or an agent."""

    GROUP = "group"
    AGENT = "agent"


# --- validation helpers ------------------------------------------------------------------


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _text_tuple(value: object, field: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if isinstance(value, list | tuple):
        items = tuple(value)
    else:
        raise ValueError(f"{field} must be a list or tuple of strings")
    for item in items:
        _require_text(item, f"{field} item")
    if not allow_empty and not items:
        raise ValueError(f"{field} must not be empty")
    if len(set(items)) != len(items):
        raise ValueError(f"{field} must not contain duplicates")
    return items


def _require_aware(value: object, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value


def _require_kind(value: object, field: str = "entry_kind") -> NsiEntryKind:
    if isinstance(value, NsiEntryKind):
        return value
    if isinstance(value, str):
        try:
            return NsiEntryKind(value)
        except ValueError:
            pass
    raise ValueError(f"{field} must be 'group' or 'agent', got {value!r}")


# --- models ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NsiEntry:
    """One dictionary entry (the payload of a version snapshot row)."""

    entry_id: str
    canonical_name: str
    aliases: tuple[str, ...] = ()
    status: NsiStatus = NsiStatus.ACTIVE
    merged_into_id: str | None = None
    split_into_ids: tuple[str, ...] = ()
    created_at: datetime | None = None
    entry_kind: NsiEntryKind = NsiEntryKind.GROUP

    def __post_init__(self) -> None:
        _require_text(self.entry_id, "entry_id")
        _require_text(self.canonical_name, "canonical_name")
        object.__setattr__(self, "entry_kind", _require_kind(self.entry_kind))
        object.__setattr__(
            self, "aliases", _text_tuple(self.aliases, "aliases", allow_empty=True)
        )
        object.__setattr__(
            self, "split_into_ids", _text_tuple(self.split_into_ids, "split_into_ids")
        )
        if not isinstance(self.status, NsiStatus):
            raise ValueError(f"status must be an NsiStatus, got {self.status!r}")
        if self.created_at is not None:
            _require_aware(self.created_at, "created_at")
        if self.merged_into_id is not None:
            _require_text(self.merged_into_id, "merged_into_id")
        if self.status is NsiStatus.MERGED:
            if self.merged_into_id is None:
                raise ValueError("merged entry must have merged_into_id")
            if self.merged_into_id == self.entry_id:
                raise ValueError("an entry cannot be merged into itself")
            if self.split_into_ids:
                raise ValueError("merged entry must not have split_into_ids")
        elif self.status is NsiStatus.SPLIT:
            if not self.split_into_ids:
                raise ValueError("split entry must have split_into_ids")
            if self.entry_id in self.split_into_ids:
                raise ValueError("split entry cannot split into itself")
            if self.merged_into_id is not None:
                raise ValueError("split entry must not have merged_into_id")
        else:
            if self.merged_into_id is not None:
                raise ValueError(f"{self.status.value} entry must not have merged_into_id")
            if self.split_into_ids:
                raise ValueError(f"{self.status.value} entry must not have split_into_ids")


@dataclass(frozen=True, slots=True)
class NsiVersion:
    """A published dictionary version (header row)."""

    version_id: int
    created_at: datetime
    comment: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.version_id, bool) or not isinstance(self.version_id, int):
            raise ValueError("version_id must be an integer")
        if self.version_id < 1:
            raise ValueError("version_id must be >= 1")
        _require_aware(self.created_at, "created_at")
        if not isinstance(self.comment, str):
            raise ValueError("comment must be a string")


@dataclass(frozen=True, slots=True)
class NsiEntryVersioned:
    """An entry snapshot stored in a concrete version."""

    version_id: int
    entry: NsiEntry

    def __post_init__(self) -> None:
        if isinstance(self.version_id, bool) or not isinstance(self.version_id, int):
            raise ValueError("version_id must be an integer")
        if self.version_id < 1:
            raise ValueError("version_id must be >= 1")
        if not isinstance(self.entry, NsiEntry):
            raise ValueError("entry must be an NsiEntry")

    @property
    def entry_id(self) -> str:
        """Stable entry id."""
        return self.entry.entry_id

    @property
    def canonical_name(self) -> str:
        """Canonical name in this version."""
        return self.entry.canonical_name

    @property
    def status(self) -> NsiStatus:
        """Status in this version."""
        return self.entry.status

    @property
    def entry_kind(self) -> NsiEntryKind:
        """Group/agent kind in this version."""
        return self.entry.entry_kind


@dataclass(frozen=True, slots=True)
class RedirectHop:
    """One step of a redirect chain followed by the resolver."""

    from_id: str
    to_id: str | None
    reason: str  # "merged" | "split" | "deprecated"

    def __post_init__(self) -> None:
        _require_text(self.from_id, "from_id")
        if self.to_id is not None:
            _require_text(self.to_id, "to_id")
        _require_text(self.reason, "reason")
        if self.reason == "merged" and self.to_id is None:
            raise ValueError("a merged hop requires to_id")
        if self.reason in {"split", "deprecated"} and self.to_id is not None:
            raise ValueError(f"a {self.reason} hop must not have to_id")


@dataclass(frozen=True, slots=True)
class ResolvedEntry:
    """Result of resolving an NSI reference (capsule group, agent, explicit group)."""

    entry_id: str
    canonical_name: str
    status: NsiStatus
    dangling: bool
    redirect_chain: tuple[RedirectHop, ...] = ()
    split_into_ids: tuple[str, ...] = ()
    fallback_used: bool = False
    origin_entry_id: str | None = None
    nsi_version: int | None = None
    entry_kind: NsiEntryKind = NsiEntryKind.GROUP

    def __post_init__(self) -> None:
        _require_text(self.entry_id, "entry_id")
        _require_text(self.canonical_name, "canonical_name")
        if not isinstance(self.status, NsiStatus):
            raise ValueError("status must be an NsiStatus")
        if not isinstance(self.dangling, bool):
            raise ValueError("dangling must be a bool")
        if not isinstance(self.redirect_chain, tuple) or not all(
            isinstance(hop, RedirectHop) for hop in self.redirect_chain
        ):
            raise ValueError("redirect_chain must be a tuple of RedirectHop")
        object.__setattr__(
            self, "split_into_ids", _text_tuple(self.split_into_ids, "split_into_ids")
        )
        object.__setattr__(self, "entry_kind", _require_kind(self.entry_kind))

    @property
    def is_active(self) -> bool:
        """True when the resolved entry is active, without fallback, of the expected kind."""
        return self.status is NsiStatus.ACTIVE and not self.dangling


# Legacy Phase 2 name kept as an alias (the resolver now serves groups and agents alike).
ResolvedGroup = ResolvedEntry
