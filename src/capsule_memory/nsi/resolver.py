"""NsiResolver: resolves a capsule's NSI group reference with redirects and ``misc`` fallback.

Algorithm:
1. Anchoring: the capsule's ``nsi_version`` must be a known version and the referenced
   entry must exist in that version's snapshot. Otherwise -> fallback to ``misc`` (audit).
2. Redirects are followed through the *current* version snapshot: ``merged`` hops move to
   ``merged_into_id`` (cycles, chains longer than 32 hops and missing targets are broken
   chains -> fallback to ``misc`` with audit); ``split`` and ``deprecated`` are terminal
   results that are returned as-is (``split`` is never resolved automatically, audit).
3. Fallback resolves the default group ``misc`` through the same redirect logic.

``dangling=True`` means the capsule's own reference could not be resolved cleanly (fallback
or broken chain). ``split``/``deprecated`` records were found, so ``dangling=False`` there.
"""

from __future__ import annotations

from dataclasses import dataclass

from capsule_memory.logging import get_logger
from capsule_memory.nsi.models import (
    DEFAULT_GROUP_ID,
    MAX_REDIRECT_HOPS,
    NsiEntry,
    NsiEntryKind,
    NsiEntryNotFoundError,
    NsiKindMismatchError,
    NsiNotSeededError,
    NsiResolutionError,
    NsiStatus,
    RedirectHop,
    ResolvedEntry,
)
from capsule_memory.nsi.store import NsiStore

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _FollowResult:
    entry: NsiEntry | None
    chain: tuple[RedirectHop, ...]
    failure: str | None = None  # None => terminal record found (active/split/deprecated)


def _chain_dump(chain: tuple[RedirectHop, ...]) -> list[dict[str, str | None]]:
    return [{"from": hop.from_id, "to": hop.to_id, "reason": hop.reason} for hop in chain]


class NsiResolver:
    """Resolves NSI group references; logs every redirect, terminal status and fallback."""

    def __init__(
        self,
        store: NsiStore,
        *,
        default_group_id: str = DEFAULT_GROUP_ID,
        max_hops: int = MAX_REDIRECT_HOPS,
    ) -> None:
        if not default_group_id.strip():
            raise ValueError("default_group_id must be a non-empty string")
        if max_hops < 1:
            raise ValueError(f"max_hops must be >= 1, got {max_hops}")
        self._store = store
        self._default_group_id = default_group_id
        self._max_hops = max_hops

    @property
    def default_group_id(self) -> str:
        """Entry id used when a capsule's own group reference cannot be resolved."""
        return self._default_group_id

    # --- public API ----------------------------------------------------------------------

    def resolve(
        self, capsule_nsi_version: str | int | None, entry_id: str | None
    ) -> ResolvedEntry:
        """Resolve a reference anchored at a version (redirects through the current version).

        Works identically for groups and agents; the result carries ``entry_kind``.
        """
        current = self._require_current_version()
        known_version: int | None = None
        if (
            isinstance(capsule_nsi_version, int)
            and not isinstance(capsule_nsi_version, bool)
            and self._store.get_version(capsule_nsi_version) is not None
        ):
            known_version = capsule_nsi_version

        anchor_ok = False
        if entry_id is not None and known_version is not None:
            anchor_ok = (
                self._store.get_entry_at_version(entry_id, known_version) is not None
            )
        if not anchor_ok:
            if entry_id is None:
                reason = "missing_group_reference"
            elif known_version is None:
                reason = "unknown_nsi_version"
            else:
                reason = "entry_missing_at_capsule_version"
            return self._fallback(
                current=current,
                origin_entry_id=entry_id,
                nsi_version=known_version,
                chain=(),
                reason=reason,
            )

        assert entry_id is not None  # anchor_ok implies entry_id is set
        follow = self._follow(current, entry_id)
        if follow.failure is not None or follow.entry is None:
            return self._fallback(
                current=current,
                origin_entry_id=entry_id,
                nsi_version=known_version,
                chain=follow.chain,
                reason=follow.failure or "broken_chain",
            )
        self._audit_terminal(follow.entry, origin_entry_id=entry_id, chain=follow.chain)
        return self._build(
            follow.entry,
            chain=follow.chain,
            dangling=False,
            fallback_used=False,
            origin_entry_id=entry_id,
            nsi_version=known_version,
        )

    def resolve_for_assignment(
        self, entry_id: str, *, expected_kind: NsiEntryKind = NsiEntryKind.GROUP
    ) -> NsiEntry:
        """Resolve an explicit reference for assignment; must end in an active entry of kind.

        Used for capsule groups (``expected_kind=GROUP``, the default) and for agents
        (``expected_kind=AGENT``). Merged entries are followed to their active target; split,
        deprecated, missing or broken references raise :class:`NsiResolutionError` /
        :class:`NsiEntryNotFoundError`; a resolved entry of the wrong kind raises
        :class:`NsiKindMismatchError`.
        """
        current = self._require_current_version()
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise NsiResolutionError("group_id must be a non-empty string")
        if self._store.get_entry_at_version(entry_id, current) is None:
            raise NsiEntryNotFoundError(f"NSI entry not found: {entry_id}")
        follow = self._follow(current, entry_id)
        if follow.failure is not None or follow.entry is None:
            self._log_broken(entry_id, follow.failure or "broken_chain", follow.chain)
            raise NsiResolutionError(
                f"group {entry_id!r} cannot be resolved: {follow.failure or 'broken_chain'}"
            )
        entry = follow.entry
        self._audit_terminal(entry, origin_entry_id=entry_id, chain=follow.chain)
        if entry.status is not NsiStatus.ACTIVE:
            raise NsiResolutionError(
                f"entry {entry_id!r} resolves to {entry.status.value} entry "
                f"{entry.entry_id!r}, not an active entry"
            )
        if entry.entry_kind is not expected_kind:
            raise NsiKindMismatchError(
                f"entry {entry_id!r} resolves to {entry.entry_kind.value} "
                f"{entry.entry_id!r}, but {expected_kind.value} was expected"
            )
        return entry

    # --- internals -----------------------------------------------------------------------

    def _require_current_version(self) -> int:
        current = self._store.current_version()
        if current is None:
            raise NsiNotSeededError(
                "NSI dictionary is empty: run scripts/seed_nsi.py first"
            )
        return current

    def _follow(self, current: int, start_id: str) -> _FollowResult:
        chain: list[RedirectHop] = []
        seen: set[str] = set()
        cur = start_id
        while True:
            if cur in seen:
                return _FollowResult(None, tuple(chain), "cycle")
            seen.add(cur)
            record = self._store.get_entry_at_version(cur, current)
            if record is None:
                return _FollowResult(None, tuple(chain), "missing_target")
            entry = record.entry
            if entry.status is NsiStatus.ACTIVE:
                return _FollowResult(entry, tuple(chain))
            if entry.status is NsiStatus.MERGED:
                target = entry.merged_into_id
                assert target is not None  # enforced by NsiEntry validation
                chain.append(RedirectHop(cur, target, "merged"))
                if len(chain) > self._max_hops:
                    return _FollowResult(None, tuple(chain), "chain_too_long")
                if target in seen:
                    return _FollowResult(None, tuple(chain), "cycle")
                cur = target
                continue
            if entry.status is NsiStatus.SPLIT:
                chain.append(RedirectHop(cur, None, "split"))
                return _FollowResult(entry, tuple(chain))
            chain.append(RedirectHop(cur, None, "deprecated"))
            return _FollowResult(entry, tuple(chain))

    def _fallback(
        self,
        *,
        current: int,
        origin_entry_id: str | None,
        nsi_version: int | None,
        chain: tuple[RedirectHop, ...],
        reason: str,
    ) -> ResolvedEntry:
        self._log_broken(origin_entry_id, reason, chain)
        follow = self._follow(current, self._default_group_id)
        if follow.entry is None or follow.entry.status is not NsiStatus.ACTIVE:
            failure = follow.failure or (
                f"default group is {follow.entry.status.value}"
                if follow.entry is not None
                else "default group is missing"
            )
            raise NsiResolutionError(
                f"cannot resolve group {origin_entry_id!r} ({reason}) and the default group "
                f"{self._default_group_id!r} is not active ({failure})"
            )
        _log.warning(
            "nsi_fallback_misc",
            reason=reason,
            default_group_id=self._default_group_id,
            origin_entry_id=origin_entry_id,
            nsi_version=nsi_version,
            redirect_chain=_chain_dump(chain + follow.chain),
        )
        return self._build(
            follow.entry,
            chain=chain + follow.chain,
            dangling=True,
            fallback_used=True,
            origin_entry_id=origin_entry_id,
            nsi_version=nsi_version,
        )

    def _build(
        self,
        entry: NsiEntry,
        *,
        chain: tuple[RedirectHop, ...],
        dangling: bool,
        fallback_used: bool,
        origin_entry_id: str | None,
        nsi_version: int | None,
    ) -> ResolvedEntry:
        return ResolvedEntry(
            entry_id=entry.entry_id,
            canonical_name=entry.canonical_name,
            status=entry.status,
            dangling=dangling,
            redirect_chain=chain,
            split_into_ids=entry.split_into_ids if entry.status is NsiStatus.SPLIT else (),
            fallback_used=fallback_used,
            origin_entry_id=origin_entry_id,
            nsi_version=nsi_version,
            entry_kind=entry.entry_kind,
        )

    def _log_broken(
        self, origin_entry_id: str | None, reason: str, chain: tuple[RedirectHop, ...]
    ) -> None:
        _log.warning(
            "nsi_resolution_broken",
            reason=reason,
            origin_entry_id=origin_entry_id,
            redirect_chain=_chain_dump(chain),
        )

    def _audit_terminal(
        self, entry: NsiEntry, *, origin_entry_id: str, chain: tuple[RedirectHop, ...]
    ) -> None:
        if entry.status is NsiStatus.ACTIVE:
            if chain:
                _log.info(
                    "nsi_redirect_resolved",
                    origin_entry_id=origin_entry_id,
                    resolved_entry_id=entry.entry_id,
                    canonical_name=entry.canonical_name,
                    hops=len(chain),
                    redirect_chain=_chain_dump(chain),
                )
        elif entry.status is NsiStatus.SPLIT:
            _log.warning(
                "nsi_split_resolved",
                origin_entry_id=origin_entry_id,
                entry_id=entry.entry_id,
                split_into_ids=list(entry.split_into_ids),
                redirect_chain=_chain_dump(chain),
            )
        else:
            _log.warning(
                "nsi_deprecated_resolved",
                origin_entry_id=origin_entry_id,
                entry_id=entry.entry_id,
                canonical_name=entry.canonical_name,
                redirect_chain=_chain_dump(chain),
            )
