"""GarbageCollector: TTL ``active -> stale`` plus explicit archive / restore / mark-stale.

Transition policy (capsules, Phase 2):
* ``active -> stale``: by TTL in :meth:`GarbageCollector.run` (``last_accessed_at +
  stale_after_days < now``) or explicitly via :meth:`mark_stale`;
* ``stale -> archived``: only explicitly via :meth:`archive` (allowed from ``active`` too);
* ``stale -> active``: automatically on access (``IndexRepository.record_access``);
* ``archived -> active``: only explicitly via :meth:`restore` (refreshes ``last_accessed_at``).

``archive`` never cascades: derived capsules that reference the archived capsule via
PROVENANCE are kept; their edges simply become dangling on the fly. An audit log record
lists the affected incoming PROVENANCE edges.

Adapters (Phase 4) follow the same lifecycle with an independent TTL
(``adapter_stale_after_days``): ``run()`` also marks ``active -> stale`` adapters;
:meth:`mark_adapter_stale`, :meth:`archive_adapter` and :meth:`restore_adapter` are the
explicit transitions; ``record_adapter_access`` revives ``stale -> active`` and never
resurrects ``archived``. Archiving an adapter is not cascaded either: the router skips
archived adapters in agent routing and rejects explicit requests with
``AdapterArchivedError``.

:meth:`delete_capsule` (Phase 4 + Phase 5 + 0.9.0) removes a capsule together with the DB
row/chunks/touching edges (one transaction), the ``.capsule`` file, all ``.kvpt`` files of
the capsule and its ``PrefetchCache`` entry. PROVENANCE dependents are handled by
``cascade``:

* ``dangling`` (default, Phase 4): deletes only when no live (``active``/``stale``) capsule
  references the target via ``PROVENANCE``; archived dependents do not block deletion and
  their incoming PROVENANCE edges are kept as dangling audit records;
* ``archive``: direct ``active``/``stale`` PROVENANCE dependents are archived in the same
  repository transaction (``updated_at = now``), then the target is deleted; the GC logs
  ``gc_cascade_archive`` (archived ids, count) and invalidates ``PrefetchCache`` entries of
  the target and of the archived dependents;
* ``archive_transitive`` (0.9.0, opt-in): every reachable ``active``/``stale`` PROVENANCE
  dependent at any depth is archived in the same repository transaction (``updated_at =
  now``) and then the target is deleted. The traversal continues through already
  ``archived`` nodes without modifying them; cycles are broken by the visited set. This
  mode never blocks with ``GcTransitionError``; it logs ``gc_cascade_archive`` with the
  full archived list and invalidates ``PrefetchCache`` entries of the target and of every
  reachable dependent;
* ``strict`` (Phase 6): transitive check over all reachable PROVENANCE dependents at any
  depth; any reachable ``active``/``stale`` capsule blocks the delete with
  ``GcTransitionError`` listing all of them. ``archived`` reachable dependents are not
  blockers (breaking change vs Phase 5, where any direct dependent including archived
  blocked). The delete itself still archives nothing.

TODO(Post-prototype): background GC runs (scheduling/threading).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from capsule_memory.cache.prefetch_cache import PrefetchCache
from capsule_memory.config import Settings
from capsule_memory.core.status import ContentStatus
from capsule_memory.gc.models import (
    AdapterGcTransition,
    CapsuleNotFoundError,
    GcAdapterNotFoundError,
    GcReport,
    GcTransition,
    GcTransitionError,
)
from capsule_memory.index.repository import (
    CASCADE_MODES,
    CascadeMode,
    IndexRepository,
    ProvenanceDependentsError,
)
from capsule_memory.index.sqlite_store import AdapterRow, CapsuleRow, EdgeKind
from capsule_memory.logging import get_logger

_log = get_logger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _validated_days(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return float(value)


class GarbageCollector:
    """Content-status GC over an :class:`IndexRepository` (stateless, injectable clock)."""

    def __init__(
        self,
        repository: IndexRepository,
        *,
        stale_after_days: float = 30.0,
        adapter_stale_after_days: float | None = None,
        clock: Callable[[], datetime] = _utc_now,
        prefetch_cache: PrefetchCache | None = None,
        kv_dir: Path | None = None,
    ) -> None:
        self._repository = repository
        self._stale_after_days = _validated_days(stale_after_days, "stale_after_days")
        adapter_days = (
            stale_after_days
            if adapter_stale_after_days is None
            else adapter_stale_after_days
        )
        self._adapter_stale_after_days = _validated_days(
            adapter_days, "adapter_stale_after_days"
        )
        self._stale_after = timedelta(days=self._stale_after_days)
        self._adapter_stale_after = timedelta(days=self._adapter_stale_after_days)
        self._clock = clock
        self._prefetch_cache = prefetch_cache
        self._kv_dir = kv_dir

    @classmethod
    def from_settings(
        cls,
        repository: IndexRepository,
        settings: Settings,
        *,
        clock: Callable[[], datetime] = _utc_now,
        prefetch_cache: PrefetchCache | None = None,
    ) -> GarbageCollector:
        """Build a collector using ``settings`` (TTLs, ``kv_dir``; optional prefetch cache)."""
        return cls(
            repository,
            stale_after_days=settings.stale_after_days,
            adapter_stale_after_days=settings.adapter_stale_after_days,
            clock=clock,
            prefetch_cache=prefetch_cache,
            kv_dir=settings.kv_dir,
        )

    @property
    def stale_after_days(self) -> float:
        """TTL after the last access before an active capsule becomes stale."""
        return self._stale_after_days

    @property
    def adapter_stale_after_days(self) -> float:
        """TTL after the last access before an active adapter becomes stale."""
        return self._adapter_stale_after_days

    # --- capsule + adapter TTL run ---------------------------------------------------------

    def run(self) -> GcReport:
        """Mark TTL-expired ``active`` capsules AND adapters as ``stale`` (never archives)."""
        now = self._now()
        rows = self._repository.list_capsules(content_status=ContentStatus.ACTIVE)
        transitions: list[GcTransition] = []
        for row in rows:
            if row.last_accessed_at + self._stale_after >= now:
                continue
            if not self._repository.update_content_status(
                row.capsule_id, ContentStatus.STALE, now=now
            ):  # pragma: no cover - row came from the same repository
                continue
            transition = GcTransition(
                capsule_id=row.capsule_id,
                from_status=ContentStatus.ACTIVE,
                to_status=ContentStatus.STALE,
                reason="ttl",
            )
            transitions.append(transition)
            _log.info(
                "gc_marked_stale",
                capsule_id=str(row.capsule_id),
                reason="ttl",
                last_accessed_at=row.last_accessed_at.isoformat(),
                now=now.isoformat(),
                stale_after_days=self._stale_after_days,
            )

        adapter_rows = self._repository.list_adapters(content_status=ContentStatus.ACTIVE)
        adapter_transitions: list[AdapterGcTransition] = []
        for adapter in adapter_rows:
            if adapter.last_accessed_at + self._adapter_stale_after >= now:
                continue
            if not self._repository.update_adapter_content_status(
                adapter.adapter_id, ContentStatus.STALE, now=now
            ):  # pragma: no cover - row came from the same repository
                continue
            adapter_transition = AdapterGcTransition(
                adapter_id=adapter.adapter_id,
                from_status=ContentStatus.ACTIVE,
                to_status=ContentStatus.STALE,
                reason="ttl",
            )
            adapter_transitions.append(adapter_transition)
            _log.info(
                "gc_adapter_marked_stale",
                adapter_id=str(adapter.adapter_id),
                name=adapter.name,
                reason="ttl",
                last_accessed_at=adapter.last_accessed_at.isoformat(),
                now=now.isoformat(),
                adapter_stale_after_days=self._adapter_stale_after_days,
            )

        report = GcReport(
            scanned=len(rows),
            transitions=tuple(transitions),
            adapter_transitions=tuple(adapter_transitions),
            adapters_scanned=len(adapter_rows),
        )
        _log.info(
            "gc_run",
            scanned=report.scanned,
            marked_stale=len(report.marked_stale),
            stale_after_days=self._stale_after_days,
            adapters_scanned=report.adapters_scanned,
            adapters_marked_stale=len(report.adapters_marked_stale),
            adapter_stale_after_days=self._adapter_stale_after_days,
        )
        return report

    # --- explicit capsule transitions ------------------------------------------------------

    def mark_stale(self, capsule_id: UUID) -> GcReport:
        """Explicitly move an ``active`` capsule to ``stale`` (no-op if already stale)."""
        row = self._require(capsule_id)
        now = self._now()
        if row.content_status is ContentStatus.STALE:
            return GcReport(scanned=1, transitions=())
        if row.content_status is ContentStatus.ARCHIVED:
            raise GcTransitionError(
                f"cannot mark archived capsule {capsule_id} as stale: restore it first"
            )
        self._repository.update_content_status(capsule_id, ContentStatus.STALE, now=now)
        transition = GcTransition(
            capsule_id=capsule_id,
            from_status=ContentStatus.ACTIVE,
            to_status=ContentStatus.STALE,
            reason="manual",
        )
        _log.info("gc_marked_stale", capsule_id=str(capsule_id), reason="manual")
        return GcReport(scanned=1, transitions=(transition,))

    def archive(self, capsule_id: UUID) -> GcReport:
        """Explicitly archive a capsule (from ``active`` or ``stale``; no-op if archived).

        Writes an audit record with the list of incoming PROVENANCE edges that become
        dangling because of this archive. No cascade happens: dependent capsules stay as
        they are.
        """
        row = self._require(capsule_id)
        if row.content_status is ContentStatus.ARCHIVED:
            return GcReport(scanned=1, transitions=())
        now = self._now()
        previous = row.content_status
        self._repository.update_content_status(capsule_id, ContentStatus.ARCHIVED, now=now)
        affected = self._affected_provenance_edges(capsule_id)
        _log.info(
            "gc_capsule_archived",
            capsule_id=str(capsule_id),
            previous_status=previous.value,
            affected_provenance_edges=affected,
            affected_count=len(affected),
            now=now.isoformat(),
        )
        transition = GcTransition(
            capsule_id=capsule_id,
            from_status=previous,
            to_status=ContentStatus.ARCHIVED,
            reason="archive",
        )
        return GcReport(scanned=1, transitions=(transition,))

    def restore(self, capsule_id: UUID) -> GcReport:
        """Explicitly restore an ``archived`` capsule to ``active`` and refresh its TTL."""
        row = self._require(capsule_id)
        if row.content_status is not ContentStatus.ARCHIVED:
            raise GcTransitionError(
                f"cannot restore capsule {capsule_id}: current status is "
                f"{row.content_status.value}, not archived"
            )
        now = self._now()
        self._repository.update_content_status(
            capsule_id, ContentStatus.ACTIVE, now=now, last_accessed_at=now
        )
        transition = GcTransition(
            capsule_id=capsule_id,
            from_status=ContentStatus.ARCHIVED,
            to_status=ContentStatus.ACTIVE,
            reason="restore",
        )
        _log.info(
            "gc_capsule_restored",
            capsule_id=str(capsule_id),
            last_accessed_at=now.isoformat(),
        )
        return GcReport(scanned=1, transitions=(transition,))

    # --- explicit adapter transitions (Phase 4) --------------------------------------------

    def mark_adapter_stale(self, adapter_id: UUID) -> GcReport:
        """Explicitly move an ``active`` adapter to ``stale`` (no-op if already stale)."""
        row = self._require_adapter(adapter_id)
        now = self._now()
        if row.content_status is ContentStatus.STALE:
            return GcReport(adapters_scanned=1)
        if row.content_status is ContentStatus.ARCHIVED:
            raise GcTransitionError(
                f"cannot mark archived adapter {adapter_id} as stale: restore it first"
            )
        self._repository.update_adapter_content_status(adapter_id, ContentStatus.STALE, now=now)
        transition = AdapterGcTransition(
            adapter_id=adapter_id,
            from_status=ContentStatus.ACTIVE,
            to_status=ContentStatus.STALE,
            reason="manual",
        )
        _log.info(
            "gc_adapter_marked_stale",
            adapter_id=str(adapter_id),
            name=row.name,
            reason="manual",
            now=now.isoformat(),
        )
        return GcReport(adapter_transitions=(transition,), adapters_scanned=1)

    def archive_adapter(self, adapter_id: UUID) -> GcReport:
        """Explicitly archive an adapter (from ``active`` or ``stale``; no-op if archived)."""
        row = self._require_adapter(adapter_id)
        if row.content_status is ContentStatus.ARCHIVED:
            return GcReport(adapters_scanned=1)
        now = self._now()
        previous = row.content_status
        self._repository.update_adapter_content_status(
            adapter_id, ContentStatus.ARCHIVED, now=now
        )
        _log.info(
            "gc_adapter_archived",
            adapter_id=str(adapter_id),
            name=row.name,
            previous_status=previous.value,
            now=now.isoformat(),
        )
        transition = AdapterGcTransition(
            adapter_id=adapter_id,
            from_status=previous,
            to_status=ContentStatus.ARCHIVED,
            reason="archive",
        )
        return GcReport(adapter_transitions=(transition,), adapters_scanned=1)

    def restore_adapter(self, adapter_id: UUID) -> GcReport:
        """Explicitly restore an ``archived`` adapter to ``active`` and refresh its TTL."""
        row = self._require_adapter(adapter_id)
        if row.content_status is not ContentStatus.ARCHIVED:
            raise GcTransitionError(
                f"cannot restore adapter {adapter_id}: current status is "
                f"{row.content_status.value}, not archived"
            )
        now = self._now()
        self._repository.update_adapter_content_status(
            adapter_id, ContentStatus.ACTIVE, now=now, last_accessed_at=now
        )
        transition = AdapterGcTransition(
            adapter_id=adapter_id,
            from_status=ContentStatus.ARCHIVED,
            to_status=ContentStatus.ACTIVE,
            reason="restore",
        )
        _log.info(
            "gc_adapter_restored",
            adapter_id=str(adapter_id),
            name=row.name,
            last_accessed_at=now.isoformat(),
        )
        return GcReport(adapter_transitions=(transition,), adapters_scanned=1)

    # --- checked deletion (Phase 4 Q8 + Phase 5 cascade) -----------------------------------

    def delete_capsule(
        self,
        capsule_id: UUID,
        *,
        cascade: CascadeMode = "dangling",
        keep_provenance_sources: Sequence[str] = (),
    ) -> tuple[UUID, ...]:
        """Delete a capsule with the requested PROVENANCE cascade mode (Phase 5 + 0.9.0).

        ``cascade="dangling"`` (default, Phase 4 Q8): delete only if no live (active/stale)
        capsule references the target via PROVENANCE; archived dependents keep their
        incoming PROVENANCE edge as a dangling audit record.
        ``cascade="archive"``: direct active/stale PROVENANCE dependents only are archived
        in the same repository transaction (``updated_at = now``) and then the capsule is
        deleted; the GC logs ``gc_cascade_archive`` (archived ids, count) and invalidates
        ``PrefetchCache`` entries of the target and of the direct dependents.
        ``cascade="archive_transitive"`` (0.9.0, opt-in): every reachable active/stale
        PROVENANCE dependent at any depth is archived in the same repository transaction
        and then the capsule is deleted; already archived nodes on the path are left
        untouched but traversed through. Never blocks with :class:`GcTransitionError`;
        logs ``gc_cascade_archive`` with all archived ids and invalidates
        ``PrefetchCache`` entries of the target and of every reachable dependent.
        ``cascade="strict"`` (Phase 6): checks all PROVENANCE dependents reachable at any
        depth; any reachable ``active``/``stale`` capsule blocks the delete with
        :class:`GcTransitionError` listing all of them and logging
        ``gc_delete_strict_blocked``. Already ``archived`` reachable dependents are not
        blockers (breaking change vs Phase 5: strict now means "no live dependents", not
        "no dependents at all"). The check is transitive; nothing is archived by strict.

        Order: pre-check/transaction (row, chunks, touching edges; kept edges stay), then
        unlink of the ``.capsule`` file and all ``.kvpt`` files of the capsule, then
        ``PrefetchCache.invalidate``. Raises :class:`GcTransitionError` when the cascade
        does not allow the deletion and :class:`CapsuleNotFoundError` for an unknown
        capsule. Returns the ids of dependents archived by ``cascade="archive"`` or
        ``cascade="archive_transitive"`` (empty tuple otherwise), sorted by id.
        """
        if cascade not in CASCADE_MODES:
            raise ValueError(
                f"unknown cascade mode {cascade!r}; expected one of {sorted(CASCADE_MODES)}"
            )
        row = self._require(capsule_id)
        dependents = self._repository.provenance_dependents(capsule_id)
        reachable: list[CapsuleRow] = []
        to_archive: list[CapsuleRow]
        if cascade == "strict":
            reachable = self._repository.provenance_dependents_transitive(capsule_id)
            reachable_live = [
                dep
                for dep in reachable
                if dep.content_status is not ContentStatus.ARCHIVED
            ]
            if reachable_live:
                ids = [str(dep.capsule_id) for dep in reachable_live]
                _log.info(
                    "gc_delete_strict_blocked",
                    capsule_id=str(capsule_id),
                    cascade=cascade,
                    dependent_ids=ids,
                    count=len(ids),
                )
                raise GcTransitionError(
                    f"cannot delete capsule {capsule_id} with cascade='strict': still "
                    f"referenced by PROVENANCE from capsule(s): {', '.join(ids)}"
                )
            to_archive = []
        elif cascade == "archive_transitive":
            reachable = self._repository.provenance_dependents_transitive(capsule_id)
            to_archive = [
                dep
                for dep in reachable
                if dep.content_status is not ContentStatus.ARCHIVED
            ]
        elif cascade == "dangling":
            live = [
                dep
                for dep in dependents
                if dep.content_status is not ContentStatus.ARCHIVED
            ]
            if live:
                ids = [str(dep.capsule_id) for dep in live]
                raise GcTransitionError(
                    f"cannot delete capsule {capsule_id}: still referenced by live "
                    f"PROVENANCE from capsule(s): {', '.join(ids)} (archive them first)"
                )
            to_archive = []
        else:  # archive
            to_archive = [
                dep
                for dep in dependents
                if dep.content_status is not ContentStatus.ARCHIVED
            ]
        archived_ids = sorted(str(dep.capsule_id) for dep in to_archive)
        now = self._now()
        kv_files: set[Path] = {
            path
            for _chunk_id, path, _created in self._repository.list_kv_checkpoints(capsule_id)
        }
        if self._kv_dir is not None:
            kv_files.update(self._kv_dir.glob(f"{capsule_id}.*.kvpt"))
        kept_provenance = sorted(
            {
                edge.src_id
                for edge in self._repository.list_edges(
                    dst_id=str(capsule_id), kind=EdgeKind.PROVENANCE
                )
            }
        )
        try:
            deleted = self._repository.delete_capsule(
                capsule_id,
                cascade=cascade,
                keep_provenance_sources=keep_provenance_sources,
                now=now,
            )
        except ProvenanceDependentsError as exc:
            # maps a repository-level refusal (e.g. a dependent appeared after the pre-check)
            raise GcTransitionError(
                f"cannot delete capsule {capsule_id} with cascade={cascade!r}: still "
                f"referenced by PROVENANCE from capsule(s): {', '.join(exc.dependent_ids)}"
            ) from exc
        if not deleted:  # pragma: no cover - checked above
            raise CapsuleNotFoundError(f"capsule not found: {capsule_id}")
        unlink_failures: list[str] = []
        if row.file_path is not None and not self._unlink(row.file_path, "capsule"):
            unlink_failures.append(str(row.file_path))
        for kv_path in sorted(kv_files):
            if not self._unlink(kv_path, "kv_checkpoint"):
                unlink_failures.append(str(kv_path))
        if self._prefetch_cache is not None:
            self._prefetch_cache.invalidate(capsule_id)
            if cascade == "archive":
                # every direct dependent is archived after the cascade: drop stale entries
                for dep in dependents:
                    self._prefetch_cache.invalidate(dep.capsule_id)
            elif cascade == "archive_transitive":
                # every reachable dependent (archived on the path included) may be cached
                for dep in reachable:
                    self._prefetch_cache.invalidate(dep.capsule_id)
        if archived_ids:
            _log.info(
                "gc_cascade_archive",
                capsule_id=str(capsule_id),
                cascade=cascade,
                archived_ids=archived_ids,
                count=len(archived_ids),
            )
        _log.info(
            "gc_capsule_deleted",
            capsule_id=str(capsule_id),
            file_path=str(row.file_path) if row.file_path is not None else None,
            kv_files=len(kv_files),
            kept_dangling_provenance_from=kept_provenance,
            unlink_failures=unlink_failures,
            now=now.isoformat(),
        )
        return tuple(dep.capsule_id for dep in to_archive)

    # --- internals -----------------------------------------------------------------------

    def _now(self) -> datetime:
        moment = self._clock()
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("GC clock must return a timezone-aware datetime")
        return moment

    def _require(self, capsule_id: UUID) -> CapsuleRow:
        row = self._repository.get_capsule(capsule_id)
        if row is None:
            raise CapsuleNotFoundError(f"capsule not found: {capsule_id}")
        return row

    def _require_adapter(self, adapter_id: UUID) -> AdapterRow:
        row = self._repository.get_adapter(adapter_id)
        if row is None:
            raise GcAdapterNotFoundError(f"adapter not found: {adapter_id}")
        return row

    def _unlink(self, path: Path, entity: str) -> bool:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - filesystem-specific failure
            _log.warning(
                "gc_unlink_failed", entity=entity, path=str(path), error=str(exc)
            )
            return False
        return True

    def _affected_provenance_edges(self, capsule_id: UUID) -> list[dict[str, Any]]:
        """Incoming PROVENANCE edges (dependent -> capsule) that become dangling."""
        edges = self._repository.list_edges(
            dst_id=str(capsule_id), kind=EdgeKind.PROVENANCE
        )
        affected: list[dict[str, Any]] = []
        for edge in edges:
            metadata = edge.metadata if isinstance(edge.metadata, dict) else {}
            affected.append(
                {
                    "capsule_id": edge.src_id,
                    "ordinal": edge.ordinal,
                    "slice_range": metadata.get("slice_range"),
                    "reason": metadata.get("reason"),
                }
            )
        return affected
