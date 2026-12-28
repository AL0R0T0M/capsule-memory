"""NsiStore: append-only versioned NSI dictionary on top of the shared SQLite index.

Storage model: full snapshot per version. Every mutation copies the current snapshot,
applies the change and publishes a new ``version_id``. This module never issues UPDATE or
DELETE against the NSI tables: old versions stay intact forever.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from capsule_memory.core.capsule import uuid7
from capsule_memory.index.sqlite_store import SqliteIndex
from capsule_memory.nsi.models import (
    NsiConflictError,
    NsiEntry,
    NsiEntryKind,
    NsiEntryNotFoundError,
    NsiEntryVersioned,
    NsiKindMismatchError,
    NsiNotSeededError,
    NsiStatus,
    NsiVersion,
)


def _now(now: datetime | None) -> datetime:
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    return moment


class NsiStore:
    """Versioned dictionary store. Shares the SQLite connection of :class:`SqliteIndex`."""

    def __init__(self, db: SqliteIndex) -> None:
        self._db = db

    @classmethod
    def open(cls, db_path: Path | str) -> NsiStore:
        """Open (and initialize if needed) the index database and bind an NSI store."""
        return cls(SqliteIndex(db_path))

    @property
    def db(self) -> SqliteIndex:
        """Underlying index database (shared connection and transactions)."""
        return self._db

    def close(self) -> None:
        """Close the underlying connection."""
        self._db.close()

    def __enter__(self) -> NsiStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --- versions ------------------------------------------------------------------------

    def current_version(self) -> int | None:
        """Id of the latest published version, or ``None`` for an empty dictionary."""
        row = self._db.connection.execute(
            "SELECT MAX(version_id) AS version_id FROM nsi_versions"
        ).fetchone()
        value = row["version_id"]
        return int(value) if value is not None else None

    def _require_current_version(self) -> int:
        version = self.current_version()
        if version is None:
            raise NsiNotSeededError(
                "NSI dictionary is empty: run scripts/seed_nsi.py (or nsi add) first"
            )
        return version

    @staticmethod
    def _version_from_row(row: sqlite3.Row) -> NsiVersion:
        return NsiVersion(
            version_id=int(row["version_id"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            comment=row["comment"],
        )

    def get_version(self, version_id: int) -> NsiVersion | None:
        """Fetch a version header by id."""
        row = self._db.connection.execute(
            "SELECT * FROM nsi_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        return self._version_from_row(row) if row is not None else None

    def list_versions(self) -> list[NsiVersion]:
        """All versions in ascending order."""
        rows = self._db.connection.execute(
            "SELECT * FROM nsi_versions ORDER BY version_id ASC"
        ).fetchall()
        return [self._version_from_row(row) for row in rows]

    def count_versions(self) -> int:
        """Number of published versions."""
        row = self._db.connection.execute("SELECT COUNT(*) AS n FROM nsi_versions").fetchone()
        return int(row["n"])

    # --- reading entries -----------------------------------------------------------------

    @staticmethod
    def _entry_from_row(row: sqlite3.Row) -> NsiEntryVersioned:
        entry = NsiEntry(
            entry_id=row["entry_id"],
            canonical_name=row["canonical_name"],
            aliases=tuple(json.loads(row["aliases"])),
            status=NsiStatus(row["status"]),
            merged_into_id=row["merged_into_id"],
            split_into_ids=tuple(json.loads(row["split_into_ids"])),
            created_at=datetime.fromisoformat(row["created_at"]),
            entry_kind=NsiEntryKind(row["entry_kind"]),
        )
        return NsiEntryVersioned(version_id=int(row["version_id"]), entry=entry)

    def get_entry_at_version(self, entry_id: str, version_id: int) -> NsiEntryVersioned | None:
        """Entry snapshot as of a concrete version."""
        row = self._db.connection.execute(
            "SELECT * FROM nsi_entries_versioned WHERE version_id = ? AND entry_id = ?",
            (version_id, entry_id),
        ).fetchone()
        return self._entry_from_row(row) if row is not None else None

    def list_entries_at_version(self, version_id: int) -> list[NsiEntryVersioned]:
        """All entry snapshots of a version, ordered by ``entry_id``."""
        rows = self._db.connection.execute(
            "SELECT * FROM nsi_entries_versioned WHERE version_id = ? ORDER BY entry_id ASC",
            (version_id,),
        ).fetchall()
        return [self._entry_from_row(row) for row in rows]

    def get_current_entry(self, entry_id: str) -> NsiEntryVersioned | None:
        """Latest snapshot of one entry (``None`` for an empty dictionary)."""
        version = self.current_version()
        if version is None:
            return None
        return self.get_entry_at_version(entry_id, version)

    def list_current_entries(self) -> list[NsiEntryVersioned]:
        """Entries of the current version (empty list for an empty dictionary)."""
        version = self.current_version()
        if version is None:
            return []
        return self.list_entries_at_version(version)

    def list_agents_at_version(self, version_id: int) -> list[NsiEntryVersioned]:
        """Agent entries (``entry_kind == agent``) of a concrete version."""
        return [
            item
            for item in self.list_entries_at_version(version_id)
            if item.entry.entry_kind is NsiEntryKind.AGENT
        ]

    def list_groups_at_version(self, version_id: int) -> list[NsiEntryVersioned]:
        """Group entries (``entry_kind == group``) of a concrete version."""
        return [
            item
            for item in self.list_entries_at_version(version_id)
            if item.entry.entry_kind is NsiEntryKind.GROUP
        ]

    def list_current_agents(self) -> list[NsiEntryVersioned]:
        """Agent entries of the current version."""
        version = self.current_version()
        if version is None:
            return []
        return self.list_agents_at_version(version)

    def list_current_groups(self) -> list[NsiEntryVersioned]:
        """Group entries of the current version."""
        version = self.current_version()
        if version is None:
            return []
        return self.list_groups_at_version(version)

    def _snapshot(self) -> tuple[int, dict[str, NsiEntry]]:
        version = self._require_current_version()
        entries = {
            item.entry.entry_id: item.entry for item in self.list_entries_at_version(version)
        }
        return version, entries

    # --- publishing ----------------------------------------------------------------------

    def _publish(
        self, entries: Sequence[NsiEntry], comment: str, created_at: datetime
    ) -> NsiVersion:
        """Insert a new version with a complete snapshot of ``entries`` atomically."""
        if not isinstance(comment, str):
            raise ValueError("comment must be a string")
        ordered = sorted(entries, key=lambda entry: entry.entry_id)
        ids = [entry.entry_id for entry in ordered]
        if len(set(ids)) != len(ids):
            raise NsiConflictError("duplicate entry_id in snapshot")
        names = [entry.canonical_name.casefold() for entry in ordered]
        if len(set(names)) != len(names):
            raise NsiConflictError("duplicate canonical_name in snapshot")
        for entry in ordered:
            if entry.created_at is None:
                raise ValueError(f"entry {entry.entry_id} has no created_at")
        with self._db.transaction():
            conn = self._db.connection
            cursor = conn.execute(
                "INSERT INTO nsi_versions (created_at, comment) VALUES (?, ?)",
                (created_at.isoformat(), comment),
            )
            version_id = int(cursor.lastrowid or 0)
            conn.executemany(
                """
                INSERT INTO nsi_entries_versioned (
                    version_id, entry_id, canonical_name, aliases, status, entry_kind,
                    merged_into_id, split_into_ids, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        version_id,
                        entry.entry_id,
                        entry.canonical_name,
                        json.dumps(list(entry.aliases), ensure_ascii=False),
                        entry.status.value,
                        entry.entry_kind.value,
                        entry.merged_into_id,
                        json.dumps(list(entry.split_into_ids), ensure_ascii=False),
                        entry.created_at.isoformat() if entry.created_at is not None else "",
                    )
                    for entry in ordered
                ],
            )
        return NsiVersion(version_id=version_id, created_at=created_at, comment=comment)

    def create_initial_version(
        self,
        entries: Sequence[NsiEntry],
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiVersion:
        """Publish version 1 from a list of entries (used by seeding). Fails if not empty."""
        if self.current_version() is not None:
            raise NsiConflictError("NSI dictionary already has versions")
        moment = _now(now)
        stamped = [
            entry if entry.created_at is not None else _with_created_at(entry, moment)
            for entry in entries
        ]
        return self._publish(stamped, comment, moment)

    # --- mutations (each publishes a new full snapshot) -----------------------------------

    def add_entries(
        self,
        entries: Sequence[NsiEntry],
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiVersion:
        """Publish one new version adding several entries to the current snapshot.

        Entry ids and canonical names of the new entries must not collide with the current
        snapshot or with each other (used by seeding).
        """
        moment = _now(now)
        _, current = self._snapshot()
        taken_ids = set(current)
        taken_names = {entry.canonical_name.casefold() for entry in current.values()}
        stamped: list[NsiEntry] = []
        for entry in entries:
            if entry.created_at is None:
                entry = _with_created_at(entry, moment)
            if entry.entry_id in taken_ids:
                raise NsiConflictError(f"entry_id already exists: {entry.entry_id}")
            folded = entry.canonical_name.casefold()
            if folded in taken_names:
                raise NsiConflictError(f"canonical_name already exists: {entry.canonical_name!r}")
            taken_ids.add(entry.entry_id)
            taken_names.add(folded)
            stamped.append(entry)
        return self._publish([*current.values(), *stamped], comment or "add entries", moment)

    def add_entry(
        self,
        canonical_name: str,
        aliases: Sequence[str] = (),
        *,
        entry_id: str | None = None,
        entry_kind: NsiEntryKind = NsiEntryKind.GROUP,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiEntryVersioned:
        """Add a new active entry (``entry_id`` defaults to a fresh UUIDv7)."""
        moment = _now(now)
        _, current = self._snapshot()
        new_id = entry_id if entry_id is not None else str(uuid7())
        entry = NsiEntry(
            entry_id=new_id,
            canonical_name=canonical_name,
            aliases=tuple(aliases),
            status=NsiStatus.ACTIVE,
            created_at=moment,
            entry_kind=entry_kind,
        )
        if new_id in current:
            raise NsiConflictError(f"entry_id already exists: {new_id}")
        self._ensure_name_free(current.values(), entry.canonical_name)
        snapshot = [*current.values(), entry]
        version = self._publish(snapshot, comment or f"add {new_id}", moment)
        return NsiEntryVersioned(version_id=version.version_id, entry=entry)

    def rename_entry(
        self,
        entry_id: str,
        new_name: str,
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiEntryVersioned:
        """Rename an entry (its ``entry_id`` and aliases stay unchanged)."""
        moment = _now(now)
        _, current = self._snapshot()
        record = self._require_entry(current, entry_id)
        replacement = NsiEntry(
            entry_id=record.entry_id,
            canonical_name=new_name,
            aliases=record.aliases,
            status=record.status,
            merged_into_id=record.merged_into_id,
            split_into_ids=record.split_into_ids,
            created_at=record.created_at,
            entry_kind=record.entry_kind,
        )
        if replacement.canonical_name == record.canonical_name:
            current_version_id = self._require_current_version()
            return NsiEntryVersioned(version_id=current_version_id, entry=record)
        self._ensure_name_free(
            (item for item in current.values() if item.entry_id != entry_id),
            replacement.canonical_name,
        )
        current[entry_id] = replacement
        version = self._publish(
            list(current.values()), comment or f"rename {entry_id} -> {new_name}", moment
        )
        return NsiEntryVersioned(version_id=version.version_id, entry=replacement)

    def merge_entries(
        self,
        from_id: str,
        into_id: str,
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiEntryVersioned:
        """Mark ``from_id`` as merged into ``into_id`` (chains are allowed)."""
        moment = _now(now)
        if from_id == into_id:
            raise ValueError("cannot merge an entry into itself")
        _, current = self._snapshot()
        source = self._require_entry(current, from_id)
        target = self._require_entry(current, into_id)
        if source.entry_kind is not target.entry_kind:
            raise NsiKindMismatchError(
                f"cannot merge {source.entry_kind.value} {from_id!r} into "
                f"{target.entry_kind.value} {into_id!r}: kinds must match"
            )
        replacement = NsiEntry(
            entry_id=source.entry_id,
            canonical_name=source.canonical_name,
            aliases=source.aliases,
            status=NsiStatus.MERGED,
            merged_into_id=into_id,
            split_into_ids=(),
            created_at=source.created_at,
            entry_kind=source.entry_kind,
        )
        current[from_id] = replacement
        version = self._publish(
            list(current.values()), comment or f"merge {from_id} -> {into_id}", moment
        )
        return NsiEntryVersioned(version_id=version.version_id, entry=replacement)

    def split_entry(
        self,
        entry_id: str,
        into_ids: Sequence[str],
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiEntryVersioned:
        """Mark an entry as split into several existing entries."""
        moment = _now(now)
        targets = tuple(into_ids)
        _, current = self._snapshot()
        source = self._require_entry(current, entry_id)
        for target in targets:
            target_entry = self._require_entry(current, target)
            if target_entry.entry_kind is not source.entry_kind:
                raise NsiKindMismatchError(
                    f"cannot split {source.entry_kind.value} {entry_id!r} into "
                    f"{target_entry.entry_kind.value} {target!r}: kinds must match"
                )
        replacement = NsiEntry(
            entry_id=source.entry_id,
            canonical_name=source.canonical_name,
            aliases=source.aliases,
            status=NsiStatus.SPLIT,
            merged_into_id=None,
            split_into_ids=targets,
            created_at=source.created_at,
            entry_kind=source.entry_kind,
        )
        current[entry_id] = replacement
        version = self._publish(
            list(current.values()),
            comment or f"split {entry_id} -> {', '.join(targets)}",
            moment,
        )
        return NsiEntryVersioned(version_id=version.version_id, entry=replacement)

    def deprecate_entry(
        self,
        entry_id: str,
        *,
        comment: str = "",
        now: datetime | None = None,
    ) -> NsiEntryVersioned:
        """Mark an entry as deprecated (terminal status, no redirect target)."""
        moment = _now(now)
        _, current = self._snapshot()
        source = self._require_entry(current, entry_id)
        replacement = NsiEntry(
            entry_id=source.entry_id,
            canonical_name=source.canonical_name,
            aliases=source.aliases,
            status=NsiStatus.DEPRECATED,
            merged_into_id=None,
            split_into_ids=(),
            created_at=source.created_at,
            entry_kind=source.entry_kind,
        )
        current[entry_id] = replacement
        version = self._publish(
            list(current.values()), comment or f"deprecate {entry_id}", moment
        )
        return NsiEntryVersioned(version_id=version.version_id, entry=replacement)

    # --- helpers -------------------------------------------------------------------------

    @staticmethod
    def _require_entry(current: dict[str, NsiEntry], entry_id: str) -> NsiEntry:
        record = current.get(entry_id)
        if record is None:
            raise NsiEntryNotFoundError(f"NSI entry not found: {entry_id}")
        return record

    @staticmethod
    def _ensure_name_free(others: Iterable[NsiEntry], canonical_name: str) -> None:
        wanted = canonical_name.casefold()
        for entry in others:
            if entry.canonical_name.casefold() == wanted:
                raise NsiConflictError(
                    f"canonical_name already exists: {canonical_name!r} (entry {entry.entry_id})"
                )


def _with_created_at(entry: NsiEntry, moment: datetime) -> NsiEntry:
    return NsiEntry(
        entry_id=entry.entry_id,
        canonical_name=entry.canonical_name,
        aliases=entry.aliases,
        status=entry.status,
        merged_into_id=entry.merged_into_id,
        split_into_ids=entry.split_into_ids,
        created_at=moment,
        entry_kind=entry.entry_kind,
    )
