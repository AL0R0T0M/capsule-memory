"""Idempotent NSI seeding from ``config/nsi_seed.yaml``.

The seed file is only a bootstrap: after the first load the database is the source of
truth. Re-running the seed is a no-op when the current snapshot already contains every seed
``entry_id``; otherwise one new version is published that adds only the missing entries
(existing entries, including renamed/merged ones, are never overwritten).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from capsule_memory.nsi.models import (
    DEFAULT_GROUP_ID,
    NsiEntry,
    NsiEntryKind,
    NsiSeedError,
    NsiVersion,
)
from capsule_memory.nsi.store import NsiStore


@dataclass(frozen=True, slots=True)
class SeedSpec:
    """One entry declaration from the seed file."""

    entry_id: str
    canonical_name: str
    aliases: tuple[str, ...] = ()
    entry_kind: NsiEntryKind = NsiEntryKind.GROUP


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Outcome of a seeding run."""

    version: NsiVersion
    created_version: bool
    added_entry_ids: tuple[str, ...]


def load_seed_file(path: Path) -> tuple[str, tuple[SeedSpec, ...]]:
    """Parse and validate the YAML seed file. Returns ``(comment, specs)``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise NsiSeedError(f"cannot read NSI seed file {path}: {exc}") from exc
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise NsiSeedError(f"invalid YAML in NSI seed file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise NsiSeedError("NSI seed file must be a mapping with an 'entries' list")
    comment_raw = raw.get("comment", "NSI seed")
    if not isinstance(comment_raw, str):
        raise NsiSeedError("seed 'comment' must be a string")
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list) or not entries_raw:
        raise NsiSeedError("NSI seed file must contain a non-empty 'entries' list")

    specs: list[SeedSpec] = []
    for index, item in enumerate(entries_raw):
        if not isinstance(item, dict):
            raise NsiSeedError(f"seed entry #{index} must be a mapping")
        entry_id = item.get("entry_id")
        canonical_name = item.get("canonical_name")
        aliases_raw = item.get("aliases", [])
        kind_raw = item.get("kind", NsiEntryKind.GROUP.value)
        try:
            entry_kind = NsiEntryKind(kind_raw)
        except ValueError as exc:
            raise NsiSeedError(
                f"seed entry #{index}: 'kind' must be 'group' or 'agent', got {kind_raw!r}"
            ) from exc
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise NsiSeedError(f"seed entry #{index}: 'entry_id' must be a non-empty string")
        if not isinstance(canonical_name, str) or not canonical_name.strip():
            raise NsiSeedError(f"seed entry #{index}: 'canonical_name' must be a non-empty string")
        if not isinstance(aliases_raw, list) or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases_raw
        ):
            raise NsiSeedError(
                f"seed entry #{index}: 'aliases' must be a list of non-empty strings"
            )
        specs.append(
            SeedSpec(
                entry_id=entry_id.strip(),
                canonical_name=canonical_name.strip(),
                aliases=tuple(alias.strip() for alias in aliases_raw),
                entry_kind=entry_kind,
            )
        )

    ids = [spec.entry_id for spec in specs]
    if len(set(ids)) != len(ids):
        raise NsiSeedError("seed contains duplicate entry_id values")
    names = [spec.canonical_name.casefold() for spec in specs]
    if len(set(names)) != len(names):
        raise NsiSeedError("seed contains duplicate canonical_name values")
    if DEFAULT_GROUP_ID not in ids:
        raise NsiSeedError(f"seed must contain the mandatory default group {DEFAULT_GROUP_ID!r}")
    misc = next(spec for spec in specs if spec.entry_id == DEFAULT_GROUP_ID)
    if misc.entry_kind is not NsiEntryKind.GROUP:
        raise NsiSeedError(f"the mandatory default group {DEFAULT_GROUP_ID!r} must be a group")
    return comment_raw, tuple(specs)


def seed_nsi(
    store: NsiStore, seed_path: Path, *, now: datetime | None = None
) -> SeedResult:
    """Apply the seed file to ``store`` idempotently (see module docstring)."""
    comment, specs = load_seed_file(seed_path)
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")

    current_version = store.current_version()
    if current_version is None:
        entries = [
            NsiEntry(
                entry_id=spec.entry_id,
                canonical_name=spec.canonical_name,
                aliases=spec.aliases,
                created_at=moment,
                entry_kind=spec.entry_kind,
            )
            for spec in specs
        ]
        version = store.create_initial_version(entries, comment=comment, now=moment)
        return SeedResult(
            version=version,
            created_version=True,
            added_entry_ids=tuple(entry.entry_id for entry in entries),
        )

    existing = store.list_current_entries()
    present_ids = {item.entry.entry_id for item in existing}
    missing = [spec for spec in specs if spec.entry_id not in present_ids]
    if not missing:
        existing_version = store.get_version(current_version)
        if existing_version is None:  # pragma: no cover - read from the same table
            raise NsiSeedError(f"NSI version {current_version} disappeared")
        return SeedResult(
            version=existing_version, created_version=False, added_entry_ids=()
        )

    new_entries = [
        NsiEntry(
            entry_id=spec.entry_id,
            canonical_name=spec.canonical_name,
            aliases=spec.aliases,
            created_at=moment,
            entry_kind=spec.entry_kind,
        )
        for spec in missing
    ]
    added_ids = tuple(entry.entry_id for entry in new_entries)
    new_version = store.add_entries(
        new_entries, comment=f"seed: add {', '.join(added_ids)}", now=moment
    )
    return SeedResult(version=new_version, created_version=True, added_entry_ids=added_ids)
