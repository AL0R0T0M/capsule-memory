"""Idempotent seeding of the adapter bank from ``config/adapter_seed.yaml``.

Like the NSI seed: the file is only a bootstrap. An adapter whose ``name`` already exists
in the ``adapters`` table is skipped (never overwritten); missing ones are created through
:class:`AdapterBank` (which validates the agents against the seeded NSI dictionary and
writes the ``AGENT_USES`` edges). The NSI dictionary must be seeded first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from capsule_memory.core.adapter import Adapter
from capsule_memory.runtime.adapter_bank import AdapterBank, AdapterBankError


class AdapterSeedError(AdapterBankError):
    """The adapter seed file is missing or malformed."""


@dataclass(frozen=True, slots=True)
class AdapterSeedSpec:
    """One adapter declaration from the seed file (``None`` -> bank defaults)."""

    name: str
    role: str
    agents: tuple[str, ...] = ()
    rank: int | None = None
    alpha: float | None = None
    d_model: int | None = None
    target_modules: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class AdapterSeedResult:
    """Outcome of an adapter seeding run."""

    created: tuple[Adapter, ...]
    skipped: tuple[str, ...]

    @property
    def created_names(self) -> tuple[str, ...]:
        """Names of the newly created adapters."""
        return tuple(adapter.name for adapter in self.created)


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterSeedError(f"{field} must be a non-empty string")
    return value.strip()


def _optional_positive_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AdapterSeedError(f"{field} must be an integer >= 1")
    return value


def _optional_positive_number(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise AdapterSeedError(f"{field} must be a number > 0")
    return float(value)


def _str_list(value: object, field: str, *, allow_none: bool) -> tuple[str, ...] | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise AdapterSeedError(f"{field} must be a non-empty list of non-empty strings")
    items = tuple(item.strip() for item in value)
    if len(set(items)) != len(items):
        raise AdapterSeedError(f"{field} must not contain duplicates")
    return items


def load_adapter_seed_file(path: Path) -> tuple[str, tuple[AdapterSeedSpec, ...]]:
    """Parse and validate the YAML adapter seed file. Returns ``(comment, specs)``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdapterSeedError(f"cannot read adapter seed file {path}: {exc}") from exc
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise AdapterSeedError(f"invalid YAML in adapter seed file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AdapterSeedError("adapter seed file must be a mapping with an 'adapters' list")
    comment_raw = raw.get("comment", "adapter seed")
    if not isinstance(comment_raw, str):
        raise AdapterSeedError("adapter seed 'comment' must be a string")
    adapters_raw = raw.get("adapters")
    if not isinstance(adapters_raw, list) or not adapters_raw:
        raise AdapterSeedError("adapter seed file must contain a non-empty 'adapters' list")

    specs: list[AdapterSeedSpec] = []
    for index, item in enumerate(adapters_raw):
        if not isinstance(item, dict):
            raise AdapterSeedError(f"adapter seed entry #{index} must be a mapping")
        name = _require_text(item.get("name"), f"adapter seed entry #{index}: 'name'")
        role = _require_text(item.get("role"), f"adapter seed entry #{index}: 'role'")
        agents_raw = item.get("agents", [])
        if not isinstance(agents_raw, list):
            raise AdapterSeedError(f"adapter seed entry #{index}: 'agents' must be a list")
        agents = tuple(
            _require_text(agent, f"adapter seed entry #{index}: 'agents' item")
            for agent in agents_raw
        )
        target_modules = _str_list(
            item.get("target_modules"), f"adapter seed entry #{index}: 'target_modules'",
            allow_none=True,
        )
        specs.append(
            AdapterSeedSpec(
                name=name,
                role=role,
                agents=agents,
                rank=_optional_positive_int(
                    item.get("rank"), f"adapter seed entry #{index}: 'rank'"
                ),
                alpha=_optional_positive_number(
                    item.get("alpha"), f"adapter seed entry #{index}: 'alpha'"
                ),
                d_model=_optional_positive_int(
                    item.get("d_model"), f"adapter seed entry #{index}: 'd_model'"
                ),
                target_modules=target_modules,
            )
        )
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise AdapterSeedError("adapter seed contains duplicate names")
    return comment_raw, tuple(specs)


def seed_adapters(
    bank: AdapterBank, seed_path: Path, *, now: datetime | None = None
) -> AdapterSeedResult:
    """Create missing seed adapters through ``bank``; existing names are skipped."""
    _, specs = load_adapter_seed_file(seed_path)
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    created: list[Adapter] = []
    skipped: list[str] = []
    for spec in specs:
        if bank.repository.get_adapter_by_name(spec.name) is not None:
            skipped.append(spec.name)
            continue
        adapter = bank.create(
            name=spec.name,
            role=spec.role,
            agent_ids=spec.agents,
            rank=spec.rank,
            alpha=spec.alpha,
            d_model=spec.d_model,
            target_modules=spec.target_modules,
            now=moment,
        )
        created.append(adapter)
    return AdapterSeedResult(created=tuple(created), skipped=tuple(skipped))
