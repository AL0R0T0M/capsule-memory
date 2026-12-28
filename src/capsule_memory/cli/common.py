"""Shared helpers for CLI commands (settings, id prefix resolution, error exit)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NoReturn
from uuid import UUID

import typer

from capsule_memory.config import Settings
from capsule_memory.index.repository import IndexRepository

DATA_DIR_HELP = "Directory with index.db and capsules/ (default: CAPSULE_MEMORY_DATA_DIR or ./data)"


def settings_for(data_dir: Path | None) -> Settings:
    """Settings from the environment/.env, optionally overriding ``data_dir``."""
    if data_dir is None:
        return Settings()
    return Settings(data_dir=data_dir)


def data_dir_option() -> Any:
    """Fresh ``--data-dir`` option for each CLI command (Typer returns an OptionInfo)."""
    return typer.Option(None, "--data-dir", help=DATA_DIR_HELP)


def fail(message: str, *, code: int = 1) -> NoReturn:
    """Print an error to stderr and exit with a non-zero code."""
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=code)


def resolve_capsule_id(repository: IndexRepository, token: str) -> UUID:
    """Accept a full capsule UUID or a unique prefix of one."""
    try:
        return UUID(token)
    except ValueError:
        pass
    prefix = token.strip().lower()
    if not prefix:
        fail("capsule id must not be empty")
    matches = [
        row.capsule_id
        for row in repository.list_capsules()
        if str(row.capsule_id).startswith(prefix)
    ]
    if not matches:
        fail(f"capsule not found: {token}")
    if len(matches) > 1:
        fail(f"ambiguous capsule id prefix {token!r}: {len(matches)} capsules match")
    return matches[0]


def resolve_adapter_id(repository: IndexRepository, token: str) -> UUID:
    """Accept a full adapter UUID or a unique prefix of one."""
    try:
        return UUID(token)
    except ValueError:
        pass
    prefix = token.strip().lower()
    if not prefix:
        fail("adapter id must not be empty")
    matches = [
        row.adapter_id
        for row in repository.list_adapters()
        if str(row.adapter_id).startswith(prefix)
    ]
    if not matches:
        fail(f"adapter not found: {token}")
    if len(matches) > 1:
        fail(f"ambiguous adapter id prefix {token!r}: {len(matches)} adapters match")
    return matches[0]


def short_capsule(capsule_id: UUID) -> str:
    """Compact capsule label for tables (first 8 hex characters)."""
    return str(capsule_id)[:8]
