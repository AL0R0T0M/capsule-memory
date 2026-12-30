"""CLI for capsule + adapter content-status GC: run, mark-stale, archive, restore,
adapter GC commands and checked delete-capsule.

Run as ``python -m capsule_memory.cli.gc ...`` or via the root CLI:
``python -m capsule_memory.cli gc ...``.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import typer

from capsule_memory.cli.common import (
    data_dir_option,
    fail,
    resolve_adapter_id,
    resolve_capsule_id,
    settings_for,
)
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import (
    CapsuleNotFoundError,
    GcAdapterNotFoundError,
    GcError,
    GcReport,
)
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging

gc_app = typer.Typer(
    add_completion=False,
    help="Content-status GC: capsules and adapters (TTL active->stale, explicit "
    "archive/restore) and checked delete-capsule "
    "(dangling/archive/archive_transitive/strict cascade).",
    no_args_is_help=True,
)


class CascadeChoice(StrEnum):
    """PROVENANCE cascade modes accepted by ``gc delete-capsule --cascade``."""

    DANGLING = "dangling"
    ARCHIVE = "archive"
    ARCHIVE_TRANSITIVE = "archive_transitive"
    STRICT = "strict"


def _print_transitions(report: GcReport) -> None:
    for transition in report.transitions:
        typer.echo(
            f"  {transition.capsule_id}: {transition.from_status.value} -> "
            f"{transition.to_status.value} ({transition.reason})"
        )
    for adapter_transition in report.adapter_transitions:
        typer.echo(
            f"  adapter {adapter_transition.adapter_id}: "
            f"{adapter_transition.from_status.value} -> "
            f"{adapter_transition.to_status.value} ({adapter_transition.reason})"
        )


@gc_app.command("run")
def run(data_dir: Path | None = data_dir_option()) -> None:
    """Mark TTL-expired active capsules AND adapters as stale (never archives automatically)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        gc = GarbageCollector.from_settings(repository, settings)
        report = gc.run()
    typer.echo(
        f"gc run: scanned {report.scanned} active capsule(s), "
        f"marked stale {len(report.marked_stale)}; "
        f"scanned {report.adapters_scanned} active adapter(s), "
        f"marked stale {len(report.adapters_marked_stale)} "
        f"(stale_after_days={gc.stale_after_days:g}, "
        f"adapter_stale_after_days={gc.adapter_stale_after_days:g})"
    )
    _print_transitions(report)


# --- capsules ------------------------------------------------------------------------------


@gc_app.command("mark-stale")
def mark_stale(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly move an active capsule to stale."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.mark_stale(resolved)
        except (CapsuleNotFoundError, GcError) as exc:
            fail(str(exc))
    if report.transitions:
        typer.echo(f"capsule {resolved} marked stale")
        _print_transitions(report)
    else:
        typer.echo(f"capsule {resolved} is already stale (no change)")


@gc_app.command("archive")
def archive(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly archive a capsule; incoming PROVENANCE edges become dangling on the fly."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.archive(resolved)
        except (CapsuleNotFoundError, GcError) as exc:
            fail(str(exc))
        dependent_ids = set(repository.capsules_with_dangling_provenance())
    if report.transitions:
        typer.echo(f"capsule {resolved} archived; no cascade to derived capsules")
        _print_transitions(report)
    else:
        typer.echo(f"capsule {resolved} is already archived (no change)")
    if dependent_ids:
        typer.echo(
            f"capsules with dangling provenance now: {len(dependent_ids)} "
            f"({', '.join(sorted(dependent_ids))})"
        )
    else:
        typer.echo("capsules with dangling provenance now: 0")


@gc_app.command("restore")
def restore(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly restore an archived capsule to active (refreshes its TTL anchor)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.restore(resolved)
        except (CapsuleNotFoundError, GcError) as exc:
            fail(str(exc))
        dangling_left = repository.capsules_with_dangling_provenance()
    typer.echo(f"capsule {resolved} restored to active")
    _print_transitions(report)
    typer.echo(f"capsules with dangling provenance now: {len(dangling_left)}")


@gc_app.command("delete-capsule")
def delete_capsule(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    cascade: CascadeChoice = typer.Option(
        CascadeChoice.DANGLING,
        "--cascade",
        help="PROVENANCE cascade: dangling (block on live dependents), archive "
        "(archive direct active/stale dependents, then delete), archive_transitive "
        "(archive all reachable active/stale dependents, then delete), strict "
        "(block on any live reachable dependent).",
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Delete a capsule; --cascade controls what happens to PROVENANCE dependents."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            archived = gc.delete_capsule(resolved, cascade=cascade.value)
        except (CapsuleNotFoundError, GcError) as exc:
            fail(str(exc))
    typer.echo(
        f"deleted capsule {resolved}: row, chunks, touching edges, .capsule and KV "
        "checkpoint files removed (archived PROVENANCE edges stay dangling)"
    )
    if cascade is CascadeChoice.ARCHIVE:
        if archived:
            typer.echo(
                f"cascade archive: archived {len(archived)} direct dependent(s): "
                f"{', '.join(str(item) for item in archived)}"
            )
        else:
            typer.echo("cascade archive: no direct dependents archived")
    elif cascade is CascadeChoice.ARCHIVE_TRANSITIVE:
        if archived:
            typer.echo(
                f"cascade archive_transitive: archived {len(archived)} transitive "
                f"dependent(s): {', '.join(str(item) for item in archived)}"
            )
        else:
            typer.echo("cascade archive_transitive: no transitive dependents archived")


# --- adapters (Phase 4) --------------------------------------------------------------------


@gc_app.command("mark-adapter-stale")
def mark_adapter_stale(
    adapter_id: str = typer.Argument(..., help="Adapter UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly move an active adapter to stale."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_adapter_id(repository, adapter_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.mark_adapter_stale(resolved)
        except (GcAdapterNotFoundError, GcError) as exc:
            fail(str(exc))
    if report.adapter_transitions:
        typer.echo(f"adapter {resolved} marked stale")
        _print_transitions(report)
    else:
        typer.echo(f"adapter {resolved} is already stale (no change)")


@gc_app.command("archive-adapter")
def archive_adapter(
    adapter_id: str = typer.Argument(..., help="Adapter UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly archive an adapter (agent routing skips it, explicit requests fail)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_adapter_id(repository, adapter_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.archive_adapter(resolved)
        except (GcAdapterNotFoundError, GcError) as exc:
            fail(str(exc))
    if report.adapter_transitions:
        typer.echo(
            f"adapter {resolved} archived; agent routing skips it, explicit requests fail"
        )
        _print_transitions(report)
    else:
        typer.echo(f"adapter {resolved} is already archived (no change)")


@gc_app.command("restore-adapter")
def restore_adapter(
    adapter_id: str = typer.Argument(..., help="Adapter UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Explicitly restore an archived adapter to active (refreshes its TTL anchor)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_adapter_id(repository, adapter_id)
        gc = GarbageCollector.from_settings(repository, settings)
        try:
            report = gc.restore_adapter(resolved)
        except (GcAdapterNotFoundError, GcError) as exc:
            fail(str(exc))
    typer.echo(f"adapter {resolved} restored to active")
    _print_transitions(report)


if __name__ == "__main__":
    gc_app()
