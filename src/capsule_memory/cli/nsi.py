"""CLI for the NSI dictionary: list, history, add, rename, merge, split, deprecate, resolve.

Run as ``python -m capsule_memory.cli.nsi ...`` or via the root CLI:
``python -m capsule_memory.cli nsi ...``.
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import data_dir_option, fail, resolve_capsule_id, settings_for
from capsule_memory.index.repository import CapsuleNotFoundError, SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import (
    NsiEntryKind,
    NsiEntryVersioned,
    NsiError,
    NsiStatus,
)
from capsule_memory.nsi.store import NsiStore

nsi_app = typer.Typer(
    add_completion=False,
    help="NSI dictionary: append-only versions, entries, aliases, merges and group resolution.",
    no_args_is_help=True,
)

def _format_entry(item: NsiEntryVersioned) -> str:
    entry = item.entry
    status = entry.status.value
    if entry.status is NsiStatus.MERGED:
        detail = f" -> {entry.merged_into_id}"
    elif entry.status is NsiStatus.SPLIT:
        detail = f" -> {', '.join(entry.split_into_ids)}"
    else:
        detail = ""
    aliases = f"  aliases: {', '.join(entry.aliases)}" if entry.aliases else ""
    return (
        f"  {entry.entry_id}  [{status}]  {entry.entry_kind.value:<5}  "
        f"{entry.canonical_name}{detail}{aliases}"
    )


@nsi_app.command("list")
def list_entries(
    kind: NsiEntryKind | None = typer.Option(
        None, "--kind", help="Only entries of this kind (group or agent)"
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """List entries of the current NSI version (optionally filtered by --kind)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        version = store.current_version()
        if version is None:
            fail(
                "NSI dictionary is empty: run `uv run python scripts/seed_nsi.py` first"
            )
        header = store.get_version(version)
        entries = store.list_current_entries()
    assert header is not None
    if kind is not None:
        entries = [item for item in entries if item.entry.entry_kind is kind]
    title = (
        f"NSI version {header.version_id} ({header.created_at.isoformat()}) — "
        f"{len(entries)} entries"
    )
    if kind is not None:
        title += f" of kind {kind.value}"
    typer.echo(title + (f" — {header.comment}" if header.comment else ""))
    for item in entries:
        typer.echo(_format_entry(item))


@nsi_app.command("history")
def history(
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Show all NSI versions (append-only; old versions are never modified)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        versions = store.list_versions()
        if not versions:
            fail(
                "NSI dictionary is empty: run `uv run python scripts/seed_nsi.py` first"
            )
        for version in versions:
            count = len(store.list_entries_at_version(version.version_id))
            marker = "*" if version.version_id == versions[-1].version_id else " "
            typer.echo(
                f"{marker} v{version.version_id}  {version.created_at.isoformat()}  "
                f"{count} entries  {version.comment}"
            )


@nsi_app.command("add")
def add(
    name: str = typer.Argument(..., help="Canonical name of the new entry"),
    alias: list[str] = typer.Option(
        [], "--alias", "-a", help="Alias (repeat the option for several aliases)"
    ),
    kind: NsiEntryKind = typer.Option(
        NsiEntryKind.GROUP, "--kind", help="Entry kind: group (default) or agent"
    ),
    comment: str = typer.Option("", "--comment", help="Version comment"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Add an active entry: a group (default) or an agent (--kind agent)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        try:
            created = store.add_entry(name, alias, entry_kind=kind, comment=comment)
        except (NsiError, ValueError) as exc:
            fail(str(exc))
    entry = created.entry
    typer.echo(
        f"added {entry.entry_id}: {entry.canonical_name} [{entry.entry_kind.value}] "
        f"(aliases: {', '.join(entry.aliases) or '—'}) in NSI version {created.version_id}"
    )


@nsi_app.command("rename")
def rename(
    entry_id: str = typer.Argument(..., help="Stable entry id (does not change on rename)"),
    new_name: str = typer.Argument(..., help="New canonical name"),
    comment: str = typer.Option("", "--comment", help="Version comment"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Rename an entry; the entry_id and aliases stay unchanged."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        try:
            renamed = store.rename_entry(entry_id, new_name, comment=comment)
        except (NsiError, ValueError) as exc:
            fail(str(exc))
    typer.echo(
        f"renamed {entry_id} -> {renamed.canonical_name} in NSI version {renamed.version_id}"
    )


@nsi_app.command("merge")
def merge(
    from_id: str = typer.Argument(..., help="Entry id that is merged away"),
    into_id: str = typer.Argument(..., help="Entry id it is merged into"),
    comment: str = typer.Option("", "--comment", help="Version comment"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Merge an entry into another one (the resolver follows merged_into_id chains)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        try:
            merged = store.merge_entries(from_id, into_id, comment=comment)
        except (NsiError, ValueError) as exc:
            fail(str(exc))
    typer.echo(
        f"merged {from_id} -> {into_id} in NSI version {merged.version_id}; "
        f"status of {from_id} is now {merged.status.value}"
    )


@nsi_app.command("split")
def split(
    entry_id: str = typer.Argument(..., help="Entry id to split"),
    into: list[str] = typer.Argument(..., help="Existing entry ids it splits into"),
    comment: str = typer.Option("", "--comment", help="Version comment"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Mark an entry as split into several entries (the resolver returns the list)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        try:
            result = store.split_entry(entry_id, into, comment=comment)
        except (NsiError, ValueError) as exc:
            fail(str(exc))
    typer.echo(
        f"split {entry_id} -> {', '.join(result.entry.split_into_ids)} "
        f"in NSI version {result.version_id}"
    )


@nsi_app.command("deprecate")
def deprecate(
    entry_id: str = typer.Argument(..., help="Entry id to deprecate"),
    comment: str = typer.Option("", "--comment", help="Version comment"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Mark an entry as deprecated (terminal status without a redirect target)."""
    settings = settings_for(data_dir)
    with NsiStore.open(settings.index_db_path) as store:
        try:
            result = store.deprecate_entry(entry_id, comment=comment)
        except (NsiError, ValueError) as exc:
            fail(str(exc))
    typer.echo(
        f"deprecated {entry_id} in NSI version {result.version_id} "
        f"(status: {result.status.value})"
    )


@nsi_app.command("resolve")
def resolve(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Show how the NSI group of a capsule resolves (redirects, fallback, dangling)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved_id = resolve_capsule_id(repository, capsule_id)
        try:
            row = repository.get_capsule(resolved_id)
            group = repository.resolve_group(resolved_id)
        except (CapsuleNotFoundError, NsiError) as exc:
            fail(str(exc))
        assert row is not None
        origin = repository.capsule_group_entry_id(resolved_id)
    typer.echo(
        f"capsule {resolved_id}  nsi_version={row.nsi_version}  "
        f"IN_GROUP -> {origin or '—'}  content_status={row.content_status.value}"
    )
    typer.echo(
        f"resolved: {group.entry_id} ({group.canonical_name})  "
        f"kind={group.entry_kind.value}  status={group.status.value}  "
        f"dangling={group.dangling}  fallback_used={group.fallback_used}"
    )
    if group.redirect_chain:
        hops = "; ".join(
            f"{hop.from_id} -> {hop.to_id or '∅'} ({hop.reason})"
            for hop in group.redirect_chain
        )
        typer.echo(f"redirect chain: {hops}")
    else:
        typer.echo("redirect chain: —")
    if group.split_into_ids:
        typer.echo(f"split into: {', '.join(group.split_into_ids)}")


if __name__ == "__main__":
    nsi_app()
