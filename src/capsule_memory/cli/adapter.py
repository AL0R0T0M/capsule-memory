"""CLI for the LoRA adapter bank: create, list, show, delete.

Run as ``python -m capsule_memory.cli adapter ...`` or via the root CLI
(``python -m capsule_memory.cli adapter ...``). Adapter ids may be full UUIDs or unique
prefixes. The values in the ADPT artifacts are deterministic fake hash values (Phase 3).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import typer

from capsule_memory.cli.common import (
    data_dir_option,
    fail,
    resolve_adapter_id,
    settings_for,
)
from capsule_memory.core.adapter import AdapterDtype
from capsule_memory.format.adapter import AdapterReader
from capsule_memory.format.header import FormatError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import AdapterRow
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import NsiError
from capsule_memory.runtime.adapter_bank import AdapterBank, AdapterBankError

adapter_app = typer.Typer(
    add_completion=False,
    help="LoRA adapter bank: create / list / show / delete adapter artifacts (.adpt).",
    no_args_is_help=True,
)


def _aligned_row(
    repository: SqliteIndexRepository, row: AdapterRow, *, score: float | None = None
) -> str:
    agents = repository.agents_of_adapter(row.adapter_id)
    line = (
        f"  {row.adapter_id}  {row.name:<14}  role={row.role:<16} "
        f"rank={row.rank} alpha={row.alpha:g} d_model={row.d_model} "
        f"agents={','.join(agents) or '—'}  status={row.content_status.value}"
    )
    if score is not None:
        line += f"  score={score:.4f}"
    return line


@adapter_app.command("create")
def create(
    name: str = typer.Option(..., "--name", help="Unique adapter name"),
    role: str = typer.Option(..., "--role", help="Adapter role description"),
    agent: list[str] = typer.Option(
        [], "--agent", help="NSI agent entry id (repeatable); must be an active agent"
    ),
    rank: int | None = typer.Option(None, "--rank", help="LoRA rank (default from settings)"),
    alpha: float | None = typer.Option(None, "--alpha", help="LoRA alpha (default from settings)"),
    d_model: int | None = typer.Option(
        None, "--d-model", help="Model hidden size (default from settings)"
    ),
    target_module: list[str] = typer.Option(
        [], "--target-module", help="Target module (repeatable; default from settings)"
    ),
    dtype: AdapterDtype | None = typer.Option(
        None,
        "--dtype",
        help="Element type of adapter matrices: float32, float16 or bfloat16 (Settings default).",
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Create an adapter artifact + index row (+ AGENT_USES edges for --agent)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        bank = AdapterBank.from_settings(repository, settings)
        try:
            adapter = bank.create(
                name=name,
                role=role,
                agent_ids=tuple(agent),
                rank=rank,
                alpha=alpha,
                d_model=d_model,
                target_modules=tuple(target_module) if target_module else None,
                dtype=dtype,
                now=datetime.now(UTC),
            )
        except (AdapterBankError, NsiError, ValueError) as exc:
            fail(str(exc))
        agents = repository.agents_of_adapter(adapter.adapter_id)
    path = settings.adapters_dir / f"{adapter.adapter_id}.adpt"
    typer.echo(
        f"created adapter {adapter.adapter_id}: name={adapter.name} role={adapter.role} "
        f"rank={adapter.rank} alpha={adapter.alpha:g} d_model={adapter.d_model} "
        f"target_modules={','.join(adapter.target_modules)} "
        f"agents={','.join(agents) or '—'} nsi_version={adapter.nsi_version} "
        f"dtype={adapter.dtype.value}"
    )
    typer.echo(f"file: {path} ({path.stat().st_size} B)")


@adapter_app.command("list")
def list_adapters(
    with_scores: bool = typer.Option(
        False,
        "--with-scores",
        help="Show cosine similarity scores (used with --query TEXT).",
    ),
    query: str | None = typer.Option(
        None,
        "--query",
        help="Semantic search query text: rank non-archived adapters by embedding cosine "
        "similarity (uses the configured embed_backend).",
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """List adapters ordered by name, or ranked semantically with --query TEXT."""
    settings = settings_for(data_dir)
    with SqliteIndexRepository.from_settings(settings) as repository:
        if query is not None:
            if not query.strip():
                fail("--query must be a non-empty string")
            rows = repository.list_adapters()
            if not rows:
                typer.echo("no adapters (run scripts/seed_adapters.py or `adapter create`)")
                return
            query_embedding = repository.embedder.embed(query)
            hits = repository.find_similar_adapters(
                query_embedding, len(rows), min_score=None
            )
            typer.echo(
                f"semantic search for {query!r}: {len(hits)} adapter(s) "
                f"(embedder={settings.embed_backend}, dim={repository.embedder.dim})"
            )
            for hit in hits:
                row = repository.get_adapter(hit.adapter_id)
                if row is None:  # pragma: no cover - hit came from the adapter table
                    continue
                typer.echo(_aligned_row(repository, row, score=hit.score))
            archived_count = len(rows) - len(hits)
            if archived_count:
                typer.echo(f"archived adapters skipped: {archived_count}")
            return
        rows = repository.list_adapters()
        if not rows:
            typer.echo("no adapters (run scripts/seed_adapters.py or `adapter create`)")
            return
        typer.echo(f"adapters: {len(rows)}")
        for row in rows:
            typer.echo(_aligned_row(repository, row))
        if with_scores:
            typer.echo("note: --with-scores needs --query TEXT (similarity requires a query)")


@adapter_app.command("show")
def show(
    adapter_id: str = typer.Argument(..., help="Adapter UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Show an adapter: index row, AGENT_USES edges and the ADPT artifact layout."""
    settings = settings_for(data_dir)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_adapter_id(repository, adapter_id)
        row = repository.get_adapter(resolved)
        if row is None:
            fail(f"adapter not found: {adapter_id}")
        agents = repository.agents_of_adapter(resolved)
    assert row is not None
    typer.echo(f"adapter {row.adapter_id}")
    typer.echo(f"  name: {row.name}")
    typer.echo(f"  role: {row.role}")
    typer.echo(
        f"  rank={row.rank} alpha={row.alpha:g} d_model={row.d_model} dtype={row.dtype} "
        f"scaling={row.alpha / row.rank:g}"
    )
    typer.echo(f"  target_modules: {', '.join(row.target_modules)}")
    typer.echo(f"  agents: {', '.join(agents) or '—'}")
    typer.echo(f"  content_hash: {row.content_hash}")
    typer.echo(
        f"  nsi_version: {row.nsi_version}  content_status: {row.content_status.value}  "
        f"access_count: {row.access_count}"
    )
    typer.echo(
        f"  created_at: {row.created_at.isoformat()}  "
        f"last_accessed_at: {row.last_accessed_at.isoformat()}"
    )
    file_path = row.file_path
    if file_path is None or not file_path.exists():
        fail(f"adapter artifact file not found: {file_path or row.adapter_id}")
    try:
        reader = AdapterReader.from_dict_path(settings.zstd_dict_path)
        header = reader.read_header(file_path)
        table = reader.read_chunk_table(file_path)
    except (FormatError, OSError) as exc:
        fail(f"cannot read adapter artifact {file_path}: {exc}")
    size = file_path.stat().st_size
    typer.echo(
        f"  file: {file_path} ({size} B, version={header.version}, "
        f"comp_id=0x{header.comp_id:02x})"
    )
    names = {0: "A", 1: "B"}
    for entry in table:
        typer.echo(
            f"  chunk {entry.chunk_id} ({names.get(entry.chunk_id, '?')}): "
            f"offset={entry.data_offset} comp_len={entry.compressed_len} "
            f"uncomp_len={entry.uncompressed_len} checksum={entry.checksum}"
        )


@adapter_app.command("delete")
def delete(
    adapter_id: str = typer.Argument(..., help="Adapter UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Delete an adapter: index row, AGENT_USES edges, artifact file and cache entry."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_adapter_id(repository, adapter_id)
        row = repository.get_adapter(resolved)
        if row is None:
            fail(f"adapter not found: {adapter_id}")
        bank = AdapterBank.from_settings(repository, settings)
        deleted = bank.delete(resolved)
    if not deleted:
        fail(f"adapter not found: {adapter_id}")
    typer.echo(f"deleted adapter {resolved} ({row.name}); AGENT_USES edges and file removed")


if __name__ == "__main__":
    adapter_app()
