"""CLI for KV checkpoints: create, show, delete-chunk, delete.

Run as ``python -m capsule_memory.cli.kv ...`` or via the root CLI:
``python -m capsule_memory.cli kv ...``. One ``.kvpt`` file per (capsule, chunk):
``<data_dir>/kv/<capsule_id>.<chunk_id>.kvpt``; the index column
``chunks.kv_checkpoint_path`` is the source of truth for the link. Layer values are
deterministic fake matrices (fake KV prefill) for KVPT v1; ``kv create`` writes v1 fake
checkpoints, while ``kv show`` also displays KVPT v2 real-state checkpoints (``2.0.0.dev0``).
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import (
    data_dir_option,
    fail,
    resolve_capsule_id,
    settings_for,
)
from capsule_memory.core.kv_checkpoint import KvCheckpointDtype
from capsule_memory.format.header import FormatError
from capsule_memory.format.kv_checkpoint import KV_VERSION_V2, KvCheckpointReader
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import (
    KvCheckpointBank,
    KvCheckpointBankError,
)

kv_app = typer.Typer(
    add_completion=False,
    help=(
        "KV checkpoints (.kvpt): create / show / delete-chunk per (capsule, chunk); "
        "delete per capsule."
    ),
    no_args_is_help=True,
)


@kv_app.command("create")
def create(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    chunk_id: int = typer.Argument(..., help="Chunk id inside the capsule"),
    dtype: KvCheckpointDtype | None = typer.Option(
        None,
        "--dtype",
        help="Element type of layer matrices: float32, float16 or bfloat16 (Settings default).",
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Create a fake KV checkpoint for one chunk (writes .kvpt + links the chunk)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        row = repository.get_capsule(resolved)
        if row is None:
            fail(f"capsule not found: {capsule_id}")
        assert row is not None
        bank = KvCheckpointBank.from_settings(repository, settings)
        if bank.exists(resolved, chunk_id) and bank.path_for(resolved, chunk_id).exists():
            fail(
                f"kv checkpoint already exists for capsule {resolved} chunk {chunk_id} "
                "(delete it first)"
            )
        if row.file_path is None or not row.file_path.exists():
            fail(f"capsule file not found: {row.file_path or resolved}")
        try:
            reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
            table = reader.read_chunk_table(row.file_path)
        except (FormatError, OSError) as exc:
            fail(f"cannot read capsule file {row.file_path}: {exc}")
        entry = next((item for item in table if item.chunk_id == chunk_id), None)
        if entry is None:
            available = ", ".join(str(item.chunk_id) for item in table) or "—"
            fail(f"chunk {chunk_id} not found in capsule {resolved} (chunks: {available})")
        assert entry is not None
        try:
            checkpoint = bank.create(
                resolved, chunk_id, entry.token_range, dtype=dtype
            )
        except (KvCheckpointBankError, FormatError, OSError, ValueError) as exc:
            fail(str(exc))
        path = bank.path_for(resolved, chunk_id)
    meta = checkpoint.meta
    typer.echo(
        f"created kv checkpoint {meta.checkpoint_id}: capsule={meta.capsule_id} "
        f"chunk={meta.chunk_id} tokens=[{meta.token_range.start},{meta.token_range.end}) "
        f"n_layers={meta.n_layers} n_heads={meta.n_heads} d_kv={meta.d_kv} "
        f"dtype={meta.dtype.value}"
    )
    typer.echo(f"file: {path} ({path.stat().st_size} B)")


@kv_app.command("show")
def show(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    chunk_id: int = typer.Argument(..., help="Chunk id inside the capsule"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Show the index link, KVPT header/meta and the layer table of a chunk checkpoint."""
    settings = settings_for(data_dir)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        if repository.get_capsule(resolved) is None:
            fail(f"capsule not found: {capsule_id}")
        path = repository.kv_checkpoint_path(resolved, chunk_id)
        if path is None:
            fail(f"no kv checkpoint for capsule {resolved} chunk {chunk_id}")
        assert path is not None
        link = repository.store.get_chunk_kv_checkpoint(resolved, chunk_id)
    if not path.exists():
        fail(
            f"kv checkpoint file is missing: {path} "
            "(run `kv create` to rebuild it)"
        )
    reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
    try:
        header = reader.read_header(path)
    except (FormatError, OSError) as exc:
        fail(f"cannot read kv checkpoint {path}: {exc}")
    size = path.stat().st_size
    if header.version == KV_VERSION_V2:
        try:
            state_meta = reader.read_state_meta(path)
            state_table = reader.read_chunk_table(path)
        except (FormatError, OSError) as exc:
            fail(f"cannot read kv checkpoint {path}: {exc}")
        linked = (
            f"  linked_at: {link[1].isoformat()}" if link is not None else ""
        )
        typer.echo(f"kv checkpoint {state_meta.checkpoint_id} (real state, KVPT v2)")
        typer.echo(
            f"  capsule: {state_meta.capsule_id}  chunk: {state_meta.chunk_id}  "
            f"tokens: [{state_meta.token_range.start},{state_meta.token_range.end}) "
            f"({state_meta.token_range.length} tokens)"
        )
        typer.echo(f"  model_fingerprint: {state_meta.model_fingerprint}")
        typer.echo(
            f"  n_ctx={state_meta.n_ctx}  rope_theta={state_meta.rope_theta}  "
            f"tokenizer_id={state_meta.tokenizer_id}  dtype={state_meta.dtype.value}"
        )
        typer.echo(
            f"  prefix_token_count={state_meta.prefix_token_count}  "
            f"prefix_sha256={state_meta.prefix_sha256}"
        )
        typer.echo(f"  state_sha256: {state_meta.state_sha256}")
        typer.echo(f"  content_hash: {state_meta.content_hash}")
        typer.echo(
            f"  created_at: {state_meta.created_at.isoformat()}{linked}"
        )
        typer.echo(
            f"  file: {path} ({size} B, version={header.version}, "
            f"comp_id=0x{header.comp_id:02x})"
        )
        for entry in state_table:
            typer.echo(
                f"  state frame {entry.chunk_id}: offset={entry.data_offset} "
                f"comp_len={entry.compressed_len} uncomp_len={entry.uncompressed_len} "
                f"checksum={entry.checksum}"
            )
        return
    try:
        meta = reader.read_meta(path)
        table = reader.read_chunk_table(path)
    except (FormatError, OSError) as exc:
        fail(f"cannot read kv checkpoint {path}: {exc}")
    typer.echo(f"kv checkpoint {meta.checkpoint_id}")
    typer.echo(
        f"  capsule: {meta.capsule_id}  chunk: {meta.chunk_id}  "
        f"tokens: [{meta.token_range.start},{meta.token_range.end}) "
        f"({meta.token_range.length} tokens)"
    )
    typer.echo(
        f"  n_layers={meta.n_layers} n_heads={meta.n_heads} d_kv={meta.d_kv} "
        f"dtype={meta.dtype.value}"
    )
    typer.echo(f"  content_hash: {meta.content_hash}")
    typer.echo(
        f"  created_at: {meta.created_at.isoformat()}"
        + (f"  linked_at: {link[1].isoformat()}" if link is not None else "")
    )
    typer.echo(
        f"  file: {path} ({size} B, version={header.version}, "
        f"comp_id=0x{header.comp_id:02x})"
    )
    for entry in table:
        typer.echo(
            f"  layer {entry.chunk_id}: offset={entry.data_offset} "
            f"comp_len={entry.compressed_len} uncomp_len={entry.uncompressed_len} "
            f"checksum={entry.checksum}"
        )


@kv_app.command("delete")
def delete(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Delete ALL KV checkpoints of a capsule (index links + .kvpt files)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        if repository.get_capsule(resolved) is None:
            fail(f"capsule not found: {capsule_id}")
        bank = KvCheckpointBank.from_settings(repository, settings)
        removed = bank.delete(resolved)
    if removed:
        typer.echo(f"deleted {removed} kv checkpoint(s) for capsule {resolved}")
    else:
        typer.echo(f"no kv checkpoints for capsule {resolved} (nothing to delete)")


@kv_app.command("delete-chunk")
def delete_chunk(
    capsule_id: str = typer.Argument(..., help="Capsule UUID or a unique prefix of it"),
    chunk_id: int = typer.Argument(..., help="Chunk id inside the capsule"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Delete ONE chunk's KV checkpoint (index link + .kvpt file), leaving others."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    with SqliteIndexRepository.from_settings(settings) as repository:
        resolved = resolve_capsule_id(repository, capsule_id)
        if repository.get_capsule(resolved) is None:
            fail(f"capsule not found: {capsule_id}")
        bank = KvCheckpointBank.from_settings(repository, settings)
        # bank.delete never reads the .kvpt file, so a missing or corrupt
        # artifact is cleaned up the same way as a healthy one.
        removed = bank.delete(resolved, chunk_id)
    if removed:
        typer.echo(f"deleted kv checkpoint for capsule {resolved} chunk {chunk_id}")
    else:
        typer.echo(
            f"no kv checkpoint for capsule {resolved} chunk {chunk_id} (nothing to delete)"
        )


if __name__ == "__main__":
    kv_app()
