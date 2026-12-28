"""CLI for embedding maintenance (Phase 6): rebuild capsule / chunk / adapter vectors.

Run as ``python -m capsule_memory.cli.embedding rebuild ...`` or via the root CLI
(``capsule-memory embedding rebuild ...``). Rebuilds only vectors whose BLOB is NULL or
of a wrong dimension for the current backend (capsules/adapters: ``embedder.dim``,
chunks: hash space ``embedding_dim``). A repeated run is a strict no-op (all counters 0).
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import data_dir_option, fail, settings_for
from capsule_memory.core.embedding import EmbedderUnavailableError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging

embedding_app = typer.Typer(
    add_completion=False,
    help="Embedding maintenance: rebuild capsule/chunk/adapter vectors after changing "
    "embed_backend or embedding_dim.",
    no_args_is_help=True,
)


@embedding_app.callback()
def _embedding_callback() -> None:
    """Embedding maintenance commands (``rebuild``)."""


def _select_scopes(
    *, capsules_only: bool, chunks_only: bool, adapters_only: bool, all_scopes: bool
) -> tuple[bool, bool, bool]:
    selected = [
        name
        for name, flag in (
            ("--capsules-only", capsules_only),
            ("--chunks-only", chunks_only),
            ("--adapters-only", adapters_only),
            ("--all", all_scopes),
        )
        if flag
    ]
    if len(selected) > 1:
        fail(f"choose only one scope flag, got: {', '.join(selected)}")
    if not selected or all_scopes:
        return True, True, True
    if capsules_only:
        return True, False, False
    if chunks_only:
        return False, True, False
    return False, False, True


@embedding_app.command("rebuild")
def rebuild(
    capsules_only: bool = typer.Option(
        False, "--capsules-only", help="Rebuild only capsule embeddings (text space)."
    ),
    chunks_only: bool = typer.Option(
        False, "--chunks-only", help="Rebuild only chunk embeddings (hash space)."
    ),
    adapters_only: bool = typer.Option(
        False, "--adapters-only", help="Rebuild only adapter embeddings (text space)."
    ),
    all_scopes: bool = typer.Option(
        False, "--all", help="Rebuild all scopes (default when no flag is given)."
    ),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Rebuild embeddings with NULL or wrong-dimension BLOB; repeated runs are no-ops."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    capsules, chunks, adapters = _select_scopes(
        capsules_only=capsules_only,
        chunks_only=chunks_only,
        adapters_only=adapters_only,
        all_scopes=all_scopes,
    )
    scope = ",".join(
        name
        for name, enabled in (
            ("capsules", capsules),
            ("chunks", chunks),
            ("adapters", adapters),
        )
        if enabled
    )
    try:
        with SqliteIndexRepository.from_settings(settings) as repository:
            report = repository.rebuild_embeddings(
                capsules=capsules, chunks=chunks, adapters=adapters
            )
    except EmbedderUnavailableError as exc:
        fail(str(exc))
    typer.echo(
        f"embedding rebuild ({scope}): capsules={report.capsules_rebuilt} "
        f"(skipped {report.capsules_skipped}), chunks={report.chunks_rebuilt} "
        f"(skipped {report.chunks_skipped}), adapters={report.adapters_rebuilt} "
        f"(skipped {report.adapters_skipped})"
    )
    if not (
        report.capsules_rebuilt
        or report.chunks_rebuilt
        or report.adapters_rebuilt
        or report.capsules_skipped
        or report.chunks_skipped
        or report.adapters_skipped
    ):
        typer.echo("nothing to rebuild (selected scope already matches expected dims)")


if __name__ == "__main__":
    embedding_app()
