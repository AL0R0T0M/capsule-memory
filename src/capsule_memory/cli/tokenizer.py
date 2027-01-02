"""CLI for the tokenizer backend (post-prototype, issue #16): status / encode / decode.

Run as ``python -m capsule_memory.cli tokenizer status`` or via the root CLI
(``capsule-memory tokenizer encode "..."``). The default backend is ``hash`` (deterministic
hash tokens); ``llama_cpp`` and ``transformers`` are opt-in real tokenizers. Chunk ANN
embeddings always stay feature-hashed (hash space); a real tokenizer only changes
``encode``/``decode``/``answer_tokens`` and capsule tokenizer metadata.
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import data_dir_option, fail, settings_for
from capsule_memory.config import Settings
from capsule_memory.core.tokenizer import (
    TokenizerBackend,
    TokenizerUnavailableError,
    create_tokenizer_backend,
)
from capsule_memory.logging import configure_logging

tokenizer_app = typer.Typer(
    add_completion=False,
    help="Tokenizer backend: status, encode and decode; hash by default, llama_cpp/"
    "transformers opt-in via settings/env.",
    no_args_is_help=True,
)


def _build(settings: Settings) -> TokenizerBackend:
    try:
        tokenizer = create_tokenizer_backend(settings)
        tokenizer.check_available()
    except (TokenizerUnavailableError, ValueError) as exc:
        fail(str(exc))
    return tokenizer


def _parse_token_ids(raw: str) -> list[int]:
    parts = raw.replace(",", " ").split()
    if not parts:
        fail("token ids must not be empty; pass comma- or space-separated integers")
    ids: list[int] = []
    for part in parts:
        try:
            token_id = int(part)
        except ValueError:
            fail(f"invalid token id: {part!r} (expected a non-negative integer)")
        if token_id < 0:
            fail(f"invalid token id: {token_id} (expected a non-negative integer)")
        ids.append(token_id)
    return ids


@tokenizer_app.command("status")
def status(data_dir: Path | None = data_dir_option()) -> None:
    """Show the configured tokenizer backend, model, vocabulary size and availability."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    tokenizer = _build(settings)
    typer.echo(f"tokenizer backend: {tokenizer.backend_name}")
    typer.echo(f"model: {tokenizer.model_name}")
    typer.echo(f"vocab_size: {tokenizer.vocab_size}")
    typer.echo("status: available")
    typer.echo("chunk_ann: hash (feature-hashed token ids; real chunk ANN is a separate issue)")


@tokenizer_app.command("encode")
def encode(
    text: str = typer.Argument(..., help="Text to encode into token ids"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Encode text with the configured tokenizer and print space-separated token ids."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    tokenizer = _build(settings)
    try:
        tokens = tokenizer.encode(text)
    except (TokenizerUnavailableError, ValueError) as exc:
        fail(str(exc))
    typer.echo(" ".join(str(token) for token in tokens))


@tokenizer_app.command("decode")
def decode(
    tokens: str = typer.Argument(..., help="Comma- or space-separated token ids"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Decode token ids with the configured tokenizer and print the text."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    tokenizer = _build(settings)
    ids = _parse_token_ids(tokens)
    try:
        decoded = tokenizer.decode(ids)
    except (TokenizerUnavailableError, ValueError) as exc:
        fail(str(exc))
    typer.echo(decoded)


if __name__ == "__main__":
    tokenizer_app()
