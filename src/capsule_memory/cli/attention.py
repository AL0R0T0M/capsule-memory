"""CLI for the attention provider (post-prototype, issue #14): ``attention status``.

The default backend is ``proxy`` (deterministic access proxy for ``attention_ema``).
``transformers`` is an opt-in local attention provider (requires the optional
``transformers`` extra and a matching ``tokenizer_backend="transformers"``). API models
(``opencode_go``, ``ollama``) do not expose attention and stay on the proxy.
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import data_dir_option, fail, settings_for
from capsule_memory.config import Settings
from capsule_memory.core.attention import (
    AttentionProvider,
    AttentionUnavailableError,
    create_attention_provider,
)
from capsule_memory.logging import configure_logging

attention_app = typer.Typer(
    add_completion=False,
    help="Attention provider for attention_ema: status; proxy by default, transformers "
    "opt-in (local models only; API models stay on proxy).",
    no_args_is_help=True,
)


def _build(settings: Settings) -> AttentionProvider:
    try:
        provider = create_attention_provider(settings)
        provider.check_available()
    except (AttentionUnavailableError, ValueError) as exc:
        fail(str(exc))
    return provider


@attention_app.command("status")
def status(data_dir: Path | None = data_dir_option()) -> None:
    """Show the configured attention backend, model and availability."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    provider = _build(settings)
    typer.echo(f"attention backend: {provider.backend_name}")
    typer.echo(f"model: {provider.model_name}")
    typer.echo("status: available")
    typer.echo("api_models: proxy (opencode_go and ollama do not expose attention)")


if __name__ == "__main__":
    attention_app()
