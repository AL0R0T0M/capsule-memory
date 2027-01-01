"""CLI for the answer-generation LLM backend: ``status`` and ``generate`` smoke.

Run as ``python -m capsule_memory.cli llm status`` or via the root CLI
(``python -m capsule_memory.cli llm generate "..."``). The default backend is ``fake``
(deterministic). ``llm_backend="ollama"`` selects Ollama, ``llama_cpp`` loads a local GGUF,
and ``opencode_go`` uses the OpenCode Go OpenAI-compatible gateway.
"""

from __future__ import annotations

from pathlib import Path

import typer

from capsule_memory.cli.common import data_dir_option, fail, settings_for
from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.llm import create_llm_backend

llm_app = typer.Typer(
    add_completion=False,
    help="LLM answer backend: status (availability) and generate (direct smoke); "
    "fake by default, Ollama/llama_cpp/opencode_go opt-in via settings/env.",
    no_args_is_help=True,
)


@llm_app.command("status")
def status(data_dir: Path | None = data_dir_option()) -> None:
    """Check that the configured LLM backend and model are available."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    try:
        backend = create_llm_backend(settings)
        backend.check_available()
    except (LLMUnavailableError, ValueError) as exc:
        fail(str(exc))
    typer.echo(f"llm backend: {backend.backend_name}")
    typer.echo(f"model: {backend.model_name}")
    if backend.backend_name == "ollama":
        typer.echo(f"base_url: {settings.llm_base_url}")
    typer.echo("status: available")


@llm_app.command("generate")
def generate(
    text: str = typer.Argument(..., help="Prompt text to send to the configured backend"),
    data_dir: Path | None = data_dir_option(),
) -> None:
    """Generate one answer directly through the configured backend (no TurnExecutor)."""
    settings = settings_for(data_dir)
    configure_logging(level=settings.log_level, json=settings.log_json)
    try:
        backend = create_llm_backend(settings)
        backend.check_available()
        answer = backend.generate(text)
    except (LLMUnavailableError, ValueError) as exc:
        fail(str(exc))
    typer.echo(answer)


if __name__ == "__main__":
    llm_app()
