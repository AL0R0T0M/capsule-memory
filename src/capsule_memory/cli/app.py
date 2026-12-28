"""Root CLI: ``capsule-memory <command>`` / ``python -m capsule_memory.cli <command>``.

Subcommands: ``demo`` (deterministic Phase 1-6 scenario), ``nsi`` (dictionary versions,
groups and agents), ``gc`` (capsules + adapters content-status GC, checked/cascading
delete-capsule), ``adapter`` (LoRA adapter bank), ``kv`` (KV checkpoints) and ``embedding``
(embedding rebuild after changing embed_backend/embedding_dim).
"""

from __future__ import annotations

import typer

from capsule_memory.cli.adapter import adapter_app
from capsule_memory.cli.demo import demo as demo_command
from capsule_memory.cli.embedding import embedding_app
from capsule_memory.cli.gc import gc_app
from capsule_memory.cli.kv import kv_app
from capsule_memory.cli.nsi import nsi_app

app = typer.Typer(
    add_completion=False,
    help=(
        "Capsule memory Phase 6 CLI: demo, NSI management, GC (capsules + adapters, "
        "delete-capsule), LoRA adapter bank, KV checkpoints and embedding rebuild."
    ),
    no_args_is_help=True,
)
app.command("demo")(demo_command)
app.add_typer(nsi_app, name="nsi")
app.add_typer(gc_app, name="gc")
app.add_typer(adapter_app, name="adapter")
app.add_typer(kv_app, name="kv")
app.add_typer(embedding_app, name="embedding")


def main() -> None:
    """Console-script entry point (``capsule-memory``)."""
    app()


if __name__ == "__main__":
    main()
