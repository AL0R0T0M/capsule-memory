"""Root CLI: ``capsule-memory <command>`` / ``python -m capsule_memory.cli <command>``.

Subcommands: ``demo`` (deterministic Phase 1-6 scenario), ``nsi`` (dictionary versions,
groups and agents), ``gc`` (capsules + adapters content-status GC, checked/cascading
delete-capsule), ``adapter`` (LoRA adapter bank), ``kv`` (KV checkpoints), ``embedding``
(embedding rebuild after changing embed_backend/embedding_dim), ``llm`` (answer backend
status / direct generate; fake by default, Ollama opt-in), ``tokenizer`` (tokenizer
backend status/encode/decode; hash by default, real tokenizer opt-in) and ``attention``
(attention provider status for ``attention_ema``; proxy default, transformers opt-in).
"""

from __future__ import annotations

import typer

from capsule_memory.cli.adapter import adapter_app
from capsule_memory.cli.attention import attention_app
from capsule_memory.cli.demo import demo as demo_command
from capsule_memory.cli.embedding import embedding_app
from capsule_memory.cli.gc import gc_app
from capsule_memory.cli.kv import kv_app
from capsule_memory.cli.llm import llm_app
from capsule_memory.cli.nsi import nsi_app
from capsule_memory.cli.tokenizer import tokenizer_app

app = typer.Typer(
    add_completion=False,
    help=(
        "Capsule memory Phase 6 CLI: demo, NSI management, GC (capsules + adapters, "
        "delete-capsule), LoRA adapter bank, KV checkpoints, embedding rebuild, "
        "LLM backend status/generate, tokenizer status/encode/decode and "
        "attention provider status."
    ),
    no_args_is_help=True,
)
app.command("demo")(demo_command)
app.add_typer(nsi_app, name="nsi")
app.add_typer(gc_app, name="gc")
app.add_typer(adapter_app, name="adapter")
app.add_typer(kv_app, name="kv")
app.add_typer(embedding_app, name="embedding")
app.add_typer(llm_app, name="llm")
app.add_typer(tokenizer_app, name="tokenizer")
app.add_typer(attention_app, name="attention")


def main() -> None:
    """Console-script entry point (``capsule-memory``)."""
    app()


if __name__ == "__main__":
    main()
