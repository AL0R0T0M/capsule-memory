"""Adapter factory for Benchmark 3 systems."""

from __future__ import annotations

from pathlib import Path

from .base import AdapterUnavailableError, MemorySystemAdapter
from .capsule_memory import CapsuleMemoryAdapter
from .competitors import COMPETITORS, OptionalCompetitorAdapter, competitor_availability
from .fullcontext import FullContextAdapter
from .naiverag import NaiveRAGAdapter
from .truncation import TruncationAdapter

BASELINE_SYSTEMS = ("fullcontext", "naiverag", "truncation")
CORE_SYSTEMS = ("capsule_memory", "fullcontext", "naiverag", "truncation")
ALL_SYSTEMS = (*CORE_SYSTEMS, *COMPETITORS)


def create_adapter(
    name: str,
    *,
    work_dir: Path,
    embed_backend: str = "hash",
    fastembed_model: str | None = None,
    truncation_words: int = 2000,
    naiverag_chunk_chars: int = 800,
    naiverag_chunk_overlap: int = 150,
    outcome_aware_routing: bool = False,
    include_provenance_in_context: bool = False,
    capsule_variant: str | None = None,
) -> MemorySystemAdapter:
    """Build a memory-system adapter by benchmark name.

    ``capsule_variant`` lets L2 select a Capsule Memory ablation:
    ``C_full`` (both opt-ins), ``C_no_outcome``, ``C_no_provenance`` or ``C_default``.
    """
    key = name.strip().lower()
    if key == "capsule_memory":
        oar = outcome_aware_routing
        ipc = include_provenance_in_context
        if capsule_variant == "C_full":
            oar, ipc = True, True
        elif capsule_variant == "C_no_outcome":
            oar, ipc = False, False
        elif capsule_variant == "C_no_provenance":
            oar, ipc = True, False
        adapter: MemorySystemAdapter = CapsuleMemoryAdapter(
            work_dir / "capsule_memory",
            embed_backend=embed_backend,
            fastembed_model=fastembed_model,
            outcome_aware_routing=oar,
            include_provenance_in_context=ipc,
        )
        adapter.name = name
        return adapter
    if key == "fullcontext":
        return FullContextAdapter()
    if key == "truncation":
        return TruncationAdapter(keep_last_words=truncation_words)
    if key == "naiverag":
        return NaiveRAGAdapter(
            embed_backend=embed_backend,
            fastembed_model=fastembed_model,
            chunk_chars=naiverag_chunk_chars,
            chunk_overlap=naiverag_chunk_overlap,
        )
    if key in COMPETITORS:
        return OptionalCompetitorAdapter(key, work_dir=work_dir)
    raise ValueError(f"unknown memory system: {name!r}; known: {', '.join(ALL_SYSTEMS)}")


def system_availability(
    name: str, *, embed_backend: str = "hash"
) -> tuple[bool, str]:
    """Lightweight pre-flight check used to emit ``not measured`` rows without running."""
    key = name.strip().lower()
    if key in COMPETITORS:
        return competitor_availability(key)
    if key in {"naiverag", "capsule_memory"} and embed_backend == "fastembed":
        import importlib.util

        if importlib.util.find_spec("fastembed") is None:
            return False, "not measured (no SDK fastembed)"
    if key in CORE_SYSTEMS:
        return True, "available"
    raise ValueError(f"unknown memory system: {name!r}")


__all__ = [
    "ALL_SYSTEMS",
    "BASELINE_SYSTEMS",
    "CORE_SYSTEMS",
    "AdapterUnavailableError",
    "create_adapter",
    "system_availability",
]
