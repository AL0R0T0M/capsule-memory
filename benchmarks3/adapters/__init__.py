"""Memory-system adapters for Benchmark 3 (baselines, Capsule Memory, optional competitors)."""

from .base import (
    AdapterUnavailableError,
    IngestSession,
    MemorySystemAdapter,
    RetrievedContext,
    SessionMessage,
)
from .factory import (
    ALL_SYSTEMS,
    BASELINE_SYSTEMS,
    CORE_SYSTEMS,
    create_adapter,
    system_availability,
)

__all__ = [
    "ALL_SYSTEMS",
    "BASELINE_SYSTEMS",
    "CORE_SYSTEMS",
    "AdapterUnavailableError",
    "IngestSession",
    "MemorySystemAdapter",
    "RetrievedContext",
    "SessionMessage",
    "create_adapter",
    "system_availability",
]
