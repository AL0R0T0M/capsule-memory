"""Common memory-system adapter interface for Benchmark 3.

Every system is evaluated through the same three steps: ``ingest(session)`` (the exact same
sessions are ingested into every system), ``query(question, top_k=...)`` (retrieved context
texts and evidence ids) and optional ``admin(op, **params)`` for L2 differentiator
scenarios (lifecycle/metadata operations such as archive, delete, NSI or outcome changes).
Adapters that do not support an admin operation return ``False`` so the report can record
``not supported`` rather than silently treating it as a wrong answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class AdapterUnavailableError(RuntimeError):
    """The adapter cannot run in this environment (missing key, SDK, dataset or service)."""


@dataclass(frozen=True, slots=True)
class SessionMessage:
    """One message/turn of a session."""

    role: str
    content: str
    message_id: str | None = None


@dataclass(frozen=True, slots=True)
class IngestSession:
    """One session/dialogue passed identically to every memory system."""

    session_id: str
    messages: tuple[SessionMessage, ...]
    date: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        """Human-readable session text (``role: content`` lines)."""
        return "\n".join(f"{message.role}: {message.content}" for message in self.messages)


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    """Context returned by ``query``; ``source_ids`` are session/turn evidence ids."""

    texts: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    truncated: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class MemorySystemAdapter(Protocol):
    """Minimal interface every benchmarked memory system implements."""

    name: str

    def reset(self) -> None: ...

    def ingest(self, session: IngestSession) -> None: ...

    def query(self, question: str, *, top_k: int = 5) -> RetrievedContext: ...

    def admin(self, operation: str, **params: Any) -> bool: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def dir_size_bytes(path: object) -> int:
    """Total size of regular files under ``path`` (0 when missing)."""
    from pathlib import Path

    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
