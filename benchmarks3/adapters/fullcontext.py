"""FullContext baseline: keep every ingested session and pass all of it as context."""

from __future__ import annotations

from typing import Any

from .base import IngestSession, RetrievedContext


class FullContextAdapter:
    """All sessions in ingestion order; no retrieval step (subject to the shared context cap)."""

    name = "fullcontext"

    def __init__(self) -> None:
        self._sessions: list[tuple[str, str]] = []

    def reset(self) -> None:
        self._sessions.clear()

    def ingest(self, session: IngestSession) -> None:
        if not any(message.content.strip() for message in session.messages):
            return
        text = session.text().strip()
        if text:
            self._sessions.append((session.session_id, text))

    def query(self, question: str, *, top_k: int = 5) -> RetrievedContext:
        del question, top_k
        return RetrievedContext(
            texts=tuple(text for _sid, text in self._sessions),
            source_ids=tuple(sid for sid, _text in self._sessions),
            metadata={"strategy": "full_context", "sessions": len(self._sessions)},
        )

    def admin(self, operation: str, **params: Any) -> bool:
        del operation, params
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "items": len(self._sessions),
            "memory_bytes": sum(len(text.encode("utf-8")) for _sid, text in self._sessions),
        }

    def close(self) -> None:
        pass
