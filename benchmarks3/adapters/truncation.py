"""Truncation baseline: keep only the most recent N words of the ingested conversation."""

from __future__ import annotations

from typing import Any

from .base import IngestSession, RetrievedContext


class TruncationAdapter:
    """Sliding window over the chronological concatenation of all ingested sessions."""

    name = "truncation"

    def __init__(self, keep_last_words: int = 2000) -> None:
        if isinstance(keep_last_words, bool) or not isinstance(keep_last_words, int):
            raise ValueError("keep_last_words must be an integer")
        if keep_last_words < 1:
            raise ValueError("keep_last_words must be >= 1")
        self._keep_last_words = keep_last_words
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
        if not self._sessions:
            return RetrievedContext(
                texts=(), source_ids=(), metadata={"strategy": "truncation", "kept_words": 0}
            )
        # Walk from the newest session backwards until the word budget is exhausted.
        words_used = 0
        pieces: list[tuple[str, str]] = []
        truncated = False
        for session_id, text in reversed(self._sessions):
            words = text.split()
            remaining = self._keep_last_words - words_used
            if remaining <= 0:
                truncated = True
                break
            if len(words) > remaining:
                pieces.append((session_id, " ".join(words[-remaining:])))
                words_used += remaining
                truncated = True
                break
            pieces.append((session_id, text))
            words_used += len(words)
        pieces.reverse()
        return RetrievedContext(
            texts=tuple(text for _sid, text in pieces),
            source_ids=tuple(session_id for session_id, _text in pieces),
            truncated=truncated,
            metadata={
                "strategy": "truncation",
                "kept_words": words_used,
                "keep_last_words": self._keep_last_words,
            },
        )

    def admin(self, operation: str, **params: Any) -> bool:
        del operation, params
        return False

    def stats(self) -> dict[str, Any]:
        return {
            "items": len(self._sessions),
            "memory_bytes": sum(len(text.encode("utf-8")) for _sid, text in self._sessions),
            "keep_last_words": self._keep_last_words,
        }

    def close(self) -> None:
        pass
