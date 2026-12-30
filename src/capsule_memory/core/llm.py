"""Pluggable LLM backends for answer generation (0.11.0, opt-in; default fake).

The capsule pipeline keeps hash tokens for chunks/ANN (``FakeEncoder.encode`` /
``embed_tokens``) — real model tokenizers live only inside an :class:`LLMBackend`.
This module owns the :class:`LLMBackend` Protocol, the missing-backend error and the
deterministic :class:`FakeLLMBackend` (default; preserves the historical mock answer).

Real local backends (e.g. Ollama over HTTP) live in ``runtime/llm_ollama.py`` and are
selected by ``Settings.llm_backend``; there is no silent fallback to the fake backend.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


class LLMUnavailableError(RuntimeError):
    """The configured LLM backend or model is not available (clear message + hint)."""


def fake_generate(query: str, context_tokens: Sequence[int] = ()) -> str:
    """Deterministic mock answer (Phase 1-6 behavior, unchanged).

    Depends on the query text and the hash context token ids, so the default
    ``FakeLLMBackend`` keeps byte-for-byte compatible answers and capsule payloads.
    """
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    digest = hashlib.sha256()
    digest.update(b"capsule-memory/answer/v1\0")
    digest.update(query.encode("utf-8"))
    digest.update(b"\0")
    digest.update(f"{len(context_tokens)}:".encode())
    digest.update(",".join(str(token) for token in context_tokens).encode())
    signature = digest.hexdigest()[:8]
    short = " ".join(query.split())
    if len(short) > 48:
        short = short[:48] + "…"
    return (
        f"Мок-ответ на «{short}»: учтено {len(context_tokens)} ток. контекста, "
        f"сигнатура {signature}."
    )


def build_llm_prompt(query: str, context: Sequence[str] = ()) -> str:
    """Build a deterministic plain-text prompt from the user query and text snippets."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if isinstance(context, str):
        raise ValueError("context must be a sequence of strings")
    snippets: list[str] = []
    for index, item in enumerate(context):
        if not isinstance(item, str):
            raise ValueError(f"context[{index}] must be a string")
        cleaned = item.strip()
        if cleaned:
            snippets.append(cleaned)
    parts = [
        "You are a helpful assistant. Use the memory context below when relevant."
    ]
    if snippets:
        parts.append("Memory context:")
        parts.extend(f"[{index}] {item}" for index, item in enumerate(snippets, 1))
    parts.append(f"User: {query.strip()}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


@runtime_checkable
class LLMBackend(Protocol):
    """Answer-generation backend (separate from ``FakeEncoder`` hash tokens/embeddings)."""

    @property
    def backend_name(self) -> str:
        """Backend identifier (``"fake"``, ``"ollama"``, ...)."""
        ...

    @property
    def model_name(self) -> str:
        """Model identifier recorded for audit (capsule ``llm_model``/trace/logs)."""
        ...

    def is_available(self) -> bool:
        """True when the backend and configured model can serve a request."""
        ...

    def check_available(self) -> None:
        """Raise :class:`LLMUnavailableError` with a hint when the backend is unavailable."""
        ...

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
    ) -> str:
        """Generate an answer for ``query``.

        ``context`` carries human-readable snippets (history/retrieved capsule text) for
        real models; ``context_tokens`` carries hash token ids for the deterministic fake
        backend. Real backends ignore ``context_tokens``; the fake backend ignores
        ``context``.
        """
        ...


class FakeLLMBackend:
    """Default deterministic LLM backend wrapping the historical mock generation."""

    def __init__(self, *, model_name: str = "fake") -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self._model_name = model_name

    @property
    def backend_name(self) -> str:
        """Backend identifier."""
        return "fake"

    @property
    def model_name(self) -> str:
        """Model identifier (fake)."""
        return self._model_name

    def is_available(self) -> bool:
        """The fake backend is always available."""
        return True

    def check_available(self) -> None:
        """No-op for the always-available fake backend."""
        return None

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
    ) -> str:
        """Deterministic mock answer depending on the query and hash context tokens."""
        del context  # fake generation preserves the historical hash-token behavior
        return fake_generate(query, context_tokens)
