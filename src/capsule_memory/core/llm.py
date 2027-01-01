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
import unicodedata
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

# Bounds for the prompt warnings block (issue #29): metadata comes from stored capsules
# and NSI names, so every line is escaped (no prompt structure injection), deduplicated,
# sorted and truncated to keep the prompt bounded.
MAX_PROMPT_WARNINGS = 32
MAX_PROMPT_WARNING_LENGTH = 240

# OpenCode Go (OpenAI-compatible Chat Completions subscription gateway). The API key is
# read only from the OPENCODE_API_KEY environment variable by the runtime backend.
OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go"
OPENCODE_GO_DEFAULT_MODEL = "deepseek-v4.1-flash"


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


def _escape_warning_text(value: str) -> str:
    """Keep a warning on one line: escape newlines/control characters, collapse spaces."""
    chars: list[str] = []
    for char in value:
        code = ord(char)
        if char == "\n":
            chars.append("\\n")
        elif char == "\r":
            chars.append("\\r")
        elif char == "\t":
            chars.append("\\t")
        elif unicodedata.category(char).startswith("C"):
            if code <= 0xFF:
                chars.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                chars.append(f"\\u{code:04x}")
            else:  # pragma: no cover - non-BMP control characters are exotic
                chars.append(f"\\U{code:08x}")
        else:
            chars.append(char)
    return " ".join("".join(chars).split())


def _normalize_warnings(warnings: Sequence[str]) -> list[str]:
    """Validate, escape, dedupe, sort and bound warning lines for the prompt."""
    if isinstance(warnings, str):
        raise ValueError("warnings must be a sequence of strings")
    normalized: list[str] = []
    for index, item in enumerate(warnings):
        if not isinstance(item, str):
            raise ValueError(f"warnings[{index}] must be a string")
        cleaned = _escape_warning_text(item)
        if not cleaned:
            continue
        if len(cleaned) > MAX_PROMPT_WARNING_LENGTH:
            cleaned = cleaned[: MAX_PROMPT_WARNING_LENGTH - 1].rstrip() + "…"
        normalized.append(cleaned)
    return sorted(set(normalized))[:MAX_PROMPT_WARNINGS]


def build_llm_prompt(
    query: str,
    context: Sequence[str] = (),
    *,
    warnings: Sequence[str] = (),
) -> str:
    """Build a deterministic plain-text prompt from the user query and text snippets.

    ``warnings`` (keyword-only, issue #29) is an optional block of system-generated
    status lines (dangling provenance / NSI / content status / failed outcome) placed
    before ``User:``. With the default empty sequence the prompt is byte-for-byte the
    historical one.
    """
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
    warning_lines = _normalize_warnings(warnings)
    parts = [
        "You are a helpful assistant. Use the memory context below when relevant."
    ]
    if snippets:
        parts.append("Memory context:")
        parts.extend(f"[{index}] {item}" for index, item in enumerate(snippets, 1))
    if warning_lines:
        parts.append("Warnings:\n" + "\n".join(f"- {item}" for item in warning_lines))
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
        warnings: Sequence[str] = (),
    ) -> str:
        """Generate an answer for ``query``.

        ``context`` carries human-readable snippets (history/retrieved capsule text) for
        real models; ``context_tokens`` carries hash token ids for the deterministic fake
        backend; ``warnings`` carries system-generated provenance/NSI/status lines for
        real models (issue #29; fake ignores it). Real backends ignore ``context_tokens``;
        the fake backend ignores ``context`` and ``warnings``.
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
        warnings: Sequence[str] = (),
    ) -> str:
        """Deterministic mock answer depending on the query and hash context tokens."""
        # Fake generation preserves the historical hash-token behavior; context/warnings
        # are accepted for the Protocol but intentionally ignored.
        del context, warnings
        return fake_generate(query, context_tokens)
