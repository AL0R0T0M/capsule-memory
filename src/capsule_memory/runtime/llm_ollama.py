"""Ollama HTTP backend for real local LLM generation (0.11.0, opt-in).

Uses the Python standard library only (``urllib.request``): no extra dependency and no
silent fallback to the fake backend. Configuration comes from ``Settings.llm_*`` or the
constructor. A local Ollama server exposes ``GET /api/tags`` (available models) and
``POST /api/generate`` (non-streaming generation).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt

# (method, url, body bytes or None, timeout) -> (status code, response bytes)
Transport = Callable[[str, str, bytes | None, float], tuple[int, bytes]]


def _default_transport(
    method: str, url: str, body: bytes | None, timeout: float
) -> tuple[int, bytes]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        try:
            payload = exc.read()
        except OSError:  # pragma: no cover - body unavailable on a broken connection
            payload = b""
        return int(exc.code), payload


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


class OllamaBackend:
    """Generate answers with a local Ollama server over HTTP (no extra dependency)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b-instruct",
        n_ctx: int = 4096,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        transport: Transport | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("llm_base_url must be a non-empty string")
        cleaned_url = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"llm_base_url must be an http(s) URL, got {base_url!r}"
            )
        if not isinstance(model, str) or not model.strip():
            raise ValueError("llm_model must be a non-empty string")
        self._base_url = cleaned_url
        self._model = model.strip()
        self._n_ctx = _validate_positive_int(n_ctx, "llm_n_ctx")
        self._max_tokens = _validate_positive_int(max_tokens, "llm_max_tokens")
        if isinstance(temperature, bool) or not isinstance(temperature, int | float):
            raise ValueError("llm_temperature must be a number")
        temp = float(temperature)
        if not 0.0 <= temp <= 2.0:
            raise ValueError("llm_temperature must be in [0.0, 2.0]")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int | float):
            raise ValueError("llm_timeout_seconds must be a number")
        timeout = float(timeout_seconds)
        if not timeout > 0.0:
            raise ValueError("llm_timeout_seconds must be > 0")
        self._temperature = temp
        self._timeout = timeout
        self._transport: Transport = transport if transport is not None else _default_transport

    @property
    def backend_name(self) -> str:
        """Backend identifier."""
        return "ollama"

    @property
    def model_name(self) -> str:
        """Configured Ollama model name."""
        return self._model

    @property
    def base_url(self) -> str:
        """Normalized Ollama base URL (without trailing slash)."""
        return self._base_url

    def _connection_hint(self) -> str:
        return (
            f"cannot connect to Ollama at {self._base_url} (backend='ollama', "
            f"model={self._model!r}); start the server with `ollama serve` or open the "
            "Ollama app"
        )

    def _model_hint(self) -> str:
        return (
            f"Ollama model {self._model!r} is not available at {self._base_url}; "
            f"pull it with `ollama pull {self._model}`"
        )

    def _request_json(
        self, method: str, path: str, payload: Mapping[str, Any] | None = None
    ) -> Any:
        url = f"{self._base_url}{path}"
        body = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        try:
            status, raw = self._transport(method, url, body, self._timeout)
        except (TimeoutError, OSError, urllib.error.URLError) as exc:
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                raise LLMUnavailableError(
                    f"Ollama request timed out after {self._timeout:g}s at {url} "
                    f"(backend='ollama', model={self._model!r})"
                ) from exc
            raise LLMUnavailableError(f"{self._connection_hint()}: {exc}") from exc
        detail = ""
        try:
            detail = raw.decode("utf-8", errors="replace").strip()
        except Exception:  # pragma: no cover - defensive for exotic transports
            detail = ""
        if status != 200:
            message = detail
            try:
                parsed_error = json.loads(detail) if detail else None
            except (ValueError, TypeError):
                parsed_error = None
            if isinstance(parsed_error, Mapping) and isinstance(parsed_error.get("error"), str):
                message = parsed_error["error"]
            text = message or f"HTTP {status}"
            if status == 404 or "not found" in text.lower() or "pull" in text.lower():
                raise LLMUnavailableError(f"{self._model_hint()} ({text})")
            raise LLMUnavailableError(
                f"Ollama request {method} {path} failed with HTTP {status} "
                f"(backend='ollama', model={self._model!r}): {text}"
            )
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError) as exc:
            raise LLMUnavailableError(
                f"Ollama returned invalid JSON from {path} "
                f"(backend='ollama', model={self._model!r})"
            ) from exc

    @staticmethod
    def _model_names(payload: Any) -> set[str]:
        if not isinstance(payload, Mapping):
            return set()
        models = payload.get("models")
        if not isinstance(models, list | tuple):
            return set()
        names: set[str] = set()
        for item in models:
            if isinstance(item, Mapping):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
        return names

    def check_available(self) -> None:
        """Check ``/api/tags``: server reachable and configured model present."""
        payload = self._request_json("GET", "/api/tags")
        names = self._model_names(payload)
        if self._model in names:
            return
        if ":" not in self._model and f"{self._model}:latest" in names:
            return
        raise LLMUnavailableError(self._model_hint())

    def is_available(self) -> bool:
        """Bool wrapper around :meth:`check_available` (never raises)."""
        try:
            self.check_available()
        except LLMUnavailableError:
            return False
        return True

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
        warnings: Sequence[str] = (),
    ) -> str:
        """Generate one non-streaming answer through Ollama ``/api/generate``."""
        del context_tokens  # the real model only consumes human-readable context
        prompt = build_llm_prompt(query, context, warnings=warnings)
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
                "num_ctx": self._n_ctx,
            },
        }
        response = self._request_json("POST", "/api/generate", payload)
        if not isinstance(response, Mapping):
            raise LLMUnavailableError(
                f"Ollama returned a non-object response "
                f"(backend='ollama', model={self._model!r})"
            )
        answer = response.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise LLMUnavailableError(
                f"Ollama returned an empty response "
                f"(backend='ollama', model={self._model!r})"
            )
        return answer.strip()
