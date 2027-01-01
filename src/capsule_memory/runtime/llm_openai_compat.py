"""OpenAI-compatible Chat Completions backend for the OpenCode Go subscription.

The backend uses only the Python standard library (``urllib.request``) and never stores
or logs the API key: every request reads ``OPENCODE_API_KEY`` from the environment and
sends it only in the ``Authorization: Bearer ...`` request header.

Endpoints (canonical OpenCode Go paths):
* model listing / availability: ``GET {base}/v1/models``;
* chat generation: ``POST {base}/openai/v1/chat/completions``.

``base`` defaults to ``https://opencode.ai/inference/go``. A base URL already ending in
``/openai/v1`` or ``/v1`` is also accepted and normalized.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from capsule_memory.core.llm import (
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_DEFAULT_MODEL,
    LLMUnavailableError,
    build_llm_prompt,
)

# (method, url, body bytes or None, timeout, headers) -> (status code, response bytes)
Transport = Callable[
    [str, str, bytes | None, float, Mapping[str, str]], tuple[int, bytes]
]

API_KEY_ENV = "OPENCODE_API_KEY"
DEFAULT_USER_AGENT = "capsule-memory/2.0.0.dev0 (opencode_go)"


def _default_transport(
    method: str,
    url: str,
    body: bytes | None,
    timeout: float,
    headers: Mapping[str, str],
) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=body, headers=dict(headers), method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        try:
            payload = exc.read()
        except OSError:  # pragma: no cover - body unavailable on a broken connection
            payload = b""
        return int(exc.code), payload


def _require_api_key() -> str:
    value = os.getenv(API_KEY_ENV)
    if not isinstance(value, str) or not value.strip():
        raise LLMUnavailableError(
            f"{API_KEY_ENV} is not set; set {API_KEY_ENV} in the environment "
            "(never commit or log the key)"
        )
    return value.strip()


def _normalize_base_url(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("llm_opencode_base_url must be a non-empty string")
    cleaned = value.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"llm_opencode_base_url must be an http(s) URL, got {value!r}")
    return cleaned


def _endpoints(base_url: str) -> tuple[str, str]:
    """Return ``(models_url, chat_completions_url)`` for a Go base URL."""
    if base_url.endswith("/openai/v1"):
        root = base_url[: -len("/openai/v1")]
        return f"{root}/v1/models", f"{base_url}/chat/completions"
    if base_url.endswith("/v1"):
        root = base_url[: -len("/v1")]
        return f"{base_url}/models", f"{root}/openai/v1/chat/completions"
    return f"{base_url}/v1/models", f"{base_url}/openai/v1/chat/completions"


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _error_detail(raw: bytes) -> str:
    """Extract a short, safe error detail from a response body (never headers/key)."""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text[:300]
    if isinstance(parsed, Mapping):
        error = parsed.get("error")
        if isinstance(error, Mapping):
            for key in ("message", "type", "code"):
                value = error.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()[:300]
        if isinstance(error, str) and error.strip():
            return error.strip()[:300]
        message = parsed.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()[:300]
    return text[:300]


def _prompt_messages(prompt: str) -> list[dict[str, str]]:
    """Split ``build_llm_prompt`` output into system (instructions/context/warnings) + user."""
    suffix = "\n\nAssistant:"
    marker = "\n\nUser: "
    if prompt.endswith(suffix):
        body = prompt[: -len(suffix)]
        system_text, separator, user_text = body.rpartition(marker)
        if separator and user_text.strip():
            return [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ]
    return [{"role": "user", "content": prompt}]


def _message_content_text(content: object) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list | tuple):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(part, str):
                parts.append(part)
        if parts:
            return "".join(parts)
    return None


class OpenAICompatBackend:
    """OpenCode Go OpenAI-compatible Chat Completions backend (stdlib HTTP only)."""

    def __init__(
        self,
        *,
        base_url: str = OPENCODE_GO_BASE_URL,
        model: str = OPENCODE_GO_DEFAULT_MODEL,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        transport: Transport | None = None,
        session_id: str | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("llm_model must be a non-empty string")
        self._base_url = _normalize_base_url(base_url)
        self._model = model.strip()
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
        if session_id is not None:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ValueError("session_id must be a non-empty string")
            resolved_session = session_id.strip()
        else:
            resolved_session = uuid.uuid4().hex
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent must be a non-empty string")
        self._models_url, self._chat_url = _endpoints(self._base_url)
        self._temperature = temp
        self._timeout = timeout
        self._transport: Transport = transport if transport is not None else _default_transport
        self._session_id = resolved_session
        self._user_agent = user_agent.strip()

    @property
    def backend_name(self) -> str:
        """Backend identifier."""
        return "opencode_go"

    @property
    def model_name(self) -> str:
        """Configured OpenCode Go model name."""
        return self._model

    @property
    def base_url(self) -> str:
        """Normalized OpenCode Go base URL (no trailing slash)."""
        return self._base_url

    @property
    def models_url(self) -> str:
        """Model listing URL used by ``check_available``."""
        return self._models_url

    @property
    def chat_url(self) -> str:
        """Chat completions URL used by ``generate``."""
        return self._chat_url

    def _headers(self, *, with_body: bool) -> dict[str, str]:
        api_key = _require_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": self._user_agent,
            "x-opencode-session": self._session_id,
        }
        if with_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request_json(
        self, method: str, url: str, payload: Mapping[str, Any] | None = None
    ) -> Any:
        body: bytes | None = None
        headers = self._headers(with_body=payload is not None)
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            status, raw = self._transport(method, url, body, self._timeout, headers)
        except (TimeoutError, OSError, urllib.error.URLError) as exc:
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                raise LLMUnavailableError(
                    f"OpenCode Go request timed out after {self._timeout:g}s at {url} "
                    f"(model={self._model!r})"
                ) from exc
            raise LLMUnavailableError(
                f"cannot connect to OpenCode Go at {url} "
                f"(model={self._model!r}): {exc}"
            ) from exc
        if status != 200:
            detail = _error_detail(raw)
            suffix = f": {detail}" if detail else ""
            if status in {401, 403}:
                raise LLMUnavailableError(
                    f"OpenCode Go rejected the API key (HTTP {status}, "
                    f"model={self._model!r}); set or refresh {API_KEY_ENV}{suffix}"
                )
            if status == 429:
                raise LLMUnavailableError(
                    f"OpenCode Go rate limit or quota exceeded (HTTP 429, "
                    f"model={self._model!r}); retry later or reduce the run{suffix}"
                )
            if status == 404 or "not found" in detail.lower():
                raise LLMUnavailableError(
                    f"OpenCode Go model {self._model!r} or endpoint is not available "
                    f"(HTTP {status}); check GET /v1/models{suffix}"
                )
            raise LLMUnavailableError(
                f"OpenCode Go request {method} {url} failed with HTTP {status} "
                f"(model={self._model!r}){suffix}"
            )
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError) as exc:
            raise LLMUnavailableError(
                f"OpenCode Go returned invalid JSON from {url} "
                f"(model={self._model!r})"
            ) from exc

    @staticmethod
    def _model_ids(payload: Any) -> set[str]:
        if not isinstance(payload, Mapping):
            return set()
        data = payload.get("data")
        if not isinstance(data, list | tuple):
            return set()
        ids: set[str] = set()
        for item in data:
            if isinstance(item, Mapping):
                value = item.get("id")
                if isinstance(value, str) and value.strip():
                    ids.add(value.strip())
        return ids

    def check_available(self) -> None:
        """Verify the key is present, ``/models`` answers and the configured model exists."""
        payload = self._request_json("GET", self._models_url)
        ids = self._model_ids(payload)
        if self._model in ids:
            return
        raise LLMUnavailableError(
            f"OpenCode Go model {self._model!r} is not available at {self._models_url}; "
            "fetch GET /v1/models and choose an OpenAI chat-completions model"
        )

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
        """Generate one answer through OpenAI-compatible Chat Completions."""
        del context_tokens  # the remote model only consumes the built prompt
        prompt = build_llm_prompt(query, context, warnings=warnings)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _prompt_messages(prompt),
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": False,
        }
        response = self._request_json("POST", self._chat_url, payload)
        if not isinstance(response, Mapping):
            raise LLMUnavailableError(
                f"OpenCode Go returned a non-object response "
                f"(model={self._model!r})"
            )
        choices = response.get("choices")
        if not isinstance(choices, list | tuple) or not choices:
            raise LLMUnavailableError(
                f"OpenCode Go returned no choices (model={self._model!r})"
            )
        first = choices[0]
        if not isinstance(first, Mapping):
            raise LLMUnavailableError(
                f"OpenCode Go returned an invalid choice (model={self._model!r})"
            )
        message = first.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        text = _message_content_text(content)
        if text is None or not text.strip():
            raise LLMUnavailableError(
                f"OpenCode Go returned an empty response (model={self._model!r})"
            )
        return text.strip()
