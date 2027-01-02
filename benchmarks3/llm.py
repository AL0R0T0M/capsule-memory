"""Minimal OpenAI-compatible chat client for Benchmark 3 (OpenCode Go subscription).

The API key is read only from ``OPENCODE_API_KEY`` at request time (never stored/logged/
written to JSON). The client supports arbitrary system/user messages, captures response
``usage`` when the API returns it, and exposes a transport hook for offline tests.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from capsule_memory.core.llm import OPENCODE_GO_BASE_URL, OPENCODE_GO_DEFAULT_MODEL

API_KEY_ENV = "OPENCODE_API_KEY"
DEFAULT_BASE_URL = OPENCODE_GO_BASE_URL
DEFAULT_MODEL = OPENCODE_GO_DEFAULT_MODEL
USER_AGENT = "capsule-memory-benchmark3/2.0.0.dev0"
Transport = Callable[
    [str, str, bytes | None, float, Mapping[str, str]], tuple[int, bytes]
]


class BenchmarkLLMError(RuntimeError):
    """Answer/judge API failure; ``status_code`` is the HTTP status when available."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def rate_limited(self) -> bool:
        return self.status_code == 429


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """One chat completion with wall-clock latency and optional usage counters."""

    text: str
    latency_seconds: float
    model: str
    usage: Mapping[str, int] | None = None
    finish_reason: str | None = None


def _endpoints(base_url: str) -> tuple[str, str]:
    base = base_url.strip().rstrip("/")
    if base.endswith("/openai/v1"):
        root = base[: -len("/openai/v1")]
        return f"{root}/v1/models", f"{base}/chat/completions"
    if base.endswith("/v1"):
        root = base[: -len("/v1")]
        return f"{base}/models", f"{root}/openai/v1/chat/completions"
    return f"{base}/v1/models", f"{base}/openai/v1/chat/completions"


def _default_transport(
    method: str,
    url: str,
    body: bytes | None,
    timeout: float,
    headers: Mapping[str, str],
) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers=dict(headers.items()),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        try:
            payload = exc.read()
        except OSError:  # pragma: no cover - body unavailable on broken connections
            payload = b""
        return int(exc.code), payload


def _parse_usage(raw: object) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    usage: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool):
            usage[key] = value
    return usage or None


class ChatClient:
    """OpenAI-compatible Chat Completions client for answer/judge calls."""

    def __init__(
        self,
        model: str = OPENCODE_GO_DEFAULT_MODEL,
        *,
        base_url: str = OPENCODE_GO_BASE_URL,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 120.0,
        transport: Transport | None = None,
        api_key_env: str = API_KEY_ENV,
        session_id: str | None = None,
        transport_retries: int = 2,
        empty_content_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer >= 1")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature must be a number")
        if not 0.0 <= float(temperature) <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if isinstance(transport_retries, bool) or not isinstance(transport_retries, int):
            raise ValueError("transport_retries must be an integer >= 0")
        if transport_retries < 0:
            raise ValueError("transport_retries must be an integer >= 0")
        if isinstance(empty_content_retries, bool) or not isinstance(empty_content_retries, int):
            raise ValueError("empty_content_retries must be an integer >= 0")
        if empty_content_retries < 0:
            raise ValueError("empty_content_retries must be an integer >= 0")
        if isinstance(retry_backoff_seconds, bool) or not isinstance(
            retry_backoff_seconds, (int, float)
        ):
            raise ValueError("retry_backoff_seconds must be a number >= 0")
        if float(retry_backoff_seconds) < 0:
            raise ValueError("retry_backoff_seconds must be a number >= 0")
        self._model = model.strip()
        self._base_url = base_url.strip().rstrip("/")
        self._models_url, self._chat_url = _endpoints(self._base_url)
        self._max_tokens = max_tokens
        self._temperature = float(temperature)
        self._timeout = float(timeout_seconds)
        self._transport: Transport = transport if transport is not None else _default_transport
        self._api_key_env = api_key_env
        self._transport_retries = transport_retries
        self._empty_content_retries = empty_content_retries
        self._retry_backoff_seconds = float(retry_backoff_seconds)
        if session_id is not None:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ValueError("session_id must be a non-empty string")
            self._session_id = session_id.strip()
        else:
            self._session_id = uuid.uuid4().hex

    @property
    def model(self) -> str:
        return self._model

    @property
    def chat_url(self) -> str:
        return self._chat_url

    @property
    def models_url(self) -> str:
        return self._models_url

    def _api_key(self) -> str:
        value = os.getenv(self._api_key_env)
        if not value or not value.strip():
            raise BenchmarkLLMError(
                f"{self._api_key_env} is not set; set it in the environment (never commit it)"
            )
        return value.strip()

    def _headers(self, *, with_body: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
            "x-opencode-session": self._session_id,
        }
        if with_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request(
        self, method: str, url: str, payload: Mapping[str, Any] | None = None
    ) -> tuple[int, bytes]:
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers(with_body=body is not None)
        for attempt in range(self._transport_retries + 1):
            try:
                return self._transport(method, url, body, self._timeout, headers)
            except (TimeoutError, OSError, urllib.error.URLError) as exc:
                if attempt >= self._transport_retries:
                    raise BenchmarkLLMError(
                        f"request to {url} failed (model={self._model!r}): {exc}"
                    ) from exc
                time.sleep(self._retry_backoff_seconds * (attempt + 1))
        raise AssertionError("unreachable")  # pragma: no cover

    def list_models(self) -> list[str]:
        """List model ids exposed by ``GET {base}/v1/models`` (API key stays in headers)."""
        status, raw = self._request("GET", self._models_url)
        if status != 200:
            raise BenchmarkLLMError(
                f"GET models failed with HTTP {status} (check the API key and base URL)",
                status_code=status,
            )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise BenchmarkLLMError("model listing returned invalid JSON") from exc
        data = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(data, list):
            return []
        models: list[str] = []
        for item in data:
            if isinstance(item, Mapping):
                model_id = item.get("id")
                if isinstance(model_id, str) and model_id.strip():
                    models.append(model_id.strip())
        return models

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResponse:
        """Send one chat completion request and return text + latency + usage."""
        if not messages:
            raise ValueError("messages must not be empty")
        token_limit = self._max_tokens if max_tokens is None else max_tokens
        temp = self._temperature if temperature is None else temperature
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(message) for message in messages],
            "temperature": temp,
            "max_tokens": token_limit,
            "stream": False,
        }
        last_finish_reason: Any = None
        for content_attempt in range(self._empty_content_retries + 1):
            started = time.perf_counter()
            status, raw = self._request("POST", self._chat_url, payload)
            elapsed = time.perf_counter() - started
            if status != 200:
                if status in {401, 403}:
                    detail = "API key rejected"
                elif status == 429:
                    detail = "rate limit or quota exceeded (HTTP 429); stop and resume later"
                elif status == 404:
                    detail = "model or endpoint not found"
                else:
                    detail = "chat request failed"
                raise BenchmarkLLMError(
                    f"{detail} (HTTP {status}, model={self._model!r})", status_code=status
                )
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise BenchmarkLLMError("chat response is not valid JSON") from exc
            choices = body.get("choices") if isinstance(body, Mapping) else None
            if not isinstance(choices, list) or not choices:
                raise BenchmarkLLMError("chat response has no choices")
            first = choices[0]
            message = first.get("message") if isinstance(first, Mapping) else None
            content = message.get("content") if isinstance(message, Mapping) else None
            finish_reason = first.get("finish_reason") if isinstance(first, Mapping) else None
            last_finish_reason = finish_reason
            if isinstance(content, str) and content.strip():
                return ChatResponse(
                    text=content.strip(),
                    latency_seconds=elapsed,
                    model=self._model,
                    usage=_parse_usage(
                        body.get("usage") if isinstance(body, Mapping) else None
                    ),
                    finish_reason=str(finish_reason) if finish_reason is not None else None,
                )
            # Reasoning models can spend the whole completion budget on hidden reasoning
            # and return empty content (often finish_reason="length"); retry the same
            # model/request a couple of times before treating it as a stop/resume error.
            if content_attempt < self._empty_content_retries:
                time.sleep(self._retry_backoff_seconds * (content_attempt + 1))
        raise BenchmarkLLMError(
            "chat response has empty content "
            f"(model={self._model!r}, finish_reason={last_finish_reason!r})"
        )
