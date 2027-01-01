"""OpenCode Go OpenAI-compatible backend tests (stdlib HTTP, mocked transport, no network)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import FakeLLMBackend, LLMUnavailableError
from capsule_memory.runtime.llm import create_llm_backend
from capsule_memory.runtime.llm_openai_compat import (
    OpenAICompatBackend,
    _default_transport,
    _error_detail,
    _message_content_text,
    _prompt_messages,
)

SECRET = "test-secret-key-do-not-log"
TransportCall = tuple[str, str, bytes | None, float, dict[str, str]]


def _json_response(payload: Any, *, status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _backend(
    handler: Callable[
        [str, str, bytes | None, float, Mapping[str, str]], tuple[int, bytes]
    ],
    **overrides: Any,
) -> tuple[OpenAICompatBackend, list[TransportCall]]:
    calls: list[TransportCall] = []

    def transport(
        method: str,
        url: str,
        body: bytes | None,
        timeout: float,
        headers: Mapping[str, str],
    ) -> tuple[int, bytes]:
        calls.append((method, url, body, timeout, dict(headers)))
        return handler(method, url, body, timeout, headers)

    params: dict[str, Any] = {
        "base_url": "https://opencode.ai/inference/go",
        "model": "deepseek-v4.1-flash",
        "max_tokens": 256,
        "temperature": 0.3,
        "timeout_seconds": 30.0,
        "transport": transport,
    }
    params.update(overrides)
    return OpenAICompatBackend(**params), calls


def _chat_ok(answer: str = "  answer text \n") -> Callable[..., tuple[int, bytes]]:
    def handler(
        method: str, url: str, body: bytes | None, timeout: float, headers: Mapping[str, str]
    ) -> tuple[int, bytes]:
        del method, url, body, timeout, headers
        return _json_response(
            {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        )

    return handler


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", SECRET)


def test_backend_properties_validation_and_endpoint_normalization() -> None:
    backend = OpenAICompatBackend(
        base_url="https://opencode.ai/inference/go/",
        model="deepseek-v4.1-flash",
        max_tokens=256,
        temperature=0.3,
        timeout_seconds=30.0,
    )
    assert backend.backend_name == "opencode_go"
    assert backend.model_name == "deepseek-v4.1-flash"
    assert backend.base_url == "https://opencode.ai/inference/go"
    assert backend.models_url == "https://opencode.ai/inference/go/v1/models"
    assert (
        backend.chat_url
        == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    )

    openai_base, _ = _backend(
        _chat_ok(), base_url="https://opencode.ai/inference/go/openai/v1"
    )
    assert openai_base.models_url == "https://opencode.ai/inference/go/v1/models"
    assert (
        openai_base.chat_url
        == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    )
    v1_base, _ = _backend(_chat_ok(), base_url="https://opencode.ai/inference/go/v1")
    assert v1_base.models_url == "https://opencode.ai/inference/go/v1/models"
    assert (
        v1_base.chat_url
        == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    )

    for bad_base in ("", "   ", "not-a-url", "ftp://opencode.ai/inference/go"):
        with pytest.raises(ValueError, match="llm_opencode_base_url"):
            OpenAICompatBackend(base_url=bad_base)
    with pytest.raises(ValueError, match="llm_model"):
        OpenAICompatBackend(model=" ")
    with pytest.raises(ValueError, match="llm_max_tokens"):
        OpenAICompatBackend(max_tokens=0)
    with pytest.raises(ValueError, match="llm_temperature"):
        OpenAICompatBackend(temperature=2.5)
    with pytest.raises(ValueError, match="llm_temperature must be a number"):
        OpenAICompatBackend(temperature=True)
    with pytest.raises(ValueError, match="llm_timeout_seconds"):
        OpenAICompatBackend(timeout_seconds=0.0)
    with pytest.raises(ValueError, match="llm_timeout_seconds must be a number"):
        OpenAICompatBackend(timeout_seconds=True)
    with pytest.raises(ValueError, match="session_id"):
        OpenAICompatBackend(session_id=" ")
    with pytest.raises(ValueError, match="user_agent"):
        OpenAICompatBackend(user_agent=" ")


def test_missing_key_raises_with_hint_and_does_not_call_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    backend, calls = _backend(_chat_ok())
    with pytest.raises(LLMUnavailableError, match="OPENCODE_API_KEY"):
        backend.check_available()
    with pytest.raises(LLMUnavailableError, match="OPENCODE_API_KEY"):
        backend.generate("hi")
    assert backend.is_available() is False
    assert calls == []


def test_check_available_uses_models_endpoint_and_headers() -> None:
    backend, calls = _backend(
        lambda method, url, body, timeout, headers: _json_response(
            {
                "data": [
                    {"id": "deepseek-v4.1-flash"},
                    {"id": "glm-5.3"},
                ]
            }
        ),
        session_id="stable-session",
    )
    backend.check_available()
    assert backend.is_available() is True
    assert len(calls) == 2
    method, url, body, timeout, headers = calls[0]
    assert method == "GET"
    assert url == "https://opencode.ai/inference/go/v1/models"
    assert body is None
    assert timeout == 30.0
    assert headers["Authorization"] == f"Bearer {SECRET}"
    assert headers["x-opencode-session"] == "stable-session"
    assert headers["Accept"] == "application/json"
    assert headers["User-Agent"].startswith("capsule-memory/2.0.0.dev0")
    assert "Content-Type" not in headers
    # Header stability across requests (session affinity).
    assert calls[1][4]["x-opencode-session"] == "stable-session"


def test_generate_posts_chat_completions_with_messages_warnings_and_headers() -> None:
    backend, calls = _backend(_chat_ok("  answer text \n"))
    answer = backend.generate(
        "What is the codename?",
        context=["Session 1 note: codename Northstar."],
        context_tokens=[1, 2, 3],
        warnings=["capsule x: outcome=failed"],
    )
    assert answer == "answer text"
    assert len(calls) == 1
    method, url, body, timeout, headers = calls[0]
    assert method == "POST"
    assert url == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert timeout == 30.0
    assert body is not None
    sent = json.loads(body.decode("utf-8"))
    assert sent["model"] == "deepseek-v4.1-flash"
    assert sent["temperature"] == 0.3
    assert sent["max_tokens"] == 256
    assert sent["stream"] is False
    messages = sent["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[1]["content"] == "What is the codename?"
    assert "Memory context:" in messages[0]["content"]
    assert "Session 1 note: codename Northstar." in messages[0]["content"]
    assert "Warnings:\n- capsule x: outcome=failed" in messages[0]["content"]
    assert SECRET not in body.decode("utf-8")
    assert headers["Authorization"] == f"Bearer {SECRET}"
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept"] == "application/json"
    assert headers["User-Agent"].startswith("capsule-memory/2.0.0.dev0")
    assert headers["x-opencode-session"]
    # A second call keeps the same session header.
    backend.generate("second query")
    assert calls[1][4]["x-opencode-session"] == headers["x-opencode-session"]


def test_generate_accepts_content_parts_list() -> None:
    backend, _ = _backend(
        lambda method, url, body, timeout, headers: _json_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "part one "},
                                {"type": "text", "text": "part two"},
                            ]
                        }
                    }
                ]
            }
        )
    )
    assert backend.generate("q") == "part one part two"


def test_check_available_model_missing_and_malformed_payloads() -> None:
    missing, _ = _backend(
        lambda method, url, body, timeout, headers: _json_response(
            {"data": [{"id": "other-model"}]}
        )
    )
    with pytest.raises(LLMUnavailableError, match=r"not available.*GET /v1/models"):
        missing.check_available()
    assert missing.is_available() is False

    for payload in ({}, {"data": "nope"}, {"data": [1, {"id": 5}]}, [], None):
        backend, _ = _backend(
            lambda method, url, body, timeout, headers, payload=payload: _json_response(
                payload
            )
        )
        with pytest.raises(LLMUnavailableError, match="not available"):
            backend.check_available()


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (401, {"error": {"message": "Invalid API key"}}, "rejected the API key"),
        (403, {"error": {"message": "Forbidden"}}, "rejected the API key"),
        (429, {"error": {"message": "Too many requests"}}, "rate limit or quota"),
        (404, {"error": {"message": "model not found"}}, "not available"),
        (500, {"error": {"message": "upstream failure"}}, "HTTP 500"),
    ],
)
def test_http_errors_map_to_clear_messages_without_leaking_key(
    status: int, payload: dict[str, Any], expected: str
) -> None:
    backend, _ = _backend(
        lambda method, url, body, timeout, headers: _json_response(payload, status=status)
    )
    with pytest.raises(LLMUnavailableError, match=expected) as excinfo:
        backend.generate("q")
    message = str(excinfo.value)
    assert SECRET not in message
    if status in {401, 403}:
        assert "OPENCODE_API_KEY" in message


def test_timeout_connection_invalid_json_and_empty_responses() -> None:
    def timeout_handler(
        method: str, url: str, body: bytes | None, timeout: float, headers: Mapping[str, str]
    ) -> tuple[int, bytes]:
        del method, url, body, timeout, headers
        raise TimeoutError("timed out")

    backend, _ = _backend(timeout_handler)
    with pytest.raises(LLMUnavailableError, match="timed out"):
        backend.generate("q")

    def connection_handler(
        method: str, url: str, body: bytes | None, timeout: float, headers: Mapping[str, str]
    ) -> tuple[int, bytes]:
        del method, url, body, timeout, headers
        raise OSError("connection refused")

    backend, _ = _backend(connection_handler)
    with pytest.raises(LLMUnavailableError, match="cannot connect to OpenCode Go"):
        backend.check_available()

    backend, _ = _backend(
        lambda method, url, body, timeout, headers: (200, b"not-json")
    )
    with pytest.raises(LLMUnavailableError, match="invalid JSON"):
        backend.check_available()

    backend, _ = _backend(
        lambda method, url, body, timeout, headers: _json_response([])
    )
    with pytest.raises(LLMUnavailableError, match="non-object response"):
        backend.generate("q")

    for payload in (
        {},
        {"choices": []},
        {"choices": ["bad"]},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": [{"message": {"content": None}}]},
    ):
        backend, _ = _backend(
            lambda method, url, body, timeout, headers, payload=payload: _json_response(
                payload
            )
        )
        with pytest.raises(LLMUnavailableError, match="OpenCode Go"):
            backend.generate("q")


def test_error_detail_handles_string_error_and_non_json_body() -> None:
    backend, _ = _backend(
        lambda method, url, body, timeout, headers: (500, b'{"error": "plain error"}')
    )
    with pytest.raises(LLMUnavailableError, match="plain error"):
        backend.generate("q")
    backend, _ = _backend(
        lambda method, url, body, timeout, headers: (502, b"bad gateway html")
    )
    with pytest.raises(LLMUnavailableError, match="bad gateway html"):
        backend.generate("q")


def test_default_transport_handles_success_and_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeResponse:
        status = 200

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"ok": true}'

    requests: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        requests.append(request)
        assert timeout == 5.0
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _default_transport(
        "GET", "https://example.test/v1/models", None, 5.0, {"User-Agent": "test"}
    ) == (200, b'{"ok": true}')
    assert requests[0].get_method() == "GET"
    assert requests[0].get_header("User-agent") == "test"

    def raise_http(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        del request, timeout
        raise urllib.error.HTTPError(
            "https://example.test",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error":"invalid"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", raise_http)
    assert _default_transport(
        "POST", "https://example.test/chat", b"{}", 5.0, {}
    ) == (401, b'{"error":"invalid"}')


def test_error_detail_prompt_messages_and_content_helpers() -> None:
    assert _error_detail(b"") == ""
    assert _error_detail(b'{"error": {"message": "m1"}}') == "m1"
    assert _error_detail(b'{"error": {"type": 7, "code": "  "}}') == (
        '{"error": {"type": 7, "code": "  "}}'
    )
    assert _error_detail(b'{"message": "m2"}') == "m2"
    assert _error_detail(b'{"error": 123}') == '{"error": 123}'
    assert _prompt_messages("plain prompt") == [{"role": "user", "content": "plain prompt"}]
    assert _message_content_text(["a", {"text": "b"}, {"text": 3}, "c"]) == "abc"
    assert _message_content_text([]) is None
    assert _message_content_text(None) is None


def test_create_llm_backend_selects_opencode_go_and_fake_default_unchanged(
    tmp_path: Path,
) -> None:
    default_settings = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert isinstance(create_llm_backend(default_settings), FakeLLMBackend)

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        data_dir=tmp_path,
        llm_backend="opencode_go",
        llm_model="deepseek-v4.1-flash",
        llm_opencode_base_url="https://opencode.ai/inference/go/",
        llm_max_tokens=256,
        llm_temperature=0.3,
        llm_timeout_seconds=45.0,
    )
    backend = create_llm_backend(settings)
    assert isinstance(backend, OpenAICompatBackend)
    assert backend.backend_name == "opencode_go"
    assert backend.model_name == "deepseek-v4.1-flash"
    assert backend.base_url == "https://opencode.ai/inference/go"
    assert backend.chat_url == (
        "https://opencode.ai/inference/go/openai/v1/chat/completions"
    )
