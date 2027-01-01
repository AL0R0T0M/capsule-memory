"""0.11.0 tests: OllamaBackend HTTP protocol, availability and clear errors (no network)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

import pytest

from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt
from capsule_memory.runtime.llm_ollama import OllamaBackend, _default_transport

TransportCall = tuple[str, str, bytes | None, float]


def _json_response(payload: Any, *, status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _backend(
    handler: Callable[[str, str, bytes | None, float], tuple[int, bytes]],
    **overrides: Any,
) -> tuple[OllamaBackend, list[TransportCall]]:
    calls: list[TransportCall] = []

    def transport(method: str, url: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
        calls.append((method, url, body, timeout))
        return handler(method, url, body, timeout)

    params: dict[str, Any] = {
        "base_url": "http://localhost:11434/",
        "model": "qwen2.5:1.5b-instruct",
        "n_ctx": 4096,
        "max_tokens": 512,
        "temperature": 0.0,
        "timeout_seconds": 60.0,
        "transport": transport,
    }
    params.update(overrides)
    return OllamaBackend(**params), calls


def test_generate_posts_prompt_options_and_parses_response() -> None:
    backend, calls = _backend(
        lambda method, url, body, timeout: _json_response({"response": "  hello world \n"}),
        n_ctx=2048,
        max_tokens=128,
        temperature=0.25,
        timeout_seconds=7.5,
    )
    assert backend.backend_name == "ollama"
    assert backend.model_name == "qwen2.5:1.5b-instruct"
    assert backend.base_url == "http://localhost:11434"
    answer = backend.generate(
        "What is borscht?",
        context=["First memory", "   ", "Second memory"],
        context_tokens=[1, 2, 3],
    )
    assert answer == "hello world"
    assert len(calls) == 1
    method, url, body, timeout = calls[0]
    assert method == "POST"
    assert url == "http://localhost:11434/api/generate"
    assert timeout == 7.5
    assert body is not None
    sent = json.loads(body.decode("utf-8"))
    assert sent["model"] == "qwen2.5:1.5b-instruct"
    assert sent["prompt"] == build_llm_prompt(
        "What is borscht?", ["First memory", "   ", "Second memory"]
    )
    assert sent["prompt"].count("Memory context:") == 1
    assert sent["stream"] is False
    assert sent["options"] == {
        "temperature": 0.25,
        "num_predict": 128,
        "num_ctx": 2048,
    }


def test_generate_forwards_warnings_to_prompt() -> None:
    backend, calls = _backend(
        lambda method, url, body, timeout: _json_response({"response": "ok"})
    )
    answer = backend.generate(
        "q",
        context=["ctx"],
        warnings=["capsule x: outcome=failed"],
    )
    assert answer == "ok"
    sent = json.loads(calls[0][2].decode("utf-8"))
    expected = build_llm_prompt(
        "q", ["ctx"], warnings=["capsule x: outcome=failed"]
    )
    assert sent["prompt"] == expected
    assert "Warnings:\n- capsule x: outcome=failed" in sent["prompt"]


def test_check_available_tags_and_model_matching() -> None:
    backend, calls = _backend(
        lambda method, url, body, timeout: _json_response(
            {"models": [{"name": "other:latest"}, {"name": "qwen2.5:1.5b-instruct"}]}
        )
    )
    backend.check_available()
    assert calls == [
        ("GET", "http://localhost:11434/api/tags", None, 60.0)
    ]
    assert backend.is_available() is True
    assert len(calls) == 2

    # model without an explicit tag matches :latest (Ollama default tag convention)
    latest_backend, _ = _backend(
        lambda method, url, body, timeout: _json_response(
            {"models": [{"name": "llama3.2:latest"}]}
        ),
        model="llama3.2",
    )
    assert latest_backend.is_available() is True

    missing_backend, _ = _backend(
        lambda method, url, body, timeout: _json_response(
            {"models": [{"name": "other:latest"}]}
        )
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        missing_backend.check_available()
    message = str(excinfo.value)
    assert "qwen2.5:1.5b-instruct" in message
    assert "`ollama pull qwen2.5:1.5b-instruct`" in message
    assert missing_backend.is_available() is False


@pytest.mark.parametrize(
    "payload",
    [{}, {"models": "nope"}, {"models": [1, {"name": 5}]}, [], None],
)
def test_check_available_malformed_tags_means_unavailable(payload: Any) -> None:
    backend, _ = _backend(lambda method, url, body, timeout: _json_response(payload))
    with pytest.raises(LLMUnavailableError, match="ollama pull"):
        backend.check_available()
    assert backend.is_available() is False


def test_connection_error_has_ollama_serve_hint_and_no_fake_fallback() -> None:
    def fail(method: str, url: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
        raise urllib.error.URLError("connection refused")

    backend, _ = _backend(fail)
    for action in (backend.check_available, lambda: backend.generate("hi")):
        with pytest.raises(LLMUnavailableError) as excinfo:
            action()
        message = str(excinfo.value)
        assert "cannot connect to Ollama at http://localhost:11434" in message
        assert "ollama serve" in message
        assert "qwen2.5:1.5b-instruct" in message
        assert "Мок-ответ" not in message


def test_timeout_has_clear_message() -> None:
    def fail(method: str, url: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
        raise TimeoutError("timed out")

    backend, _ = _backend(fail, timeout_seconds=3.5)
    with pytest.raises(LLMUnavailableError) as excinfo:
        backend.generate("hi")
    message = str(excinfo.value)
    assert "timed out" in message
    assert "3.5s" in message
    assert "qwen2.5:1.5b-instruct" in message


def test_http_404_and_model_not_found_error_mentions_ollama_pull() -> None:
    backend, _ = _backend(
        lambda method, url, body, timeout: _json_response(
            {"error": "model 'qwen2.5:1.5b-instruct' not found"}, status=404
        )
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        backend.generate("hi")
    message = str(excinfo.value)
    assert "`ollama pull qwen2.5:1.5b-instruct`" in message
    assert "not found" in message

    backend200, _ = _backend(
        lambda method, url, body, timeout: _json_response(
            {"error": "model qwen2.5:1.5b-instruct not found, pull it"}, status=400
        )
    )
    with pytest.raises(LLMUnavailableError, match="ollama pull"):
        backend200.generate("hi")


def test_http_500_and_invalid_responses_are_wrapped() -> None:
    backend500, _ = _backend(
        lambda method, url, body, timeout: _json_response({"error": "boom"}, status=500)
    )
    with pytest.raises(LLMUnavailableError, match="HTTP 500"):
        backend500.generate("hi")
    backend500_text, _ = _backend(
        lambda method, url, body, timeout: (500, b"internal server error")
    )
    with pytest.raises(LLMUnavailableError, match="internal server error"):
        backend500_text.check_available()

    bad_json, _ = _backend(lambda method, url, body, timeout: (200, b"not json"))
    with pytest.raises(LLMUnavailableError, match="invalid JSON"):
        bad_json.generate("hi")
    bad_json_tags, _ = _backend(lambda method, url, body, timeout: (200, b"{"))
    with pytest.raises(LLMUnavailableError, match="invalid JSON"):
        bad_json_tags.check_available()

    non_object, _ = _backend(lambda method, url, body, timeout: (200, b"[]"))
    with pytest.raises(LLMUnavailableError, match="non-object response"):
        non_object.generate("hi")

    for payload in ({}, {"response": ""}, {"response": "   "}, {"response": 5}):
        empty, _ = _backend(lambda method, url, body, timeout, p=payload: _json_response(p))
        with pytest.raises(LLMUnavailableError, match="empty response"):
            empty.generate("hi")


def test_default_transport_urllib_success_and_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Response:
        status = 200

        def read(self) -> bytes:
            return b'{"response":"ok"}'

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

    seen: list[urllib.request.Request] = []
    timeouts: list[float] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        seen.append(request)
        timeouts.append(timeout)
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    status, raw = _default_transport(
        "POST", "http://localhost:11434/api/generate", b'{"a":1}', 4.5
    )
    assert (status, raw) == (200, b'{"response":"ok"}')
    assert seen[0].get_method() == "POST"
    assert seen[0].data == b'{"a":1}'
    assert seen[0].get_header("Content-type") == "application/json"

    status_get, body_get = _default_transport(
        "GET", "http://localhost:11434/api/tags", None, 1.0
    )
    assert (status_get, body_get) == (200, b'{"response":"ok"}')
    assert seen[1].get_method() == "GET"
    assert seen[1].data is None
    assert timeouts == [4.5, 1.0]

    def http_error(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.HTTPError(
            "http://localhost:11434/api/generate",
            404,
            "Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"model not found"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", http_error)
    status_err, body_err = _default_transport(
        "POST", "http://localhost:11434/api/generate", b"{}", 2.0
    )
    assert status_err == 404
    assert body_err == b'{"error":"model not found"}'


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"base_url": ""}, "llm_base_url"),
        ({"base_url": "   "}, "llm_base_url"),
        ({"base_url": "ftp://localhost:11434"}, "llm_base_url"),
        ({"base_url": "localhost:11434"}, "llm_base_url"),
        ({"model": ""}, "llm_model"),
        ({"model": "  "}, "llm_model"),
        ({"n_ctx": 0}, "llm_n_ctx"),
        ({"n_ctx": True}, "llm_n_ctx"),
        ({"max_tokens": 0}, "llm_max_tokens"),
        ({"max_tokens": True}, "llm_max_tokens"),
        ({"temperature": -0.1}, "llm_temperature"),
        ({"temperature": 2.1}, "llm_temperature"),
        ({"temperature": True}, "llm_temperature"),
        ({"timeout_seconds": 0.0}, "llm_timeout_seconds"),
        ({"timeout_seconds": True}, "llm_timeout_seconds"),
    ],
)
def test_constructor_validation(overrides: dict[str, Any], message: str) -> None:
    params: dict[str, Any] = {
        "base_url": "http://localhost:11434",
        "model": "m",
        "transport": lambda method, url, body, timeout: (200, b"{}"),
    }
    params.update(overrides)
    with pytest.raises(ValueError, match=message):
        OllamaBackend(**params)
