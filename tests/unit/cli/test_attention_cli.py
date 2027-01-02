"""CLI tests for ``attention status``."""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

import capsule_memory.cli.attention as attention_cli
from capsule_memory.cli.app import app
from capsule_memory.core.attention import AttentionUnavailableError

runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


def test_attention_status_default_proxy() -> None:
    expected = (
        "attention backend: proxy\n"
        "model: proxy\n"
        "status: available\n"
        "api_models: proxy (opencode_go and ollama do not expose attention)\n"
    )
    result = _run("attention", "status")
    assert result.exit_code == 0, _out(result)
    assert _out(result) == expected


def test_attention_status_real_backend_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Stub:
        backend_name = "transformers"
        model_name = "org/model"

        def check_available(self) -> None:
            return None

    monkeypatch.setattr(attention_cli, "create_attention_provider", lambda settings: _Stub())
    result = _run("attention", "status")
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "attention backend: transformers" in out
    assert "model: org/model" in out
    assert "status: available" in out
    assert "opencode_go and ollama do not expose attention" in out


def test_attention_status_unavailable_exits_1_with_hint_no_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unavailable(_settings: Any) -> Any:
        raise AttentionUnavailableError(
            "attention_backend='llama_cpp' is TODO(Post-prototype): use 'transformers' or 'proxy'"
        )

    monkeypatch.setattr(attention_cli, "create_attention_provider", _unavailable)
    result = _run("attention", "status")
    assert result.exit_code == 1
    out = _out(result)
    assert "error:" in out
    assert "TODO" in out and "transformers" in out
    assert "Traceback" not in out


def test_attention_status_env_llama_cpp_error_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_ATTENTION_BACKEND", "llama_cpp")
    result = _run("attention", "status")
    assert result.exit_code == 1
    out = _out(result)
    assert "attention_backend='llama_cpp' is TODO" in out
    assert "Traceback" not in out
