"""0.11.0 CLI tests: ``llm status`` and ``llm generate`` (fake default, Ollama opt-in)."""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from capsule_memory.cli import llm as llm_cli
from capsule_memory.cli.app import app
from capsule_memory.core.llm import FakeLLMBackend, LLMUnavailableError
from capsule_memory.runtime.llm_ollama import OllamaBackend

runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


class _StubBackend:
    def __init__(
        self,
        *,
        backend_name: str = "ollama",
        model_name: str = "qwen2.5:1.5b-instruct",
        answer: str = "stub answer",
        unavailable: Exception | None = None,
        fail_generate: Exception | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.model_name = model_name
        self.answer = answer
        self.unavailable = unavailable
        self.fail_generate = fail_generate
        self.checks = 0

    def is_available(self) -> bool:
        return self.unavailable is None

    def check_available(self) -> None:
        self.checks += 1
        if self.unavailable is not None:
            raise self.unavailable

    def generate(self, query: str, *, context: Any = (), context_tokens: Any = ()) -> str:
        del context, context_tokens
        if self.fail_generate is not None:
            raise self.fail_generate
        return self.answer


def test_llm_status_and_generate_default_fake() -> None:
    status = _run("llm", "status")
    assert status.exit_code == 0, _out(status)
    assert _out(status) == (
        "llm backend: fake\n"
        "model: fake\n"
        "status: available\n"
    )

    generated = _run("llm", "generate", "привет")
    assert generated.exit_code == 0, _out(generated)
    assert _out(generated).strip() == FakeLLMBackend().generate("привет")


def test_llm_status_ollama_available_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BACKEND", "ollama")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MODEL", "qwen2.5:1.5b-instruct")
    monkeypatch.setattr(
        OllamaBackend,
        "check_available",
        lambda self: None,
    )
    result = _run("llm", "status")
    assert result.exit_code == 0, _out(result)
    assert _out(result) == (
        "llm backend: ollama\n"
        "model: qwen2.5:1.5b-instruct\n"
        "base_url: http://localhost:11434\n"
        "status: available\n"
    )


def test_llm_status_unavailable_exits_1_with_hint_and_no_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BACKEND", "ollama")

    def _down(self: OllamaBackend) -> None:
        raise LLMUnavailableError(
            "cannot connect to Ollama at http://localhost:11434; "
            "start it with `ollama serve` and `ollama pull qwen2.5:1.5b-instruct`"
        )

    monkeypatch.setattr(OllamaBackend, "check_available", _down)
    result = _run("llm", "status")
    assert result.exit_code == 1
    out = _out(result)
    assert "error:" in out
    assert "ollama serve" in out and "ollama pull" in out
    assert "Traceback" not in out


def test_llm_generate_uses_backend_and_maps_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _StubBackend(answer="hello from ollama")
    monkeypatch.setattr(llm_cli, "create_llm_backend", lambda settings: stub)
    result = _run("llm", "generate", "say hello")
    assert result.exit_code == 0, _out(result)
    assert _out(result).strip() == "hello from ollama"
    assert stub.checks == 1

    failing = _StubBackend(
        fail_generate=LLMUnavailableError(
            "Ollama model 'qwen2.5:1.5b-instruct' is not available; "
            "run `ollama pull qwen2.5:1.5b-instruct`"
        )
    )
    monkeypatch.setattr(llm_cli, "create_llm_backend", lambda settings: failing)
    failed = _run("llm", "generate", "say hello")
    assert failed.exit_code == 1
    out = _out(failed)
    assert "error:" in out and "ollama pull" in out
    assert "Traceback" not in out


def test_llm_generate_unavailable_at_check_exits_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _StubBackend(unavailable=LLMUnavailableError("ollama is down"))
    monkeypatch.setattr(llm_cli, "create_llm_backend", lambda settings: stub)
    result = _run("llm", "generate", "hi")
    assert result.exit_code == 1
    assert "error: ollama is down" in _out(result)
    assert "Traceback" not in _out(result)


def test_llm_cli_help_and_root_help() -> None:
    root = _out(_run("--help"))
    assert "llm" in root
    help_out = _out(_run("llm", "--help"))
    assert "status" in help_out and "generate" in help_out
    gen_help = _out(_run("llm", "generate", "--help"))
    assert "Prompt text" in gen_help
    status_help = _out(_run("llm", "status", "--help"))
    assert "--data-dir" in status_help
