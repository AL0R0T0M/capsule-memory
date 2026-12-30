"""Slow real local LLM tests (Ollama; excluded from CI via ``-m "not slow"``).

Run with a local Ollama server and the default 1.5B model::

    ollama pull qwen2.5:1.5b-instruct
    uv run pytest -m slow

Override the model/server with ``CAPSULE_MEMORY_LLM_MODEL`` /
``CAPSULE_MEMORY_LLM_BASE_URL``. Tests skip with a clear reason when Ollama or the
configured model is unavailable.
"""

from __future__ import annotations

import os

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.runtime.llm_ollama import OllamaBackend

pytestmark = pytest.mark.slow

DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_BASE_URL = "http://localhost:11434"


def _ollama_backend() -> tuple[OllamaBackend, str]:
    model = os.environ.get("CAPSULE_MEMORY_LLM_MODEL", DEFAULT_MODEL)
    base_url = os.environ.get("CAPSULE_MEMORY_LLM_BASE_URL", DEFAULT_BASE_URL)
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        llm_backend="ollama",
        llm_model=model,
        llm_base_url=base_url,
        llm_timeout_seconds=120.0,
    )
    assert settings.llm_backend == "ollama"
    backend = OllamaBackend(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        n_ctx=settings.llm_n_ctx,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    try:
        backend.check_available()
    except LLMUnavailableError as exc:
        pytest.skip(f"Ollama is not available: {exc}")
    return backend, model


def test_ollama_generate_returns_nonempty_answer_and_model_name() -> None:
    backend, expected_model = _ollama_backend()
    assert backend.backend_name == "ollama"
    assert backend.model_name == expected_model
    answer = backend.generate(
        "Ответь одним коротким предложением: что такое капсульная память?",
        context=["Capsule memory stores reusable attempts with provenance."],
    )
    assert isinstance(answer, str)
    assert answer.strip() != ""


def test_ollama_unavailable_error_is_clear_for_bad_endpoint() -> None:
    backend = OllamaBackend(
        base_url="http://127.0.0.1:9",
        model="missing-model",
        timeout_seconds=1.0,
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        backend.check_available()
    message = str(excinfo.value)
    assert "ollama" in message.lower()
    assert "missing-model" in message or "127.0.0.1:9" in message
