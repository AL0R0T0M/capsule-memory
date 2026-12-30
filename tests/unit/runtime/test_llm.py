"""0.11.0 tests: LLMBackend Protocol, FakeLLMBackend and the backend factory."""

from __future__ import annotations

from pathlib import Path

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import (
    FakeLLMBackend,
    LLMBackend,
    LLMUnavailableError,
    build_llm_prompt,
    fake_generate,
)
from capsule_memory.runtime.executor import FakeEncoder
from capsule_memory.runtime.llm import create_llm_backend
from capsule_memory.runtime.llm_ollama import OllamaBackend


def test_fake_backend_is_llm_backend_and_always_available() -> None:
    backend = FakeLLMBackend()
    assert isinstance(backend, LLMBackend)
    assert backend.backend_name == "fake"
    assert backend.model_name == "fake"
    assert backend.is_available() is True
    assert backend.check_available() is None
    assert FakeLLMBackend(model_name="custom-fake").model_name == "custom-fake"
    with pytest.raises(ValueError, match="model_name"):
        FakeLLMBackend(model_name=" ")
    assert issubclass(LLMUnavailableError, RuntimeError)


def test_fake_backend_matches_fake_encoder_generate_exactly() -> None:
    encoder = FakeEncoder(vocab_size=500, embedding_dim=8)
    backend = FakeLLMBackend()
    cases = [
        ("привет", []),
        ("как сварить борщ?", [1, 2, 3, 4]),
        ("", []),
        ("a" * 100, [42, 7]),
    ]
    for query, tokens in cases:
        expected = encoder.generate(query, tokens)
        assert backend.generate(query, context_tokens=tokens) == expected
        assert backend.generate(query, context=["ignored text"], context_tokens=tokens) == expected
        assert fake_generate(query, tokens) == expected


def test_build_llm_prompt_includes_context_and_query_deterministically() -> None:
    prompt = build_llm_prompt(
        "  Что такое борщ?  ",
        ["first memory", "   ", "second memory", "\nthird memory\n"],
    )
    assert "User: Что такое борщ?" in prompt
    assert "Memory context:" in prompt
    assert "[1] first memory" in prompt
    assert "[2] second memory" in prompt
    assert "[3] third memory" in prompt
    assert "[4]" not in prompt
    assert prompt.endswith("Assistant:")
    assert prompt == build_llm_prompt(
        "  Что такое борщ?  ",
        ["first memory", "   ", "second memory", "\nthird memory\n"],
    )
    no_context = build_llm_prompt("hello")
    assert "Memory context:" not in no_context
    assert "User: hello" in no_context
    with pytest.raises(ValueError, match="query must be a string"):
        build_llm_prompt(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence of strings"):
        build_llm_prompt("q", "not-a-sequence-of-items")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"context\[0\] must be a string"):
        build_llm_prompt("q", [123])  # type: ignore[list-item]


def test_fake_generate_validates_query_type() -> None:
    with pytest.raises(ValueError, match="query must be a string"):
        fake_generate(5)  # type: ignore[arg-type]


def test_factory_selects_fake_by_default_and_ollama_when_configured(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    default = create_llm_backend(settings)
    assert isinstance(default, FakeLLMBackend)
    assert default.backend_name == "fake"

    ollama = create_llm_backend(
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            data_dir=tmp_path,
            llm_backend="ollama",
            llm_model="qwen2.5:1.5b-instruct",
            llm_base_url="http://127.0.0.1:11434/",
            llm_n_ctx=2048,
            llm_max_tokens=128,
            llm_temperature=0.2,
            llm_timeout_seconds=5.0,
        )
    )
    assert isinstance(ollama, OllamaBackend)
    assert isinstance(ollama, LLMBackend)
    assert ollama.backend_name == "ollama"
    assert ollama.model_name == "qwen2.5:1.5b-instruct"
    assert ollama.base_url == "http://127.0.0.1:11434"


def test_factory_rejects_unknown_backend(tmp_path: Path) -> None:
    settings = Settings.model_construct(data_dir=tmp_path, llm_backend="other")
    with pytest.raises(ValueError, match="unknown llm_backend"):
        create_llm_backend(settings)  # type: ignore[arg-type]
