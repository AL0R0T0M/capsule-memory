"""Tests for the LlamaCppBackend in-memory state hooks used by KVPT v2 (issue #13)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.runtime.llm_llama_cpp import LlamaCppBackend


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.gguf"
    path.write_bytes(b"fake-gguf-payload-for-fingerprint")
    return path


@pytest.fixture
def settings(model_file: Path) -> Settings:
    return Settings(
        llm_backend="llama_cpp",
        llm_model_path=model_file,
        llm_n_ctx=512,
        llm_n_gpu_layers=0,
        llm_temperature=0.2,
        llm_max_tokens=16,
    )


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock_model = Mock()
    mock_model.metadata = {"llama.rope.freq_base": "10000"}
    mock_model.save_state.return_value = b"state-bytes"
    mock_model.tokenize.return_value = [1, 2, 3]
    constructor = Mock(return_value=mock_model)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=constructor))
    return mock_model


def test_fingerprint_tokenizer_id_and_n_ctx(settings: Settings, model_file: Path) -> None:
    backend = LlamaCppBackend(settings)
    expected = hashlib.sha256(model_file.read_bytes()).hexdigest()
    assert backend.n_ctx == 512
    assert backend.model_fingerprint() == expected
    assert backend.tokenizer_id() == f"llama_cpp:gguf:{expected}"
    # cached: works after the file disappears (no second read)
    model_file.unlink()
    assert backend.model_fingerprint() == expected
    assert backend.tokenizer_id() == f"llama_cpp:gguf:{expected}"
    # a fresh backend with a missing path reports the standard hint
    with pytest.raises(LLMUnavailableError, match="LLM_MODEL_PATH"):
        LlamaCppBackend(settings).model_fingerprint()


def test_fingerprint_wraps_read_errors(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(self: Path, *args: object, **kwargs: object) -> object:
        raise OSError("access denied")

    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(LLMUnavailableError, match="Cannot read GGUF"):
        LlamaCppBackend(settings).model_fingerprint()


def test_rope_theta_from_metadata(settings: Settings, model: Mock) -> None:
    backend = LlamaCppBackend(settings)
    assert backend.rope_theta() == 10000.0
    model.metadata = {"llama.rope.freq_base": 500000}
    assert backend.rope_theta() == 500000.0
    for metadata in ({}, {"llama.rope.freq_base": "bad"}, {"llama.rope.freq_base": "0"},
                     {"llama.rope.freq_base": "-1"}, {"llama.rope.freq_base": "nan"},
                     {"llama.rope.freq_base": None}, None, ["not", "a", "mapping"]):
        model.metadata = metadata
        assert backend.rope_theta() is None


def test_save_state_and_load_state(settings: Settings, model: Mock) -> None:
    backend = LlamaCppBackend(settings)
    assert backend.save_state() == b"state-bytes"
    model.save_state.return_value = bytearray(b"other")
    assert backend.save_state() == b"other"
    for empty in (b"", bytearray(), None, "string"):
        model.save_state.return_value = empty
        with pytest.raises(LLMUnavailableError, match="state"):
            backend.save_state()
    model.save_state.side_effect = RuntimeError("boom")
    with pytest.raises(LLMUnavailableError, match="Cannot save"):
        backend.save_state()

    model.load_state.reset_mock()
    backend.load_state(b"state-bytes")
    model.load_state.assert_called_once_with(b"state-bytes")
    backend.load_state(bytearray(b"array"))
    model.load_state.assert_called_with(b"array")
    for bad in (b"", bytearray(), None, "text", 5):
        with pytest.raises(ValueError, match="non-empty bytes"):
            backend.load_state(bad)  # type: ignore[arg-type]
    model.load_state.side_effect = RuntimeError("broken")
    with pytest.raises(LLMUnavailableError, match="Cannot load"):
        backend.load_state(b"state-bytes")


def test_tokenize_text_success_and_errors(settings: Settings, model: Mock) -> None:
    backend = LlamaCppBackend(settings)
    assert backend.tokenize_text("hello") == (1, 2, 3)
    model.tokenize.assert_called_once_with(b"hello", add_bos=True)
    for bad_text in ("", None, 5):
        with pytest.raises(ValueError, match="non-empty string"):
            backend.tokenize_text(bad_text)  # type: ignore[arg-type]
    for reply in ([], "abc", [1, True], [1, -2], [1, "2"], None):
        model.tokenize.return_value = reply
        with pytest.raises(LLMUnavailableError):
            backend.tokenize_text("hello")
    model.tokenize.side_effect = RuntimeError("tokenizer down")
    with pytest.raises(LLMUnavailableError, match="tokenization failed"):
        backend.tokenize_text("hello")


def test_capture_prefix_state_resets_and_evaluates(settings: Settings, model: Mock) -> None:
    backend = LlamaCppBackend(settings)
    state, tokens = backend.capture_prefix_state("prefix text")
    assert state == b"state-bytes"
    assert tokens == (1, 2, 3)
    model.tokenize.assert_called_once_with(b"prefix text", add_bos=True)
    model.eval.assert_called_once_with([1, 2, 3])
    assert model.reset.call_count == 2  # before evaluation and in finally

    model.reset.reset_mock()
    model.eval.reset_mock()
    model.eval.side_effect = RuntimeError("eval failed")
    with pytest.raises(LLMUnavailableError, match="prefix prefill failed"):
        backend.capture_prefix_state("prefix text")
    assert model.reset.call_count == 2  # cleanup still attempted
    model.eval.side_effect = None

    # a model object without reset() is still supported
    stripped = SimpleNamespace(
        metadata={},
        tokenize=lambda data, add_bos=True: [9],
        eval=Mock(),
        save_state=Mock(return_value=b"s"),
        create_completion=Mock(),
    )
    backend._model = stripped  # type: ignore[assignment]
    state2, tokens2 = backend.capture_prefix_state("x")
    assert state2 == b"s" and tokens2 == (9,)
    stripped.eval.assert_called_once_with([9])

    reset_error = Mock()
    reset_error.side_effect = RuntimeError("reset boom")
    stripped.reset = reset_error
    with pytest.raises(LLMUnavailableError, match="Cannot reset"):
        backend.capture_prefix_state("x")
