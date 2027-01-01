import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt
from capsule_memory.runtime.llm import create_llm_backend
from capsule_memory.runtime.llm_llama_cpp import LlamaCppBackend


@pytest.fixture
def settings(tmp_path):
    model = tmp_path / "tiny.gguf"
    model.touch()
    return Settings(
        llm_backend="llama_cpp",
        llm_model_path=model,
        llm_n_ctx=256,
        llm_n_gpu_layers=-1,
        llm_temperature=0.4,
        llm_max_tokens=12,
    )


@pytest.fixture
def llama(monkeypatch):
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=constructor))
    return constructor


def test_generation_uses_shared_prompt_and_settings(settings, llama):
    backend = create_llm_backend(settings)
    assert isinstance(backend, LlamaCppBackend)
    llama.assert_not_called()
    assert backend.is_available()
    model = llama.return_value
    model.create_completion.return_value = {"choices": [{"text": " answer "}]}
    assert (
        backend.generate("why?", context=["fact"], context_tokens=[42], warnings=["note"])
        == "answer"
    )
    llama.assert_called_once_with(
        model_path=str(settings.llm_model_path), n_ctx=256, n_gpu_layers=-1, verbose=False
    )
    model.create_completion.assert_called_once_with(
        prompt=build_llm_prompt("why?", ["fact"], warnings=["note"]),
        temperature=0.4,
        max_tokens=12,
        stream=False,
    )
    # 2.0.0.dev0 (post-prototype #13): in-memory state hooks are back for KVPT v2 real KV.
    assert callable(backend.save_state)
    assert callable(backend.load_state)


def test_missing_model_or_package(settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    backend = create_llm_backend(settings)
    assert not backend.is_available()
    with pytest.raises(LLMUnavailableError, match="uv sync"):
        backend.generate("query")
    settings.llm_model_path.unlink()
    with pytest.raises(LLMUnavailableError, match="LLM_MODEL_PATH"):
        backend.check_available()


@pytest.mark.parametrize(
    "reply", [None, {}, {"choices": []}, {"choices": [{"text": " "}]}, RuntimeError("overflow")]
)
def test_bad_response(settings, llama, reply):
    llama.return_value.create_completion.side_effect = [reply]
    with pytest.raises(LLMUnavailableError, match="llama_cpp"):
        create_llm_backend(settings).generate("hello")


def test_invalid_gguf(settings, llama):
    llama.side_effect = ValueError("bad magic")
    with pytest.raises(LLMUnavailableError, match="GGUF"):
        create_llm_backend(settings).check_available()


@pytest.mark.slow
def test_local_gguf():
    backend = create_llm_backend(Settings(llm_backend="llama_cpp"))
    try:
        backend.check_available()
    except LLMUnavailableError as exc:
        pytest.skip(str(exc))
    assert backend.generate("Write the numbers one through five.")
