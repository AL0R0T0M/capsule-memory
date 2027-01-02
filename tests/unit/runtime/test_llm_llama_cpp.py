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
    assert not hasattr(backend, "save_state")
    assert not hasattr(backend, "load_state")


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


@pytest.fixture
def snapshot(settings, llama, tmp_path, monkeypatch):
    import numpy as np

    binding = sys.modules["llama_cpp"]
    monkeypatch.setattr(binding, "__version__", "0.3.38", raising=False)
    monkeypatch.setattr(binding, "LlamaState", SimpleNamespace, raising=False)
    model = llama.return_value
    model.n_ctx.return_value = 256
    model.n_vocab.return_value = 10
    model.input_ids = np.full(256, 7, dtype=np.int32)
    model.scores = np.full((256, 10), 123, dtype=np.float32)
    model.save_state.return_value = SimpleNamespace(
        n_tokens=2,
        seed=41,
        input_ids=model.input_ids,
        llama_state=b"native",
        llama_state_size=6,
    )
    path = tmp_path / "snapshot.bin"
    backend = LlamaCppBackend(settings)
    backend.state_save_file(path)
    return backend, model, path


def test_native_roundtrip(snapshot):
    backend, model, path = snapshot
    backend.state_load_file(str(path))
    state = model.load_state.call_args.args[0]
    assert state.llama_state == b"native" and state.seed == 41
    assert state.n_tokens == 2 and state.llama_state_size == 6
    assert state.input_ids[:3].tolist() == [7, 7, 0]
    assert not state.scores.any()


@pytest.mark.parametrize("change", ["KVPT", "version", "truncated", "checksum", "extra"])
def test_bad_file_never_reaches_binding(snapshot, change):
    backend, model, path = snapshot
    data = path.read_bytes()
    path.write_bytes(
        {
            "KVPT": b"KVPT",
            "version": data[:4] + bytes([2]) + data[5:],
            "truncated": data[:-1],
            "checksum": data.replace(b"native", b"broken"),
            "extra": data + b"x",
        }[change]
    )
    with pytest.raises(LLMUnavailableError, match=r"native|Native"):
        backend.state_load_file(path)
    model.load_state.assert_not_called()


@pytest.mark.parametrize("field", ["context", "gguf_sha256", "gpu_layers", "llama_cpp_python"])
def test_identity_mismatch(snapshot, settings, field, monkeypatch):
    _, model, path = snapshot
    if field == "context":
        model.n_ctx.return_value = 512
    elif field == "gguf_sha256":
        settings.llm_model_path.write_bytes(b"other")
    elif field == "gpu_layers":
        settings.llm_n_gpu_layers = 0
    else:
        monkeypatch.setattr(sys.modules["llama_cpp"], "__version__", "different")
    with pytest.raises(LLMUnavailableError, match=field):
        LlamaCppBackend(settings).state_load_file(path)
    model.load_state.assert_not_called()


def test_failed_native_load_discards_context(snapshot, llama):
    backend, model, path = snapshot
    model.load_state.side_effect = RuntimeError("restore failed")
    with pytest.raises(LLMUnavailableError, match="restore failed"):
        backend.state_load_file(path)
    backend.check_available()
    assert llama.call_count == 2


def test_failed_write_preserves_files(snapshot, settings, monkeypatch):
    backend, _, path = snapshot
    before = path.read_bytes()
    with pytest.raises(LLMUnavailableError, match="must differ"):
        backend.state_save_file(settings.llm_model_path)
    monkeypatch.setattr(
        "capsule_memory.runtime.llama_state.os.replace", Mock(side_effect=OSError("disk"))
    )
    with pytest.raises(LLMUnavailableError, match="disk"):
        backend.state_save_file(path)
    assert path.read_bytes() == before
    assert set(path.parent.iterdir()) == {settings.llm_model_path, path}


@pytest.mark.slow
def test_native_file_real_model(tmp_path):
    settings = Settings(llm_backend="llama_cpp")
    if not settings.llm_model_path or not settings.llm_model_path.is_file():
        pytest.skip("Set CAPSULE_MEMORY_LLM_MODEL_PATH to a local GGUF")
    pytest.importorskip("llama_cpp")
    backend = LlamaCppBackend(settings)
    prompt = "Once upon a time"
    assert backend.generate(prompt)
    path = tmp_path / "native.bin"
    backend.state_save_file(path)
    count = backend._model.n_tokens
    del backend
    restored = LlamaCppBackend(settings)
    restored.state_load_file(path)
    assert restored._model.n_tokens == count > 0
    assert restored.generate(prompt)
