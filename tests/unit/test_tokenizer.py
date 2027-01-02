"""Tests for the post-prototype (#16) TokenizerBackend: fake/llama_cpp/transformers."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import msgpack
import pytest

import capsule_memory.core.tokenizer as tokenizer_module
import capsule_memory.runtime.executor as executor_module
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsuleMeta
from capsule_memory.core.embedding import decode_tokens, embed_tokens, hash_tokens
from capsule_memory.core.tokenizer import (
    FakeTokenizer,
    LlamaCppTokenizer,
    TokenizerBackend,
    TokenizerUnavailableError,
    TransformersTokenizer,
    create_tokenizer_backend,
)
from capsule_memory.format import codec
from capsule_memory.format.header import CorruptDataError
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import FakeEncoder, TurnExecutor, TurnInput

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# --- FakeTokenizer -----------------------------------------------------------------------


def test_fake_tokenizer_is_backend_and_matches_hash_tokens() -> None:
    tokenizer = FakeTokenizer(vocab_size=500)
    assert isinstance(tokenizer, TokenizerBackend)
    assert tokenizer.backend_name == "hash"
    assert tokenizer.model_name == "hash"
    assert tokenizer.vocab_size == 500
    assert tokenizer.is_available() is True
    assert tokenizer.check_available() is None
    text = "привет, capsule memory 42!"
    tokens = tokenizer.encode(text)
    assert tokens == hash_tokens(text, vocab_size=500)
    assert tokenizer.decode(tokens) == decode_tokens(tokens)
    assert tokenizer.encode(tokenizer.decode(tokens)) == tokens
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    with pytest.raises(ValueError, match="text must be a string"):
        tokenizer.encode(123)  # type: ignore[arg-type]


def test_fake_tokenizer_defaults_and_validation() -> None:
    tokenizer = FakeTokenizer()
    assert tokenizer.vocab_size == 32_000
    for bad in (0, -1, True, 1.5, "500"):
        with pytest.raises(ValueError, match="vocab_size"):
            FakeTokenizer(vocab_size=bad)  # type: ignore[arg-type]


def test_config_tokenizer_defaults_env_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    default = _settings()
    assert default.tokenizer_backend == "hash"
    assert default.tokenizer_model is None
    assert default.tokenizer_id == "fake-tokenizer-v1"

    monkeypatch.setenv("CAPSULE_MEMORY_TOKENIZER_BACKEND", "transformers")
    monkeypatch.setenv("CAPSULE_MEMORY_TOKENIZER_MODEL", "  org/model  ")
    from_env = _settings()
    assert from_env.tokenizer_backend == "transformers"
    assert from_env.tokenizer_model == "org/model"

    with pytest.raises(ValueError, match="tokenizer_model"):
        _settings(tokenizer_model="   ")
    with pytest.raises(ValueError):
        _settings(tokenizer_backend="bogus")  # type: ignore[arg-type]


def test_create_tokenizer_backend_hash_and_unknown() -> None:
    settings = _settings(vocab_size=777)
    tokenizer = create_tokenizer_backend(settings)
    assert isinstance(tokenizer, FakeTokenizer)
    assert tokenizer.vocab_size == 777
    assert tokenizer.model_name == "hash"
    bogus = SimpleNamespace(tokenizer_backend="bogus", vocab_size=10)
    with pytest.raises(ValueError, match="unknown tokenizer_backend"):
        create_tokenizer_backend(bogus)  # type: ignore[arg-type]


# --- LlamaCppTokenizer -------------------------------------------------------------------


class _FakeLlama:
    instances: ClassVar[list[_FakeLlama]] = []
    fail_init: ClassVar[Exception | None] = None

    def __init__(self, **kwargs: Any) -> None:
        if self.fail_init is not None:
            raise self.fail_init
        self.kwargs = kwargs
        self.tokenize_calls: list[tuple[bytes, bool]] = []
        self.detokenize_calls: list[list[int]] = []
        _FakeLlama.instances.append(self)

    def n_vocab(self) -> int:
        return 1000

    def tokenize(self, data: bytes, *, add_bos: bool = True) -> list[int]:
        self.tokenize_calls.append((data, add_bos))
        return [11, 22, 33]

    def detokenize(self, tokens: list[int]) -> bytes:
        self.detokenize_calls.append(list(tokens))
        if tokens == [99]:
            raise RuntimeError("detokenize boom")
        return b"decoded:" + b",".join(str(token).encode() for token in tokens)


@pytest.fixture
def gguf_file(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.gguf"
    path.write_bytes(b"fake-gguf-payload-for-tokenizer")
    return path


@pytest.fixture
def fake_llama(monkeypatch: pytest.MonkeyPatch) -> type[_FakeLlama]:
    _FakeLlama.instances = []
    _FakeLlama.fail_init = None
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=_FakeLlama))
    return _FakeLlama


def test_llama_cpp_tokenizer_unavailable_without_path_or_package(
    gguf_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = LlamaCppTokenizer()
    assert missing.backend_name == "llama_cpp"
    assert missing.model_name == "llama_cpp:unconfigured"
    assert missing.is_available() is False
    with pytest.raises(TokenizerUnavailableError, match=r"TOKENIZER_MODEL.*LLM_MODEL_PATH"):
        missing.check_available()
    with pytest.raises(TokenizerUnavailableError, match="TOKENIZER_MODEL"):
        _ = missing.vocab_size

    no_pkg = LlamaCppTokenizer(model_path=gguf_file)

    def _no_module(name: str) -> Any:
        raise ImportError(f"no module {name}")

    monkeypatch.setattr(tokenizer_module, "import_module", _no_module)
    assert no_pkg.is_available() is False
    with pytest.raises(TokenizerUnavailableError, match=r"uv sync --extra llama-cpp"):
        no_pkg.check_available()


def test_llama_cpp_tokenizer_mock_success_and_errors(
    gguf_file: Path, fake_llama: type[_FakeLlama], monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = LlamaCppTokenizer(model_path=str(gguf_file), n_ctx=128)
    assert tokenizer.is_available() is True
    assert tokenizer.vocab_size == 1000
    instance = fake_llama.instances[0]
    assert instance.kwargs == {
        "model_path": str(gguf_file),
        "n_ctx": 128,
        "n_gpu_layers": 0,
        "verbose": False,
    }
    expected_name = f"llama_cpp:gguf:{hashlib.sha256(gguf_file.read_bytes()).hexdigest()}"
    assert tokenizer.model_name == expected_name
    assert tokenizer.encode("hello") == [11, 22, 33]
    assert instance.tokenize_calls == [(b"hello", False)]
    assert tokenizer.decode([11, 22, 33]) == "decoded:11,22,33"
    assert instance.detokenize_calls == [[11, 22, 33]]
    assert tokenizer.decode([]) == ""
    # cached model: a second call does not reload
    tokenizer.check_available()
    assert len(fake_llama.instances) == 1

    with pytest.raises(ValueError, match="text must be a string"):
        tokenizer.encode(None)  # type: ignore[arg-type]
    for bad in ([True], [-1], ["1"], "abc"):
        with pytest.raises(ValueError, match=r"token id|sequence"):
            tokenizer.decode(bad)  # type: ignore[arg-type]
    with pytest.raises(TokenizerUnavailableError, match="detokenization failed"):
        tokenizer.decode([99])
    instance.tokenize = lambda data, add_bos=False: "not-a-list"
    with pytest.raises(TokenizerUnavailableError, match="non-list"):
        tokenizer.encode("x")
    instance.tokenize = lambda data, add_bos=False: [-5]
    with pytest.raises(ValueError, match="token id"):
        tokenizer.encode("x")
    instance.tokenize = lambda data, add_bos=False: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(TokenizerUnavailableError, match="tokenization failed"):
        tokenizer.encode("x")
    instance.detokenize = lambda tokens: 123
    with pytest.raises(TokenizerUnavailableError, match="non-text"):
        tokenizer.decode([1])

    # invalid constructor args
    for bad_ctx in (0, -1, True, "128"):
        with pytest.raises(ValueError, match="n_ctx"):
            LlamaCppTokenizer(model_path=gguf_file, n_ctx=bad_ctx)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model_path"):
        LlamaCppTokenizer(model_path=123)  # type: ignore[arg-type]
    blank = LlamaCppTokenizer(model_path="   ")
    assert blank.model_name == "llama_cpp:unconfigured"

    # construction failure is wrapped
    fake_llama.fail_init = RuntimeError("bad gguf")
    broken = LlamaCppTokenizer(model_path=gguf_file)
    with pytest.raises(TokenizerUnavailableError, match="Cannot load"):
        broken.check_available()


def test_llama_cpp_tokenizer_vocab_fallbacks_and_read_error(
    gguf_file: Path, fake_llama: type[_FakeLlama], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _NoVocab:
        def __init__(self, **kwargs: Any) -> None:
            self.tokenizer_ = SimpleNamespace(n_vocab=lambda: 321)

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=_NoVocab))
    assert LlamaCppTokenizer(model_path=gguf_file).vocab_size == 321

    class _NoVocab2:
        def __init__(self, **kwargs: Any) -> None:
            pass

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=_NoVocab2))
    with pytest.raises(TokenizerUnavailableError, match="vocab_size"):
        LlamaCppTokenizer(model_path=gguf_file).check_available()

    def _deny(self: Path, *args: object, **kwargs: object) -> object:
        raise OSError("access denied")

    monkeypatch.setattr(Path, "open", _deny)
    with pytest.raises(TokenizerUnavailableError, match="Cannot read GGUF"):
        _ = LlamaCppTokenizer(model_path=gguf_file).model_name


def test_llama_cpp_tokenizer_extra_branches(
    gguf_file: Path, fake_llama: type[_FakeLlama]
) -> None:
    with pytest.raises(TokenizerUnavailableError, match="TOKENIZER_MODEL"):
        LlamaCppTokenizer()._fingerprint_hex()
    tokenizer = LlamaCppTokenizer(model_path=gguf_file)
    tokenizer.check_available()
    instance = fake_llama.instances[0]

    def _str_detokenize(tokens: list[int]) -> str:
        return "text:" + ",".join(str(token) for token in tokens)

    instance.detokenize = _str_detokenize
    assert tokenizer.decode([4, 5]) == "text:4,5"


def test_create_tokenizer_backend_llama_cpp_path_precedence(
    gguf_file: Path, tmp_path: Path, fake_llama: type[_FakeLlama]
) -> None:
    other = tmp_path / "other.gguf"
    other.write_bytes(b"other")
    preferred = _settings(
        tokenizer_backend="llama_cpp", tokenizer_model=str(gguf_file), llm_model_path=other
    )
    tokenizer = create_tokenizer_backend(preferred)
    assert isinstance(tokenizer, LlamaCppTokenizer)
    assert fake_llama.instances[-1].kwargs["model_path"] == str(gguf_file)
    assert tokenizer.model_name.startswith("llama_cpp:gguf:")

    fallback = _settings(tokenizer_backend="llama_cpp", llm_model_path=other)
    create_tokenizer_backend(fallback)
    assert fake_llama.instances[-1].kwargs["model_path"] == str(other)

    with pytest.raises(TokenizerUnavailableError, match="TOKENIZER_MODEL"):
        create_tokenizer_backend(_settings(tokenizer_backend="llama_cpp"))


# --- TransformersTokenizer ---------------------------------------------------------------


class _FakeAutoTokenizer:
    instances: ClassVar[list[_FakeAutoTokenizer]] = []
    fail_load: ClassVar[Exception | None] = None

    def __init__(self, vocab_size: int = 50257) -> None:
        self.vocab_size = vocab_size
        self.encode_calls: list[tuple[str, bool]] = []
        self.decode_calls: list[tuple[list[int], bool]] = []

    @classmethod
    def from_pretrained(cls, name: str) -> _FakeAutoTokenizer:
        if cls.fail_load is not None:
            raise cls.fail_load
        instance = cls()
        instance.loaded_name = name  # type: ignore[attr-defined]
        cls.instances.append(instance)
        return instance

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        self.encode_calls.append((text, add_special_tokens))
        if text == "boom":
            raise RuntimeError("encode boom")
        return [ord(char) for char in text]

    def decode(self, tokens: list[int], *, skip_special_tokens: bool = True) -> str:
        self.decode_calls.append((list(tokens), skip_special_tokens))
        if tokens == [99]:
            raise RuntimeError("decode boom")
        return "".join(chr(token) for token in tokens)


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> type[_FakeAutoTokenizer]:
    _FakeAutoTokenizer.instances = []
    _FakeAutoTokenizer.fail_load = None
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=_FakeAutoTokenizer),
    )
    return _FakeAutoTokenizer


def test_transformers_tokenizer_unavailable_without_model_or_package(
    gguf_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unconfigured = TransformersTokenizer()
    assert unconfigured.backend_name == "transformers"
    assert unconfigured.model_name == "transformers:unconfigured"
    assert unconfigured.is_available() is False
    with pytest.raises(TokenizerUnavailableError, match="CAPSULE_MEMORY_TOKENIZER_MODEL"):
        unconfigured.check_available()
    with pytest.raises(TokenizerUnavailableError, match="CAPSULE_MEMORY_TOKENIZER_MODEL"):
        _ = unconfigured.vocab_size
    with pytest.raises(ValueError, match="model_name"):
        TransformersTokenizer(model_name=123)  # type: ignore[arg-type]
    assert TransformersTokenizer(model_name="   ").model_name == "transformers:unconfigured"

    missing_pkg = TransformersTokenizer(model_name="org/model")

    def _no_module(name: str) -> Any:
        raise ImportError(f"no module {name}")

    monkeypatch.setattr(tokenizer_module, "import_module", _no_module)
    with pytest.raises(TokenizerUnavailableError, match=r"uv sync --extra transformers"):
        missing_pkg.check_available()


def test_transformers_tokenizer_mock_success_and_errors(
    fake_transformers: type[_FakeAutoTokenizer], monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = TransformersTokenizer(model_name="  org/model  ")
    assert tokenizer.model_name == "org/model"
    assert tokenizer.is_available() is True
    assert tokenizer.vocab_size == 50257
    instance = fake_transformers.instances[0]
    assert instance.loaded_name == "org/model"  # type: ignore[attr-defined]
    assert tokenizer.encode("hi!") == [ord("h"), ord("i"), ord("!")]
    assert instance.encode_calls == [("hi!", False)]
    assert tokenizer.decode([104, 105]) == "hi"
    assert instance.decode_calls == [([104, 105], False)]
    assert tokenizer.decode([]) == ""
    tokenizer.check_available()
    assert len(fake_transformers.instances) == 1

    with pytest.raises(ValueError, match="text must be a string"):
        tokenizer.encode(5)  # type: ignore[arg-type]
    for bad in ([True], [-1], [1.5], "abc"):
        with pytest.raises(ValueError, match=r"token id|sequence"):
            tokenizer.decode(bad)  # type: ignore[arg-type]
    with pytest.raises(TokenizerUnavailableError, match="tokenization failed"):
        tokenizer.encode("boom")
    with pytest.raises(TokenizerUnavailableError, match="detokenization failed"):
        tokenizer.decode([99])
    instance.decode = lambda tokens, skip_special_tokens=True: b"bytes"
    with pytest.raises(TokenizerUnavailableError, match="non-text"):
        tokenizer.decode([1])
    instance.encode = lambda text, add_special_tokens=False: "not-list"
    with pytest.raises(TokenizerUnavailableError, match="non-list"):
        tokenizer.encode("x")
    instance.encode = lambda text, add_special_tokens=False: [-2]
    with pytest.raises(ValueError, match="token id"):
        tokenizer.encode("x")

    fake_transformers.fail_load = RuntimeError("no such model")
    broken = TransformersTokenizer(model_name="org/missing")
    with pytest.raises(TokenizerUnavailableError, match="Cannot load transformers tokenizer"):
        broken.check_available()

    class _LenOnly:
        vocab_size = None

        def __init__(self) -> None:
            self.tokenizer = True

        def __len__(self) -> int:
            return 17

        @classmethod
        def from_pretrained(cls, name: str) -> _LenOnly:
            return cls()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=_LenOnly))
    use_len = TransformersTokenizer(model_name="org/len")
    assert use_len.vocab_size == 17

    class _NoVocabNoLen:
        vocab_size = None

        @classmethod
        def from_pretrained(cls, name: str) -> _NoVocabNoLen:
            return cls()

        def __len__(self) -> int:
            raise TypeError("no length")

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=_NoVocabNoLen)
    )
    with pytest.raises(TokenizerUnavailableError, match="did not report vocab size"):
        TransformersTokenizer(model_name="org/nolen").check_available()


def test_create_tokenizer_backend_transformers(fake_transformers: type[_FakeAutoTokenizer]) -> None:
    settings = _settings(tokenizer_backend="transformers", tokenizer_model="org/model")
    tokenizer = create_tokenizer_backend(settings)
    assert isinstance(tokenizer, TransformersTokenizer)
    assert tokenizer.model_name == "org/model"
    with pytest.raises(TokenizerUnavailableError, match="CAPSULE_MEMORY_TOKENIZER_MODEL"):
        create_tokenizer_backend(_settings(tokenizer_backend="transformers"))


# --- META tokenizer_backend --------------------------------------------------------------


def test_meta_tokenizer_backend_optional_roundtrip_and_validation(
    capsule_factory: Callable[..., Capsule],
) -> None:
    capsule = capsule_factory()
    assert capsule.tokenizer_backend is None
    meta = capsule.to_meta()
    assert meta.tokenizer_backend is None
    doc = msgpack.unpackb(codec.encode_meta(meta), raw=False)
    assert "tokenizer_backend" not in doc

    with_backend = capsule_factory(tokenizer_backend="llama_cpp")
    meta_with = with_backend.to_meta()
    assert meta_with.tokenizer_backend == "llama_cpp"
    encoded = codec.encode_meta(meta_with)
    decoded_doc = msgpack.unpackb(encoded, raw=False)
    assert decoded_doc["tokenizer_backend"] == "llama_cpp"
    decoded = codec.decode_meta(encoded)
    assert decoded == meta_with
    assert decoded.tokenizer_backend == "llama_cpp"

    # explicit None and an older document without the key are accepted as None
    with_null = dict(doc)
    with_null["tokenizer_backend"] = None
    decoded_null = codec.decode_meta(bytes(msgpack.packb(with_null, use_bin_type=True)))
    assert decoded_null.tokenizer_backend is None
    with_value = dict(doc)
    with_value["tokenizer_backend"] = "transformers"
    assert (
        codec.decode_meta(bytes(msgpack.packb(with_value, use_bin_type=True))).tokenizer_backend
        == "transformers"
    )
    for bad in (5, ["llama_cpp"], True):
        mutated = dict(doc)
        mutated["tokenizer_backend"] = bad
        with pytest.raises(CorruptDataError, match="tokenizer_backend"):
            codec.decode_meta(bytes(msgpack.packb(mutated, use_bin_type=True)))
    for bad_text in ("", "   "):
        mutated = dict(doc)
        mutated["tokenizer_backend"] = bad_text
        with pytest.raises(CorruptDataError, match="tokenizer_backend"):
            codec.decode_meta(bytes(msgpack.packb(mutated, use_bin_type=True)))
    for bad in ("", "   ", 5, ["x"]):
        with pytest.raises(ValueError, match="tokenizer_backend"):
            CapsuleMeta(
                capsule_id=meta.capsule_id,
                content_hash=meta.content_hash,
                timestamp=meta.timestamp,
                session_id=meta.session_id,
                seq=0,
                tokenizer_id="t",
                model_id="m",
                nsi_version=1,
                tokenizer_backend=bad,  # type: ignore[arg-type]
            )


def test_capsule_reader_writer_roundtrip_tokenizer_backend(
    capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    capsule = capsule_factory(tokenizer_backend="transformers", tokenizer_id="org/model")
    path = tmp_path / "tokenizer.capsule"
    CapsuleWriter(None).write(capsule, path)
    loaded = CapsuleReader(None).read_all(path)
    assert loaded == capsule
    assert loaded.tokenizer_backend == "transformers"
    assert loaded.tokenizer_id == "org/model"
    assert CapsuleReader(None).read_meta(path).tokenizer_backend == "transformers"


# --- FakeEncoder / TurnExecutor integration ----------------------------------------------


class _RealLikeTokenizer:
    """Deterministic non-hash tokenizer for tests (character code points)."""

    backend_name = "transformers"
    model_name = "org/test-tokenizer"
    vocab_size = 0x110000

    def __init__(self) -> None:
        self.encode_calls: list[str] = []
        self.decode_calls: list[list[int]] = []

    def encode(self, text: str) -> list[int]:
        self.encode_calls.append(text)
        return [ord(char) for char in text]

    def decode(self, tokens: Any) -> str:
        ids = list(tokens)
        self.decode_calls.append(ids)
        return "".join(chr(token) for token in ids)

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        return None


def test_fake_encoder_delegates_to_tokenizer_and_keeps_hash_embed_tokens() -> None:
    default = FakeEncoder(vocab_size=500, embedding_dim=8)
    assert isinstance(default.tokenizer, FakeTokenizer)
    assert default.vocab_size == 500
    tokens = default.encode("abc")
    assert tokens == hash_tokens("abc", vocab_size=500)
    assert default.decode(tokens) == decode_tokens(tokens)
    assert default.embed_tokens(tokens) == embed_tokens(tokens, 8)

    real = _RealLikeTokenizer()
    encoder = FakeEncoder(vocab_size=500, embedding_dim=8, tokenizer=real)
    assert encoder.tokenizer is real
    assert encoder.vocab_size == real.vocab_size
    assert encoder.encode("abc") == [97, 98, 99]
    assert encoder.decode([97, 98, 99]) == "abc"
    assert real.encode_calls == ["abc"] and real.decode_calls == [[97, 98, 99]]
    # chunk/ANN vectors stay in the feature-hashing space regardless of the tokenizer
    assert encoder.embed_tokens([97, 98, 99]) == embed_tokens([97, 98, 99], 8)
    with pytest.raises(ValueError, match="vocab_size"):
        FakeEncoder(vocab_size=0)
    with pytest.raises(ValueError, match="embedding_dim"):
        FakeEncoder(embedding_dim=0)


def _executor_settings(
    make_settings: Callable[..., Settings], tmp_path: Path, **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "ann_backend": "brute",
        "embedding_dim": 8,
        "vocab_size": 200,
        "zstd_dict_path": None,
        "buffer_max_tokens": 1,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "prefetch_enabled": False,
        "kv_checkpoints_enabled": False,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=datetime(2026, 1, 1, tzinfo=UTC))
    return settings


def test_executor_default_hash_tokenizer_preserves_meta_bytes(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    settings = _executor_settings(make_settings, tmp_path)
    with TurnExecutor(settings, clock=fake_clock, session_id="tok-hash") as executor:
        assert isinstance(executor.tokenizer, FakeTokenizer)
        out = executor.execute(TurnInput("привет"))
        assert out.rotated_capsule_id is not None
        path = settings.capsules_dir / f"{out.rotated_capsule_id}.capsule"
        capsule = CapsuleReader(None).read_all(path)
        assert capsule.tokenizer_id == settings.tokenizer_id == "fake-tokenizer-v1"
        assert capsule.tokenizer_backend is None
        doc = msgpack.unpackb(codec.encode_meta(capsule.to_meta()), raw=False)
        assert "tokenizer_backend" not in doc


def test_executor_real_tokenizer_answer_tokens_meta_and_hash_embed(
    make_settings: Callable[..., Settings],
    fake_clock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = _RealLikeTokenizer()
    monkeypatch.setattr(
        executor_module, "create_tokenizer_backend", lambda settings: tokenizer
    )
    settings = _executor_settings(make_settings, tmp_path)
    with TurnExecutor(settings, clock=fake_clock, session_id="tok-real") as executor:
        assert executor.tokenizer is tokenizer
        assert executor.encoder.vocab_size == tokenizer.vocab_size
        assert executor.encoder.encode("hello") == [ord(c) for c in "hello"]
        assert executor.encoder.decode([104, 105]) == "hi"
        out = executor.execute(TurnInput("hello"))
        assert out.answer_tokens == tuple(tokenizer.encode(out.answer))
        assert out.answer_tokens != tuple(
            hash_tokens(out.answer, vocab_size=settings.vocab_size)
        )
        assert out.rotated_capsule_id is not None
        path = settings.capsules_dir / f"{out.rotated_capsule_id}.capsule"
        capsule = CapsuleReader(None).read_all(path)
        assert capsule.tokenizer_id == "org/test-tokenizer"
        assert capsule.tokenizer_backend == "transformers"
        assert capsule.to_meta().tokenizer_backend == "transformers"
        assert capsule.chunks[0].tokens == tuple(ord(c) for c in "hello")
        # chunk ANN vectors remain feature-hashed in embedding_dim, not real embeddings
        assert executor.encoder.embed_tokens(capsule.chunks[0].tokens) == embed_tokens(
            capsule.chunks[0].tokens, settings.embedding_dim
        )


def test_executor_real_tokenizer_fail_fast_closes_repository(
    make_settings: Callable[..., Settings],
    fake_clock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _executor_settings(make_settings, tmp_path)

    def _unavailable(_settings: Settings) -> TokenizerBackend:
        raise TokenizerUnavailableError("set CAPSULE_MEMORY_TOKENIZER_MODEL")

    monkeypatch.setattr(executor_module, "create_tokenizer_backend", _unavailable)
    with pytest.raises(TokenizerUnavailableError, match="CAPSULE_MEMORY_TOKENIZER_MODEL"):
        TurnExecutor(settings, clock=fake_clock, session_id="tok-fail")
    # repository was closed: it can be opened again (no leaked lock/connection)
    reopened = SqliteIndexRepository.from_settings(settings)
    reopened.close()


def test_executor_warns_on_tokenizer_id_mismatch(
    make_settings: Callable[..., Settings],
    fake_clock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _executor_settings(make_settings, tmp_path)
    with TurnExecutor(settings, clock=fake_clock, session_id="tok-old") as executor:
        executor.execute(TurnInput("старый токенизатор"))

    tokenizer = _RealLikeTokenizer()
    monkeypatch.setattr(
        executor_module, "create_tokenizer_backend", lambda settings: tokenizer
    )
    capsys.readouterr()
    with TurnExecutor(settings, clock=fake_clock, session_id="tok-new") as executor:
        assert executor.tokenizer is tokenizer
    events: list[dict[str, Any]] = []
    for line in capsys.readouterr().out.splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("event") == "tokenizer_id_mismatch":
            events.append(data)
    assert len(events) == 1
    event = events[0]
    assert event["expected"] == "org/test-tokenizer"
    assert event["count"] == 1
    assert event["existing"] == {"fake-tokenizer-v1": 1}
    assert "do not mix hash and real tokenizer spaces" in event["hint"]


def test_tokenizer_unavailable_error_is_runtime_error() -> None:
    assert issubclass(TokenizerUnavailableError, RuntimeError)
    tokenizer = FakeTokenizer(vocab_size=3)
    assert tokenizer.encode("x") == hash_tokens("x", vocab_size=3)
