"""Tests for the Phase 5 Embedder Protocol: HashEmbedder, FastEmbedder, create_embedder."""

from __future__ import annotations

import math
import sys
import types
import warnings
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.embedding import (
    DEFAULT_FASTEMBED_MODEL,
    HASH_MODEL_NAME,
    MULTILINGUAL_FASTEMBED_MODEL,
    Embedder,
    EmbedderUnavailableError,
    FastEmbedder,
    HashEmbedder,
    adapter_embedding_text,
    create_embedder,
    embed_text,
)


def _settings(**overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "embed_backend": "hash",
        "embedding_dim": 16,
        "vocab_size": 500,
    }
    params.update(overrides)
    return Settings(_env_file=None, **params)


# --- adapter text format -----------------------------------------------------------------


def test_adapter_embedding_text_is_name_space_role() -> None:
    assert adapter_embedding_text("code-helper", "code-assistant") == "code-helper code-assistant"
    assert adapter_embedding_text("a", "b") == "a b"
    with pytest.raises(ValueError, match="strings"):
        adapter_embedding_text("a", 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strings"):
        adapter_embedding_text(None, "b")  # type: ignore[arg-type]


# --- HashEmbedder ------------------------------------------------------------------------


def test_hash_embedder_is_an_embedder_and_matches_embed_text() -> None:
    embedder = HashEmbedder(dim=16, vocab_size=500)
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 16
    assert embedder.model_name == HASH_MODEL_NAME == "hash"
    assert embedder.vocab_size == 500
    vector = embedder.embed("рецепт борща")
    assert isinstance(vector, tuple)
    assert len(vector) == 16
    assert all(isinstance(value, float) for value in vector)
    assert vector == tuple(embed_text("рецепт борща", 16, vocab_size=500))
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)
    # deterministic; different text -> different vector; empty text -> fixed empty vector
    assert embedder.embed("рецепт борща") == vector
    assert embedder.embed("другой текст") != vector
    assert embedder.embed("") == tuple(embed_text("", 16, vocab_size=500))
    assert len(embedder.embed("")) == 16


def test_hash_embedder_defaults_and_validation() -> None:
    default = HashEmbedder()
    assert default.dim == 64
    assert default.vocab_size == 32_000
    for bad_dim in (0, -1, True, 1.5, "16"):
        with pytest.raises(ValueError, match="dimension"):
            HashEmbedder(dim=bad_dim)  # type: ignore[arg-type]
    for bad_vocab in (0, -5, False, "500"):
        with pytest.raises(ValueError, match="vocab_size"):
            HashEmbedder(dim=8, vocab_size=bad_vocab)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text must be a string"):
        default.embed(123)  # type: ignore[arg-type]


# --- FastEmbedder ------------------------------------------------------------------------


class _FakeTextEmbedding:
    """Minimal stand-in for fastembed.TextEmbedding (records calls, deterministic)."""

    instances: ClassVar[list[_FakeTextEmbedding]] = []

    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.calls: list[list[str]] = []
        _FakeTextEmbedding.instances.append(self)

    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        self.calls.append(list(texts))
        for text in texts:
            if text == "__empty_vector__":
                yield []
            else:
                seed = sum(ord(char) for char in text) % 97
                yield [float(seed), 1.0, float(len(text)), 0.5]


class _EmptyProbeEmbedding(_FakeTextEmbedding):
    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        self.calls.append(list(texts))
        for _text in texts:
            yield []


class _NoVectorEmbedding(_FakeTextEmbedding):
    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        # the probe works, later embeds return nothing at all
        self.calls.append(list(texts))
        if texts == ["_dim_probe_"]:
            yield [0.1, 0.2, 0.3]
        return
        yield  # pragma: no cover - makes this a generator


class _UnsupportedModelEmbedding(_FakeTextEmbedding):
    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        raise ValueError(f"Model {model_name} is not supported in TextEmbedding")


class _FailingProbeEmbedding(_FakeTextEmbedding):
    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        raise RuntimeError("download failed: offline or model file missing")
        yield  # pragma: no cover - makes this a generator


class _SymlinkWarningEmbedding(_FakeTextEmbedding):
    """Mimics huggingface_hub's symlink warning on Windows during the first download."""

    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        warnings.warn(
            "`huggingface_hub` cache-system uses symlinks by default to efficiently store "
            "duplicated files but your machine does not support them",
            UserWarning,
            stacklevel=2,
        )
        super().__init__(model_name=model_name, **kwargs)


def _install_fake_fastembed(
    monkeypatch: pytest.MonkeyPatch, cls: type = _FakeTextEmbedding
) -> type:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return cls


def test_fast_embedder_uses_fastembed_text_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeTextEmbedding.instances.clear()
    _install_fake_fastembed(monkeypatch)
    embedder = FastEmbedder(model_name="fake/model")
    assert isinstance(embedder, Embedder)
    assert embedder.model_name == "fake/model"
    model = _FakeTextEmbedding.instances[-1]
    assert model.model_name == "fake/model"
    # dim is discovered with a probe embedding at construction time
    assert model.calls[0] == ["_dim_probe_"]
    assert embedder.dim == 4

    vector = embedder.embed("hello")
    assert isinstance(vector, tuple) and len(vector) == 4
    assert all(isinstance(value, float) for value in vector)
    expected_seed = float(sum(ord(char) for char in "hello") % 97)
    assert vector == (expected_seed, 1.0, 5.0, 0.5)
    assert model.calls[-1] == ["hello"]
    assert embedder.embed("another text") != vector
    with pytest.raises(ValueError, match="text must be a string"):
        embedder.embed(5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model_name"):
        FastEmbedder(model_name="  ")


def test_fast_embedder_empty_probe_and_no_vector_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_fastembed(monkeypatch, _EmptyProbeEmbedding)
    with pytest.raises(EmbedderUnavailableError, match="empty embedding"):
        FastEmbedder(model_name="empty/model")

    _install_fake_fastembed(monkeypatch, _NoVectorEmbedding)
    embedder = FastEmbedder(model_name="mute/model")
    assert embedder.dim == 3
    with pytest.raises(RuntimeError, match="returned no vector"):
        embedder.embed("anything")


def test_fast_embedder_without_package_raises_with_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # simulate the optional package being absent even if it happens to be installed
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(EmbedderUnavailableError) as excinfo:
        FastEmbedder()
    message = str(excinfo.value)
    assert "fastembed" in message
    assert "uv sync --extra fastembed" in message
    # create_embedder propagates the same error (no silent fallback to hash)
    with pytest.raises(EmbedderUnavailableError, match="uv sync --extra fastembed"):
        create_embedder(_settings(embed_backend="fastembed"))
    assert issubclass(EmbedderUnavailableError, RuntimeError)
    assert DEFAULT_FASTEMBED_MODEL == "BAAI/bge-small-en-v1.5"


def test_fast_embedder_model_load_errors_are_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_fastembed(monkeypatch, _UnsupportedModelEmbedding)
    with pytest.raises(EmbedderUnavailableError) as excinfo:
        FastEmbedder(model_name="fake/unsupported")
    message = str(excinfo.value)
    assert "fake/unsupported" in message
    assert "is not supported" in message
    assert "list_supported_models()" in message
    assert "uv sync --extra fastembed" in message

    _install_fake_fastembed(monkeypatch, _FailingProbeEmbedding)
    with pytest.raises(EmbedderUnavailableError) as excinfo:
        FastEmbedder(model_name="fake/offline")
    message = str(excinfo.value)
    assert "fake/offline" in message
    assert "download failed" in message
    assert "first use downloads" in message
    assert "list_supported_models()" in message
    assert "uv sync --extra fastembed" in message

    # The harmless huggingface_hub symlink warning (Windows, first download) must not
    # fail FastEmbedder under pytest's `filterwarnings = ["error"]`.
    _install_fake_fastembed(monkeypatch, _SymlinkWarningEmbedding)
    embedder = FastEmbedder(model_name="fake/symlink-warning")
    assert embedder.dim == 4
    assert embedder.embed("hello") == (float(sum(ord(c) for c in "hello") % 97), 1.0, 5.0, 0.5)


def test_multilingual_model_constant_is_recommended_not_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert MULTILINGUAL_FASTEMBED_MODEL == (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert MULTILINGUAL_FASTEMBED_MODEL != DEFAULT_FASTEMBED_MODEL
    assert DEFAULT_FASTEMBED_MODEL == "BAAI/bge-small-en-v1.5"
    # The default stays English; the multilingual model is an explicit opt-in.
    settings = _settings()
    assert settings.embed_backend == "hash"
    assert settings.fastembed_model == DEFAULT_FASTEMBED_MODEL

    _FakeTextEmbedding.instances.clear()
    _install_fake_fastembed(monkeypatch)
    embedder = create_embedder(
        _settings(
            embed_backend="fastembed",
            fastembed_model=MULTILINGUAL_FASTEMBED_MODEL,
        )
    )
    assert isinstance(embedder, FastEmbedder)
    assert embedder.model_name == MULTILINGUAL_FASTEMBED_MODEL
    assert _FakeTextEmbedding.instances[-1].model_name == MULTILINGUAL_FASTEMBED_MODEL


@pytest.mark.slow
def test_fast_embedder_real_package_if_installed() -> None:
    pytest.importorskip("fastembed")
    embedder = FastEmbedder()
    assert embedder.model_name == DEFAULT_FASTEMBED_MODEL
    assert embedder.dim > 0
    vector = embedder.embed("hello world")
    assert isinstance(vector, tuple)
    assert len(vector) == embedder.dim


# --- create_embedder ---------------------------------------------------------------------


def test_create_embedder_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    # hash must not touch fastembed at all
    monkeypatch.setitem(sys.modules, "fastembed", None)
    embedder = create_embedder(_settings(embed_backend="hash", embedding_dim=32, vocab_size=99))
    assert isinstance(embedder, HashEmbedder)
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 32
    assert embedder.model_name == "hash"
    assert embedder.vocab_size == 99
    vector = embedder.embed("текст")
    assert vector == tuple(embed_text("текст", 32, vocab_size=99))


def test_create_embedder_fastembed_uses_model_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeTextEmbedding.instances.clear()
    _install_fake_fastembed(monkeypatch)
    embedder = create_embedder(_settings(embed_backend="fastembed", fastembed_model="my/model"))
    assert isinstance(embedder, FastEmbedder)
    assert embedder.model_name == "my/model"
    assert embedder.dim == 4
    assert _FakeTextEmbedding.instances[-1].model_name == "my/model"


def test_create_embedder_rejects_unknown_backend() -> None:
    bogus = SimpleNamespace(
        embed_backend="openai",
        embedding_dim=8,
        vocab_size=100,
        fastembed_model="x",
    )
    with pytest.raises(ValueError, match="unknown embed_backend"):
        create_embedder(bogus)  # type: ignore[arg-type]
