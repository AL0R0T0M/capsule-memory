"""Tests for the post-prototype (#14) AttentionProvider: proxy, transformers, factory."""

from __future__ import annotations

import contextlib
import math
import sys
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

import capsule_memory.core.attention as attention_module
from capsule_memory.config import Settings
from capsule_memory.core.attention import (
    MAX_ATTENTION_TOKENS,
    AttentionProvider,
    AttentionResult,
    AttentionUnavailableError,
    ProxyAttentionProvider,
    TransformersAttentionProvider,
    attention_mass,
    create_attention_provider,
    normalize_attention_weights,
    validate_attention_value,
)

# --- AttentionResult / helpers -----------------------------------------------------------


def test_attention_result_from_weights_normalizes_and_aggregates() -> None:
    result = AttentionResult.from_weights(
        backend_name="transformers",
        model_name="org/model",
        weights=[2.0, 2.0],
        layer=1,
        timestamp="2027-01-01T00:00:00+00:00",
    )
    assert result.backend_name == "transformers"
    assert result.model_name == "org/model"
    assert result.token_count == 2
    assert result.layer == 1
    assert result.weights == (0.5, 0.5)
    assert result.mean_weight == pytest.approx(0.5)
    assert result.max_weight == pytest.approx(0.5)
    assert result.entropy == pytest.approx(1.0)
    assert result.timestamp == "2027-01-01T00:00:00+00:00"

    skewed = AttentionResult.from_weights(
        backend_name="transformers", model_name="org/model", weights=[1.0, 0.0, 0.0]
    )
    assert skewed.weights == (1.0, 0.0, 0.0)
    assert skewed.mean_weight == pytest.approx(1.0 / 3.0)
    assert skewed.max_weight == pytest.approx(1.0)
    assert skewed.entropy == pytest.approx(0.0)
    assert skewed.timestamp

    # direct construction fills aggregates if omitted
    direct = AttentionResult(
        backend_name="b", model_name="m", token_count=3, weights=(0.2, 0.3, 0.5)
    )
    assert direct.mean_weight == pytest.approx(1.0 / 3.0)
    assert direct.max_weight == pytest.approx(0.5)
    assert direct.entropy is not None and 0.0 < direct.entropy < 1.5

    # token_count=1 -> entropy 0
    single = AttentionResult.from_weights(
        backend_name="b", model_name="m", weights=[4.0]
    )
    assert single.weights == (1.0,) and single.entropy == 0.0


def test_attention_result_validation_errors() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_attention_weights([])
    for bad_weights in (
        [-1.0, 2.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [True, 1.0],
        ["0.5", 0.5],
        [0.0, 0.0],
        "0.5 0.5",
    ):
        with pytest.raises(ValueError):
            normalize_attention_weights(bad_weights)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected 2"):
        normalize_attention_weights([1.0, 2.0, 3.0], token_count=2)
    for kwargs in (
        {"backend_name": "", "model_name": "m", "token_count": 1},
        {"backend_name": "b", "model_name": " ", "token_count": 1},
        {"backend_name": "b", "model_name": "m", "token_count": 0},
        {"backend_name": "b", "model_name": "m", "token_count": True},
        {"backend_name": "b", "model_name": "m", "token_count": 1, "layer": -1},
        {"backend_name": "b", "model_name": "m", "token_count": 1, "layer": True},
        {"backend_name": "b", "model_name": "m", "token_count": 1, "timestamp": " "},
        {
            "backend_name": "b",
            "model_name": "m",
            "token_count": 1,
            "weights": [0.5, 0.5],
        },
        {
            "backend_name": "b",
            "model_name": "m",
            "token_count": 1,
            "mean_weight": 1.5,
        },
        {
            "backend_name": "b",
            "model_name": "m",
            "token_count": 1,
            "max_weight": float("nan"),
        },
        {
            "backend_name": "b",
            "model_name": "m",
            "token_count": 1,
            "entropy": -0.1,
        },
        {
            "backend_name": "b",
            "model_name": "m",
            "token_count": 1,
            "weights": (0.5, 0.5),
        },
        {"backend_name": "b", "model_name": "m", "token_count": 1, "weights": 5},
        {"backend_name": "b", "model_name": "m", "token_count": 1, "mean_weight": "0.5"},
    ):
        with pytest.raises(ValueError):
            AttentionResult(**kwargs)  # type: ignore[arg-type]


def test_attention_mass_and_value_validation() -> None:
    result = AttentionResult.from_weights(
        backend_name="b", model_name="m", weights=[0.2, 0.3, 0.5]
    )
    assert attention_mass(None, token_count=2) is None
    assert attention_mass(result, token_count=0) == 0.0
    assert attention_mass(result, token_count=2) == pytest.approx(0.5)
    assert attention_mass(result, token_count=3) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="exceeds"):
        attention_mass(result, token_count=4)
    with pytest.raises(ValueError, match="non-negative"):
        attention_mass(result, token_count=-1)
    with pytest.raises(ValueError, match="non-negative"):
        attention_mass(result, token_count=True)  # type: ignore[arg-type]
    no_weights = AttentionResult(backend_name="b", model_name="m", token_count=1)
    assert attention_mass(no_weights, token_count=1) is None

    assert validate_attention_value(0) == 0.0
    assert validate_attention_value(1) == 1.0
    assert validate_attention_value(0.25) == pytest.approx(0.25)
    for bad in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.5", None):
        with pytest.raises(ValueError, match="attention"):
            validate_attention_value(bad)
    with pytest.raises(ValueError, match="custom"):
        validate_attention_value(-1, name="custom")


# --- Proxy / config / factory ------------------------------------------------------------


def test_proxy_attention_provider() -> None:
    proxy = ProxyAttentionProvider()
    assert isinstance(proxy, AttentionProvider)
    assert proxy.backend_name == "proxy" and proxy.model_name == "proxy"
    assert proxy.is_available() is True
    assert proxy.check_available() is None
    assert proxy.get_attention([1, 2, 3]) is None
    assert proxy.get_attention([]) is None


def test_attention_config_defaults_env_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    default = Settings(_env_file=None)
    assert default.attention_backend == "proxy"
    assert default.attention_model is None

    monkeypatch.setenv("CAPSULE_MEMORY_ATTENTION_BACKEND", "transformers")
    monkeypatch.setenv("CAPSULE_MEMORY_ATTENTION_MODEL", "  org/model  ")
    from_env = Settings(_env_file=None)
    assert from_env.attention_backend == "transformers"
    assert from_env.attention_model == "org/model"

    with pytest.raises(ValueError, match="attention_model"):
        Settings(_env_file=None, attention_model="   ")
    with pytest.raises(ValueError):
        Settings(_env_file=None, attention_backend="bogus")  # type: ignore[arg-type]


def test_create_attention_provider_proxy_and_errors() -> None:
    proxy = create_attention_provider(Settings(_env_file=None))
    assert isinstance(proxy, ProxyAttentionProvider)
    assert isinstance(proxy, AttentionProvider)

    llama = Settings(_env_file=None, attention_backend="llama_cpp")
    with pytest.raises(AttentionUnavailableError, match=r"llama_cpp.*TODO"):
        create_attention_provider(llama)

    missing = Settings(_env_file=None, attention_backend="transformers")
    with pytest.raises(AttentionUnavailableError, match="CAPSULE_MEMORY_ATTENTION_MODEL"):
        create_attention_provider(missing)

    mismatch = Settings(
        _env_file=None,
        attention_backend="transformers",
        attention_model="org/model",
    )
    with pytest.raises(AttentionUnavailableError, match="requires tokenizer_backend"):
        create_attention_provider(mismatch)

    different = Settings(
        _env_file=None,
        attention_backend="transformers",
        attention_model="org/model-a",
        tokenizer_backend="transformers",
        tokenizer_model="org/model-b",
    )
    with pytest.raises(AttentionUnavailableError, match="same model id"):
        create_attention_provider(different)

    with pytest.raises(ValueError, match="unknown attention_backend"):
        create_attention_provider(
            SimpleNamespace(attention_backend="bogus")  # type: ignore[arg-type]
        )


# --- TransformersAttentionProvider (mock) ------------------------------------------------


class _Tensor:
    def __init__(self, data: Any) -> None:
        self._data = data

    def tolist(self) -> Any:
        return self._data


class _FakeModel:
    instances: ClassVar[list[_FakeModel]] = []
    fail_load: ClassVar[Exception | None] = None
    fail_attn_kwarg_once: ClassVar[bool] = False
    forward_error: ClassVar[Exception | None] = None
    attentions: ClassVar[Any] = None
    vocab_size: ClassVar[int] = 100
    max_context: ClassVar[int | None] = 2048

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []
        self.eval_called = False
        _FakeModel.instances.append(self)

    @classmethod
    def from_pretrained(cls, name: str, **kwargs: Any) -> _FakeModel:
        if cls.fail_load is not None:
            raise cls.fail_load
        if "attn_implementation" in kwargs and cls.fail_attn_kwarg_once:
            cls.fail_attn_kwarg_once = False
            raise TypeError("unexpected keyword argument")
        return cls(name)

    @property
    def config(self) -> Any:
        return SimpleNamespace(max_position_embeddings=self.max_context)

    def eval(self) -> _FakeModel:
        self.eval_called = True
        return self

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.forward_error is not None:
            raise self.forward_error
        if self.attentions is None:
            return SimpleNamespace(attentions=None)
        return SimpleNamespace(
            attentions=tuple(_Tensor(layer) for layer in self.attentions)
        )


class _FakeTokenizer:
    vocab_size = 100

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def from_pretrained(cls, name: str) -> _FakeTokenizer:
        return cls(name)


@contextlib.contextmanager
def _no_grad() -> Any:
    yield


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> type[_FakeModel]:
    _FakeModel.instances = []
    _FakeModel.fail_load = None
    _FakeModel.fail_attn_kwarg_once = False
    _FakeModel.forward_error = None
    _FakeModel.vocab_size = 100
    _FakeModel.max_context = 2048
    _FakeModel.attentions = [
        [
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.3, 0.5]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.4, 0.2]],
            ]
        ],
        [
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.2, 0.7]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.3, 0.4]],
            ]
        ],
    ]
    torch = SimpleNamespace(
        no_grad=_no_grad,
        tensor=lambda data, dtype=None: data,
        long="torch.long",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_FakeTokenizer,
            AutoModelForCausalLM=_FakeModel,
        ),
    )
    return _FakeModel


def test_transformers_attention_provider_mock_mean_layers_and_heads(
    fake_transformers: type[_FakeModel],
) -> None:
    provider = TransformersAttentionProvider(model_name="  org/model  ")
    assert isinstance(provider, AttentionProvider)
    assert provider.backend_name == "transformers"
    assert provider.model_name == "org/model"
    assert provider.is_available() is True
    model = fake_transformers.instances[-1]
    assert model.name == "org/model" and model.eval_called is True

    result = provider.get_attention([1, 2, 3])
    assert isinstance(result, AttentionResult)
    assert result.token_count == 3 and result.layer is None
    assert result.weights is not None
    # layer0 mean = (0.3, 0.35, 0.35); layer1 mean = (0.2, 0.25, 0.55)
    expected = (0.25, 0.3, 0.45)
    for actual, wanted in zip(result.weights, expected, strict=True):
        assert actual == pytest.approx(wanted)
    assert result.max_weight == pytest.approx(0.45)
    assert result.mean_weight == pytest.approx(1.0 / 3.0)
    assert result.entropy is not None and 0.9 < result.entropy < 1.0
    assert result.timestamp
    call = model.calls[-1]
    assert call["input_ids"] == [[1, 2, 3]]
    assert call["output_attentions"] is True
    assert call["use_cache"] is False
    assert call["return_dict"] is True

    one_layer = provider.get_attention([1, 2, 3], layer=1)
    assert one_layer is not None and one_layer.layer == 1
    assert one_layer.weights is not None
    for actual, wanted in zip(one_layer.weights, (0.2, 0.25, 0.55), strict=True):
        assert actual == pytest.approx(wanted)

    # cached model: no second load
    assert len(fake_transformers.instances) == 1
    assert provider.get_attention([4, 5, 6]) is not None


def test_transformers_attention_provider_errors(
    monkeypatch: pytest.MonkeyPatch, fake_transformers: type[_FakeModel]
) -> None:
    unconfigured = TransformersAttentionProvider()
    assert unconfigured.model_name == "transformers:unconfigured"
    with pytest.raises(AttentionUnavailableError, match="CAPSULE_MEMORY_ATTENTION_MODEL"):
        unconfigured.check_available()
    assert unconfigured.is_available() is False
    with pytest.raises(ValueError, match="model_name"):
        TransformersAttentionProvider(model_name=123)  # type: ignore[arg-type]

    provider = TransformersAttentionProvider(model_name="org/model")
    provider.check_available()

    for bad in ([], [-1], [True], ["1"], "abc"):
        with pytest.raises(ValueError):
            provider.get_attention(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="layer"):
        provider.get_attention([1, 2], layer=-1)
    with pytest.raises(ValueError, match="out of range"):
        provider.get_attention([1, 2], layer=2)
    with pytest.raises(AttentionUnavailableError, match="vocabulary"):
        provider.get_attention([1, 100])
    with pytest.raises(AttentionUnavailableError, match="limit"):
        provider.get_attention(list(range(MAX_ATTENTION_TOKENS + 1)))
    fake_transformers.max_context = 2
    too_long = TransformersAttentionProvider(model_name="org/model")
    with pytest.raises(AttentionUnavailableError, match="supports at most"):
        too_long.get_attention([1, 2, 3])

    # missing/malformed attention outputs
    for bad_attentions in (
        None,
        [],
        [[[[[0.1, 0.2]]]]],
        [[[[]]]],
        [[[[[0.1, "x", 0.2]]]]],
        [[[[[0.1, -0.1, 1.0]]]]],
        [[[[[float("nan"), 0.5, 0.5]]]]],
    ):
        fake_transformers.attentions = bad_attentions
        bad_provider = TransformersAttentionProvider(model_name="org/model")
        with pytest.raises(AttentionUnavailableError):
            bad_provider.get_attention([1, 2, 3])

    fake_transformers.attentions = None
    fake_transformers.forward_error = RuntimeError("forward boom")
    with pytest.raises(AttentionUnavailableError, match="forward failed"):
        TransformersAttentionProvider(model_name="org/model").get_attention([1, 2])

    fake_transformers.fail_load = RuntimeError("not cached")
    with pytest.raises(AttentionUnavailableError, match="Cannot load transformers attention"):
        TransformersAttentionProvider(model_name="org/missing").check_available()

    # missing package
    original_import = attention_module.import_module

    def _no_transformers(name: str) -> Any:
        if name == "transformers":
            raise ImportError("no transformers")
        return original_import(name)

    monkeypatch.setattr(attention_module, "import_module", _no_transformers)
    with pytest.raises(AttentionUnavailableError, match=r"uv sync --extra transformers"):
        TransformersAttentionProvider(model_name="org/model").check_available()

    def _no_torch(name: str) -> Any:
        if name == "torch":
            raise ImportError("no torch")
        return SimpleNamespace(
            AutoTokenizer=_FakeTokenizer, AutoModelForCausalLM=_FakeModel
        )

    monkeypatch.setattr(attention_module, "import_module", _no_torch)
    with pytest.raises(AttentionUnavailableError, match="PyTorch"):
        TransformersAttentionProvider(model_name="org/model").check_available()


def _one_head_attention(rows: list[list[Any]]) -> list[Any]:
    """attentions = [layer] -> layer = [batch] -> batch = [head] -> head = rows."""
    head = rows
    batch = [head]
    layer = [batch]
    return [layer]


def test_transformers_attention_provider_shapes_and_prepare_branches(
    monkeypatch: pytest.MonkeyPatch, fake_transformers: type[_FakeModel]
) -> None:
    provider = TransformersAttentionProvider(model_name="org/model")
    provider.check_available()

    # raw nested lists (no .tolist()) are accepted
    fake_transformers.attentions = _one_head_attention([[0.25, 0.75]])
    raw = provider.get_attention([1, 2])
    assert raw is not None and raw.weights is not None
    assert raw.weights == pytest.approx((0.25, 0.75))

    for bad_attentions in (
        [5],
        [[]],
        [[[]]],
        [[[[]]]],
        _one_head_attention([[0.5]]),
        _one_head_attention([[0.1, "x"]]),
        _one_head_attention([[-0.1, 1.1]]),
        _one_head_attention([[0.0, 0.0]]),
    ):
        fake_transformers.attentions = bad_attentions
        with pytest.raises(AttentionUnavailableError):
            provider.get_attention([1, 2])

    fake_transformers.forward_error = AttentionUnavailableError("stop directly")
    with pytest.raises(AttentionUnavailableError, match="stop directly"):
        TransformersAttentionProvider(model_name="org/model").get_attention([1, 2])

    # model without eval(), config using n_positions, tokenizer without vocab_size
    class _MinimalModel:
        def __init__(self, name: str) -> None:
            self.name = name
            self.config = SimpleNamespace(max_position_embeddings=None, n_positions=64)
            self.calls: list[dict[str, Any]] = []

        @classmethod
        def from_pretrained(cls, name: str, **kwargs: Any) -> _MinimalModel:
            del kwargs
            return cls(name)

        def __call__(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return {"attentions": _one_head_attention([[0.4, 0.6]])}

    class _NoVocabTokenizer:
        @classmethod
        def from_pretrained(cls, name: str) -> _NoVocabTokenizer:
            return cls()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_NoVocabTokenizer, AutoModelForCausalLM=_MinimalModel
        ),
    )
    minimal = TransformersAttentionProvider(model_name="org/minimal")
    minimal.check_available()
    result = minimal.get_attention([1, 2])
    assert result is not None and result.weights == pytest.approx((0.4, 0.6))

    # model preparation failure is wrapped with a clear message
    class _BrokenEvalModel:
        config = SimpleNamespace(max_position_embeddings=64)

        @classmethod
        def from_pretrained(cls, name: str, **kwargs: Any) -> _BrokenEvalModel:
            del kwargs
            return cls()

        def eval(self) -> None:
            raise RuntimeError("eval broken")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=_NoVocabTokenizer, AutoModelForCausalLM=_BrokenEvalModel
        ),
    )
    with pytest.raises(AttentionUnavailableError, match="Cannot prepare"):
        TransformersAttentionProvider(model_name="org/broken").check_available()


def test_transformers_attention_provider_fallback_and_factory(
    fake_transformers: type[_FakeModel],
) -> None:
    fake_transformers.fail_attn_kwarg_once = True
    provider = TransformersAttentionProvider(model_name="org/model")
    provider.check_available()
    assert len(fake_transformers.instances) == 1

    settings = Settings(
        _env_file=None,
        attention_backend="transformers",
        attention_model="org/model",
        tokenizer_backend="transformers",
        tokenizer_model="org/model",
    )
    built = create_attention_provider(settings)
    assert isinstance(built, TransformersAttentionProvider)
    assert built.model_name == "org/model"
    assert isinstance(built, AttentionProvider)
    result = built.get_attention([1, 2, 3])
    assert result is not None and math.isclose(sum(result.weights or ()), 1.0, rel_tol=1e-9)
