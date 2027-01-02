"""Pluggable attention providers for ``attention_ema`` (post-prototype, issue #14).

The default :class:`ProxyAttentionProvider` keeps the historical deterministic proxy:
every cache access counts as attention ``1.0`` (no model is called). The opt-in
:class:`TransformersAttentionProvider` runs a local Hugging Face causal LM with
``output_attentions=True`` and exposes the attention of the **last query token** over the
input positions, averaged over the selected layer(s) and all heads.

Aggregation / normalization contract
------------------------------------
* ``weights`` has one value per input position (length ``token_count``), is
  non-negative, finite and normalized so that the sum is approximately ``1.0``
  (re-normalized after averaging over layers/heads).
* ``mean_weight``, ``max_weight`` and ``entropy`` are simple aggregates of ``weights``
  (``entropy`` is the Shannon entropy divided by ``log(token_count)`` and bounded to
  ``[0, 1]``).
* The scalar used by ``attention_ema`` for a slice is the **attention mass on the slice
  tokens**: the caller puts the slice tokens first and the query tokens last, runs the
  provider on ``slice_tokens + query_tokens`` and sums ``weights`` over the slice prefix
  (clamped to ``[0, 1]``). Averaging over all positions would be ~``1/N`` and would not
  distinguish slices.

Real attention requires real token ids: for ``attention_backend="transformers"``,
``Settings.tokenizer_backend`` must be ``"transformers"`` with the same model id in
``tokenizer_model`` and ``attention_model`` (hash token ids belong to a different
vocabulary). API backends (``opencode_go``, ``ollama``) do not expose attention and stay
on the proxy. ``llama_cpp`` attention is a documented ``TODO(Post-prototype)`` because
``llama-cpp-python`` does not expose attention weight matrices in its public API.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import import_module
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from capsule_memory.config import Settings

# Bound for the sequence passed to a local real-attention model (slice tokens + query
# tokens). Keeps CPU inference bounded; documented in ARCHITECTURE (EN/RU).
MAX_ATTENTION_TOKENS = 512


class AttentionUnavailableError(RuntimeError):
    """The configured attention provider/model is not available (clear hint, no fallback)."""


def validate_attention_value(value: object, *, name: str = "attention_value") -> float:
    """Validate a scalar attention signal in ``[0, 1]`` (bool/NaN/inf rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")
    return result


def normalize_attention_weights(
    weights: Sequence[float], *, token_count: int | None = None
) -> tuple[float, ...]:
    """Validate non-negative finite weights and normalize them to sum ``1.0``."""
    if isinstance(weights, (str, bytes, bytearray)):
        raise ValueError("attention weights must be a sequence of numbers")
    values: list[float] = []
    for index, raw in enumerate(weights):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"attention weight[{index}] must be a number, got {raw!r}")
        value = float(raw)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"attention weight[{index}] must be a finite non-negative number, got {raw!r}"
            )
        values.append(value)
    if not values:
        raise ValueError("attention weights must not be empty")
    if token_count is not None and len(values) != token_count:
        raise ValueError(
            f"expected {token_count} attention weights, got {len(values)}"
        )
    total = math.fsum(values)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("attention weights must have a positive finite sum")
    return tuple(value / total for value in values)


def _normalized_entropy(weights: Sequence[float]) -> float:
    count = len(weights)
    if count <= 1:
        return 0.0
    entropy = 0.0
    for weight in weights:
        if weight > 0.0:
            entropy -= weight * math.log(weight)
    value = entropy / math.log(count)
    return max(0.0, min(1.0, value))


@dataclass(frozen=True, slots=True)
class AttentionResult:
    """Attention distribution of the last query token over all input positions."""

    backend_name: str
    model_name: str
    token_count: int
    layer: int | None = None
    weights: tuple[float, ...] | None = None
    mean_weight: float | None = None
    max_weight: float | None = None
    entropy: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if not isinstance(self.backend_name, str) or not self.backend_name.strip():
            raise ValueError("backend_name must be a non-empty string")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if isinstance(self.token_count, bool) or not isinstance(self.token_count, int) or (
            self.token_count <= 0
        ):
            raise ValueError(f"token_count must be a positive integer, got {self.token_count!r}")
        if self.layer is not None and (
            isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0
        ):
            raise ValueError(f"layer must be a non-negative integer or None, got {self.layer!r}")
        if not isinstance(self.timestamp, str) or not self.timestamp.strip():
            raise ValueError("timestamp must be a non-empty string")
        if self.weights is not None:
            raw_weights: object = self.weights
            if isinstance(raw_weights, (str, bytes, bytearray)) or not isinstance(
                raw_weights, Sequence
            ):
                raise ValueError("weights must be a sequence of numbers or None")
            validated = normalize_attention_weights(raw_weights, token_count=self.token_count)
            object.__setattr__(self, "weights", validated)
            computed_mean = math.fsum(validated) / len(validated)
            computed_max = max(validated)
            computed_entropy = _normalized_entropy(validated)
            if self.mean_weight is None:
                object.__setattr__(self, "mean_weight", computed_mean)
            if self.max_weight is None:
                object.__setattr__(self, "max_weight", computed_max)
            if self.entropy is None:
                object.__setattr__(self, "entropy", computed_entropy)
        for field_name in ("mean_weight", "max_weight", "entropy"):
            raw = getattr(self, field_name)
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"{field_name} must be a number or None, got {raw!r}")
            value = float(raw)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be a finite number in [0, 1], got {raw!r}")
            object.__setattr__(self, field_name, value)

    @classmethod
    def from_weights(
        cls,
        *,
        backend_name: str,
        model_name: str,
        weights: Sequence[float],
        layer: int | None = None,
        timestamp: str | None = None,
    ) -> AttentionResult:
        """Build a result from raw weights (validate + normalize + aggregate)."""
        normalized = normalize_attention_weights(weights)
        result = cls(
            backend_name=backend_name,
            model_name=model_name,
            token_count=len(normalized),
            layer=layer,
            weights=normalized,
            mean_weight=math.fsum(normalized) / len(normalized),
            max_weight=max(normalized),
            entropy=_normalized_entropy(normalized),
            timestamp=timestamp if timestamp is not None else datetime.now(UTC).isoformat(),
        )
        return result


def attention_mass(result: AttentionResult | None, *, token_count: int) -> float | None:
    """Attention mass on the first ``token_count`` positions of ``result.weights``.

    Returns the clamped mass in ``[0, 1]`` or ``None`` when the result has no weights.
    Raises ``ValueError`` for invalid bounds or malformed weight lengths.
    """
    if result is None or result.weights is None:
        return None
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
        raise ValueError(f"token_count must be a non-negative integer, got {token_count!r}")
    if token_count > len(result.weights):
        raise ValueError(
            f"token_count {token_count} exceeds attention weights length {len(result.weights)}"
        )
    if token_count == 0:
        return 0.0
    mass = math.fsum(result.weights[:token_count])
    return validate_attention_value(max(0.0, min(1.0, mass)), name="attention_mass")


@runtime_checkable
class AttentionProvider(Protocol):
    """Attention source for ``attention_ema`` (proxy default; real local model opt-in)."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def check_available(self) -> None: ...

    def get_attention(
        self, token_ids: Sequence[int], *, layer: int | None = None
    ) -> AttentionResult | None: ...


class ProxyAttentionProvider:
    """Default provider: no model call; the cache applies the historical ``1.0`` proxy."""

    @property
    def backend_name(self) -> str:
        return "proxy"

    @property
    def model_name(self) -> str:
        return "proxy"

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        return None

    def get_attention(
        self, token_ids: Sequence[int], *, layer: int | None = None
    ) -> AttentionResult | None:
        del token_ids, layer
        return None


def _validate_token_ids(token_ids: Sequence[int]) -> list[int]:
    if isinstance(token_ids, (str, bytes, bytearray)):
        raise ValueError("token_ids must be a sequence of non-negative integers")
    result: list[int] = []
    for token in token_ids:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"token id must be a non-negative integer, got {token!r}")
        result.append(token)
    if not result:
        raise ValueError("token_ids must not be empty")
    return result


def _to_nested_list(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


class TransformersAttentionProvider:
    """Opt-in local Hugging Face causal-LM attention (``output_attentions=True``).

    Requires the optional ``transformers`` extra plus PyTorch. The provider is lazy: the
    tokenizer and model are loaded only by :meth:`check_available` / :meth:`get_attention`.
    Inputs longer than the model context or than :data:`MAX_ATTENTION_TOKENS` are rejected
    (the executor bounds the sequence before calling).
    """

    def __init__(self, *, model_name: str | None = None) -> None:
        if model_name is not None and not isinstance(model_name, str):
            raise ValueError("model_name must be a string or None")
        cleaned = model_name.strip() if isinstance(model_name, str) else None
        self._requested_name: str | None = cleaned or None
        self._model: Any = None
        self._tokenizer: Any = None
        self._vocab_size: int | None = None
        self._max_context: int | None = None

    @property
    def backend_name(self) -> str:
        return "transformers"

    @property
    def model_name(self) -> str:
        return self._requested_name or "transformers:unconfigured"

    def check_available(self) -> None:
        if self._model is not None:
            return
        if self._requested_name is None:
            raise AttentionUnavailableError(
                "Set CAPSULE_MEMORY_ATTENTION_MODEL to a Hugging Face causal-LM model id "
                "for attention_backend='transformers'"
            )
        try:
            transformers = import_module("transformers")
            auto_tokenizer = transformers.AutoTokenizer
            auto_model = transformers.AutoModelForCausalLM
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise AttentionUnavailableError(
                "Cannot import transformers for attention_backend='transformers'. "
                f"Run 'uv sync --extra transformers' (PyTorch is also required): {exc}"
            ) from exc
        try:
            import_module("torch")
        except (ImportError, OSError, RuntimeError) as exc:
            raise AttentionUnavailableError(
                "transformers attention requires PyTorch (torch); install torch in the "
                f"environment with the transformers extra: {exc}"
            ) from exc
        try:
            tokenizer = auto_tokenizer.from_pretrained(self._requested_name)
            try:
                model = auto_model.from_pretrained(
                    self._requested_name, attn_implementation="eager"
                )
            except TypeError:
                # Older transformers versions do not accept attn_implementation.
                model = auto_model.from_pretrained(self._requested_name)
        except Exception as exc:
            raise AttentionUnavailableError(
                f"Cannot load transformers attention model {self._requested_name!r}. "
                f"Check the model id, network access and cache: {exc}"
            ) from exc
        try:
            eval_method = getattr(model, "eval", None)
            if callable(eval_method):
                eval_method()
            config = getattr(model, "config", None)
            raw_current = getattr(config, "max_position_embeddings", None)
            if raw_current is None:
                raw_current = getattr(config, "n_positions", None)
            if (
                isinstance(raw_current, int)
                and not isinstance(raw_current, bool)
                and raw_current > 0
            ):
                self._max_context = raw_current
            raw_vocab = getattr(tokenizer, "vocab_size", None)
            if isinstance(raw_vocab, int) and not isinstance(raw_vocab, bool) and raw_vocab > 0:
                self._vocab_size = raw_vocab
        except Exception as exc:
            raise AttentionUnavailableError(
                f"Cannot prepare transformers attention model {self._requested_name!r}: {exc}"
            ) from exc
        self._tokenizer = tokenizer
        self._model = model

    def is_available(self) -> bool:
        try:
            self.check_available()
        except AttentionUnavailableError:
            return False
        return True

    def get_attention(
        self, token_ids: Sequence[int], *, layer: int | None = None
    ) -> AttentionResult | None:
        ids = _validate_token_ids(token_ids)
        if layer is not None and (
            isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
        ):
            raise ValueError(f"layer must be a non-negative integer or None, got {layer!r}")
        if len(ids) > MAX_ATTENTION_TOKENS:
            raise AttentionUnavailableError(
                f"attention input has {len(ids)} tokens, limit is {MAX_ATTENTION_TOKENS}"
            )
        self.check_available()
        if self._vocab_size is not None and max(ids) >= self._vocab_size:
            raise AttentionUnavailableError(
                f"token id {max(ids)} is outside the tokenizer vocabulary "
                f"({self._vocab_size}); configure a matching real tokenizer"
            )
        if self._max_context is not None and len(ids) > self._max_context:
            raise AttentionUnavailableError(
                f"attention input has {len(ids)} tokens, model supports at most "
                f"{self._max_context}"
            )
        try:
            torch = import_module("torch")
            with torch.no_grad():
                outputs = self._model(
                    input_ids=torch.tensor([ids], dtype=torch.long),
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )
        except AttentionUnavailableError:
            raise
        except Exception as exc:
            raise AttentionUnavailableError(
                f"transformers attention forward failed for {self.model_name}: {exc}"
            ) from exc
        attentions = (
            outputs.get("attentions")
            if isinstance(outputs, dict)
            else getattr(outputs, "attentions", None)
        )
        if not isinstance(attentions, (list, tuple)) or not attentions:
            raise AttentionUnavailableError(
                f"transformers model {self.model_name} did not return attention weights "
                "(output_attentions=True requires a model with eager attention)"
            )
        if layer is not None and layer >= len(attentions):
            raise ValueError(
                f"layer {layer} is out of range: model returned {len(attentions)} layers"
            )
        selected = range(len(attentions)) if layer is None else (layer,)
        totals = [0.0] * len(ids)
        head_count = 0
        for layer_index in selected:
            layer_data = _to_nested_list(attentions[layer_index])
            if not isinstance(layer_data, (list, tuple)) or not layer_data:
                raise AttentionUnavailableError(
                    f"transformers layer {layer_index} attention has unexpected shape"
                )
            batch = layer_data[0]
            if not isinstance(batch, (list, tuple)) or not batch:
                raise AttentionUnavailableError(
                    f"transformers layer {layer_index} attention has no heads"
                )
            for head in batch:
                if not isinstance(head, (list, tuple)) or not head:
                    raise AttentionUnavailableError(
                        f"transformers layer {layer_index} head attention is malformed"
                    )
                row = head[-1]
                if not isinstance(row, (list, tuple)) or len(row) != len(ids):
                    raise AttentionUnavailableError(
                        f"transformers attention row length does not match {len(ids)} tokens"
                    )
                for position, raw in enumerate(row):
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                        raise AttentionUnavailableError(
                            "transformers attention returned a non-numeric weight"
                        )
                    value = float(raw)
                    if not math.isfinite(value) or value < 0.0:
                        raise AttentionUnavailableError(
                            "transformers attention returned a negative/non-finite weight"
                        )
                    totals[position] += value
                head_count += 1
        if head_count == 0:  # pragma: no cover - layer checks require non-empty heads
            raise AttentionUnavailableError("transformers returned no attention heads")
        averaged = [value / head_count for value in totals]
        try:
            return AttentionResult.from_weights(
                backend_name=self.backend_name,
                model_name=self.model_name,
                weights=averaged,
                layer=layer,
            )
        except ValueError as exc:
            raise AttentionUnavailableError(
                f"transformers attention weights are invalid: {exc}"
            ) from exc


def create_attention_provider(settings: Settings) -> AttentionProvider:
    """Build the configured attention provider; real providers fail fast."""
    backend = settings.attention_backend
    if backend == "proxy":
        return ProxyAttentionProvider()
    if backend == "llama_cpp":
        raise AttentionUnavailableError(
            "attention_backend='llama_cpp' is TODO(Post-prototype): llama-cpp-python "
            "does not expose attention weight matrices in its public API; use "
            "attention_backend='transformers' or 'proxy'"
        )
    if backend == "transformers":
        model_name = settings.attention_model
        if not isinstance(model_name, str) or not model_name.strip():
            raise AttentionUnavailableError(
                "Set CAPSULE_MEMORY_ATTENTION_MODEL to a Hugging Face causal-LM model id "
                "for attention_backend='transformers'"
            )
        cleaned = model_name.strip()
        if (
            settings.tokenizer_backend != "transformers"
            or settings.tokenizer_model != cleaned
        ):
            raise AttentionUnavailableError(
                "attention_backend='transformers' requires tokenizer_backend='transformers' "
                "with the same model id in CAPSULE_MEMORY_TOKENIZER_MODEL "
                f"({cleaned!r}); hash token ids use a different vocabulary. Set "
                "CAPSULE_MEMORY_TOKENIZER_BACKEND=transformers and "
                "CAPSULE_MEMORY_TOKENIZER_MODEL to the same id, or use "
                "attention_backend='proxy'"
            )
        provider: AttentionProvider = TransformersAttentionProvider(model_name=cleaned)
        provider.check_available()
        return provider
    raise ValueError(f"unknown attention_backend: {backend!r}")


__all__ = [
    "MAX_ATTENTION_TOKENS",
    "AttentionProvider",
    "AttentionResult",
    "AttentionUnavailableError",
    "ProxyAttentionProvider",
    "TransformersAttentionProvider",
    "attention_mass",
    "create_attention_provider",
    "normalize_attention_weights",
    "validate_attention_value",
]
