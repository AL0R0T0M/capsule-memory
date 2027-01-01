"""Deterministic mock tokenizer, feature-hashing embeddings and pluggable text embedders.

Phases 1-4: deterministic tokenizer + feature-hashing embeddings (stdlib only). Phase 5
adds the :class:`Embedder` Protocol with two implementations:

* :class:`HashEmbedder` — the Phase 1-4 feature-hashing behavior (``hash_tokens`` +
  ``embed_tokens``, dimension = ``Settings.embedding_dim``);
* :class:`FastEmbedder` — optional real semantic embeddings via ``fastembed`` (ONNX, CPU;
  ``uv sync --extra fastembed``). The import is lazy; when the package is missing or the
  model cannot be loaded, :class:`EmbedderUnavailableError` is raised with a hint (no silent
  fallback to hash embeddings). The default model is English-only; for RU + EN set
  ``Settings.fastembed_model`` to :data:`MULTILINGUAL_FASTEMBED_MODEL` (the default stays
  ``BAAI/bge-small-en-v1.5``).

Two vector spaces exist in Phase 5 and are NEVER compared with each other:

* **text space** (``Embedder.embed``): capsule embeddings (``embedding_text``), query
  texts for the capsule ANN / semantic adapter routing, adapter embeddings
  (``adapter_embedding_text(name, role)``); dimension = ``embedder.dim`` (for ``hash`` it
  equals ``Settings.embedding_dim``);
* **chunk/hash space** (``embed_tokens`` / ``hash_tokens``): chunk embeddings for the
  chunk ANN and slice selection; dimension = ``Settings.embedding_dim``. Chunks keep
  hash embeddings under any ``embed_backend`` because only hash token ids are stored in
  capsules (there is no source text to embed with a real model).

Consequences of the hash mock (document honestly, do not mistake for semantics):
* the embedding is a *bag of token ids*: order does not matter, repeated tokens count more;
* ``embed(decode(tokens))`` equals the embedding of the token multiset, so identical token
  sequences score 1.0, partial token overlap scores in between, unrelated sequences ~0;
* the block-wise SHA-256 tokenizer produces identical tokens only for identical text (or
  copies carried through provenance), so in practice hash cosine scores are ~1.0 or ~0.

TODO(Post-prototype): real LLM tokenizer/encoder for chunks (text embeddings already
support the optional fastembed backend, including multilingual RU + EN models).
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from capsule_memory.config import Settings

DEFAULT_VOCAB_SIZE = 32_000
PROJECTIONS_PER_TOKEN = 4
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Model name recorded in embedding metadata for the hash space (chunks always use it;
# HashEmbedder reports it as its model_name).
HASH_MODEL_NAME = "hash"
# Recommended RU + EN setting for ``Settings.fastembed_model`` (NOT the default).
# Verified against fastembed 0.10.0 (uv.lock): 384 dim, ONNX ~0.22 GB, ~50 languages,
# 128-token truncation, Apache-2.0, no query/document prefixes. The default above stays
# unchanged; ``intfloat/multilingual-e5-small`` is NOT in fastembed 0.10.0's supported list.
MULTILINGUAL_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_TOKEN_WORD = re.compile(r"tok(\d+)")
_EMPTY_SEED = b"capsule-memory/embed/v1\0empty"


def decode_tokens(tokens: Sequence[int]) -> str:
    """Deterministic pseudo-text of a token sequence: ``"tok12 tok345"`` (empty -> ``""``)."""
    parts: list[str] = []
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"token id must be a non-negative integer, got {token!r}")
        parts.append(f"tok{token}")
    return " ".join(parts)


def _parse_decoded_tokens(text: str, vocab_size: int) -> list[int] | None:
    """Return token ids if the whole text is decoded pseudo-text, else ``None``."""
    words = text.split()
    if not words:
        return None
    ids: list[int] = []
    for word in words:
        match = _TOKEN_WORD.fullmatch(word)
        if match is None:
            return None
        value = int(match.group(1))
        if value >= vocab_size:
            return None
        ids.append(value)
    return ids


def hash_tokens(text: str, *, vocab_size: int = DEFAULT_VOCAB_SIZE) -> list[int]:
    """Mock tokenizer: text -> token ids in ``[0, vocab_size)``.

    Decoded pseudo-text (``tok<id>`` words) maps back to its ids; any other text goes
    through the Phase 1 SHA-256 stream (about one token per 4 UTF-8 bytes).
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if not text:
        return []
    escaped = _parse_decoded_tokens(text, vocab_size)
    if escaped is not None:
        return escaped
    data = text.encode("utf-8")
    n_tokens = max(1, (len(data) + 3) // 4)
    tokens: list[int] = []
    block = 0
    while len(tokens) < n_tokens:
        digest = hashlib.sha256(
            b"capsule-memory/tokens/v1\0" + block.to_bytes(4, "big") + data
        ).digest()
        for (value,) in struct.iter_unpack(">I", digest):
            tokens.append(value % vocab_size)
            if len(tokens) == n_tokens:
                break
        block += 1
    return tokens


def _empty_embedding(dim: int) -> list[float]:
    raw = hashlib.shake_256(_EMPTY_SEED).digest(dim * 4)
    values = [(value / 0xFFFFFFFF) * 2.0 - 1.0 for (value,) in struct.iter_unpack("<I", raw)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


def embed_tokens(tokens: Sequence[int], dim: int) -> list[float]:
    """Feature-hash a bag of token ids into a unit vector of length ``dim``."""
    if dim <= 0:
        raise ValueError(f"embedding dimension must be positive, got {dim}")
    if not tokens:
        return _empty_embedding(dim)
    vector = [0.0] * dim
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"token id must be a non-negative integer, got {token!r}")
        for projection in range(PROJECTIONS_PER_TOKEN):
            digest = hashlib.blake2b(
                f"capsule-memory/embed/v1\0{token}:{projection}".encode(),
                digest_size=8,
            ).digest()
            value = int.from_bytes(digest, "little")
            sign = 1.0 if value >> 63 else -1.0
            vector[value % dim] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:  # pragma: no cover - exact cancellation is practically impossible
        return _empty_embedding(dim)
    return [value / norm for value in vector]


def embed_text(
    text: str, dim: int, *, vocab_size: int = DEFAULT_VOCAB_SIZE
) -> list[float]:
    """Embed text: tokenize with :func:`hash_tokens`, then feature-hash the token ids."""
    return embed_tokens(hash_tokens(text, vocab_size=vocab_size), dim)


# --- pluggable text embedders (Phase 5) ---------------------------------------------------


class EmbedderUnavailableError(RuntimeError):
    """The requested embedding backend is not available (e.g. fastembed is not installed)."""


@runtime_checkable
class Embedder(Protocol):
    """Text -> unit vector. The *text* embedding space (capsules, queries, adapters)."""

    @property
    def dim(self) -> int: ...

    @property
    def model_name(self) -> str:
        """Stable model identifier stored in embedding metadata (``"hash"`` or model id)."""
        ...

    def embed(self, text: str) -> tuple[float, ...]: ...


def adapter_embedding_text(name: str, role: str) -> str:
    """Canonical text embedded for an adapter: ``"<name> <role>"`` (single space).

    Single source of truth for the adapter embedding format: used by the repository
    backfill, :class:`~capsule_memory.runtime.adapter_bank.AdapterBank` and tests.
    """
    if not isinstance(name, str) or not isinstance(role, str):
        raise ValueError("adapter name and role must be strings")
    return f"{name} {role}"


class HashEmbedder:
    """Feature-hashing text embedder (Phase 1-4 behavior, stdlib only)."""

    def __init__(self, *, dim: int = 64, vocab_size: int = DEFAULT_VOCAB_SIZE) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"embedding dimension must be positive, got {dim!r}")
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ValueError(f"vocab_size must be positive, got {vocab_size!r}")
        self._dim = dim
        self._vocab_size = vocab_size

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return self._dim

    @property
    def model_name(self) -> str:
        """Model name recorded in embedding metadata: always ``"hash"``."""
        return HASH_MODEL_NAME

    @property
    def vocab_size(self) -> int:
        """Mock tokenizer vocabulary size."""
        return self._vocab_size

    def embed(self, text: str) -> tuple[float, ...]:
        """Feature-hash ``text`` (``hash_tokens`` -> token-bag embedding)."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return tuple(embed_text(text, self._dim, vocab_size=self._vocab_size))


class FastEmbedder:
    """Optional real semantic embedder backed by ``fastembed`` (ONNX, CPU).

    ``fastembed`` is an optional extra (``uv sync --extra fastembed``); it is imported
    lazily in ``__init__``. When the package is missing or the model cannot be loaded,
    :class:`EmbedderUnavailableError` is raised with a hint — there is no silent fallback
    to hash embeddings. ``dim`` is taken from the model itself (probe embedding of a tiny
    text). The default model is English-only; pass
    :data:`MULTILINGUAL_FASTEMBED_MODEL` (RU + EN) via ``Settings.fastembed_model`` if
    needed. The first use of a model downloads its ONNX files into the fastembed cache.
    """

    def __init__(self, *, model_name: str = DEFAULT_FASTEMBED_MODEL) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        try:
            import fastembed  # type: ignore[import-not-found, unused-ignore]
        except ImportError as exc:
            raise EmbedderUnavailableError(
                "embed_backend='fastembed' requires the optional 'fastembed' package: "
                "run `uv sync --extra fastembed` (or `pip install fastembed`)"
            ) from exc
        self._model_name = model_name
        try:
            with warnings.catch_warnings():
                # huggingface_hub warns about missing symlink support on Windows during the
                # first model download; caching still works (only slower/duplicated files).
                # The warning would otherwise become an error under pytest's -W error.
                warnings.filterwarnings(
                    "ignore",
                    message=r".*cache-system uses symlinks.*",
                    category=UserWarning,
                )
                self._model: Any = fastembed.TextEmbedding(model_name=model_name)
                probe = list(self._model.embed(["_dim_probe_"]))
        except Exception as exc:
            raise EmbedderUnavailableError(
                f"cannot load fastembed model {model_name!r}: {exc}. "
                "The first use downloads the ONNX model (check network access and cache); "
                "ensure the model is supported via `fastembed.TextEmbedding."
                "list_supported_models()`, install the optional extra with "
                "`uv sync --extra fastembed`, or choose another `fastembed_model`."
            ) from exc
        if not probe or len(probe[0]) == 0:
            raise EmbedderUnavailableError(
                f"fastembed model {model_name!r} returned an empty embedding"
            )
        self._dim = len(probe[0])

    @property
    def dim(self) -> int:
        """Embedding dimension of the underlying model."""
        return self._dim

    @property
    def model_name(self) -> str:
        """Name of the underlying fastembed model (stored in embedding metadata)."""
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed ``text`` with the real model (one vector per input text)."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        vectors = list(self._model.embed([text]))
        if not vectors:
            raise RuntimeError(f"fastembed model {self._model_name!r} returned no vector")
        return tuple(float(value) for value in vectors[0])


def create_embedder(settings: Settings) -> Embedder:
    """Build the text embedder selected by ``settings.embed_backend``.

    ``hash`` -> :class:`HashEmbedder` (``embedding_dim``/``vocab_size``);
    ``fastembed`` -> :class:`FastEmbedder` (``fastembed_model``), raises
    :class:`EmbedderUnavailableError` when the optional package is not installed.
    """
    backend = settings.embed_backend
    if backend == "hash":
        return HashEmbedder(dim=settings.embedding_dim, vocab_size=settings.vocab_size)
    if backend == "fastembed":
        return FastEmbedder(model_name=settings.fastembed_model)
    raise ValueError(f"unknown embed_backend: {backend!r}")
