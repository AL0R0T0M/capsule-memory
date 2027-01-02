"""Pluggable tokenizer backends for capsule/chunk tokens (post-prototype, issue #16).

The default :class:`FakeTokenizer` is the historical deterministic hash tokenizer
(``core.embedding.hash_tokens`` / ``decode_tokens``). Opt-in real backends:

* :class:`LlamaCppTokenizer` — a local GGUF vocabulary via the optional
  ``llama-cpp-python`` extra (lazy import; the GGUF file may be set by
  ``Settings.tokenizer_model`` or fall back to ``Settings.llm_model_path``);
* :class:`TransformersTokenizer` — a Hugging Face tokenizer via the optional
  ``transformers`` extra (lazy import).

Real tokenizers change ``encode``/``decode``/``answer_tokens`` and the capsule
``tokenizer_id`` / ``tokenizer_backend`` metadata only. Chunk embeddings and the chunk ANN
stay in the historical feature-hashing space (``embed_tokens`` over token ids,
``embedding_dim``); real chunk retrieval is a separate follow-up.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from capsule_memory.core.embedding import DEFAULT_VOCAB_SIZE, decode_tokens, hash_tokens

if TYPE_CHECKING:
    from capsule_memory.config import Settings

_FINGERPRINT_CHUNK_BYTES = 1024 * 1024


class TokenizerUnavailableError(RuntimeError):
    """The configured tokenizer backend/model is not available (clear hint, no fallback)."""


def _validate_vocab_size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"vocab_size must be a positive integer, got {value!r}")
    return value


def _validate_text(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return text


def _normalize_tokens(tokens: Sequence[int], *, backend: str) -> list[int]:
    if isinstance(tokens, (str, bytes, bytearray)):
        raise ValueError("tokens must be a sequence of non-negative integers")
    result: list[int] = []
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(
                f"{backend} token id must be a non-negative integer, got {token!r}"
            )
        result.append(token)
    return result


@runtime_checkable
class TokenizerBackend(Protocol):
    """Text <-> token ids backend used for capsule chunks, answers and tokenizer metadata."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Sequence[int]) -> str: ...

    def is_available(self) -> bool: ...

    def check_available(self) -> None: ...


class FakeTokenizer:
    """Deterministic default tokenizer: delegates to ``hash_tokens``/``decode_tokens``."""

    def __init__(self, *, vocab_size: int = DEFAULT_VOCAB_SIZE) -> None:
        self._vocab_size = _validate_vocab_size(vocab_size)

    @property
    def backend_name(self) -> str:
        return "hash"

    @property
    def model_name(self) -> str:
        return "hash"

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> list[int]:
        value = _validate_text(text)
        return hash_tokens(value, vocab_size=self._vocab_size)

    def decode(self, tokens: Sequence[int]) -> str:
        return decode_tokens(tokens)

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        return None


class LlamaCppTokenizer:
    """Opt-in local GGUF tokenizer via the optional ``llama-cpp-python`` package."""

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        n_ctx: int = 512,
    ) -> None:
        if isinstance(model_path, str):
            cleaned = model_path.strip()
            self._path: Path | None = Path(cleaned) if cleaned else None
        elif isinstance(model_path, Path):
            self._path = model_path
        elif model_path is None:
            self._path = None
        else:
            raise ValueError("model_path must be a path, a string or None")
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError(f"n_ctx must be a positive integer, got {n_ctx!r}")
        self._n_ctx = n_ctx
        self._model: Any = None
        self._model_name: str | None = None
        self._vocab_size: int | None = None

    @property
    def backend_name(self) -> str:
        return "llama_cpp"

    def _fingerprint_hex(self) -> str:
        if self._path is None or not self._path.is_file():
            raise TokenizerUnavailableError(
                "Set CAPSULE_MEMORY_TOKENIZER_MODEL (or CAPSULE_MEMORY_LLM_MODEL_PATH) "
                "to an existing GGUF file"
            )
        digest = hashlib.sha256()
        try:
            with self._path.open("rb") as handle:
                while True:
                    chunk = handle.read(_FINGERPRINT_CHUNK_BYTES)
                    if not chunk:
                        break
                    digest.update(chunk)
        except OSError as exc:
            raise TokenizerUnavailableError(
                f"Cannot read GGUF file {self._path}: {exc}"
            ) from exc
        return digest.hexdigest()

    @property
    def model_name(self) -> str:
        if self._model_name is None:
            if self._path is not None and self._path.is_file():
                self._model_name = f"llama_cpp:gguf:{self._fingerprint_hex()}"
            else:
                return "llama_cpp:unconfigured"
        return self._model_name

    @property
    def vocab_size(self) -> int:
        if self._vocab_size is None:
            self.check_available()
        if self._vocab_size is None:  # pragma: no cover - check_available always sets it
            raise TokenizerUnavailableError("llama_cpp tokenizer did not report vocab size")
        return self._vocab_size

    @staticmethod
    def _read_vocab_size(model: Any) -> int:
        raw = getattr(model, "n_vocab", None)
        value = raw() if callable(raw) else raw
        if isinstance(value, bool) or not isinstance(value, int):
            tokenizer = getattr(model, "tokenizer_", None)
            raw = getattr(tokenizer, "n_vocab", None)
            value = raw() if callable(raw) else raw
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise TokenizerUnavailableError(
                "llama_cpp model did not report a positive vocab_size (n_vocab)"
            )
        return value

    def check_available(self) -> None:
        if self._model is not None:
            return
        if self._path is None or not self._path.is_file():
            raise TokenizerUnavailableError(
                "Set CAPSULE_MEMORY_TOKENIZER_MODEL (or CAPSULE_MEMORY_LLM_MODEL_PATH) "
                "to an existing GGUF file"
            )
        try:
            llama_cls = import_module("llama_cpp").Llama
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise TokenizerUnavailableError(
                "Cannot import llama-cpp-python for tokenizer_backend='llama_cpp'. "
                f"Run 'uv sync --extra llama-cpp': {exc}"
            ) from exc
        try:
            model = llama_cls(
                model_path=str(self._path),
                n_ctx=self._n_ctx,
                n_gpu_layers=0,
                verbose=False,
            )
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"Cannot load {self._path} for llama_cpp tokenizer. "
                f"Check GGUF compatibility and available memory: {exc}"
            ) from exc
        vocab_size = self._read_vocab_size(model)
        if self._model_name is None:
            self._model_name = f"llama_cpp:gguf:{self._fingerprint_hex()}"
        self._model = model
        self._vocab_size = vocab_size

    def is_available(self) -> bool:
        try:
            self.check_available()
        except TokenizerUnavailableError:
            return False
        return True

    def encode(self, text: str) -> list[int]:
        value = _validate_text(text)
        self.check_available()
        try:
            raw = self._model.tokenize(value.encode("utf-8"), add_bos=False)
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"llama_cpp tokenization failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(raw, (list, tuple)):
            raise TokenizerUnavailableError("llama_cpp returned non-list token ids")
        return _normalize_tokens(raw, backend="llama_cpp")

    def decode(self, tokens: Sequence[int]) -> str:
        normalized = _normalize_tokens(tokens, backend="llama_cpp")
        self.check_available()
        if not normalized:
            return ""
        try:
            raw = self._model.detokenize(normalized)
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"llama_cpp detokenization failed for {self.model_name}: {exc}"
            ) from exc
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw).decode("utf-8", errors="replace")
        if isinstance(raw, str):
            return raw
        raise TokenizerUnavailableError("llama_cpp returned non-text detokenize result")


class TransformersTokenizer:
    """Opt-in Hugging Face tokenizer via the optional ``transformers`` extra."""

    def __init__(self, *, model_name: str | None = None) -> None:
        if model_name is not None and not isinstance(model_name, str):
            raise ValueError("model_name must be a string or None")
        cleaned = model_name.strip() if isinstance(model_name, str) else None
        self._requested_name: str | None = cleaned or None
        self._tokenizer: Any = None
        self._vocab_size: int | None = None

    @property
    def backend_name(self) -> str:
        return "transformers"

    @property
    def model_name(self) -> str:
        return self._requested_name or "transformers:unconfigured"

    @property
    def vocab_size(self) -> int:
        if self._vocab_size is None:
            self.check_available()
        if self._vocab_size is None:  # pragma: no cover - check_available always sets it
            raise TokenizerUnavailableError("transformers tokenizer did not report vocab size")
        return self._vocab_size

    def check_available(self) -> None:
        if self._tokenizer is not None:
            return
        if self._requested_name is None:
            raise TokenizerUnavailableError(
                "Set CAPSULE_MEMORY_TOKENIZER_MODEL to a Hugging Face tokenizer model id "
                "for tokenizer_backend='transformers'"
            )
        try:
            auto_tokenizer = import_module("transformers").AutoTokenizer
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise TokenizerUnavailableError(
                "Cannot import transformers for tokenizer_backend='transformers'. "
                f"Run 'uv sync --extra transformers': {exc}"
            ) from exc
        try:
            tokenizer = auto_tokenizer.from_pretrained(self._requested_name)
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"Cannot load transformers tokenizer {self._requested_name!r}. "
                f"Check the model id, network access and cache: {exc}"
            ) from exc
        raw_vocab: object = getattr(tokenizer, "vocab_size", None)
        if isinstance(raw_vocab, bool) or not isinstance(raw_vocab, int) or raw_vocab <= 0:
            try:
                raw_vocab = len(tokenizer)
            except Exception as exc:
                raise TokenizerUnavailableError(
                    f"transformers tokenizer {self._requested_name!r} did not report vocab size: "
                    f"{exc}"
                ) from exc
        self._vocab_size = _validate_vocab_size(raw_vocab)
        self._tokenizer = tokenizer

    def is_available(self) -> bool:
        try:
            self.check_available()
        except TokenizerUnavailableError:
            return False
        return True

    def encode(self, text: str) -> list[int]:
        value = _validate_text(text)
        self.check_available()
        try:
            raw = self._tokenizer.encode(value, add_special_tokens=False)
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"transformers tokenization failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(raw, (list, tuple)):
            raise TokenizerUnavailableError("transformers returned non-list token ids")
        return _normalize_tokens(raw, backend="transformers")

    def decode(self, tokens: Sequence[int]) -> str:
        normalized = _normalize_tokens(tokens, backend="transformers")
        self.check_available()
        try:
            raw = self._tokenizer.decode(normalized, skip_special_tokens=False)
        except Exception as exc:
            raise TokenizerUnavailableError(
                f"transformers detokenization failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(raw, str):
            raise TokenizerUnavailableError("transformers returned non-text decode result")
        return raw


def create_tokenizer_backend(settings: Settings) -> TokenizerBackend:
    """Build the tokenizer selected by ``settings.tokenizer_backend`` (fail-fast for real)."""
    backend = settings.tokenizer_backend
    if backend == "hash":
        return FakeTokenizer(vocab_size=settings.vocab_size)
    if backend == "llama_cpp":
        model_path = settings.tokenizer_model or settings.llm_model_path
        tokenizer: TokenizerBackend = LlamaCppTokenizer(model_path=model_path)
        tokenizer.check_available()
        return tokenizer
    if backend == "transformers":
        transformers_tokenizer = TransformersTokenizer(model_name=settings.tokenizer_model)
        transformers_tokenizer.check_available()
        return transformers_tokenizer
    raise ValueError(f"unknown tokenizer_backend: {backend!r}")


__all__ = [
    "FakeTokenizer",
    "LlamaCppTokenizer",
    "TokenizerBackend",
    "TokenizerUnavailableError",
    "TransformersTokenizer",
    "create_tokenizer_backend",
]
