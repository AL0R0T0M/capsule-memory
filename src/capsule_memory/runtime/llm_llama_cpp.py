"""Optional in-process GGUF generation, with one model per backend instance.

Besides ``generate``, the backend exposes the optional in-memory state hooks used by
real KVPT v2 checkpoints (``post-prototype``, issue #13): ``model_fingerprint``,
``tokenizer_id``, ``rope_theta``, ``tokenize_text``, ``save_state``, ``load_state`` and
``capture_prefix_state``. State is opaque llama.cpp context bytes and is reusable only for
the exact same token prefix (same-prefix rule); native ``state_save_file`` /
``state_load_file`` persistence is tracked in issue #38.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt

_STATE_HASH_CHUNK_BYTES = 1024 * 1024


class LlamaCppBackend:
    """Load the local model lazily and reuse it for subsequent turns."""

    backend_name = "llama_cpp"

    def __init__(self, settings: Settings) -> None:
        self._path = settings.llm_model_path
        self._n_ctx = settings.llm_n_ctx
        self._gpu_layers = settings.llm_n_gpu_layers
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_tokens
        self._model: Any = None
        self._fingerprint: str | None = None

    @property
    def model_name(self) -> str:
        return self._path.name if self._path else "unconfigured"

    @property
    def n_ctx(self) -> int:
        """Context size configured for the loaded model."""
        return self._n_ctx

    def model_fingerprint(self) -> str:
        """SHA-256 of the GGUF file bytes (cached per backend instance).

        Does not load the model; only requires ``llm_model_path`` to be an existing file.
        This binds a real KVPT v2 state to the exact weights file.
        """
        if self._fingerprint is not None:
            return self._fingerprint
        if self._path is None or not self._path.is_file():
            raise LLMUnavailableError("Set CAPSULE_MEMORY_LLM_MODEL_PATH to an existing GGUF file")
        digest = hashlib.sha256()
        try:
            with self._path.open("rb") as handle:
                while True:
                    chunk = handle.read(_STATE_HASH_CHUNK_BYTES)
                    if not chunk:
                        break
                    digest.update(chunk)
        except OSError as exc:
            raise LLMUnavailableError(f"Cannot read GGUF file {self._path}: {exc}") from exc
        self._fingerprint = digest.hexdigest()
        return self._fingerprint

    def tokenizer_id(self) -> str:
        """Opaque tokenizer identity bound to the GGUF file fingerprint."""
        return f"llama_cpp:gguf:{self.model_fingerprint()}"

    def rope_theta(self) -> float | None:
        """RoPE base from llama.cpp metadata when exposed; ``None`` if unknown."""
        self.check_available()
        metadata = getattr(self._model, "metadata", None)
        if not isinstance(metadata, Mapping):
            return None
        raw = metadata.get("llama.rope.freq_base")
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    def tokenize_text(self, text: str) -> tuple[int, ...]:
        """Tokenize prefix text with the loaded GGUF tokenizer (BOS included)."""
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        self.check_available()
        try:
            tokens = self._model.tokenize(text.encode("utf-8"), add_bos=True)
        except Exception as exc:
            raise LLMUnavailableError(
                f"llama_cpp tokenization failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise LLMUnavailableError("llama_cpp returned no tokens for the prefix text")
        result: list[int] = []
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise LLMUnavailableError("llama_cpp returned invalid token ids")
            result.append(token)
        return tuple(result)

    def save_state(self) -> bytes:
        """Capture the current llama.cpp context state in memory (opaque bytes)."""
        self.check_available()
        try:
            state = self._model.save_state()
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot save llama_cpp state: {exc}") from exc
        if not isinstance(state, (bytes, bytearray)) or not state:
            raise LLMUnavailableError("llama_cpp returned an empty state")
        return bytes(state)

    def load_state(self, state: bytes) -> None:
        """Restore opaque in-memory llama.cpp state captured by this same model/context."""
        if not isinstance(state, (bytes, bytearray)) or not state:
            raise ValueError("state must be non-empty bytes")
        self.check_available()
        try:
            self._model.load_state(bytes(state))
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot load llama_cpp state: {exc}") from exc

    def capture_prefix_state(self, text: str) -> tuple[bytes, tuple[int, ...]]:
        """Evaluate ``text`` from scratch and return ``(state bytes, prefix token ids)``.

        The model is reset before evaluation and again afterwards, so capturing a state
        does not leak prefix tokens into later ``generate`` calls. The returned state is
        valid for the exact returned prefix only (same-prefix rule).
        """
        tokens = self.tokenize_text(text)
        model = self._model
        try:
            self._reset_model_state()
            model.eval(list(tokens))
            state = self.save_state()
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(
                f"llama_cpp prefix prefill failed for {self.model_name}: {exc}"
            ) from exc
        finally:
            self._reset_model_state()
        return state, tokens

    def _reset_model_state(self) -> None:
        reset = getattr(self._model, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception as exc:
                raise LLMUnavailableError(f"Cannot reset llama_cpp state: {exc}") from exc

    def check_available(self) -> None:
        if self._model is not None:
            return
        if self._path is None or not self._path.is_file():
            raise LLMUnavailableError("Set CAPSULE_MEMORY_LLM_MODEL_PATH to an existing GGUF file")
        try:
            llama = import_module("llama_cpp").Llama
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise LLMUnavailableError(
                f"Cannot import llama-cpp-python. Run 'uv sync --extra llama-cpp': {exc}"
            ) from exc
        try:
            self._model = llama(
                model_path=str(self._path),
                n_ctx=self._n_ctx,
                n_gpu_layers=self._gpu_layers,
                verbose=False,
            )
        except Exception as exc:
            raise LLMUnavailableError(
                f"Cannot load {self._path}. Check GGUF compatibility and available memory: {exc}"
            ) from exc

    def is_available(self) -> bool:
        try:
            self.check_available()
        except LLMUnavailableError:
            return False
        return True

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
        warnings: Sequence[str] = (),
    ) -> str:
        # Capsule hash tokens have no mapping to the GGUF vocabulary.
        del context_tokens
        self.check_available()
        prompt = build_llm_prompt(query, context, warnings=warnings)
        try:
            response = self._model.create_completion(
                prompt=prompt,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=False,
            )
            text = response["choices"][0]["text"]
        except Exception as exc:
            raise LLMUnavailableError(
                f"llama_cpp generation failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMUnavailableError("llama_cpp returned an empty completion")
        return text.strip()
