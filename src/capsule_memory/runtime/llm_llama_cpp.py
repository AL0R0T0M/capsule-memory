"""Optional in-process GGUF generation, with one model per backend instance."""

from collections.abc import Sequence
from importlib import import_module
from typing import Any

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt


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

    @property
    def model_name(self) -> str:
        return self._path.name if self._path else "unconfigured"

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

    def save_state(self) -> object:
        """Snapshot native inference state in memory, independently of capsule KVPT."""
        self.check_available()
        try:
            return self._model.save_state()
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot snapshot llama_cpp state: {exc}") from exc

    def load_state(self, state: object) -> None:
        """Restore a trusted snapshot produced by this same model and context."""
        self.check_available()
        try:
            self._model.load_state(state)
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot restore llama_cpp state: {exc}") from exc
