"""Optional in-process GGUF generation, with one model per backend instance."""

from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError, build_llm_prompt
from capsule_memory.runtime import llama_state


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
        self._source: tuple[int, ...] | None = None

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
            self._source = self._signature(self._path)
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

    @staticmethod
    def _signature(path: Path) -> tuple[int, ...]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _identity(self, path: Path) -> dict[str, object]:
        if self._path is None or self._signature(self._path) != self._source:
            raise ValueError("GGUF changed since model load")
        if path.resolve() == self._path.resolve() or (path.exists() and path.samefile(self._path)):
            raise ValueError("State path must differ from the GGUF model")
        return llama_state.identity(
            self._model, self._path, import_module("llama_cpp").__version__, self._gpu_layers
        )

    def state_save_file(self, path: str | Path) -> None:
        """Atomically replace a private snapshot after generation."""
        self.check_available()
        try:
            target = Path(path)
            llama_state.save(target, self._model, self._identity(target))
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot save llama_cpp state: {exc}") from exc

    def state_load_file(self, path: str | Path) -> None:
        """Restore a trusted local snapshot. Never pass untrusted or KVPT files."""
        self.check_available()
        try:
            source = Path(path)
            state = llama_state.read(
                source, self._model, self._identity(source), import_module("llama_cpp").LlamaState
            )
            try:
                self._model.load_state(state)
            except Exception:
                # The binding mutates Python buffers before restoring the native context.
                self._model = None
                raise
        except Exception as exc:
            raise LLMUnavailableError(f"Cannot load llama_cpp state: {exc}") from exc
