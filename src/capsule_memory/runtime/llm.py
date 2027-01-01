"""Factory for the configured answer-generation backend (0.11.0)."""

from __future__ import annotations

from capsule_memory.config import Settings
from capsule_memory.core.llm import FakeLLMBackend, LLMBackend
from capsule_memory.runtime.llm_ollama import OllamaBackend
from capsule_memory.runtime.llm_openai_compat import OpenAICompatBackend


def create_llm_backend(settings: Settings) -> LLMBackend:
    """Build the chosen LLM backend (fake, Ollama, llama.cpp or OpenCode Go).

    ``fake`` (default) -> deterministic :class:`FakeLLMBackend`; ``ollama`` ->
    :class:`OllamaBackend` (``Settings.llm_*``); ``llama_cpp`` ->
    :class:`~capsule_memory.runtime.llm_llama_cpp.LlamaCppBackend` (optional
    ``llama-cpp-python`` extra, local GGUF via ``llm_model_path``); ``opencode_go`` ->
    :class:`OpenAICompatBackend` (OpenCode Go subscription; key from env
    ``OPENCODE_API_KEY`` only). No silent fallback to fake: an unavailable real backend
    raises :class:`~capsule_memory.core.llm.LLMUnavailableError` on ``check_available()`` /
    ``generate()``.
    """
    backend = settings.llm_backend
    if backend == "fake":
        return FakeLLMBackend()
    if backend == "llama_cpp":
        from capsule_memory.runtime.llm_llama_cpp import LlamaCppBackend

        return LlamaCppBackend(settings)
    if backend == "ollama":
        return OllamaBackend(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            n_ctx=settings.llm_n_ctx,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if backend == "opencode_go":
        return OpenAICompatBackend(
            base_url=settings.llm_opencode_base_url,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ValueError(f"unknown llm_backend: {backend!r}")
