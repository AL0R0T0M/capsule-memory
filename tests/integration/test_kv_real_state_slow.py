"""Slow real-model tests for KVPT v2 real state with llama_cpp (issue #13).

Skipped with a clear reason when ``llama-cpp-python`` is not installed or
``CAPSULE_MEMORY_LLM_MODEL_PATH`` does not point to an existing GGUF file.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.runtime.llm_llama_cpp import LlamaCppBackend

pytestmark = pytest.mark.slow


def _real_backend() -> LlamaCppBackend:
    model_path = os.environ.get("CAPSULE_MEMORY_LLM_MODEL_PATH")
    if not model_path:
        pytest.skip("Set CAPSULE_MEMORY_LLM_MODEL_PATH to an existing GGUF file")
    if not Path(model_path).is_file():
        pytest.skip(f"GGUF file not found: {model_path}")
    settings = Settings(
        _env_file=None,
        llm_backend="llama_cpp",
        llm_model_path=Path(model_path),
        llm_n_ctx=512,
        llm_max_tokens=16,
        llm_temperature=0.0,
    )
    backend = LlamaCppBackend(settings)
    try:
        backend.check_available()
    except LLMUnavailableError as exc:
        pytest.skip(str(exc))
    return backend


def test_real_state_save_load_and_same_prefix_continuation() -> None:
    backend = _real_backend()
    fingerprint = backend.model_fingerprint()
    assert len(fingerprint) == 64
    assert backend.tokenizer_id() == f"llama_cpp:gguf:{fingerprint}"
    assert backend.n_ctx == 512

    prefix = "Capsule Memory keeps"
    continuation = " the context."
    state, prefix_tokens = backend.capture_prefix_state(prefix)
    assert state and len(prefix_tokens) > 0
    assert backend.tokenize_text(prefix) == prefix_tokens

    # A state captured for the same model/context/prefix loads back without errors.
    backend.load_state(state)
    answer = backend.generate("What does Capsule Memory keep?")
    assert answer

    # Best-effort parity check: load the saved state and continue the prefix with the
    # low-level API, then compare against a fresh full-prefill continuation.
    model = backend._model  # type: ignore[attr-defined]
    if not all(
        callable(getattr(model, name, None))
        for name in ("eval", "sample", "reset", "tokenize", "detokenize", "token_eos")
    ):
        pytest.skip("llama_cpp low-level eval/sample API is not available")

    def greedy_continuation(tokens: list[int], steps: int = 6) -> list[int]:
        model.eval(tokens)
        produced: list[int] = []
        try:
            eos = int(model.token_eos())
            for _ in range(steps):
                token = int(model.sample(temp=0.0, top_k=1))
                if token == eos:
                    break
                produced.append(token)
                model.eval([token])
        except TypeError as exc:  # llama-cpp-python version with a different sample API
            pytest.skip(f"llama_cpp sample API differs from the tested version: {exc}")
        return produced

    # A: restore the captured prefix state and evaluate only the continuation tokens.
    backend.load_state(state)
    continuation_tokens = model.tokenize(continuation.encode("utf-8"), add_bos=False)
    assert continuation_tokens
    state_continuation = greedy_continuation(list(continuation_tokens))

    # B: full prefill from scratch (reset) of prefix + continuation.
    model.reset()
    full_tokens = model.tokenize((prefix + continuation).encode("utf-8"), add_bos=True)
    full_continuation = greedy_continuation(list(full_tokens))

    assert len(state_continuation) == len(full_continuation)
    if full_continuation:
        matches = sum(
            int(a == b) for a, b in zip(state_continuation, full_continuation, strict=True)
        )
        # Same-prefix KV reuse must match greedy full prefill (allow one near-tie token).
        assert matches >= len(full_continuation) - 1


def test_real_state_fingerprint_and_roundtrip_are_stable() -> None:
    backend = _real_backend()
    fingerprint = backend.model_fingerprint()
    assert fingerprint == backend.model_fingerprint()
    assert backend.tokenizer_id() == f"llama_cpp:gguf:{fingerprint}"
    assert backend.model_fingerprint() != "0" * 64
    state, tokens = backend.capture_prefix_state("Capsule Memory keeps")
    assert len(tokens) > 0
    backend.load_state(state)
    restored = backend.save_state()
    assert restored
    # A second capture of the same prefix yields a state with the same prefix tokens;
    # the bytes may differ in RNG/session metadata but must stay non-empty.
    state2, tokens2 = backend.capture_prefix_state("Capsule Memory keeps")
    assert tokens2 == tokens
    assert state2
