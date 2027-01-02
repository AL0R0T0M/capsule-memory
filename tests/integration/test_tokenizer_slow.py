"""Slow live tests for optional real tokenizers (skipped without package/model)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from capsule_memory.core.tokenizer import LlamaCppTokenizer, TransformersTokenizer

pytestmark = pytest.mark.slow


def test_llama_cpp_tokenizer_live_smoke() -> None:
    raw_path = os.getenv("CAPSULE_MEMORY_TOKENIZER_TEST_GGUF") or os.getenv(
        "CAPSULE_MEMORY_LLM_MODEL_PATH"
    )
    if not raw_path:
        pytest.skip(
            "Set CAPSULE_MEMORY_TOKENIZER_TEST_GGUF (or CAPSULE_MEMORY_LLM_MODEL_PATH) "
            "to an existing GGUF file"
        )
    if not Path(raw_path).is_file():
        pytest.skip(f"GGUF file does not exist: {raw_path}")
    if importlib.util.find_spec("llama_cpp") is None:
        pytest.skip("llama-cpp-python extra is not installed (`uv sync --extra llama-cpp`)")
    tokenizer = LlamaCppTokenizer(model_path=raw_path)
    tokenizer.check_available()
    assert tokenizer.model_name.startswith("llama_cpp:gguf:")
    assert tokenizer.vocab_size > 0
    text = "hello tokenizer"
    tokens = tokenizer.encode(text)
    assert tokens and all(token >= 0 for token in tokens)
    decoded = tokenizer.decode(tokens)
    assert "hello" in decoded.lower()


def test_transformers_tokenizer_live_smoke() -> None:
    model_name = os.getenv("CAPSULE_MEMORY_TOKENIZER_TEST_MODEL")
    if not model_name:
        pytest.skip("Set CAPSULE_MEMORY_TOKENIZER_TEST_MODEL to a Hugging Face tokenizer id")
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers extra is not installed (`uv sync --extra transformers`)")
    tokenizer = TransformersTokenizer(model_name=model_name)
    tokenizer.check_available()
    assert tokenizer.model_name == model_name
    assert tokenizer.vocab_size > 0
    tokens = tokenizer.encode("hello tokenizer")
    assert tokens and all(token >= 0 for token in tokens)
    assert "hello" in tokenizer.decode(tokens).lower()
