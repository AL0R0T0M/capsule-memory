"""Slow live test for the optional transformers attention provider (skips if unavailable)."""

from __future__ import annotations

import importlib.util
import math
import os

import pytest

from capsule_memory.core.attention import TransformersAttentionProvider

pytestmark = pytest.mark.slow


def test_transformers_attention_live_smoke() -> None:
    model_name = os.getenv("CAPSULE_MEMORY_ATTENTION_TEST_MODEL")
    if not model_name:
        pytest.skip(
            "Set CAPSULE_MEMORY_ATTENTION_TEST_MODEL to a small Hugging Face causal-LM id"
        )
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers extra is not installed (`uv sync --extra transformers`)")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is required for transformers attention (install torch)")
    provider = TransformersAttentionProvider(model_name=model_name)
    provider.check_available()
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    token_ids = tokenizer.encode(
        "The capsule remembers the relevant slice", add_special_tokens=False
    )
    result = provider.get_attention(token_ids)
    assert result is not None and result.weights is not None
    assert result.token_count == len(token_ids)
    assert math.isclose(sum(result.weights), 1.0, rel_tol=1e-6)
    assert result.max_weight is not None and 0.0 <= result.max_weight <= 1.0
