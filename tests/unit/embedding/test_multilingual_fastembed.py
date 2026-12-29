"""Optional slow tests for the recommended multilingual fastembed model (RU + EN).

Run manually after ``uv sync --extra fastembed``: ``uv run pytest -m slow``.
Skipped when ``fastembed`` is absent or the model cannot be loaded (for example offline
without a cached ONNX model); no model download happens in the baseline CI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    EmbedderUnavailableError,
    FastEmbedder,
)

pytestmark = pytest.mark.slow


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    assert norm_left > 0.0 and norm_right > 0.0
    return dot / (norm_left * norm_right)


@pytest.fixture(scope="module")
def multilingual_embedder() -> FastEmbedder:
    pytest.importorskip("fastembed")
    try:
        return FastEmbedder(model_name=MULTILINGUAL_FASTEMBED_MODEL)
    except EmbedderUnavailableError as exc:
        pytest.skip(f"multilingual fastembed model is unavailable: {exc}")


def test_multilingual_embedder_dim_is_consistent_for_ru_and_en(
    multilingual_embedder: FastEmbedder,
) -> None:
    ru = multilingual_embedder.embed("Как сварить борщ?")
    en = multilingual_embedder.embed("How do I cook borscht?")
    assert multilingual_embedder.model_name == MULTILINGUAL_FASTEMBED_MODEL
    assert multilingual_embedder.dim > 0
    assert len(ru) == len(en) == multilingual_embedder.dim
    assert all(isinstance(value, float) for value in ru)
    # deterministic: the same text yields the same vector
    assert ru == multilingual_embedder.embed("Как сварить борщ?")


def test_default_english_and_multilingual_models_share_dim_but_differ_by_name() -> None:
    pytest.importorskip("fastembed")
    try:
        english = FastEmbedder()
        multilingual = FastEmbedder(model_name=MULTILINGUAL_FASTEMBED_MODEL)
    except EmbedderUnavailableError as exc:
        pytest.skip(f"fastembed model is unavailable: {exc}")
    # Both models are 384-dim, so only model_name (stored in embedding metadata) can detect
    # a switch between them.
    assert english.dim == multilingual.dim == 384
    assert english.model_name == "BAAI/bge-small-en-v1.5"
    assert multilingual.model_name == MULTILINGUAL_FASTEMBED_MODEL
    assert english.model_name != multilingual.model_name


def test_multilingual_cross_lingual_similarity_beats_unrelated(
    multilingual_embedder: FastEmbedder,
) -> None:
    ru_close = multilingual_embedder.embed("Как сварить борщ?")
    en_close = multilingual_embedder.embed("How do I cook borscht?")
    ru_unrelated = multilingual_embedder.embed("Уравнение Шрёдингера в квантовой механике")
    en_unrelated = multilingual_embedder.embed("The stock market fell after the earnings report")

    close = _cosine(ru_close, en_close)
    # Relative comparison only: no fragile absolute cosine threshold in this test.
    assert close > _cosine(ru_close, ru_unrelated)
    assert close > _cosine(ru_close, en_unrelated)
    assert _cosine(ru_close, ru_close) == pytest.approx(1.0, abs=1e-6)
