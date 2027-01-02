"""Slow live tests for Benchmark 3: skipped without OPENCODE_API_KEY or cached datasets."""

from __future__ import annotations

import os

import pytest
from benchmarks3.datasets.locomo import load_locomo
from benchmarks3.datasets.sources import DEFAULT_CACHE_DIR
from benchmarks3.llm import DEFAULT_MODEL, ChatClient

pytestmark = pytest.mark.slow


def test_cached_locomo_loader_smoke() -> None:
    path = DEFAULT_CACHE_DIR / "locomo10.json"
    if not path.is_file():
        pytest.skip(
            "LoCoMo dataset is not cached "
            "(run `uv run python -m benchmarks3.datasets.sources locomo`)"
        )
    episodes = load_locomo(path, normal_per_dialogue=1, adversarial_per_dialogue=1, seed=0)
    assert len(episodes) == 10
    questions = [question for episode in episodes for question in episode.questions]
    assert len(questions) == 20
    assert sum(1 for question in questions if question.is_adversarial) == 10


def test_live_opencode_chat_on_cached_locomo() -> None:
    if not os.getenv("OPENCODE_API_KEY"):
        pytest.skip("OPENCODE_API_KEY is not set")
    locomo = DEFAULT_CACHE_DIR / "locomo10.json"
    if not locomo.is_file():
        pytest.skip(
            "LoCoMo dataset is not cached (run `uv run python -m benchmarks3.datasets.sources all`)"
        )
    # reasoning models spend completion tokens on hidden reasoning first, so a small
    # budget can return empty content; 1024 leaves room for reasoning + "OK"
    client = ChatClient(DEFAULT_MODEL, max_tokens=1024, temperature=0.0)
    models = client.list_models()
    assert models, "GET /v1/models returned no models"
    response = client.chat(
        [{"role": "user", "content": "Reply with the single word OK."}], max_tokens=1024
    )
    assert response.text
    assert response.latency_seconds >= 0
