"""Slow real-model smoke for the benchmark harness (Ollama + fastembed; skipped if absent)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import yaml
from benchmarks.run import run_benchmark

from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.runtime.llm_ollama import OllamaBackend

pytestmark = pytest.mark.slow

DEFAULT_MODEL = "qwen2.5:1.5b-instruct"


def test_benchmark_c_ollama_fastembed_smoke(tmp_path: Path) -> None:
    if importlib.util.find_spec("fastembed") is None:
        pytest.skip("fastembed extra is not installed: run `uv sync --extra fastembed`")
    model = os.environ.get("CAPSULE_MEMORY_LLM_MODEL", DEFAULT_MODEL)
    backend = OllamaBackend(
        base_url=os.environ.get("CAPSULE_MEMORY_LLM_BASE_URL", "http://localhost:11434"),
        model=model,
        n_ctx=4096,
        max_tokens=64,
        temperature=0.0,
        timeout_seconds=120.0,
    )
    try:
        backend.check_available()
    except LLMUnavailableError as exc:
        pytest.skip(f"Ollama is not available: {exc}")
    tasks = {
        "version": 1,
        "truncation_max_words": 5,
        "rag_chunk_chars": 100,
        "rag_chunk_overlap": 10,
        "rag_top_k": 2,
        "tasks": [
            {
                "id": "slow_codeword",
                "category": "qa",
                "prompt": "What is the codeword? Answer with one word only.",
                "setup": ["The codeword is ORANGE.", "The office opens at nine."],
                "success": {"type": "contains", "values": ["orange"]},
            }
        ],
    }
    tasks_file = tmp_path / "tasks.yaml"
    tasks_file.write_text(yaml.safe_dump(tasks, allow_unicode=True), encoding="utf-8")
    report = run_benchmark(
        config="C",
        tasks_file=tasks_file,
        model=model,
        backend=backend,
        embed_backend="fastembed",
        workdir=tmp_path / "work",
    )
    assert report["summary"]["tasks_total"] == 1
    assert report["metadata"]["llm_backend"] == "ollama"
    assert report["tasks"][0]["answer"].strip()
    assert report["summary"]["memory_growth_bytes"] > 0
