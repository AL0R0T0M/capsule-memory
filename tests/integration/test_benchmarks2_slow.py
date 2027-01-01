"""Slow real-model smoke for Benchmark 2 multi-session LLM harness."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import yaml
from benchmarks2.run import run_benchmark2

from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.runtime.llm_ollama import OllamaBackend

pytestmark = pytest.mark.slow

DEFAULT_MODEL = "qwen2.5:1.5b-instruct"


def test_benchmark2_llm_multi_session_smoke(tmp_path: Path) -> None:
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
        "kind": "llm_multi_session",
        "rag_chunk_chars": 400,
        "rag_chunk_overlap": 80,
        "rag_top_k": 3,
        "sessions": [
            {"id": "session-1", "notes": ["The secret city is Paris."]},
            {"id": "session-2", "notes": ["The office opens at nine."]},
        ],
        "tasks": [
            {
                "id": "slow_city",
                "category": "multi_session",
                "prompt": "What is the secret city? Answer briefly.",
                "success": {"type": "contains", "values": ["Paris"]},
            }
        ],
    }
    tasks_file = tmp_path / "llm.yaml"
    tasks_file.write_text(yaml.safe_dump(tasks, allow_unicode=True), encoding="utf-8")
    report = run_benchmark2(
        suite="llm",
        llm_tasks_file=tasks_file,
        model=model,
        backend=backend,
        embed_backend="fastembed",
        workdir=tmp_path / "work",
    )
    configs = report["llm"]["configs"]
    assert set(configs) == {"B", "C"}
    for config in ("B", "C"):
        summary = configs[config]["summary"]
        assert summary["tasks_total"] == 1
        assert summary["memory_growth_bytes"] > 0
        assert configs[config]["tasks"][0]["answer"].strip()
    # Both configs see the same note; at least one must answer Paris on the smoke model.
    assert any(configs[config]["summary"]["tasks_passed"] >= 1 for config in ("B", "C"))
