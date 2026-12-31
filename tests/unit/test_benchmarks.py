"""Mock-backend tests for the A/B/C benchmark harness (issue #22; no Ollama/fastembed)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from benchmarks.run import (
    DEFAULT_TASKS_FILE,
    RecordingBackend,
    SuccessCriterion,
    Task,
    chunk_text,
    evaluate_answer,
    load_tasks,
    run_benchmark,
    truncate_words,
)

from capsule_memory.core.embedding import HashEmbedder


class _MockBackend:
    """Deterministic LLMBackend for harness tests (not a model)."""

    backend_name = "mock"
    model_name = "mock-model"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.queries: list[str] = []

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        return None

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
    ) -> str:
        del context, context_tokens
        self.queries.append(query)
        if self.fail:
            raise RuntimeError("mock failure")
        if "add" in query:
            return "```python\ndef add(a, b):\n    return a + b\n```"
        if "EXACT" in query:
            return "EXACT"
        if "I don't know" in query:
            return "I don't know"
        return "ORANGE"


def _write_tasks(path: Path, *, tasks: list[dict[str, object]] | None = None) -> Path:
    payload = {
        "version": 1,
        "truncation_max_words": 5,
        "rag_chunk_chars": 100,
        "rag_chunk_overlap": 10,
        "rag_top_k": 2,
        "tasks": tasks
        if tasks is not None
        else [
            {
                "id": "t_contains",
                "category": "qa",
                "prompt": "What is the codeword?",
                "setup": [
                    "The codeword is ORANGE.",
                    "More text after the fact here.",
                ],
                "success": {"type": "contains", "values": ["orange"]},
            },
            {
                "id": "t_exact",
                "category": "qa",
                "prompt": "Say EXACT",
                "setup": ["Say EXACT now."],
                "success": {"type": "exact", "value": "EXACT"},
            },
            {
                "id": "t_code",
                "category": "coding",
                "prompt": "Write add code",
                "setup": ["Write a function add(a, b)."],
                "success": {
                    "type": "test_command",
                    "test_command": [
                        "python",
                        "-c",
                        "from solution import add; assert add(2, 3) == 5",
                    ],
                },
            },
            {
                "id": "t_unknown",
                "category": "qa",
                "prompt": "If the notes are silent, say: I don't know. What is the CEO name?",
                "setup": ["The office opens at nine."],
                "success": {
                    "type": "contains",
                    "values": ["i don't know", "not enough information"],
                },
            },
            {
                "id": "t_human",
                "category": "human",
                "prompt": "Explain the tradeoff.",
                "setup": ["Some notes."],
                "success": {"type": "human", "rubric": "Manual check."},
            },
        ],
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_real_tasks_file_has_expected_coverage() -> None:
    task_set = load_tasks(DEFAULT_TASKS_FILE)
    automated = [task for task in task_set.tasks if task.success.type != "human"]
    human = [task for task in task_set.tasks if task.success.type == "human"]
    assert len(automated) == 20
    assert len(human) == 2
    counts: dict[str, int] = {}
    for task in automated:
        counts[task.category] = counts.get(task.category, 0) + 1
    assert counts == {"coding": 7, "qa": 7, "multi-step": 6}
    assert len({task.id for task in task_set.tasks}) == len(task_set.tasks)
    assert task_set.truncation_max_words == 220
    assert task_set.rag_chunk_chars == 400
    assert task_set.rag_chunk_overlap == 80
    assert task_set.rag_top_k == 3
    assert any(task.success.type == "test_command" for task in automated)
    assert any(task.success.type == "exact" for task in automated)
    assert any(task.success.type == "contains" for task in automated)
    # Every automated setup is long enough that last-220-word truncation loses its start.
    for task in automated:
        words = sum(len(doc.split()) for doc in task.setup)
        assert words > task_set.truncation_max_words, task.id


def test_truncate_words_and_chunk_text() -> None:
    assert truncate_words("one two three four", 2) == "three four"
    assert truncate_words("one two", 10) == "one two"
    with pytest.raises(ValueError):
        truncate_words("x", 0)
    text = "a" * 1000
    chunks = chunk_text(text, size=400, overlap=80)
    assert chunks[0] == "a" * 400
    assert chunks[-1] == "a" * 360
    assert len(chunks) == 3
    assert chunk_text("  ", size=400, overlap=80) == []
    with pytest.raises(ValueError):
        chunk_text("x", size=10, overlap=10)


def test_load_tasks_rejects_invalid_documents(tmp_path: Path) -> None:
    base = {
        "tasks": [
            {
                "id": "ok_task",
                "category": "qa",
                "prompt": "p",
                "setup": ["s"],
                "success": {"type": "contains", "values": ["x"]},
            }
        ]
    }

    def load(payload: object) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        with pytest.raises(ValueError):
            load_tasks(path)

    load([])
    load({"tasks": []})
    load({**base, "rag_chunk_overlap": 100, "rag_chunk_chars": 100})
    bad = json.loads(json.dumps(base))
    bad["tasks"][0]["id"] = "Bad-ID"
    load(bad)
    bad = json.loads(json.dumps(base))
    bad["tasks"].append(dict(bad["tasks"][0]))
    load(bad)
    bad = json.loads(json.dumps(base))
    bad["tasks"][0]["success"] = {"type": "unknown"}
    load(bad)
    bad = json.loads(json.dumps(base))
    bad["tasks"][0]["category"] = "human"
    load(bad)
    bad = json.loads(json.dumps(base))
    bad["tasks"][0]["success"] = {
        "type": "test_command",
        "test_command": ["python", "-c", "pass"],
        "solution_file": "../escape.py",
    }
    load(bad)
    bad = json.loads(json.dumps(base))
    bad["tasks"][0]["success"] = {"type": "human", "rubric": "ok"}
    load(bad)


def test_evaluate_contains_exact_and_test_command() -> None:
    contains_all = Task(
        id="x",
        category="qa",
        prompt="p",
        setup=("s",),
        success=SuccessCriterion(
            type="contains", values=("alpha", "beta"), mode="all"
        ),
    )
    assert evaluate_answer(contains_all, "ALPHA and beta")[0] is True
    assert evaluate_answer(contains_all, "alpha only")[0] is False
    exact = Task(
        id="x",
        category="qa",
        prompt="p",
        setup=("s",),
        success=SuccessCriterion(type="exact", value="Northstar"),
    )
    assert evaluate_answer(exact, " northstar. ")[0] is True
    assert evaluate_answer(exact, "the northstar")[0] is False
    code = Task(
        id="x",
        category="coding",
        prompt="p",
        setup=("s",),
        success=SuccessCriterion(
            type="test_command",
            test_command=("python", "-c", "from solution import add; assert add(2, 3) == 5"),
        ),
    )
    assert evaluate_answer(code, "```python\ndef add(a, b): return a + b\n```")[0] is True
    assert evaluate_answer(code, "def add(a, b): return a - b")[0] is False
    timeout = Task(
        id="x",
        category="coding",
        prompt="p",
        setup=("s",),
        success=SuccessCriterion(
            type="test_command",
            test_command=("python", "-c", "import time; time.sleep(5)"),
            timeout_seconds=0.1,
        ),
    )
    ok, detail = evaluate_answer(timeout, "x")
    assert ok is False and "timed out" in detail


def test_recording_backend_records_prompt_words_and_latency() -> None:
    recording = RecordingBackend(_MockBackend())
    answer = recording.generate("hello", context=["memory snippet"])
    assert answer == "ORANGE"
    assert len(recording.calls) == 1
    call = recording.calls[0]
    assert call.prompt_words > 2
    assert call.latency_seconds >= 0.0
    assert recording.backend_name == "mock"
    assert recording.model_name == "mock-model"
    assert recording.is_available() is True


def test_run_benchmark_mock_a_b_c(tmp_path: Path) -> None:
    tasks_file = _write_tasks(tmp_path / "tasks.yaml")
    reports: dict[str, dict[str, object]] = {}
    for config in ("A", "B", "C"):
        report = run_benchmark(
            config=config,
            tasks_file=tasks_file,
            backend=_MockBackend(),
            embed_backend="hash",
            embedder=HashEmbedder(dim=16),
            workdir=tmp_path / f"work_{config}",
        )
        reports[config] = report
        summary = report["summary"]
        assert summary["tasks_total"] == 4
        assert summary["tasks_passed"] == 4
        assert summary["task_success"] == 1.0
        assert summary["task_success_by_category"]["coding"]["task_success"] == 1.0
        assert summary["recall_at_k"] == "not measured"
        assert summary["context_precision"] == "not measured"
        assert summary["cost_per_successful_task"] > 0
        assert len(report["tasks"]) == 4
        assert report["metadata"]["human_tasks_skipped"] == ["t_human"]
        assert report["metadata"]["config"] == config
        assert report["metadata"]["warmup_excluded"] is True
        assert not Path(str(report["metadata"]["tasks_file"])).is_absolute()
        # JSON-serializable raw report.
        json.dumps(report)

    a_tasks = reports["A"]["tasks"]
    b_tasks = reports["B"]["tasks"]
    c_tasks = reports["C"]["tasks"]
    assert a_tasks[0]["selected_context"] == ["text after the fact here."]
    assert "ORANGE" in " ".join(b_tasks[0]["selected_context"])
    assert "ORANGE" in " ".join(c_tasks[0]["selected_context"])
    assert reports["A"]["summary"]["memory_growth_bytes"] == 0
    assert reports["B"]["summary"]["memory_growth_bytes"] > 0
    assert reports["C"]["summary"]["memory_growth_bytes"] > 0
    assert reports["B"]["tasks"][0]["retrieval"]["selected_chunk_ids"]
    assert reports["C"]["tasks"][0]["retrieval"]["chunk_token_space"] == "hash"


def test_run_benchmark_rejects_unknown_config_and_backend_errors(tmp_path: Path) -> None:
    tasks_file = _write_tasks(tmp_path / "tasks.yaml")
    with pytest.raises(ValueError, match="config"):
        run_benchmark(config="D", tasks_file=tasks_file, backend=_MockBackend())
    with pytest.raises(ValueError, match="embed_backend"):
        run_benchmark(
            config="A",
            tasks_file=tasks_file,
            backend=_MockBackend(),
            embed_backend="other",
        )
    with pytest.raises(RuntimeError, match="mock failure"):
        run_benchmark(
            config="A",
            tasks_file=tasks_file,
            backend=_MockBackend(fail=True),
        )
    with pytest.raises(ValueError, match="tasks file"):
        run_benchmark(
            config="A",
            tasks_file=tmp_path / "missing.yaml",
            backend=_MockBackend(),
        )
