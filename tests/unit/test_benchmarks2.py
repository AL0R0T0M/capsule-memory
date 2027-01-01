"""Tests for Benchmark 2: system checks and mock-backend LLM multi-session harness."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from benchmarks2.run import (
    DEFAULT_LLM_TASKS,
    DEFAULT_SYSTEM_TASKS,
    build_parser,
    load_llm_tasks,
    load_system_tasks,
    main,
    run_benchmark2,
)

from capsule_memory.core.embedding import HashEmbedder


class _MockBackend:
    backend_name = "mock"
    model_name = "mock-model"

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
        if "city" in query.lower():
            return "Paris"
        if "code" in query.lower():
            return "1234"
        return "unknown"


def _write_llm_tasks(path: Path) -> Path:
    payload = {
        "version": 1,
        "kind": "llm_multi_session",
        "rag_chunk_chars": 400,
        "rag_chunk_overlap": 80,
        "rag_top_k": 3,
        "sessions": [
            {"id": "session-1", "notes": ["The secret city is Paris."]},
            {"id": "session-2", "notes": ["The secret code is 1234."]},
        ],
        "tasks": [
            {
                "id": "llm_city",
                "category": "multi_session",
                "prompt": "What is the secret city? Answer briefly.",
                "success": {"type": "contains", "values": ["Paris"]},
            },
            {
                "id": "llm_code",
                "category": "multi_session",
                "prompt": "What is the secret code? Answer with digits only.",
                "success": {"type": "exact", "value": "1234"},
            },
        ],
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_real_benchmark2_files_have_expected_coverage() -> None:
    system_tasks = load_system_tasks(DEFAULT_SYSTEM_TASKS)
    assert len(system_tasks) == 20
    counts: dict[str, int] = {}
    for task in system_tasks:
        counts[task.category] = counts.get(task.category, 0) + 1
    assert counts == {"provenance": 5, "gc": 2, "nsi": 10, "outcome": 3}
    assert len({task.id for task in system_tasks}) == 20
    assert all(task.expected for task in system_tasks)
    assert all(task.setup_actions for task in system_tasks)

    llm_tasks = load_llm_tasks(DEFAULT_LLM_TASKS)
    assert len(llm_tasks.sessions) == 5
    assert sum(len(session.notes) for session in llm_tasks.sessions) == 10
    assert len(llm_tasks.tasks) == 8
    assert {task.category for task in llm_tasks.tasks} == {"multi_session"}
    assert llm_tasks.chunk_chars == 400
    assert llm_tasks.chunk_overlap == 80
    assert llm_tasks.top_k == 3


def test_load_tasks_rejects_invalid_documents(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_system_tasks(bad)
    with pytest.raises(ValueError):
        load_llm_tasks(bad)

    system = {
        "version": 1,
        "kind": "system",
        "tasks": [
            {
                "id": "s1",
                "category": "provenance",
                "scenario": "prov_archive_dangling",
                "description": "d",
                "setup_actions": ["a"],
                "expected": {"x": 1},
            }
        ],
    }
    bad.write_text(yaml.safe_dump(system), encoding="utf-8")
    assert load_system_tasks(bad)[0].id == "s1"
    system["tasks"][0]["scenario"] = "unknown"
    bad.write_text(yaml.safe_dump(system), encoding="utf-8")
    with pytest.raises(ValueError, match="scenario"):
        load_system_tasks(bad)
    system["tasks"][0]["scenario"] = "prov_archive_dangling"
    system["tasks"].append(dict(system["tasks"][0]))
    bad.write_text(yaml.safe_dump(system), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_system_tasks(bad)

    llm = {
        "version": 1,
        "kind": "llm_multi_session",
        "rag_chunk_chars": 400,
        "rag_chunk_overlap": 80,
        "rag_top_k": 3,
        "sessions": [{"id": "s1", "notes": ["note"]}],
        "tasks": [
            {
                "id": "t1",
                "category": "multi_session",
                "prompt": "q",
                "success": {"type": "contains", "values": ["x"]},
            }
        ],
    }
    bad.write_text(yaml.safe_dump(llm), encoding="utf-8")
    assert load_llm_tasks(bad).tasks[0].id == "t1"
    llm["rag_chunk_overlap"] = 400
    bad.write_text(yaml.safe_dump(llm), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        load_llm_tasks(bad)
    llm["rag_chunk_overlap"] = 80
    llm["tasks"][0]["category"] = "qa"
    bad.write_text(yaml.safe_dump(llm), encoding="utf-8")
    with pytest.raises(ValueError, match="multi_session"):
        load_llm_tasks(bad)


def test_system_suite_passes_all_checks(tmp_path: Path) -> None:
    report = run_benchmark2(suite="system", workdir=tmp_path)
    system = report["system"]
    assert system["summary"]["tasks_total"] == 20
    assert system["summary"]["tasks_passed"] == 20
    assert system["summary"]["tasks_failed"] == 0
    assert system["summary"]["pass_rate"] == 1.0
    assert system["summary"]["by_category"]["provenance"]["passed"] == 5
    assert system["summary"]["by_category"]["gc"]["passed"] == 2
    assert system["summary"]["by_category"]["nsi"]["passed"] == 10
    assert system["summary"]["by_category"]["outcome"]["passed"] == 3
    tasks = {task["id"]: task for task in system["tasks"]}
    gap = tasks["outcome_03_routing_gap"]["actual"]
    assert gap["failed_routed"] is True
    assert gap["outcome_aware_routing"] is False
    gc_delete = tasks["gc_02_archive_delete_recall"]["actual"]
    assert gc_delete["memory_after_delete"] < gc_delete["memory_before_delete"]
    # The report must be JSON-serializable and contain no machine-specific temp path.
    encoded = json.dumps(report, ensure_ascii=False)
    assert str(tmp_path) not in encoded
    assert str(tmp_path).replace("\\", "/") not in encoded


def test_llm_suite_mock_backend_compares_b_and_c(tmp_path: Path) -> None:
    tasks_file = _write_llm_tasks(tmp_path / "llm.yaml")
    report = run_benchmark2(
        suite="llm",
        llm_tasks_file=tasks_file,
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
    )
    llm = report["llm"]["configs"]
    assert set(llm) == {"B", "C"}
    for config in ("B", "C"):
        summary = llm[config]["summary"]
        assert summary["tasks_total"] == 2
        assert summary["tasks_passed"] == 2
        assert summary["task_success"] == 1.0
        assert summary["token_consumption"] > 0
        assert summary["latency_seconds_mean"] >= 0.0
        assert summary["memory_growth_bytes"] > 0
        assert summary["cost_per_successful_task"] > 0
        assert summary["recall_at_k"] == "not measured"
        assert summary["context_precision"] == "not measured"
        assert len(llm[config]["tasks"]) == 2
        contexts = [
            " ".join(task["selected_context"])
            for task in llm[config]["tasks"]
        ]
        assert any("Paris" in context for context in contexts)
        assert any("1234" in context for context in contexts)
    assert llm["B"]["tasks"][0]["selected_chunk_ids"]
    assert llm["C"]["metadata"]["session_count"] == 2
    assert "C" in llm and report["metadata"]["issue"] == "#25"
    json.dumps(report)


def test_all_suite_mock_and_cli_system(tmp_path: Path) -> None:
    llm_file = _write_llm_tasks(tmp_path / "llm.yaml")
    report = run_benchmark2(
        suite="all",
        llm_tasks_file=llm_file,
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
    )
    assert report["system"]["summary"]["tasks_passed"] == 20
    assert report["llm"]["configs"]["C"]["summary"]["tasks_passed"] == 2

    out = tmp_path / "out.json"
    exit_code = main(["--scenario", "system", "--out", str(out)])
    assert exit_code == 0
    assert out.exists()
    loaded: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["system"]["summary"]["tasks_passed"] == 20
    parser = build_parser()
    assert parser.parse_args(["--scenario", "system"]).suite == "system"


def test_benchmark2_rejects_unknown_suite_and_embed_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="suite"):
        run_benchmark2(suite="other", workdir=tmp_path)
    with pytest.raises(ValueError, match="embed_backend"):
        run_benchmark2(suite="system", embed_backend="other", workdir=tmp_path)
