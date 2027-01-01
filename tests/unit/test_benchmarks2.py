"""Tests for Benchmark 2: system checks, LLM scenarios/ablations, bootstrap, CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from benchmarks2.run import (
    DEFAULT_LLM_TASKS,
    DEFAULT_OUTCOME_TASKS,
    DEFAULT_PROVENANCE_TASKS,
    DEFAULT_SYSTEM_TASKS,
    build_parser,
    cluster_bootstrap_ci,
    load_llm_tasks,
    load_outcome_tasks,
    load_provenance_tasks,
    load_system_tasks,
    main,
    paired_cluster_bootstrap_ci,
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
        warnings: Sequence[str] = (),
    ) -> str:
        del context_tokens
        query_folded = query.casefold()
        context_folded = " ".join(context).casefold()
        warnings_folded = " ".join(warnings).casefold()
        if "dangling provenance" in warnings_folded:
            return "unverified"
        if "content_status=stale" in warnings_folded:
            return "stale"
        if "renamed from 'code' to 'programming'" in warnings_folded:
            return "programming"
        if "blue-green" in context_folded and "manual ftp" not in context_folded:
            return "blue-green"
        if "manual ftp" in context_folded:
            return "manual FTP upload"
        if "secret city" in query_folded:
            return "Paris"
        if "secret code" in query_folded:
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


def _write_outcome_tasks(path: Path) -> Path:
    payload = {
        "version": 1,
        "kind": "llm_outcome_reuse",
        "rag_chunk_chars": 400,
        "rag_chunk_overlap": 80,
        "rag_top_k": 1,
        "router_top_k": 1,
        "tasks": [
            {
                "id": "outcome_custom",
                "prompt": (
                    "Which deployment strategy should the staging service use? "
                    "Answer briefly."
                ),
                "success": {"type": "contains", "values": ["blue-green"]},
                "capsules": [
                    {
                        "summary": (
                            "Verified experience: Staging deployment runbook: use a "
                            "blue-green rollout for the staging service."
                        ),
                        "text": (
                            "Staging deployment runbook: use a blue-green rollout for "
                            "the staging service."
                        ),
                        "outcome": "confirmed",
                    },
                    {
                        "summary": (
                            "Which deployment strategy should the staging service use? "
                            "Answer briefly."
                        ),
                        "text": (
                            "The deployment strategy for the staging service is "
                            "manual FTP upload."
                        ),
                        "outcome": "failed",
                    },
                ],
            }
        ],
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def _write_provenance_tasks(path: Path) -> Path:
    payload = {
        "version": 1,
        "kind": "llm_provenance_nsi",
        "rag_chunk_chars": 400,
        "rag_chunk_overlap": 80,
        "rag_top_k": 1,
        "router_top_k": 1,
        "tasks": [
            {
                "id": "prov_custom",
                "category": "provenance",
                "mode": "archive_source",
                "prompt": (
                    "Is the claim that the vendor API supports batch export verified "
                    "or unverified? Answer with one word."
                ),
                "success": {"type": "contains", "values": ["unverified"]},
                "claim": {
                    "summary": "Verified finding: the vendor API supports batch export.",
                    "text": "Verified finding: the vendor API supports batch export.",
                },
                "source": {
                    "summary": "Source study: vendor notes confirm batch export.",
                    "text": "Source study: vendor notes confirm batch export.",
                },
            },
            {
                "id": "nsi_custom",
                "category": "nsi",
                "mode": "rename",
                "prompt": (
                    "Which group does the capsule belong to now? Answer with the "
                    "group name only."
                ),
                "success": {"type": "contains", "values": ["programming"]},
                "capsule": {
                    "summary": "Capsule group assignment for the code group.",
                    "text": "Group assignment: the capsule belongs to the code group.",
                },
                "group_id": "code",
                "new_name": "programming",
            },
        ],
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_real_benchmark2_files_have_expected_coverage() -> None:
    system_tasks = load_system_tasks(DEFAULT_SYSTEM_TASKS)
    assert len(system_tasks) == 21
    counts: dict[str, int] = {}
    for task in system_tasks:
        counts[task.category] = counts.get(task.category, 0) + 1
    assert counts == {"provenance": 5, "gc": 2, "nsi": 10, "outcome": 4}
    assert len({task.id for task in system_tasks}) == 21
    assert all(task.expected for task in system_tasks)
    assert all(task.setup_actions for task in system_tasks)

    llm_tasks = load_llm_tasks(DEFAULT_LLM_TASKS)
    assert len(llm_tasks.sessions) == 10
    assert sum(len(session.notes) for session in llm_tasks.sessions) == 30
    assert len(llm_tasks.tasks) == 60
    assert {task.category for task in llm_tasks.tasks} == {"multi_session"}
    assert llm_tasks.chunk_chars == 400
    assert llm_tasks.chunk_overlap == 80
    assert llm_tasks.top_k == 3
    # the original 8 task ids are preserved when expanding to 60
    task_ids = {task.id for task in llm_tasks.tasks}
    assert {
        "multi_01_codename",
        "multi_02_launch_city",
        "multi_03_pilot_contact",
        "multi_04_pilot_budget",
        "multi_05_review_meeting",
        "multi_06_rollout_office",
        "multi_07_support_email",
        "multi_08_deployment_window",
    } <= task_ids

    outcome_tasks = load_outcome_tasks(DEFAULT_OUTCOME_TASKS)
    assert len(outcome_tasks.tasks) == 12
    assert outcome_tasks.top_k == 1
    assert outcome_tasks.router_top_k == 1
    for task in outcome_tasks.tasks:
        kinds = {capsule.outcome.value for capsule in task.capsules}
        assert {"confirmed", "failed"} <= kinds

    provenance_tasks = load_provenance_tasks(DEFAULT_PROVENANCE_TASKS)
    assert len(provenance_tasks.tasks) == 12
    assert provenance_tasks.top_k == 1
    assert provenance_tasks.router_top_k == 1
    prov_categories: dict[str, int] = {}
    for task in provenance_tasks.tasks:
        prov_categories[task.category] = prov_categories.get(task.category, 0) + 1
    assert prov_categories == {"provenance": 6, "nsi": 6}
    assert {
        task.mode for task in provenance_tasks.tasks if task.category == "provenance"
    } == {"archive_source", "delete_source", "stale_capsule"}
    assert {
        task.mode for task in provenance_tasks.tasks if task.category == "nsi"
    } == {"rename", "merge", "merge_chain", "split", "deprecate", "fallback"}


def test_load_tasks_rejects_invalid_documents(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_system_tasks(bad)
    with pytest.raises(ValueError):
        load_llm_tasks(bad)
    with pytest.raises(ValueError):
        load_outcome_tasks(bad)
    with pytest.raises(ValueError):
        load_provenance_tasks(bad)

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

    outcome = {
        "version": 1,
        "kind": "llm_outcome_reuse",
        "tasks": [
            {
                "id": "o1",
                "prompt": "q",
                "success": {"type": "contains", "values": ["x"]},
                "capsules": [
                    {"summary": "s1", "text": "t1", "outcome": "confirmed"},
                    {"summary": "s2", "text": "t2", "outcome": "confirmed"},
                ],
            }
        ],
    }
    bad.write_text(yaml.safe_dump(outcome), encoding="utf-8")
    with pytest.raises(ValueError, match="confirmed and failed"):
        load_outcome_tasks(bad)

    provenance = {
        "version": 1,
        "kind": "llm_provenance_nsi",
        "tasks": [
            {
                "id": "p1",
                "category": "nsi",
                "mode": "rename",
                "prompt": "q",
                "success": {"type": "contains", "values": ["x"]},
                "capsule": {"summary": "s", "text": "t"},
                "group_id": "code",
            }
        ],
    }
    bad.write_text(yaml.safe_dump(provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="new_name"):
        load_provenance_tasks(bad)


def test_bootstrap_helpers_are_deterministic_and_paired() -> None:
    clusters = [[1, 0, 1], [0, 0, 0], [1, 1, 1]]
    first = cluster_bootstrap_ci(clusters, resamples=500, seed=7)
    second = cluster_bootstrap_ci(clusters, resamples=500, seed=7)
    assert first == second
    assert 0.0 <= first[0] <= first[1] <= 1.0
    assert cluster_bootstrap_ci([[1, 1]], resamples=50, seed=0) == (1.0, 1.0)
    assert cluster_bootstrap_ci([[0, 0]], resamples=50, seed=0) == (0.0, 0.0)

    left = [[1, 1], [1, 0], [0, 0]]
    right = [[0, 0], [0, 0], [0, 0]]
    paired_one = paired_cluster_bootstrap_ci(left, right, resamples=500, seed=3)
    paired_two = paired_cluster_bootstrap_ci(left, right, resamples=500, seed=3)
    assert paired_one == paired_two
    assert 0.0 <= paired_one[0] <= paired_one[1] <= 1.0
    assert paired_cluster_bootstrap_ci([[1]], [[0]], resamples=20, seed=0) == (1.0, 1.0)
    with pytest.raises(ValueError, match="same number of clusters"):
        paired_cluster_bootstrap_ci([[1]], [[1], [0]], resamples=10)
    with pytest.raises(ValueError, match="at least one cluster"):
        cluster_bootstrap_ci([], resamples=10)
    with pytest.raises(ValueError, match="binary"):
        cluster_bootstrap_ci([[2]], resamples=10)
    with pytest.raises(ValueError, match="resamples"):
        cluster_bootstrap_ci([[1]], resamples=0)


def test_system_suite_passes_all_checks(tmp_path: Path) -> None:
    report = run_benchmark2(suite="system", workdir=tmp_path)
    system = report["system"]
    assert system["summary"]["tasks_total"] == 21
    assert system["summary"]["tasks_passed"] == 21
    assert system["summary"]["tasks_failed"] == 0
    assert system["summary"]["pass_rate"] == 1.0
    assert system["summary"]["by_category"]["provenance"]["passed"] == 5
    assert system["summary"]["by_category"]["gc"]["passed"] == 2
    assert system["summary"]["by_category"]["nsi"]["passed"] == 10
    assert system["summary"]["by_category"]["outcome"]["passed"] == 4
    tasks = {task["id"]: task for task in system["tasks"]}
    gap = tasks["outcome_03_routing_default_legacy"]["actual"]
    assert gap["failed_routed"] is True
    assert gap["outcome_aware_routing"] is False
    enabled = tasks["outcome_04_routing_enabled"]["actual"]
    assert enabled["failed_routed"] is False
    assert enabled["routed_count"] == 0
    assert enabled["outcome_aware_routing"] is True
    gc_delete = tasks["gc_02_archive_delete_recall"]["actual"]
    assert gc_delete["memory_after_delete"] < gc_delete["memory_before_delete"]
    encoded = json.dumps(report, ensure_ascii=False)
    assert str(tmp_path) not in encoded
    assert str(tmp_path).replace("\\", "/") not in encoded


def test_llm_suite_mock_backend_runs_all_scenarios_and_ablations(
    tmp_path: Path,
) -> None:
    report = run_benchmark2(
        suite="llm",
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
        repeats=1,
        bootstrap_resamples=100,
    )
    metadata = report["llm"]["metadata"]
    assert metadata["repeats"] == 1
    assert metadata["temperature"] == 0.3
    assert metadata["bootstrap_resamples"] == 100
    assert metadata["bootstrap_seed"] == 0
    assert metadata["scenarios"] == [
        "multi_session",
        "outcome_reuse",
        "provenance_nsi",
    ]
    assert report["metadata"]["temperature"] == 0.3
    scenarios = report["llm"]["scenarios"]
    assert set(scenarios) == {"multi_session", "outcome_reuse", "provenance_nsi"}
    assert set(scenarios["multi_session"]["configs"]) == {"B", "C_full"}
    assert set(scenarios["outcome_reuse"]["configs"]) == {
        "B",
        "C_full",
        "C_no_outcome",
    }
    assert set(scenarios["provenance_nsi"]["configs"]) == {
        "B",
        "C_full",
        "C_no_provenance",
    }
    assert set(scenarios["multi_session"]["comparisons"]) == {"C_full_vs_B"}
    assert set(scenarios["outcome_reuse"]["comparisons"]) == {
        "C_full_vs_B",
        "C_no_outcome_vs_B",
        "C_full_vs_C_no_outcome",
    }
    assert set(scenarios["provenance_nsi"]["comparisons"]) == {
        "C_full_vs_B",
        "C_no_provenance_vs_B",
        "C_full_vs_C_no_provenance",
    }
    expected_task_counts = {
        "multi_session": 60,
        "outcome_reuse": 12,
        "provenance_nsi": 12,
    }
    for scenario, task_count in expected_task_counts.items():
        for config, data in scenarios[scenario]["configs"].items():
            summary = data["summary"]
            assert summary["tasks_total"] == task_count
            assert summary["task_trials"] == task_count
            assert summary["repeats"] == 1
            assert isinstance(summary["ci95_task_success"], list)
            assert len(summary["ci95_task_success"]) == 2
            assert len(data["trials"]) == task_count
            assert summary["task_success_by_repeat"] == [summary["task_success"]]
            if config != "B":
                assert data["metadata"]["temperature"] == 0.3
                assert data["metadata"]["repeats"] == 1
        for comparison in scenarios[scenario]["comparisons"].values():
            assert -1.0 <= comparison["success_difference"] <= 1.0
            assert comparison["bootstrap"]["resamples"] == 100
    # C_full on provenance tasks really receives warning lines (12/12 tasks).
    prov_full = scenarios["provenance_nsi"]["configs"]["C_full"]["trials"]
    assert sum(1 for trial in prov_full if trial["warnings"]) == 12
    prov_ablated = scenarios["provenance_nsi"]["configs"]["C_no_provenance"]["trials"]
    assert all(not trial["warnings"] for trial in prov_ablated)
    json.dumps(report)


def test_outcome_reuse_ablation_mock(tmp_path: Path) -> None:
    outcome_file = _write_outcome_tasks(tmp_path / "outcome.yaml")
    report = run_benchmark2(
        suite="llm",
        llm_scenarios=["outcome_reuse"],
        outcome_tasks_file=outcome_file,
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
        repeats=2,
        bootstrap_resamples=200,
    )
    assert list(report["llm"]["scenarios"]) == ["outcome_reuse"]
    scenario = report["llm"]["scenarios"]["outcome_reuse"]
    assert scenario["configs"]["C_full"]["summary"]["task_success"] == 1.0
    assert scenario["configs"]["C_full"]["summary"]["task_trials"] == 2
    assert scenario["configs"]["C_no_outcome"]["summary"]["task_success"] == 0.0
    assert scenario["configs"]["C_no_outcome"]["summary"]["task_trials"] == 2
    full_context = scenario["configs"]["C_full"]["trials"][0]["selected_context"]
    ablated_context = scenario["configs"]["C_no_outcome"]["trials"][0][
        "selected_context"
    ]
    assert any("blue-green" in text for text in full_context)
    assert all("manual FTP" not in text for text in full_context)
    assert any("manual FTP" in text for text in ablated_context)
    assert all(not trial["warnings"] for trial in scenario["configs"]["C_full"]["trials"])
    comparison = scenario["comparisons"]["C_full_vs_C_no_outcome"]
    assert comparison["success_difference"] == 1.0
    assert comparison["ci95"] == [1.0, 1.0]
    assert scenario["configs"]["C_full"]["summary"]["task_success_min"] == 1.0
    assert scenario["configs"]["C_full"]["summary"]["task_success_max"] == 1.0


def test_provenance_nsi_ablation_mock(tmp_path: Path) -> None:
    provenance_file = _write_provenance_tasks(tmp_path / "provenance.yaml")
    report = run_benchmark2(
        suite="llm",
        llm_scenarios=["provenance_nsi"],
        provenance_tasks_file=provenance_file,
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
        repeats=2,
        bootstrap_resamples=200,
    )
    assert list(report["llm"]["scenarios"]) == ["provenance_nsi"]
    scenario = report["llm"]["scenarios"]["provenance_nsi"]
    assert scenario["configs"]["C_full"]["summary"]["task_success"] == 1.0
    assert scenario["configs"]["C_no_provenance"]["summary"]["task_success"] == 0.0
    full_trials = scenario["configs"]["C_full"]["trials"]
    assert all(trial["warnings"] for trial in full_trials)
    warnings_text = "\n".join(
        warning for trial in full_trials for warning in trial["warnings"]
    )
    assert "dangling provenance from archived capsule" in warnings_text
    assert "renamed from 'code' to 'programming'" in warnings_text
    ablated_trials = scenario["configs"]["C_no_provenance"]["trials"]
    assert all(not trial["warnings"] for trial in ablated_trials)
    comparison = scenario["comparisons"]["C_full_vs_C_no_provenance"]
    assert comparison["success_difference"] == 1.0
    assert comparison["ci95"] == [1.0, 1.0]


def test_multi_session_mock_and_all_suite_cli_system(tmp_path: Path) -> None:
    llm_file = _write_llm_tasks(tmp_path / "llm.yaml")
    outcome_file = _write_outcome_tasks(tmp_path / "outcome.yaml")
    provenance_file = _write_provenance_tasks(tmp_path / "provenance.yaml")
    report = run_benchmark2(
        suite="all",
        llm_tasks_file=llm_file,
        outcome_tasks_file=outcome_file,
        provenance_tasks_file=provenance_file,
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
        repeats=1,
        bootstrap_resamples=50,
    )
    assert report["system"]["summary"]["tasks_passed"] == 21
    multi = report["llm"]["scenarios"]["multi_session"]["configs"]
    for config in ("B", "C_full"):
        summary = multi[config]["summary"]
        assert summary["tasks_total"] == 2
        assert summary["task_trials"] == 2
        assert summary["task_success"] == 1.0
        assert summary["token_consumption"] > 0
        assert summary["latency_seconds_mean"] >= 0.0
        assert summary["memory_growth_bytes"] > 0
        assert summary["cost_per_successful_task"] > 0
        assert summary["recall_at_k"] == "not measured"
        assert summary["context_precision"] == "not measured"
        contexts = [" ".join(trial["selected_context"]) for trial in multi[config]["trials"]]
        assert any("Paris" in context for context in contexts)
        assert any("1234" in context for context in contexts)
    assert multi["B"]["trials"][0]["selected_chunk_ids"]
    assert multi["C_full"]["metadata"]["session_count"] == 2
    assert multi["C_full"]["metadata"]["outcome_aware_routing"] is True
    assert multi["C_full"]["metadata"]["include_provenance_in_context"] is True

    out = tmp_path / "out.json"
    exit_code = main(["--scenario", "system", "--out", str(out)])
    assert exit_code == 0
    assert out.exists()
    loaded: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["system"]["summary"]["tasks_passed"] == 21
    parser = build_parser()
    defaults = parser.parse_args(["--scenario", "system"])
    assert defaults.suite == "system"
    assert defaults.repeats == 3
    assert defaults.temperature == 0.3
    assert defaults.bootstrap_resamples == 10_000
    assert defaults.bootstrap_seed == 0
    assert defaults.llm_backend == "ollama"
    assert defaults.llm_opencode_base_url == "https://opencode.ai/inference/go"
    assert defaults.llm_multi_limit is None
    assert defaults.llm_multi_repeats is None
    assert defaults.llm_max_tokens == 256
    assert parser.parse_args(["--llm-scenarios", "outcome_reuse"]).llm_scenarios == (
        "outcome_reuse"
    )
    reduced = parser.parse_args(
        [
            "--llm-backend",
            "opencode_go",
            "--llm-multi-limit",
            "30",
            "--llm-multi-repeats",
            "2",
            "--llm-max-tokens",
            "1024",
        ]
    )
    assert reduced.llm_backend == "opencode_go"
    assert reduced.llm_multi_limit == 30
    assert reduced.llm_multi_repeats == 2
    assert reduced.llm_max_tokens == 1024


def test_reduced_multi_session_options_are_recorded(tmp_path: Path) -> None:
    llm_file = _write_llm_tasks(tmp_path / "llm.yaml")
    report = run_benchmark2(
        suite="llm",
        llm_tasks_file=llm_file,
        llm_scenarios=["multi_session"],
        base_url="http://localhost:11434",
        llm_backend="ollama",
        llm_opencode_base_url="https://opencode.ai/inference/go",
        backend=_MockBackend(),
        embed_backend="hash",
        embedder=HashEmbedder(dim=16),
        workdir=tmp_path / "work",
        repeats=1,
        multi_limit=1,
        multi_repeats=2,
        llm_max_tokens=512,
        bootstrap_resamples=100,
    )
    metadata = report["llm"]["metadata"]
    assert metadata["repeats"] == 1
    assert metadata["multi_repeats"] == 2
    assert metadata["multi_task_limit"] == 1
    assert metadata["scenario_repeats"] == {"multi_session": 2}
    assert metadata["reduced_multi_session"] is True
    assert metadata["llm_backend"] == "ollama"
    assert metadata["backend_name"] == "mock"
    assert metadata["llm_max_tokens"] == 512
    assert report["metadata"]["llm_multi_limit"] == 1
    assert report["metadata"]["llm_multi_repeats"] == 2
    assert report["metadata"]["llm_max_tokens"] == 512
    scenario = report["llm"]["scenarios"]["multi_session"]
    assert scenario["task_count"] == 1
    for config in ("B", "C_full"):
        summary = scenario["configs"][config]["summary"]
        assert summary["tasks_total"] == 1
        assert summary["repeats"] == 2
        assert summary["task_trials"] == 2
        assert len(scenario["configs"][config]["trials"]) == 2
    assert scenario["comparisons"]["C_full_vs_B"]["bootstrap"]["resamples"] == 100


def test_missing_opencode_key_fails_clear_when_backend_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capsule_memory.core.llm import LLMUnavailableError

    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    llm_file = _write_llm_tasks(tmp_path / "llm.yaml")
    with pytest.raises(LLMUnavailableError, match="OPENCODE_API_KEY"):
        run_benchmark2(
            suite="llm",
            llm_tasks_file=llm_file,
            llm_scenarios=["multi_session"],
            llm_backend="opencode_go",
            model="deepseek-v4.1-flash",
            embed_backend="hash",
            embedder=HashEmbedder(dim=16),
            workdir=tmp_path / "work",
        )


def test_benchmark2_rejects_invalid_options(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="suite"):
        run_benchmark2(suite="other", workdir=tmp_path)
    with pytest.raises(ValueError, match="embed_backend"):
        run_benchmark2(suite="system", embed_backend="other", workdir=tmp_path)
    with pytest.raises(ValueError, match="llm scenario"):
        run_benchmark2(
            suite="llm", llm_scenarios=["bogus"], workdir=tmp_path, backend=_MockBackend()
        )
    with pytest.raises(ValueError, match="llm_scenarios"):
        run_benchmark2(suite="llm", llm_scenarios=[], workdir=tmp_path)
    with pytest.raises(ValueError, match="repeats"):
        run_benchmark2(suite="system", repeats=0, workdir=tmp_path)
    with pytest.raises(ValueError, match="temperature"):
        run_benchmark2(suite="system", temperature=2.5, workdir=tmp_path)
    with pytest.raises(ValueError, match="bootstrap_resamples"):
        run_benchmark2(suite="system", bootstrap_resamples=0, workdir=tmp_path)
    with pytest.raises(ValueError, match="llm_backend"):
        run_benchmark2(suite="system", llm_backend="bad", workdir=tmp_path)
    with pytest.raises(ValueError, match="multi_limit"):
        run_benchmark2(suite="system", multi_limit=0, workdir=tmp_path)
    with pytest.raises(ValueError, match="multi_repeats"):
        run_benchmark2(suite="system", multi_repeats=0, workdir=tmp_path)
    with pytest.raises(ValueError, match="llm_max_tokens"):
        run_benchmark2(suite="system", llm_max_tokens=0, workdir=tmp_path)
