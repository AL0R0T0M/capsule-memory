"""Benchmark 3 runner: L1 public datasets (LongMemEval/LoCoMo), L2 differentiators, L3 ops.

Design principles (see docs/BENCHMARK3.md):
* identical answer model, prompt, context budget, judge and ingestion for every system;
* resumable JSONL trial checkpoint; stop on HTTP 429/API error and write a partial report;
* sanitized JSON (no API keys, no absolute user paths, no raw environments);
* ``not measured``/``not supported`` is explicit; L2 scenarios are marked synthetic.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks3.adapters import ALL_SYSTEMS, CORE_SYSTEMS, create_adapter, system_availability
from benchmarks3.adapters.base import (
    MemorySystemAdapter,
    RetrievedContext,
)
from benchmarks3.adapters.competitors import COMPETITORS
from benchmarks3.datasets.locomo import load_locomo
from benchmarks3.datasets.longmemeval import load_longmemeval
from benchmarks3.datasets.schemas import EvalEpisode, EvalQuestion
from benchmarks3.datasets.sources import (
    DEFAULT_CACHE_DIR,
    ensure_dataset,
)
from benchmarks3.judge import JudgeOutcome, answer_question, evaluate_prediction
from benchmarks3.l2 import DEFAULT_L2_TASKS, L2Task, expected_checks_pass, load_l2_tasks
from benchmarks3.llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    BenchmarkLLMError,
    ChatClient,
)
from benchmarks3.metrics import source_mrr, source_recall_at_k
from benchmarks3.stats import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    cluster_bootstrap_ci,
    summarize_numeric,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "benchmarks3" / "results" / "benchmark3.json"
BENCHMARK_VERSION = "2.0.0.dev0"
DEFAULT_REPEATS = 2
DEFAULT_TOP_K = 5
DEFAULT_MAX_CONTEXT_CHARS = 32_000
DEFAULT_ANSWER_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TRUNCATION_WORDS = 2000
DEFAULT_NAIVERAG_CHUNK_CHARS = 800
DEFAULT_NAIVERAG_CHUNK_OVERLAP = 150
DEFAULT_LME_ANSWERABLE = 60
DEFAULT_LME_ABSTENTION = 30
DEFAULT_LOCOMO_NORMAL = 10
DEFAULT_LOCOMO_ADVERSARIAL = 5
_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class SystemSpec:
    """One requested system/ablation; ``label`` is the report column name."""

    label: str
    name: str
    capsule_variant: str | None = None


class TrialStore:
    """Append-only JSONL trial checkpoint (resume support; never stores secrets)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []
        self._ids: set[str] = set()
        if self.path.exists():
            for line_number, line in enumerate(
                self.path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{self.path}: malformed JSONL at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict) or "trial_id" not in record:
                    raise ValueError(
                        f"{self.path}: trial record without trial_id at line {line_number}"
                    )
                self._records.append(record)
                self._ids.add(str(record["trial_id"]))

    def has(self, trial_id: str) -> bool:
        return trial_id in self._ids

    def append(self, record: dict[str, Any]) -> None:
        trial_id = str(record["trial_id"])
        if trial_id in self._ids:
            return
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self._records.append(record)
        self._ids.add(trial_id)

    def records(self) -> list[dict[str, Any]]:
        return list(self._records)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_name(text: str) -> str:
    return _SAFE_RE.sub("_", text)[:80] or "item"


def _resolve_specs(
    systems: Sequence[str] | None, *, layer: str, capsule_variant: str | None
) -> list[SystemSpec]:
    tokens = (
        [item.strip() for item in systems if item.strip()]
        if systems is not None
        else list(CORE_SYSTEMS)
    )
    if not tokens:
        tokens = list(CORE_SYSTEMS)
    specs: list[SystemSpec] = []
    seen: set[str] = set()
    for token in tokens:
        if token == "all":
            for name in ALL_SYSTEMS:
                if name not in {spec.name for spec in specs}:
                    specs.append(
                        SystemSpec(label=name, name=name, capsule_variant=None)
                    )
            continue
        base, _, suffix = token.partition(":")
        if base not in ALL_SYSTEMS:
            raise ValueError(
                f"unknown system {token!r}; known: {', '.join(ALL_SYSTEMS)}"
            )
        variant: str | None = None
        if base == "capsule_memory":
            if suffix:
                variant = suffix
            elif layer in {"l2", "all"}:
                variant = capsule_variant or "C_full"
            else:
                variant = capsule_variant
            if variant is not None and variant not in {
                "C_full",
                "C_no_outcome",
                "C_no_provenance",
                "C_default",
            }:
                raise ValueError(f"unknown capsule variant: {variant!r}")
        elif suffix:
            raise ValueError(f"variant suffix is only valid for capsule_memory: {token!r}")
        label = f"{base}:{variant}" if variant else base
        if label in seen:
            continue
        seen.add(label)
        specs.append(SystemSpec(label=label, name=base, capsule_variant=variant))
    return specs


def _check_spec_availability(spec: SystemSpec, *, embed_backend: str) -> tuple[bool, str]:
    ok, reason = system_availability(spec.name, embed_backend=embed_backend)
    if not ok:
        return ok, reason
    return True, reason


def _build_context(texts: Sequence[str], max_chars: int) -> tuple[str, bool]:
    if max_chars < 1:
        raise ValueError("max_context_chars must be >= 1")
    cleaned = [text.strip() for text in texts if text and text.strip()]
    if not cleaned:
        return "", False
    full = "\n\n---\n\n".join(cleaned)
    if len(full) <= max_chars:
        return full, False
    # Keep the beginning of the context and mark truncation explicitly.
    return full[:max_chars].rstrip() + "\n[context truncated]", True


def _warnings_from_context(context: RetrievedContext) -> tuple[str, ...]:
    raw = context.metadata.get("warnings", ()) if isinstance(context.metadata, Mapping) else ()
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, (list, tuple)):
        return tuple(str(item) for item in raw if str(item).strip())
    return ()


def _trial_id(layer: str, dataset: str, task_id: str, system: str, repeat: int) -> str:
    return f"{layer}|{dataset}|{task_id}|{system}|{repeat}"


def _usage_totals(*usages: Mapping[str, int] | None) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for usage in usages:
        if not isinstance(usage, Mapping):
            continue
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                totals[key] += value
    return dict(totals)


def _trial_api_call_count(trial: Mapping[str, Any]) -> int:
    calls = 0
    if trial.get("status", "completed") == "completed":
        calls += 1  # answer call
    judge_latency = trial.get("judge_latency_seconds")
    if isinstance(judge_latency, Mapping):
        calls += len(judge_latency)
    return calls


def _operational_summary(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    completed = [trial for trial in trials if trial.get("status", "completed") == "completed"]
    retrieval_latencies = [
        float(trial["retrieval_latency_seconds"])
        for trial in completed
        if isinstance(trial.get("retrieval_latency_seconds"), (int, float))
    ]
    answer_latencies = [
        float(trial["answer_latency_seconds"])
        for trial in completed
        if isinstance(trial.get("answer_latency_seconds"), (int, float))
    ]
    judge_latencies = [
        float(trial["judge_latency_sum_seconds"])
        for trial in completed
        if isinstance(trial.get("judge_latency_sum_seconds"), (int, float))
    ]
    total_latencies = [
        float(trial["total_latency_seconds"])
        for trial in completed
        if isinstance(trial.get("total_latency_seconds"), (int, float))
    ]
    answer_words = [
        float(trial["answer_words"])
        for trial in completed
        if isinstance(trial.get("answer_words"), (int, float))
    ]
    context_words = [
        float(trial["context_words"])
        for trial in completed
        if isinstance(trial.get("context_words"), (int, float))
    ]
    context_chars = [
        float(trial["context_chars"])
        for trial in completed
        if isinstance(trial.get("context_chars"), (int, float))
    ]
    memory_values = [
        float(trial["memory_bytes"])
        for trial in trials
        if isinstance(trial.get("memory_bytes"), (int, float))
    ]
    ingest_values = [
        float(trial["ingest_seconds"])
        for trial in trials
        if isinstance(trial.get("ingest_seconds"), (int, float))
    ]
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    usage_samples = 0
    api_calls = 0
    for trial in completed:
        api_calls += 1
        judge_latency = trial.get("judge_latency_seconds")
        if isinstance(judge_latency, Mapping):
            api_calls += len(judge_latency)
        usages: list[Mapping[str, int] | None] = [trial.get("answer_usage")]
        judge_usage = trial.get("judge_usage")
        if isinstance(judge_usage, Mapping):
            usages.extend(value for value in judge_usage.values() if isinstance(value, Mapping))
        combined = _usage_totals(*usages)
        if combined:
            usage_samples += 1
            prompt_tokens += combined.get("prompt_tokens", 0)
            completion_tokens += combined.get("completion_tokens", 0)
            total_tokens += combined.get("total_tokens", 0)
    return {
        "trials": len(trials),
        "completed_trials": len(completed),
        "api_calls": api_calls,
        "api_calls_per_query": (api_calls / len(completed)) if completed else None,
        "latency_seconds": {
            "retrieval": summarize_numeric(retrieval_latencies),
            "answer": summarize_numeric(answer_latencies),
            "judge": summarize_numeric(judge_latencies),
            "total": summarize_numeric(total_latencies),
        },
        "token_consumption": {
            "answer_words_mean": (sum(answer_words) / len(answer_words)) if answer_words else None,
            "context_words_mean": (
                sum(context_words) / len(context_words) if context_words else None
            ),
            "context_chars_mean": (
                sum(context_chars) / len(context_chars) if context_chars else None
            ),
            "usage_samples": usage_samples,
            "prompt_tokens_sum": prompt_tokens if usage_samples else None,
            "completion_tokens_sum": completion_tokens if usage_samples else None,
            "total_tokens_sum": total_tokens if usage_samples else None,
            "prompt_tokens_mean": (prompt_tokens / usage_samples) if usage_samples else None,
            "completion_tokens_mean": (
                completion_tokens / usage_samples if usage_samples else None
            ),
            "total_tokens_mean": (total_tokens / usage_samples) if usage_samples else None,
        },
        "memory_growth_bytes": {
            "mean": (sum(memory_values) / len(memory_values)) if memory_values else None,
            "max": max(memory_values) if memory_values else None,
        },
        "ingest_seconds": summarize_numeric(ingest_values),
        "cost": {
            "usd_per_query": None,
            "note": "not measured (subscription; no price table provided); see api_calls and usage",
        },
    }


def _aggregate_trials(
    trials: Sequence[Mapping[str, Any]],
    *,
    resamples: int,
    bootstrap_seed: int,
    include_retrieval: bool,
) -> dict[str, Any]:
    completed = [trial for trial in trials if trial.get("status", "completed") == "completed"]
    total = len(completed)
    correct = sum(1 for trial in completed if bool(trial.get("correct")))
    clusters: dict[str, list[float]] = defaultdict(list)
    for trial in sorted(completed, key=lambda item: (str(item["task_id"]), int(item["repeat"]))):
        clusters[str(trial["task_id"])].append(1.0 if trial.get("correct") else 0.0)
    ci95: list[float] | None = None
    if clusters:
        low, high = cluster_bootstrap_ci(
            list(clusters.values()), resamples=resamples, seed=bootstrap_seed
        )
        ci95 = [low, high]
    by_category: dict[str, Any] = {}
    for category in sorted({str(trial.get("category", "unknown")) for trial in completed}):
        cat_trials = [trial for trial in completed if str(trial.get("category")) == category]
        cat_correct = sum(1 for trial in cat_trials if bool(trial.get("correct")))
        by_category[category] = {
            "trials": len(cat_trials),
            "correct": cat_correct,
            "success_rate": (cat_correct / len(cat_trials)) if cat_trials else None,
        }
    summary: dict[str, Any] = {
        "trials": total,
        "tasks": len(clusters),
        "correct": correct,
        "success_rate": (correct / total) if total else None,
        "ci95": ci95,
        "by_category": by_category,
        "abstention": None,
        "adversarial": None,
        "operational": _operational_summary(trials),
    }
    for key, flag in (("abstention", "is_abstention"), ("adversarial", "is_adversarial")):
        subset = [trial for trial in completed if bool(trial.get(flag))]
        if subset:
            subset_correct = sum(1 for trial in subset if bool(trial.get("correct")))
            summary[key] = {
                "trials": len(subset),
                "correct": subset_correct,
                "success_rate": subset_correct / len(subset),
            }
    if include_retrieval:
        retrieval_metrics: dict[str, Any] = {}
        for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr"):
            values = [
                float(trial[metric])
                for trial in completed
                if isinstance(trial.get(metric), (int, float))
            ]
            retrieval_metrics[metric] = (sum(values) / len(values)) if values else None
        retrieval_metrics["trials_with_gold"] = sum(
            1
            for trial in completed
            if isinstance(trial.get("recall_at_5"), (int, float))
        )
        summary["retrieval"] = retrieval_metrics
    return summary


def _aggregate_l2(
    trials: Sequence[Mapping[str, Any]], *, resamples: int, seed: int
) -> dict[str, Any]:
    unsupported = [trial for trial in trials if trial.get("status") == "not_supported"]
    summary = _aggregate_trials(
        trials, resamples=resamples, bootstrap_seed=seed, include_retrieval=False
    )
    summary["trials_total"] = len(trials)
    summary["not_supported"] = len(unsupported)
    summary["unsupported_operations"] = sorted(
        {
            str(trial.get("unsupported_operation"))
            for trial in unsupported
            if trial.get("unsupported_operation")
        }
    )
    unsupported_by_category: dict[str, int] = defaultdict(int)
    for trial in unsupported:
        unsupported_by_category[str(trial.get("category", "unknown"))] += 1
    summary["not_supported_by_category"] = dict(sorted(unsupported_by_category.items()))
    return summary


def _load_episodes(
    dataset: str,
    *,
    lme_file: Path | None,
    locomo_file: Path | None,
    cache_dir: Path,
    download: bool,
    reduced: bool,
    lme_answerable: int,
    lme_abstention: int,
    locomo_normal: int,
    locomo_adversarial: int,
    seed: int,
    locomo_dialogue_limit: int | None = None,
) -> tuple[tuple[EvalEpisode, ...], dict[str, Any]]:
    if dataset == "longmemeval":
        path = lme_file or ensure_dataset(
            "longmemeval", cache_dir=cache_dir, variant="s_cleaned", download=download
        )
        episodes = load_longmemeval(
            path,
            answerable_limit=lme_answerable if reduced else None,
            abstention_limit=lme_abstention if reduced else None,
            seed=seed,
        )
        questions = [q for episode in episodes for q in episode.questions]
        sampling = {
            "mode": "reduced" if reduced else "full",
            "seed": seed,
            "answerable_limit": lme_answerable if reduced else None,
            "abstention_limit": lme_abstention if reduced else None,
            "questions": len(questions),
            "episodes": len(episodes),
            "abstention_questions": sum(1 for q in questions if q.is_abstention),
            "categories": _category_counts(questions),
            "file": Path(path).name,
        }
        return episodes, sampling
    if dataset == "locomo":
        path = locomo_file or ensure_dataset(
            "locomo", cache_dir=cache_dir, download=download
        )
        episodes = load_locomo(
            path,
            dialogue_limit=locomo_dialogue_limit,
            normal_per_dialogue=locomo_normal if reduced else None,
            adversarial_per_dialogue=locomo_adversarial if reduced else None,
            seed=seed,
        )
        questions = [q for episode in episodes for q in episode.questions]
        adversarial = sum(1 for q in questions if q.is_adversarial)
        sampling = {
            "mode": "reduced" if reduced else "full",
            "seed": seed,
            "normal_per_dialogue": locomo_normal if reduced else None,
            "adversarial_per_dialogue": locomo_adversarial if reduced else None,
            "dialogue_limit": locomo_dialogue_limit,
            "dialogues": len(episodes),
            "questions": len(questions),
            "adversarial_questions": adversarial,
            "normal_questions": len(questions) - adversarial,
            "categories": _category_counts(questions),
            "file": Path(path).name,
        }
        return episodes, sampling
    raise ValueError(f"unknown dataset: {dataset!r}")


def _category_counts(questions: Sequence[EvalQuestion]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for question in questions:
        counts[question.category] += 1
    return dict(sorted(counts.items()))


def _create_adapter_for_spec(
    spec: SystemSpec,
    *,
    adapter_dir: Path,
    embed_backend: str,
    fastembed_model: str | None,
    truncation_words: int,
    naiverag_chunk_chars: int,
    naiverag_chunk_overlap: int,
    outcome_aware_routing: bool,
    include_provenance_in_context: bool,
) -> MemorySystemAdapter:
    return create_adapter(
        spec.name,
        work_dir=adapter_dir,
        embed_backend=embed_backend,
        fastembed_model=fastembed_model,
        truncation_words=truncation_words,
        naiverag_chunk_chars=naiverag_chunk_chars,
        naiverag_chunk_overlap=naiverag_chunk_overlap,
        outcome_aware_routing=outcome_aware_routing,
        include_provenance_in_context=include_provenance_in_context,
        capsule_variant=spec.capsule_variant,
    )


def _trial_record(
    *,
    trial_id: str,
    layer: str,
    dataset: str,
    episode_id: str,
    task_id: str,
    category: str,
    spec: SystemSpec,
    repeat: int,
    context: RetrievedContext,
    context_text: str,
    context_truncated: bool,
    warnings: tuple[str, ...],
    answer_text: str,
    outcome: JudgeOutcome,
    answer_latency_seconds: float,
    answer_usage: Mapping[str, int] | None,
    retrieval_latency_seconds: float,
    ingest_seconds: float,
    memory_bytes: int | None,
    adapter_stats: Mapping[str, Any],
    gold_source_ids: Sequence[str],
    is_abstention: bool,
    is_adversarial: bool,
    correct: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    source_ids = tuple(context.source_ids)
    judge_latency_total = sum(outcome.judge_latency_seconds.values())
    total_latency = retrieval_latency_seconds + answer_latency_seconds + judge_latency_total
    record: dict[str, Any] = {
        "trial_id": trial_id,
        "layer": layer,
        "dataset": dataset,
        "episode_id": episode_id,
        "task_id": task_id,
        "category": category,
        "system": spec.label,
        "repeat": repeat,
        "status": "completed",
        "correct": bool(correct),
        "method": outcome.method,
        "judge_average": outcome.judge_average,
        "judge_votes": outcome.judge_votes,
        "judge_errors": outcome.judge_errors,
        "judge_usage": outcome.judge_usage,
        "judge_latency_seconds": outcome.judge_latency_seconds,
        "deterministic": outcome.deterministic,
        "answer": answer_text[:2000],
        "answer_chars": len(answer_text),
        "answer_words": len(answer_text.split()),
        "answer_usage": dict(answer_usage) if answer_usage is not None else None,
        "retrieval_latency_seconds": retrieval_latency_seconds,
        "answer_latency_seconds": answer_latency_seconds,
        "judge_latency_sum_seconds": judge_latency_total,
        "total_latency_seconds": total_latency,
        "ingest_seconds": ingest_seconds,
        "memory_bytes": memory_bytes,
        "adapter_stats": dict(adapter_stats),
        "source_ids_top": list(source_ids[:10]),
        "recall_at_1": source_recall_at_k(source_ids, gold_source_ids, 1),
        "recall_at_3": source_recall_at_k(source_ids, gold_source_ids, 3),
        "recall_at_5": source_recall_at_k(source_ids, gold_source_ids, 5),
        "mrr": source_mrr(source_ids, gold_source_ids),
        "context_chars": len(context_text),
        "context_words": len(context_text.split()),
        "context_items": len(context.texts),
        "context_truncated": context_truncated,
        "warnings_count": len(warnings),
        "is_abstention": is_abstention,
        "is_adversarial": is_adversarial,
    }
    if extra:
        record.update(extra)
    return record


def _compose_report(
    *,
    layer: str,
    mode: str,
    reduced: bool,
    model: str,
    judge_models: Sequence[str],
    temperature: float,
    answer_max_tokens: int,
    top_k: int,
    max_context_chars: int,
    embed_backend: str,
    fastembed_model: str | None,
    repeats: int,
    seed: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    specs: Sequence[SystemSpec],
    availability: Mapping[str, Any],
    sampling: Mapping[str, Any],
    l1_results: Mapping[str, Any],
    l2_results: Mapping[str, Any] | None,
    trials: Sequence[Mapping[str, Any]],
    started_utc: str,
    started_perf: float,
    stopped: Mapping[str, Any] | None,
    datasets: Sequence[str],
    l2_task_count: int | None,
    download: bool,
) -> dict[str, Any]:
    completed = [trial for trial in trials if trial.get("status", "completed") == "completed"]
    l3_systems: dict[str, Any] = {}
    for system in sorted({str(trial.get("system")) for trial in trials}):
        system_trials = [trial for trial in trials if str(trial.get("system")) == system]
        l3_systems[system] = _operational_summary(system_trials)
    l3 = {
        "note": (
            "L3 operational metrics are aggregated over all completed trials of this run "
            "(L1 and L2); cost in USD is not measured on the subscription gateway."
        ),
        "overall": _operational_summary(completed),
        "systems": l3_systems,
    }
    not_measured: list[dict[str, Any]] = [
        {"item": "BEAM", "layer": "l1", "reason": "not measured (budget; 10M-token benchmark)"}
    ]
    if reduced:
        not_measured.append(
            {
                "item": "full L1 (LongMemEval 500 + LoCoMo 1986 + 446 adversarial)",
                "layer": "l1",
                "reason": (
                    "not measured (budget; this run is reduced and states sampling in metadata)"
                ),
            }
        )
    for name in COMPETITORS:
        reason = str(availability.get(name, {}).get("reason", "not measured (no key/SDK)"))
        if reason.startswith("not measured"):
            entry: dict[str, Any] = {
                "item": f"competitor:{name}",
                "layer": "l1/l2",
                "reason": reason,
            }
            if entry not in not_measured:
                not_measured.append(entry)
    if "l1" not in layer and layer != "all":
        not_measured.append(
            {"item": "L1 public datasets", "layer": "l1", "reason": "not run in this layer"}
        )
    results: dict[str, Any] = {"l1": dict(l1_results)}
    if l2_results is not None:
        results["l2"] = dict(l2_results)
    results["l3"] = l3
    report = {
        "benchmark": "benchmark3",
        "version": BENCHMARK_VERSION,
        "release_base": "post-prototype (2.0.0.dev0); main stays v1.1.0",
        "mode": mode,
        "synthetic_notice": "L2 tasks are synthetic; not comparable to public leaderboards.",
        "environment": {
            "answer_model": model,
            "judge_models": list(judge_models),
            "single_judge": (
                len(judge_models) <= 1 if judge_models else True
            ),
            "temperature": temperature,
            "answer_max_tokens": answer_max_tokens,
            "top_k": top_k,
            "max_context_chars": max_context_chars,
            "embed_backend": embed_backend,
            "fastembed_model": fastembed_model,
            "repeats": repeats,
            "seed": seed,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "datasets": list(datasets),
            "l2_tasks": l2_task_count,
            "download_enabled": bool(download),
            "systems_requested": [spec.label for spec in specs],
            "system_base_versions": {
                spec.label: "2.0.0.dev0" for spec in specs
            },
        },
        "sampling": dict(sampling),
        "availability": dict(availability),
        "not_measured": not_measured,
        "results": results,
        "stopped": dict(stopped) if stopped is not None else None,
        "trials": list(trials),
        "started_utc": started_utc,
        "finished_utc": _now_iso(),
        "duration_seconds": round(time.perf_counter() - started_perf, 3),
    }
    return report


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _run_l1(
    *,
    datasets: Sequence[str],
    specs: Sequence[SystemSpec],
    store: TrialStore,
    answer_client: ChatClient,
    judge_clients: Mapping[str, ChatClient],
    work_root: Path,
    lme_file: Path | None,
    locomo_file: Path | None,
    cache_dir: Path,
    download: bool,
    reduced: bool,
    lme_answerable: int,
    lme_abstention: int,
    locomo_normal: int,
    locomo_adversarial: int,
    locomo_dialogue_limit: int | None,
    seed: int,
    repeats: int,
    top_k: int,
    max_context_chars: int,
    answer_max_tokens: int,
    temperature: float,
    embed_backend: str,
    fastembed_model: str | None,
    truncation_words: int,
    naiverag_chunk_chars: int,
    naiverag_chunk_overlap: int,
    outcome_aware_routing: bool,
    include_provenance_in_context: bool,
    resamples: int,
    bootstrap_seed: int,
    planned_tracker: dict[str, int] | None = None,
    workers: int = 1,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    if workers < 1:
        raise ValueError("workers must be >= 1")
    l1_results: dict[str, Any] = {}
    sampling_all: dict[str, Any] = {}
    planned = 0
    for dataset in datasets:
        episodes, sampling = _load_episodes(
            dataset,
            lme_file=lme_file,
            locomo_file=locomo_file,
            cache_dir=cache_dir,
            download=download,
            reduced=reduced,
            lme_answerable=lme_answerable,
            lme_abstention=lme_abstention,
            locomo_normal=locomo_normal,
            locomo_adversarial=locomo_adversarial,
            seed=seed,
            locomo_dialogue_limit=locomo_dialogue_limit,
        )
        sampling_all[dataset] = sampling
        questions_per_episode = sum(len(episode.questions) for episode in episodes)
        planned += questions_per_episode * len(specs) * repeats
        if planned_tracker is not None:
            planned_tracker["l1"] = planned
        systems_results: dict[str, Any] = {}
        for spec in specs:
            for episode_index, episode in enumerate(episodes):
                pending = [
                    (question, repeat)
                    for question in episode.questions
                    for repeat in range(repeats)
                    if not store.has(
                        _trial_id("l1", dataset, question.task_id, spec.label, repeat)
                    )
                ]
                if not pending:
                    continue
                adapter_dir = (
                    work_root / _safe_name(spec.label) / f"l1-{dataset}-{episode_index:04d}"
                )
                adapter = _create_adapter_for_spec(
                    spec,
                    adapter_dir=adapter_dir,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    truncation_words=truncation_words,
                    naiverag_chunk_chars=naiverag_chunk_chars,
                    naiverag_chunk_overlap=naiverag_chunk_overlap,
                    outcome_aware_routing=outcome_aware_routing,
                    include_provenance_in_context=include_provenance_in_context,
                )
                try:
                    ingest_started = time.perf_counter()
                    for session in episode.sessions:
                        adapter.ingest(session)
                    ingest_seconds = time.perf_counter() - ingest_started
                    adapter_stats = adapter.stats()
                    memory_value = adapter_stats.get("memory_bytes")
                    memory_bytes = (
                        int(memory_value)
                        if isinstance(memory_value, (int, float))
                        else None
                    )
                    prepared: list[dict[str, Any]] = []
                    for question, repeat in pending:
                        trial_id = _trial_id(
                            "l1", dataset, question.task_id, spec.label, repeat
                        )
                        retrieval_started = time.perf_counter()
                        context = adapter.query(question.question, top_k=top_k)
                        retrieval_latency = time.perf_counter() - retrieval_started
                        context_text, truncated = _build_context(
                            context.texts, max_context_chars
                        )
                        prepared.append(
                            {
                                "trial_id": trial_id,
                                "question": question,
                                "repeat": repeat,
                                "context": context,
                                "context_text": context_text,
                                "truncated": truncated,
                                "warnings": _warnings_from_context(context),
                                "retrieval_latency": retrieval_latency,
                            }
                        )

                    def run_trial(
                        item: dict[str, Any],
                        *,
                        dataset: str = dataset,
                        episode: EvalEpisode = episode,
                        spec: SystemSpec = spec,
                        ingest_seconds: float = ingest_seconds,
                        memory_bytes: int | None = memory_bytes,
                        adapter_stats: dict[str, Any] = adapter_stats,
                        episode_index: int = episode_index,
                    ) -> dict[str, Any]:
                        question: EvalQuestion = item["question"]
                        answer_started = time.perf_counter()
                        response = answer_question(
                            answer_client,
                            question.question,
                            item["context_text"],
                            warnings=item["warnings"],
                            max_tokens=answer_max_tokens,
                            temperature=temperature,
                        )
                        # response.latency_seconds is transport time; keep wall clock too
                        wall_answer_latency = time.perf_counter() - answer_started
                        outcome = evaluate_prediction(
                            question, response.text, judge_clients=judge_clients
                        )
                        return _trial_record(
                            trial_id=item["trial_id"],
                            layer="l1",
                            dataset=dataset,
                            episode_id=episode.episode_id,
                            task_id=question.task_id,
                            category=question.category,
                            spec=spec,
                            repeat=item["repeat"],
                            context=item["context"],
                            context_text=item["context_text"],
                            context_truncated=item["truncated"],
                            warnings=item["warnings"],
                            answer_text=response.text,
                            outcome=outcome,
                            answer_latency_seconds=max(
                                wall_answer_latency, float(response.latency_seconds)
                            ),
                            answer_usage=response.usage,
                            retrieval_latency_seconds=item["retrieval_latency"],
                            ingest_seconds=ingest_seconds,
                            memory_bytes=memory_bytes,
                            adapter_stats=adapter_stats,
                            gold_source_ids=question.gold_source_ids,
                            is_abstention=question.is_abstention,
                            is_adversarial=question.is_adversarial,
                            correct=outcome.correct,
                            extra={"sample_index": episode_index},
                        )

                    if workers <= 1:
                        for item in prepared:
                            store.append(run_trial(item))
                    else:
                        first_error: Exception | None = None
                        executor = ThreadPoolExecutor(max_workers=workers)
                        futures = {}
                        try:
                            for item in prepared:
                                futures[executor.submit(run_trial, item)] = item
                            for future in as_completed(futures):
                                try:
                                    record = future.result()
                                except Exception as exc:
                                    if first_error is None:
                                        first_error = exc
                                    for other in futures:
                                        other.cancel()
                                    continue
                                store.append(record)
                        finally:
                            executor.shutdown(wait=True, cancel_futures=True)
                        if first_error is not None:
                            raise first_error
                finally:
                    adapter.close()
                    shutil.rmtree(adapter_dir, ignore_errors=True)
            system_trials = [
                trial
                for trial in store.records()
                if trial.get("layer") == "l1"
                and trial.get("dataset") == dataset
                and trial.get("system") == spec.label
            ]
            systems_results[spec.label] = _aggregate_trials(
                system_trials,
                resamples=resamples,
                bootstrap_seed=bootstrap_seed,
                include_retrieval=True,
            )
        l1_results[dataset] = {
            "episodes": len(episodes),
            "questions": questions_per_episode,
            "sampling": sampling,
            "systems": systems_results,
        }
    return l1_results, sampling_all, planned


def _run_l2(
    *,
    tasks: Sequence[L2Task],
    specs: Sequence[SystemSpec],
    store: TrialStore,
    answer_client: ChatClient,
    judge_clients: Mapping[str, ChatClient],
    work_root: Path,
    repeats: int,
    top_k: int,
    max_context_chars: int,
    answer_max_tokens: int,
    temperature: float,
    embed_backend: str,
    fastembed_model: str | None,
    truncation_words: int,
    naiverag_chunk_chars: int,
    naiverag_chunk_overlap: int,
    resamples: int,
    bootstrap_seed: int,
    planned_tracker: dict[str, int] | None = None,
) -> tuple[dict[str, Any], int]:
    planned = len(tasks) * len(specs) * repeats
    if planned_tracker is not None:
        planned_tracker["l2"] = planned
    for spec in specs:
        for task_index, task in enumerate(tasks):
            for repeat in range(repeats):
                trial_id = _trial_id("l2", "synthetic", task.task_id, spec.label, repeat)
                if store.has(trial_id):
                    continue
                adapter_dir = (
                    work_root
                    / _safe_name(spec.label)
                    / f"l2-{task_index:03d}-{repeat}-{_safe_name(task.task_id)}"
                )
                adapter = _create_adapter_for_spec(
                    spec,
                    adapter_dir=adapter_dir,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    truncation_words=truncation_words,
                    naiverag_chunk_chars=naiverag_chunk_chars,
                    naiverag_chunk_overlap=naiverag_chunk_overlap,
                    outcome_aware_routing=False,
                    include_provenance_in_context=False,
                )
                try:
                    ingest_started = time.perf_counter()
                    for session in task.sessions:
                        adapter.ingest(session)
                    ingest_seconds = time.perf_counter() - ingest_started
                    adapter_stats = adapter.stats()
                    memory_value = adapter_stats.get("memory_bytes")
                    memory_bytes = (
                        int(memory_value)
                        if isinstance(memory_value, (int, float))
                        else None
                    )
                    unsupported: str | None = None
                    for op in task.ops:
                        op_name = str(op.get("op", ""))
                        params = {key: value for key, value in op.items() if key != "op"}
                        if not adapter.admin(op_name, **params):
                            unsupported = op_name
                            break
                    if unsupported is not None:
                        store.append(
                            {
                                "trial_id": trial_id,
                                "layer": "l2",
                                "dataset": "synthetic",
                                "episode_id": task.task_id,
                                "task_id": task.task_id,
                                "category": task.category,
                                "system": spec.label,
                                "repeat": repeat,
                                "status": "not_supported",
                                "supported": False,
                                "unsupported_operation": unsupported,
                                "correct": False,
                                "ingest_seconds": ingest_seconds,
                                "memory_bytes": memory_bytes,
                                "adapter_stats": adapter_stats,
                                "synthetic": True,
                            }
                        )
                        continue
                    retrieval_started = time.perf_counter()
                    context = adapter.query(task.question, top_k=top_k)
                    retrieval_latency = time.perf_counter() - retrieval_started
                    context_text, truncated = _build_context(context.texts, max_context_chars)
                    warnings = _warnings_from_context(context)
                    answer_started = time.perf_counter()
                    response = answer_question(
                        answer_client,
                        task.question,
                        context_text,
                        warnings=warnings,
                        max_tokens=answer_max_tokens,
                        temperature=temperature,
                    )
                    wall_answer_latency = time.perf_counter() - answer_started
                    eval_question = EvalQuestion(
                        task_id=task.task_id,
                        dataset="l2",
                        question=task.question,
                        gold_answer=task.gold_answer,
                        category=task.category,
                        is_abstention=task.is_abstention,
                    )
                    outcome = evaluate_prediction(
                        eval_question, response.text, judge_clients=judge_clients
                    )
                    expected_ok, expected_details = expected_checks_pass(task, response.text)
                    # With judges, both the judge and deterministic expected checks must pass.
                    success = expected_ok and (
                        outcome.correct if outcome.method == "llm_judge" else True
                    )
                    record = _trial_record(
                        trial_id=trial_id,
                        layer="l2",
                        dataset="synthetic",
                        episode_id=task.task_id,
                        task_id=task.task_id,
                        category=task.category,
                        spec=spec,
                        repeat=repeat,
                        context=context,
                        context_text=context_text,
                        context_truncated=truncated,
                        warnings=warnings,
                        answer_text=response.text,
                        outcome=outcome,
                        answer_latency_seconds=max(
                            wall_answer_latency, float(response.latency_seconds)
                        ),
                        answer_usage=response.usage,
                        retrieval_latency_seconds=retrieval_latency,
                        ingest_seconds=ingest_seconds,
                        memory_bytes=memory_bytes,
                        adapter_stats=adapter_stats,
                        gold_source_ids=(),
                        is_abstention=task.is_abstention,
                        is_adversarial=False,
                        correct=success,
                        extra={
                            "synthetic": True,
                            "supported": True,
                            "expected_ok": expected_ok,
                            "expected_checks": expected_details,
                            "judge_correct": outcome.correct,
                            "ops_applied": [str(op.get("op")) for op in task.ops],
                        },
                    )
                    store.append(record)
                finally:
                    adapter.close()
                    shutil.rmtree(adapter_dir, ignore_errors=True)
    l2_systems: dict[str, Any] = {}
    for spec in specs:
        system_trials = [
            trial
            for trial in store.records()
            if trial.get("layer") == "l2" and trial.get("system") == spec.label
        ]
        l2_systems[spec.label] = _aggregate_l2(
            system_trials, resamples=resamples, seed=bootstrap_seed
        )
    return (
        {
            "synthetic": True,
            "notice": "synthetic; not comparable to public leaderboards",
            "tasks": len(tasks),
            "systems": l2_systems,
        },
        planned,
    )


def auto_judge_models(answer_model: str, available_models: Sequence[str]) -> list[str]:
    """Pick judge models: one extra chat model if available, else the answer model (single)."""
    excluded_tokens = ("embed", "whisper", "tts", "image", "dall", "audio", "rerank")
    candidates: list[str] = []
    for model in available_models:
        cleaned = model.strip()
        if not cleaned or cleaned == answer_model:
            continue
        lowered = cleaned.casefold()
        if any(token in lowered for token in excluded_tokens):
            continue
        candidates.append(cleaned)
    if candidates:
        # Two judges: the answer model and one independent extra chat model (average).
        return [answer_model, sorted(candidates)[0]]
    return [answer_model]


def run_benchmark3(
    *,
    layer: str = "l1",
    systems: Sequence[str] | None = None,
    datasets: Sequence[str] = ("longmemeval", "locomo"),
    model: str = DEFAULT_MODEL,
    judge_models: Sequence[str] = (),
    answer_client: ChatClient | None = None,
    judge_clients: Mapping[str, ChatClient] | None = None,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 0,
    out: Path = DEFAULT_OUT,
    lme_file: Path | None = None,
    locomo_file: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    download: bool = True,
    embed_backend: str = "fastembed",
    fastembed_model: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    answer_max_tokens: int = DEFAULT_ANSWER_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    truncation_words: int = DEFAULT_TRUNCATION_WORDS,
    naiverag_chunk_chars: int = DEFAULT_NAIVERAG_CHUNK_CHARS,
    naiverag_chunk_overlap: int = DEFAULT_NAIVERAG_CHUNK_OVERLAP,
    l2_tasks_file: Path = DEFAULT_L2_TASKS,
    capsule_variant: str | None = None,
    outcome_aware_routing: bool = False,
    include_provenance_in_context: bool = False,
    reduced: bool = True,
    lme_answerable: int = DEFAULT_LME_ANSWERABLE,
    lme_abstention: int = DEFAULT_LME_ABSTENTION,
    locomo_normal: int = DEFAULT_LOCOMO_NORMAL,
    locomo_adversarial: int = DEFAULT_LOCOMO_ADVERSARIAL,
    locomo_dialogue_limit: int | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    trials_file: Path | None = None,
    work_root: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run Benchmark 3 and return the report dict (also written to ``out``).

    The runner catches ``BenchmarkLLMError`` (e.g. HTTP 429) and returns a partial report
    with ``stopped`` metadata; a later invocation with the same trials file resumes.
    """
    started_utc = _now_iso()
    started_perf = time.perf_counter()
    layer = layer.strip().lower()
    if layer not in {"l1", "l2", "l3", "all"}:
        raise ValueError(f"unknown layer: {layer!r}")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trials_path = (
        Path(trials_file)
        if trials_file is not None
        else out_path.with_suffix(".trials.jsonl")
    )
    store = TrialStore(trials_path)
    mode = "reduced" if reduced else "full"
    specs = _resolve_specs(systems, layer=layer, capsule_variant=capsule_variant)
    availability: dict[str, Any] = {}
    for name in ALL_SYSTEMS:
        ok, reason = system_availability(name, embed_backend=embed_backend)
        availability[name] = {"available": ok, "reason": reason}
    active_specs: list[SystemSpec] = []
    for spec in specs:
        ok, reason = _check_spec_availability(spec, embed_backend=embed_backend)
        availability[spec.label] = {"available": ok, "reason": reason}
        if ok:
            active_specs.append(spec)
    if layer == "l3":
        report = _compose_report(
            layer=layer,
            mode=mode,
            reduced=reduced,
            model=model,
            judge_models=judge_models,
            temperature=temperature,
            answer_max_tokens=answer_max_tokens,
            top_k=top_k,
            max_context_chars=max_context_chars,
            embed_backend=embed_backend,
            fastembed_model=fastembed_model,
            repeats=repeats,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
            specs=specs,
            availability=availability,
            sampling={},
            l1_results={},
            l2_results=None,
            trials=store.records(),
            started_utc=started_utc,
            started_perf=started_perf,
            stopped=None,
            datasets=datasets,
            l2_task_count=None,
            download=download,
        )
        _write_report(out_path, report)
        return report
    if answer_client is None:
        answer_client = ChatClient(
            model=model,
            base_url=DEFAULT_BASE_URL,
            max_tokens=answer_max_tokens,
            temperature=temperature,
        )
    if judge_clients is None:
        judge_clients = {
            judge_model: ChatClient(
                model=judge_model,
                base_url=DEFAULT_BASE_URL,
                max_tokens=64,
                temperature=0.0,
            )
            for judge_model in judge_models
        }
    work_base: Path
    temp_work: str | None = None
    if work_root is not None:
        work_base = Path(work_root)
        work_base.mkdir(parents=True, exist_ok=True)
    else:
        temp_work = tempfile.mkdtemp(prefix="bench3-")
        work_base = Path(temp_work)
    l1_results: dict[str, Any] = {}
    sampling: dict[str, Any] = {}
    l2_results: dict[str, Any] | None = None
    tasks_l2: tuple[L2Task, ...] = ()
    planned = {"l1": 0, "l2": 0}
    stopped: dict[str, Any] | None = None
    try:
        if layer in {"l1", "all"} and active_specs:
            try:
                l1_results, sampling, _planned_l1 = _run_l1(
                    datasets=datasets,
                    specs=active_specs,
                    store=store,
                    answer_client=answer_client,
                    judge_clients=judge_clients,
                    work_root=work_base,
                    lme_file=lme_file,
                    locomo_file=locomo_file,
                    cache_dir=cache_dir,
                    download=download,
                    reduced=reduced,
                    lme_answerable=lme_answerable,
                    lme_abstention=lme_abstention,
                    locomo_normal=locomo_normal,
                    locomo_adversarial=locomo_adversarial,
                    locomo_dialogue_limit=locomo_dialogue_limit,
                    seed=seed,
                    repeats=repeats,
                    top_k=top_k,
                    max_context_chars=max_context_chars,
                    answer_max_tokens=answer_max_tokens,
                    temperature=temperature,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    truncation_words=truncation_words,
                    naiverag_chunk_chars=naiverag_chunk_chars,
                    naiverag_chunk_overlap=naiverag_chunk_overlap,
                    outcome_aware_routing=outcome_aware_routing,
                    include_provenance_in_context=include_provenance_in_context,
                    resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                    planned_tracker=planned,
                    workers=workers,
                )
            except BenchmarkLLMError as exc:
                stopped = _stopped_info(exc, store, planned["l1"] + planned["l2"])
                l1_results = _partial_l1_results(
                    store, datasets, active_specs, bootstrap_resamples, bootstrap_seed
                )
                report = _compose_report(
                    layer=layer,
                    mode=mode,
                    reduced=reduced,
                    model=model,
                    judge_models=judge_models,
                    temperature=temperature,
                    answer_max_tokens=answer_max_tokens,
                    top_k=top_k,
                    max_context_chars=max_context_chars,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    repeats=repeats,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                    specs=specs,
                    availability=availability,
                    sampling=sampling,
                    l1_results=l1_results,
                    l2_results=None,
                    trials=store.records(),
                    started_utc=started_utc,
                    started_perf=started_perf,
                    stopped=stopped,
                    datasets=datasets,
                    l2_task_count=0,
                    download=download,
                )
                _write_report(out_path, report)
                return report
        if layer in {"l2", "all"} and active_specs:
            try:
                tasks_l2 = load_l2_tasks(l2_tasks_file)
                l2_results, _planned_l2 = _run_l2(
                    tasks=tasks_l2,
                    specs=active_specs,
                    store=store,
                    answer_client=answer_client,
                    judge_clients=judge_clients,
                    work_root=work_base,
                    repeats=repeats,
                    top_k=top_k,
                    max_context_chars=max_context_chars,
                    answer_max_tokens=answer_max_tokens,
                    temperature=temperature,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    truncation_words=truncation_words,
                    naiverag_chunk_chars=naiverag_chunk_chars,
                    naiverag_chunk_overlap=naiverag_chunk_overlap,
                    resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                    planned_tracker=planned,
                )
            except BenchmarkLLMError as exc:
                stopped = _stopped_info(exc, store, planned["l1"] + planned["l2"])
                l2_results = _partial_l2_results(
                    store, active_specs, bootstrap_resamples, bootstrap_seed
                )
                report = _compose_report(
                    layer=layer,
                    mode=mode,
                    reduced=reduced,
                    model=model,
                    judge_models=judge_models,
                    temperature=temperature,
                    answer_max_tokens=answer_max_tokens,
                    top_k=top_k,
                    max_context_chars=max_context_chars,
                    embed_backend=embed_backend,
                    fastembed_model=fastembed_model,
                    repeats=repeats,
                    seed=seed,
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                    specs=specs,
                    availability=availability,
                    sampling=sampling,
                    l1_results=l1_results,
                    l2_results=l2_results,
                    trials=store.records(),
                    started_utc=started_utc,
                    started_perf=started_perf,
                    stopped=stopped,
                    datasets=datasets,
                    l2_task_count=len(tasks_l2) if tasks_l2 else None,
                    download=download,
                )
                _write_report(out_path, report)
                return report
    finally:
        if temp_work is not None:
            shutil.rmtree(temp_work, ignore_errors=True)
    report = _compose_report(
        layer=layer,
        mode=mode,
        reduced=reduced,
        model=model,
        judge_models=judge_models,
        temperature=temperature,
        answer_max_tokens=answer_max_tokens,
        top_k=top_k,
        max_context_chars=max_context_chars,
        embed_backend=embed_backend,
        fastembed_model=fastembed_model,
        repeats=repeats,
        seed=seed,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        specs=specs,
        availability=availability,
        sampling=sampling,
        l1_results=l1_results,
        l2_results=l2_results,
        trials=store.records(),
        started_utc=started_utc,
        started_perf=started_perf,
        stopped=stopped,
        datasets=datasets,
        l2_task_count=len(tasks_l2) if tasks_l2 else None,
        download=download,
    )
    _write_report(out_path, report)
    return report


def _stopped_info(exc: BenchmarkLLMError, store: TrialStore, planned: int) -> dict[str, Any]:
    completed = len(store.records())
    if exc.status_code == 429:
        reason = "rate_limited"
    elif exc.status_code in {401, 403}:
        reason = "auth_error"
    else:
        reason = "api_error"
    return {
        "reason": reason,
        "status_code": exc.status_code,
        "message": str(exc),
        "completed_trials": completed,
        "planned_trials": planned,
        "remaining_trials": max(0, planned - completed),
        "resume": "re-run the same command with the same --out/--trials-file to resume",
    }


def _partial_l1_results(
    store: TrialStore,
    datasets: Sequence[str],
    specs: Sequence[SystemSpec],
    resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    records = store.records()
    for dataset in datasets:
        dataset_trials = [
            trial
            for trial in records
            if trial.get("layer") == "l1" and trial.get("dataset") == dataset
        ]
        systems: dict[str, Any] = {}
        for spec in specs:
            system_trials = [
                trial for trial in dataset_trials if trial.get("system") == spec.label
            ]
            systems[spec.label] = _aggregate_trials(
                system_trials,
                resamples=resamples,
                bootstrap_seed=bootstrap_seed,
                include_retrieval=True,
            )
        results[dataset] = {"systems": systems, "partial": True}
    return results


def _partial_l2_results(
    store: TrialStore,
    specs: Sequence[SystemSpec],
    resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    records = [trial for trial in store.records() if trial.get("layer") == "l2"]
    systems: dict[str, Any] = {}
    for spec in specs:
        system_trials = [trial for trial in records if trial.get("system") == spec.label]
        systems[spec.label] = _aggregate_l2(
            system_trials, resamples=resamples, seed=bootstrap_seed
        )
    return {"synthetic": True, "partial": True, "systems": systems}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capsule Memory Benchmark 3: L1 public datasets (LongMemEval/LoCoMo), "
            "L2 differentiators and L3 operational metrics with answer/judge models."
        )
    )
    parser.add_argument(
        "--layer",
        choices=["l1", "l2", "l3", "all"],
        default="l1",
        help=(
            "l1=public datasets, l2=synthetic differentiators, "
            "l3=aggregate existing trials, all=l1+l2+l3"
        ),
    )
    parser.add_argument(
        "--systems",
        default=None,
        help=(
            f"comma-separated systems (default: {','.join(CORE_SYSTEMS)}); "
            "use all or name:variant"
        ),
    )
    parser.add_argument("--datasets", default="longmemeval,locomo")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--judge-models",
        default=None,
        help=(
            "comma-separated judge models; default auto "
            "(one extra chat model if available, else answer model)"
        ),
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--trials-file", default=None)
    parser.add_argument("--lme-file", default=None)
    parser.add_argument("--locomo-file", default=None)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--no-download", action="store_true", help="never download datasets")
    parser.add_argument("--embed-backend", choices=["hash", "fastembed"], default="fastembed")
    parser.add_argument("--fastembed-model", default=None)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-context-chars", type=int, default=DEFAULT_MAX_CONTEXT_CHARS)
    parser.add_argument("--answer-max-tokens", type=int, default=DEFAULT_ANSWER_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--truncation-words", type=int, default=DEFAULT_TRUNCATION_WORDS)
    parser.add_argument("--naiverag-chunk-chars", type=int, default=DEFAULT_NAIVERAG_CHUNK_CHARS)
    parser.add_argument(
        "--naiverag-chunk-overlap", type=int, default=DEFAULT_NAIVERAG_CHUNK_OVERLAP
    )
    parser.add_argument("--l2-tasks-file", default=str(DEFAULT_L2_TASKS))
    parser.add_argument(
        "--capsule-variant",
        choices=["C_full", "C_no_outcome", "C_no_provenance", "C_default"],
        default=None,
    )
    parser.add_argument("--outcome-aware-routing", action="store_true")
    parser.add_argument("--include-provenance-in-context", action="store_true")
    parser.add_argument("--full-l1", action="store_true", help="disable reduced L1 sampling")
    parser.add_argument("--lme-answerable", type=int, default=DEFAULT_LME_ANSWERABLE)
    parser.add_argument("--lme-abstention", type=int, default=DEFAULT_LME_ABSTENTION)
    parser.add_argument("--locomo-normal", type=int, default=DEFAULT_LOCOMO_NORMAL)
    parser.add_argument("--locomo-adversarial", type=int, default=DEFAULT_LOCOMO_ADVERSARIAL)
    parser.add_argument(
        "--locomo-dialogues",
        type=int,
        default=None,
        help="optional limit of LoCoMo dialogues (sampled with --seed; recorded in sampling)",
    )
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES
    )
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--no-judge", action="store_true", help="deterministic checks only (no judge calls)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel answer/judge calls per episode (default: 1; stop/resume on HTTP 429)",
    )
    return parser


def _csv(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _resolve_cli_judges(args: argparse.Namespace, answer_client: ChatClient) -> list[str]:
    if args.no_judge:
        return []
    explicit = _csv(args.judge_models)
    if explicit:
        return explicit
    try:
        available = answer_client.list_models()
    except BenchmarkLLMError as exc:
        print(
            f"warning: model listing failed ({exc}); using the answer model as single judge",
            file=sys.stderr,
        )
        return [args.model]
    return auto_judge_models(args.model, available)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    layer = str(args.layer)
    out_path = Path(args.out)
    try:
        if layer == "l3":
            report = run_benchmark3(
                layer="l3",
                systems=_csv(args.systems) or None,
                datasets=_csv(args.datasets) or ("longmemeval", "locomo"),
                model=args.model,
                repeats=args.repeats,
                seed=args.seed,
                out=out_path,
                trials_file=Path(args.trials_file) if args.trials_file else None,
                reduced=not args.full_l1,
                bootstrap_resamples=args.bootstrap_resamples,
                bootstrap_seed=args.bootstrap_seed,
            )
            _print_summary(report)
            return 0
        answer_client = ChatClient(
            model=args.model,
            base_url=DEFAULT_BASE_URL,
            max_tokens=args.answer_max_tokens,
            temperature=args.temperature,
        )
        judge_models = _resolve_cli_judges(args, answer_client)
        report = run_benchmark3(
            layer=layer,
            systems=_csv(args.systems) or None,
            datasets=_csv(args.datasets) or ("longmemeval", "locomo"),
            model=args.model,
            judge_models=judge_models,
            answer_client=answer_client,
            repeats=args.repeats,
            seed=args.seed,
            out=out_path,
            lme_file=Path(args.lme_file) if args.lme_file else None,
            locomo_file=Path(args.locomo_file) if args.locomo_file else None,
            cache_dir=Path(args.cache_dir),
            download=not args.no_download,
            embed_backend=args.embed_backend,
            fastembed_model=args.fastembed_model,
            top_k=args.top_k,
            max_context_chars=args.max_context_chars,
            answer_max_tokens=args.answer_max_tokens,
            temperature=args.temperature,
            truncation_words=args.truncation_words,
            naiverag_chunk_chars=args.naiverag_chunk_chars,
            naiverag_chunk_overlap=args.naiverag_chunk_overlap,
            l2_tasks_file=Path(args.l2_tasks_file),
            capsule_variant=args.capsule_variant,
            outcome_aware_routing=args.outcome_aware_routing,
            include_provenance_in_context=args.include_provenance_in_context,
            reduced=not args.full_l1,
            lme_answerable=args.lme_answerable,
            lme_abstention=args.lme_abstention,
            locomo_normal=args.locomo_normal,
            locomo_adversarial=args.locomo_adversarial,
            locomo_dialogue_limit=args.locomo_dialogues,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            trials_file=Path(args.trials_file) if args.trials_file else None,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_summary(report)
    if report.get("stopped"):
        return 2
    return 0


def _print_summary(report: Mapping[str, Any]) -> None:
    print(f"benchmark3 mode={report.get('mode')} version={report.get('version')}")
    l1 = report.get("results", {}).get("l1", {})
    for dataset, data in l1.items():
        for system, summary in data.get("systems", {}).items():
            rate = summary.get("success_rate")
            rate_text = f"{rate:.3f}" if isinstance(rate, (int, float)) else "n/a"
            print(
                f"L1 {dataset}/{system}: {summary.get('correct')}/{summary.get('trials')} "
                f"success={rate_text} ci95={summary.get('ci95')}"
            )
    l2 = report.get("results", {}).get("l2", {})
    if l2:
        for system, summary in l2.get("systems", {}).items():
            rate = summary.get("success_rate")
            rate_text = f"{rate:.3f}" if isinstance(rate, (int, float)) else "n/a"
            print(
                f"L2 {system}: {summary.get('correct')}/{summary.get('trials')} "
                f"success={rate_text} not_supported={summary.get('not_supported')}"
            )
    stopped = report.get("stopped")
    if stopped:
        print(
            f"STOPPED: {stopped.get('reason')} after {stopped.get('completed_trials')} trials; "
            f"remaining~{stopped.get('remaining_trials')}; resume with the same command"
        )
    print(f"results: {report.get('mode')} report written")


if __name__ == "__main__":
    raise SystemExit(main())
