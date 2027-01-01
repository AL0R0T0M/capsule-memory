"""Cluster bootstrap statistics for Benchmark 3 (same algorithm as ``benchmarks2/run.py``)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 0


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (same helper as Benchmark 2)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile of an empty sample")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _normalize_clusters(
    cluster_successes: Sequence[Sequence[float | bool]],
) -> list[list[float]]:
    if not cluster_successes:
        raise ValueError("bootstrap requires at least one cluster")
    normalized: list[list[float]] = []
    for index, cluster in enumerate(cluster_successes):
        if not cluster:
            raise ValueError(f"bootstrap cluster {index} is empty")
        values: list[float] = []
        for value in cluster:
            if value not in (0, 1, False, True):
                raise ValueError("cluster values must be binary successes (0/1)")
            values.append(1.0 if value else 0.0)
        normalized.append(values)
    return normalized


def cluster_bootstrap_ci(
    cluster_successes: Sequence[Sequence[float | bool]],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile cluster bootstrap CI for task success (clusters = tasks)."""
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    normalized = _normalize_clusters(cluster_successes)
    cluster_count = len(normalized)
    sums = [sum(cluster) for cluster in normalized]
    counts = [len(cluster) for cluster in normalized]
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(resamples):
        total_success = 0.0
        total_trials = 0
        for _ in range(cluster_count):
            index = rng.randrange(cluster_count)
            total_success += sums[index]
            total_trials += counts[index]
        samples.append(total_success / total_trials)
    alpha = (1.0 - confidence) / 2.0
    return quantile(samples, alpha), quantile(samples, 1.0 - alpha)


def paired_cluster_bootstrap_ci(
    clusters_left: Sequence[Sequence[float | bool]],
    clusters_right: Sequence[Sequence[float | bool]],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Paired cluster bootstrap CI for mean(left - right) success (clusters = tasks)."""
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    left = _normalize_clusters(clusters_left)
    right = _normalize_clusters(clusters_right)
    if len(left) != len(right):
        raise ValueError("paired bootstrap requires the same number of clusters")
    diffs: list[float] = []
    counts: list[int] = []
    for index, (left_cluster, right_cluster) in enumerate(
        zip(left, right, strict=True)
    ):
        if len(left_cluster) != len(right_cluster):
            raise ValueError(f"cluster {index}: left and right trial counts differ")
        diffs.append(sum(left_cluster) - sum(right_cluster))
        counts.append(len(left_cluster))
    cluster_count = len(left)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(resamples):
        total_diff = 0.0
        total_trials = 0
        for _ in range(cluster_count):
            index = rng.randrange(cluster_count)
            total_diff += diffs[index]
            total_trials += counts[index]
        samples.append(total_diff / total_trials)
    alpha = (1.0 - confidence) / 2.0
    return quantile(samples, alpha), quantile(samples, 1.0 - alpha)


def summarize_numeric(values: Sequence[float]) -> dict[str, float | int | None]:
    """Count/mean/median/p50/p95/min/max for latency or resource samples."""
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(float(value) for value in values)
    return {
        "n": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "median": quantile(ordered, 0.5),
        "p50": quantile(ordered, 0.5),
        "p95": quantile(ordered, 0.95),
        "min": ordered[0],
        "max": ordered[-1],
    }
