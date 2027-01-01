"""Benchmark 2: differentiating features of Capsule Memory (issue #25).

Two suites live side by side:

* **system** — deterministic checks of provenance/dangling/cascade, GC/lifecycle,
  NSI merge/rename/split resolution, outcome tracking and prefetch outcome
  filtering, plus an explicit gap check that routing ignores outcome. These use
  public APIs, an injected clock and hash embeddings only (no LLM/model).
* **llm** — multi-session recall tasks comparing B (persistent global RAG chunk
  index) and C (Capsule Memory shared repository across sessions) with the same
  local Ollama model, temperature 0.0 and one warmup per configuration.

This package is benchmark-only and does not modify ``src/`` or Benchmark 1
(``benchmarks/``). Raw results are JSON; ``benchmarks2/results/`` is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from capsule_memory.cache.prefetch_cache import PrefetchCache
from capsule_memory.config import (
    DEFAULT_NEGATIVE_KEYWORDS,
    DEFAULT_POSITIVE_KEYWORDS,
    Settings,
)
from capsule_memory.core.capsule import Capsule, CapsulePayload, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    Embedder,
    FastEmbedder,
    HashEmbedder,
    hash_tokens,
)
from capsule_memory.core.llm import LLMBackend, build_llm_prompt
from capsule_memory.core.status import Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcTransitionError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import NsiResolutionError
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.llm_ollama import OllamaBackend
from capsule_memory.runtime.outcome import OutcomeTracker
from capsule_memory.runtime.prefetch import Prefetcher

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM_TASKS = REPO_ROOT / "benchmarks2" / "tasks" / "system.yaml"
DEFAULT_LLM_TASKS = REPO_ROOT / "benchmarks2" / "tasks" / "llm_multi_session.yaml"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks2" / "results"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_LLM_N_CTX = 4096
DEFAULT_LLM_MAX_TOKENS = 256
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
SYSTEM_CATEGORIES = {"provenance", "gc", "nsi", "outcome"}
SCENARIO_NAMES = {
    "prov_archive_dangling",
    "prov_delete_dangling_blocked",
    "prov_delete_archive_cascade",
    "prov_delete_strict_blocked",
    "prov_delete_archive_transitive_chain",
    "gc_ttl_restore",
    "gc_archive_delete_recall",
    "nsi_rename",
    "nsi_merge_direct",
    "nsi_merge_chain",
    "nsi_split",
    "nsi_merge_into_split",
    "nsi_deprecate",
    "nsi_missing_entry_fallback",
    "nsi_unknown_version_fallback",
    "nsi_assignment_follows_merge",
    "nsi_assignment_rejects_split",
    "outcome_tracker_transitions",
    "outcome_prefetch_filter",
    "outcome_routing_gap",
}


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SystemTask:
    id: str
    category: str
    scenario: str
    description: str
    setup_actions: tuple[str, ...]
    expected: dict[str, Any]


@dataclass(frozen=True)
class LLMSuccess:
    type: str
    values: tuple[str, ...] = ()
    mode: str = "any"
    value: str = ""
    case_sensitive: bool = False


@dataclass(frozen=True)
class LLMSession:
    id: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class LLMTask:
    id: str
    category: str
    prompt: str
    success: LLMSuccess


@dataclass(frozen=True)
class LLMTaskSet:
    sessions: tuple[LLMSession, ...]
    tasks: tuple[LLMTask, ...]
    chunk_chars: int
    chunk_overlap: int
    top_k: int


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def load_system_tasks(path: str | Path = DEFAULT_SYSTEM_TASKS) -> tuple[SystemTask, ...]:
    """Load and validate the system-check YAML file (trusted input)."""
    tasks_path = Path(path)
    try:
        raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read system tasks file {tasks_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {tasks_path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("kind") != "system":
        raise ValueError("system tasks file must be a mapping with kind: system")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("system tasks file must contain a non-empty 'tasks' list")
    tasks: list[SystemTask] = []
    seen: set[str] = set()
    for index, item in enumerate(tasks_raw):
        if not isinstance(item, dict):
            raise ValueError(f"system task #{index}: expected a mapping")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"system task #{index}: id must match {TASK_ID_RE.pattern}")
        if task_id in seen:
            raise ValueError(f"duplicate system task id: {task_id}")
        seen.add(task_id)
        category = item.get("category")
        if category not in SYSTEM_CATEGORIES:
            raise ValueError(f"{task_id}: unknown category {category!r}")
        scenario = item.get("scenario")
        if scenario not in SCENARIO_NAMES:
            raise ValueError(f"{task_id}: unknown scenario {scenario!r}")
        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{task_id}: description must be a non-empty string")
        actions = item.get("setup_actions", [])
        if not isinstance(actions, list) or not all(
            isinstance(action, str) and action.strip() for action in actions
        ):
            raise ValueError(f"{task_id}: setup_actions must be a list of strings")
        expected = item.get("expected")
        if not isinstance(expected, dict) or not expected:
            raise ValueError(f"{task_id}: expected must be a non-empty mapping")
        tasks.append(
            SystemTask(
                id=task_id,
                category=category,
                scenario=scenario,
                description=description.strip(),
                setup_actions=tuple(action.strip() for action in actions),
                expected=expected,
            )
        )
    return tuple(tasks)


def _parse_llm_success(raw: object, task_id: str) -> LLMSuccess:
    if not isinstance(raw, dict):
        raise ValueError(f"task {task_id}: success must be a mapping")
    kind = raw.get("type")
    if kind == "contains":
        values = raw.get("values")
        if not isinstance(values, list) or not values or not all(
            isinstance(item, str) and item.strip() for item in values
        ):
            raise ValueError(f"task {task_id}: contains needs non-empty string values")
        mode = raw.get("mode", "any")
        if mode not in {"any", "all"}:
            raise ValueError(f"task {task_id}: contains mode must be any or all")
        case_sensitive = raw.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(f"task {task_id}: case_sensitive must be bool")
        return LLMSuccess(
            type="contains",
            values=tuple(values),
            mode=mode,
            case_sensitive=case_sensitive,
        )
    if kind == "exact":
        value = raw.get("value")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"task {task_id}: exact needs a non-empty value")
        case_sensitive = raw.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(f"task {task_id}: case_sensitive must be bool")
        return LLMSuccess(type="exact", value=value, case_sensitive=case_sensitive)
    raise ValueError(f"task {task_id}: unknown success type {kind!r}")


def load_llm_tasks(path: str | Path = DEFAULT_LLM_TASKS) -> LLMTaskSet:
    """Load and validate the multi-session LLM task file (trusted input)."""
    tasks_path = Path(path)
    try:
        raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read LLM tasks file {tasks_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {tasks_path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("kind") != "llm_multi_session":
        raise ValueError("LLM tasks file must be a mapping with kind: llm_multi_session")
    chunk_chars = _positive_int(raw.get("rag_chunk_chars", 400), "rag_chunk_chars")
    overlap = raw.get("rag_chunk_overlap", 80)
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("rag_chunk_overlap must be an integer >= 0")
    if overlap >= chunk_chars:
        raise ValueError("rag_chunk_overlap must be smaller than rag_chunk_chars")
    top_k = _positive_int(raw.get("rag_top_k", 3), "rag_top_k")
    sessions_raw = raw.get("sessions")
    if not isinstance(sessions_raw, list) or not sessions_raw:
        raise ValueError("LLM tasks file must contain a non-empty 'sessions' list")
    sessions: list[LLMSession] = []
    seen_sessions: set[str] = set()
    for index, item in enumerate(sessions_raw):
        if not isinstance(item, dict):
            raise ValueError(f"session #{index}: expected a mapping")
        session_id = item.get("id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError(f"session #{index}: id must be a non-empty string")
        if session_id in seen_sessions:
            raise ValueError(f"duplicate session id: {session_id}")
        seen_sessions.add(session_id)
        notes = item.get("notes")
        if (
            not isinstance(notes, list)
            or not notes
            or not all(isinstance(note, str) and note.strip() for note in notes)
        ):
            raise ValueError(f"session {session_id}: notes must be a non-empty list of strings")
        sessions.append(
            LLMSession(id=session_id, notes=tuple(note.strip() for note in notes))
        )
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("LLM tasks file must contain a non-empty 'tasks' list")
    tasks: list[LLMTask] = []
    seen_tasks: set[str] = set()
    for index, item in enumerate(tasks_raw):
        if not isinstance(item, dict):
            raise ValueError(f"LLM task #{index}: expected a mapping")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"LLM task #{index}: invalid id {task_id!r}")
        if task_id in seen_tasks:
            raise ValueError(f"duplicate LLM task id: {task_id}")
        seen_tasks.add(task_id)
        category = item.get("category")
        if category != "multi_session":
            raise ValueError(f"{task_id}: category must be 'multi_session'")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{task_id}: prompt must be a non-empty string")
        tasks.append(
            LLMTask(
                id=task_id,
                category=category,
                prompt=prompt.strip(),
                success=_parse_llm_success(item.get("success"), task_id),
            )
        )
    return LLMTaskSet(
        sessions=tuple(sessions),
        tasks=tuple(tasks),
        chunk_chars=chunk_chars,
        chunk_overlap=overlap,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _chunk_text(text: str, *, size: int, overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _evaluate_llm(task: LLMTask, answer: str) -> tuple[bool, str]:
    criterion = task.success
    if criterion.type == "contains":
        haystack = answer if criterion.case_sensitive else answer.casefold()
        needles = [
            value if criterion.case_sensitive else value.casefold()
            for value in criterion.values
        ]
        if criterion.mode == "all":
            missing = [value for value in needles if value not in haystack]
            return not missing, "matched all" if not missing else f"missing: {missing}"
        match = next((value for value in needles if value in haystack), None)
        return match is not None, (
            f"matched {match!r}" if match is not None else "none of the expected strings matched"
        )
    expected = criterion.value.strip().rstrip(".!").strip()
    actual = answer.strip().rstrip(".!").strip()
    if not criterion.case_sensitive:
        expected = expected.casefold()
        actual = actual.casefold()
    return actual == expected, f"expected {expected!r}, got {actual!r}"


def _match_expected(expected: object, actual: object, path: str = "$") -> tuple[bool, str]:
    """Require every expected key/value to match; extra actual metrics are allowed."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False, f"{path}: expected mapping, got {type(actual).__name__}"
        for key, expected_value in expected.items():
            if key not in actual:
                return False, f"{path}.{key}: missing in actual result"
            ok, detail = _match_expected(expected_value, actual[key], f"{path}.{key}")
            if not ok:
                return False, detail
        return True, "ok"
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)):
            return False, f"{path}: expected list, got {type(actual).__name__}"
        if list(actual) != expected:
            return False, f"{path}: expected {expected!r}, got {list(actual)!r}"
        return True, "ok"
    if actual != expected:
        return False, f"{path}: expected {expected!r}, got {actual!r}"
    return True, "ok"


# ---------------------------------------------------------------------------
# System checks (deterministic, no LLM)
# ---------------------------------------------------------------------------


@dataclass
class _SystemEnv:
    settings: Settings
    repository: SqliteIndexRepository
    writer: CapsuleWriter
    gc: GarbageCollector
    nsi_store: NsiStore
    clock: _Clock
    nsi_version: int
    labels: dict[str, Capsule]


def _system_settings(
    data_dir: Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    zstd_dict = REPO_ROOT / "tests" / "fixtures" / "zstd.dict"
    params: dict[str, Any] = {
        "data_dir": data_dir,
        "ann_backend": "brute",
        "zstd_dict_path": zstd_dict if zstd_dict.is_file() else None,
        "zstd_level": 3,
        "embedding_dim": 16,
        "vocab_size": 32_000,
        "embed_backend": "hash",
        "llm_backend": "fake",
        "prefetch_enabled": False,
        "prefetch_skip_outcomes": (),
        "kv_checkpoints_enabled": False,
        "stale_after_days": 30.0,
        "adapter_stale_after_days": 30.0,
        "outcome_window_turns": 1,
        "outcome_window_seconds": 300.0,
        "nsi_seed_path": REPO_ROOT / "config" / "nsi_seed.yaml",
        "adapter_seed_path": REPO_ROOT / "config" / "adapter_seed.yaml",
        "outcome_anchors_path": REPO_ROOT / "config" / "outcome_anchors.yaml",
    }
    if overrides:
        params.update(overrides)
    return Settings(_env_file=None, **params)  # type: ignore[call-arg]


@contextmanager
def _open_system_env(
    task_dir: Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> Iterator[_SystemEnv]:
    task_dir.mkdir(parents=True, exist_ok=True)
    settings = _system_settings(task_dir, overrides=overrides)
    settings.capsules_dir.mkdir(parents=True, exist_ok=True)
    clock = _Clock(T0)
    with NsiStore.open(settings.index_db_path) as nsi_store:
        seed_nsi(nsi_store, settings.nsi_seed_path, now=T0)
        nsi_version = nsi_store.current_version()
        if nsi_version is None:  # pragma: no cover - seed creates a version
            raise RuntimeError("NSI seed did not create a version")
        repository = SqliteIndexRepository.from_settings(settings)
        writer = CapsuleWriter.from_dict_path(settings.zstd_dict_path, level=settings.zstd_level)
        gc = GarbageCollector.from_settings(repository, settings, clock=clock)
        env = _SystemEnv(
            settings=settings,
            repository=repository,
            writer=writer,
            gc=gc,
            nsi_store=nsi_store,
            clock=clock,
            nsi_version=nsi_version,
            labels={},
        )
        try:
            yield env
        finally:
            repository.close()


def _provenance_edge(source: Capsule) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source.capsule_id,
        slice_range=TokenRange(0, 1),
        reason="benchmark",
    )


def _put_system_capsule(
    env: _SystemEnv,
    label: str,
    text: str,
    *,
    timestamp: datetime | None = None,
    group_id: str = "misc",
    nsi_version: int | None = None,
    provenance_edges: tuple[ProvenanceEdge, ...] = (),
    outcome: Outcome = Outcome.CONFIRMED,
    session_id: str | None = None,
    seq: int = 0,
) -> Capsule:
    tokens = tuple(hash_tokens(text, vocab_size=env.settings.vocab_size))
    chunks: tuple[Chunk, ...] = ()
    if tokens:
        chunks = (
            Chunk(
                chunk_id=0,
                token_range=TokenRange(0, len(tokens)),
                tokens=tokens,
            ),
        )
    capsule = Capsule(
        capsule_id=uuid7(),
        timestamp=timestamp if timestamp is not None else T0,
        session_id=session_id if session_id is not None else f"bench-{label}",
        seq=seq,
        tokenizer_id=env.settings.tokenizer_id,
        model_id=env.settings.model_id,
        nsi_version=nsi_version if nsi_version is not None else env.nsi_version,
        payload=CapsulePayload(query=text, answer=text),
        chunks=chunks,
        outcome=outcome,
        summary=text,
        provenance_edges=provenance_edges,
    )
    path = env.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    env.writer.write(capsule, path)
    env.repository.create_capsule(capsule, file_path=path, group_id=group_id)
    env.labels[label] = capsule
    return capsule


def _status_of(env: _SystemEnv, label: str) -> str:
    capsule = env.labels[label]
    row = env.repository.get_capsule(capsule.capsule_id)
    if row is None:
        return "missing"
    return row.content_status.value


def _labels_for_ids(env: _SystemEnv, ids: Sequence[object]) -> list[str]:
    by_id = {str(capsule.capsule_id): label for label, capsule in env.labels.items()}
    return sorted(by_id.get(str(item), str(item)) for item in ids)


def _dangling_labels(env: _SystemEnv) -> list[str]:
    return _labels_for_ids(env, env.repository.capsules_with_dangling_provenance())


def _dangling_edge_count(env: _SystemEnv, label: str) -> int:
    capsule = env.labels[label]
    edges = env.repository.dangling_provenance(capsule.capsule_id)
    return sum(1 for edge in edges if edge.dangling)


def _resolve_payload(result: Any) -> dict[str, Any]:
    return {
        "entry_id": result.entry_id,
        "canonical_name": result.canonical_name,
        "status": result.status.value,
        "is_active": result.is_active,
        "fallback_used": result.fallback_used,
        "dangling": result.dangling,
        "chain_len": len(result.redirect_chain),
        "split_into_ids": list(result.split_into_ids),
        "origin_entry_id": result.origin_entry_id,
        "nsi_version": result.nsi_version,
    }


def _scenario_prov_archive_dangling(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        a = _put_system_capsule(env, "A", "Source capsule A for archive/dangling check.")
        b = _put_system_capsule(
            env,
            "B",
            "Dependent capsule B derived from A.",
            timestamp=T0 + timedelta(seconds=1),
            provenance_edges=(_provenance_edge(a),),
        )
        env.gc.archive(a.capsule_id)
        return {
            "a_status": _status_of(env, "A"),
            "b_status": _status_of(env, "B"),
            "dangling_children": _dangling_labels(env),
            "b_dangling_edges": _dangling_edge_count(env, "B"),
            "b_id": str(b.capsule_id),
        }


def _scenario_prov_delete_dangling_blocked(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        a = _put_system_capsule(env, "A", "Source capsule A for blocked dangling delete.")
        _put_system_capsule(
            env,
            "B",
            "Live dependent B blocks default dangling delete.",
            timestamp=T0 + timedelta(seconds=1),
            provenance_edges=(_provenance_edge(a),),
        )
        blocked = False
        try:
            env.gc.delete_capsule(a.capsule_id, cascade="dangling")
        except GcTransitionError:
            blocked = True
        return {
            "blocked": blocked,
            "a_exists": env.repository.get_capsule(a.capsule_id) is not None,
            "b_status": _status_of(env, "B"),
            "dangling_children": _dangling_labels(env),
        }


def _scenario_prov_delete_archive_cascade(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        a = _put_system_capsule(env, "A", "Source capsule A for archive cascade.")
        _put_system_capsule(
            env,
            "B",
            "Direct dependent B archived by cascade.",
            timestamp=T0 + timedelta(seconds=1),
            provenance_edges=(_provenance_edge(a),),
        )
        archived = env.gc.delete_capsule(a.capsule_id, cascade="archive")
        return {
            "archived_dependents": _labels_for_ids(env, archived),
            "a_exists": env.repository.get_capsule(a.capsule_id) is not None,
            "b_status": _status_of(env, "B"),
            "dangling_children": _dangling_labels(env),
        }


def _scenario_prov_delete_strict_blocked(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        a = _put_system_capsule(env, "A", "Source capsule A for strict delete.")
        _put_system_capsule(
            env,
            "B",
            "Live dependent B blocks strict delete.",
            timestamp=T0 + timedelta(seconds=1),
            provenance_edges=(_provenance_edge(a),),
        )
        blocked = False
        try:
            env.gc.delete_capsule(a.capsule_id, cascade="strict")
        except GcTransitionError:
            blocked = True
        return {
            "blocked": blocked,
            "a_exists": env.repository.get_capsule(a.capsule_id) is not None,
            "b_status": _status_of(env, "B"),
            "dangling_children": _dangling_labels(env),
        }


def _scenario_prov_delete_archive_transitive_chain(
    task: SystemTask, task_dir: Path
) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        a = _put_system_capsule(env, "A", "Source capsule A for transitive archive.")
        b = _put_system_capsule(
            env,
            "B",
            "Middle capsule B derived from A.",
            timestamp=T0 + timedelta(seconds=1),
            provenance_edges=(_provenance_edge(a),),
        )
        _put_system_capsule(
            env,
            "C",
            "Leaf capsule C derived from B.",
            timestamp=T0 + timedelta(seconds=2),
            provenance_edges=(_provenance_edge(b),),
        )
        archived = env.gc.delete_capsule(a.capsule_id, cascade="archive_transitive")
        return {
            "archived_dependents": _labels_for_ids(env, archived),
            "a_exists": env.repository.get_capsule(a.capsule_id) is not None,
            "b_status": _status_of(env, "B"),
            "c_status": _status_of(env, "C"),
            "dangling_children": _dangling_labels(env),
        }


def _scenario_gc_ttl_restore(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        old_ids: list[Capsule] = []
        fresh_ids: list[Capsule] = []
        for index in range(20):
            old_ids.append(
                _put_system_capsule(
                    env,
                    f"old{index}",
                    f"Old capsule {index}: " + "legacy context " * 40,
                    timestamp=T0 + timedelta(seconds=index),
                    session_id=f"old-session-{index}",
                )
            )
        for index in range(20):
            fresh_ids.append(
                _put_system_capsule(
                    env,
                    f"fresh{index}",
                    f"Fresh capsule {index}: " + "current context " * 40,
                    timestamp=T0 + timedelta(days=25, seconds=index),
                    session_id=f"fresh-session-{index}",
                )
            )
        env.clock.now = T0 + timedelta(days=31)
        env.gc.run()
        old_statuses = [_status_of(env, f"old{i}") for i in range(20)]
        fresh_statuses = [_status_of(env, f"fresh{i}") for i in range(20)]
        files_before = len(list(env.settings.capsules_dir.glob("*.capsule")))
        env.gc.archive(old_ids[0].capsule_id)
        env.gc.restore(old_ids[0].capsule_id)
        files_after = len(list(env.settings.capsules_dir.glob("*.capsule")))
        return {
            "old_stale": sum(1 for status in old_statuses if status == "stale"),
            "fresh_active": sum(1 for status in fresh_statuses if status == "active"),
            "restored_status": _status_of(env, "old0"),
            "capsule_files_preserved": files_before == files_after,
            "memory_bytes": _dir_size(env.settings.data_dir),
            "fresh_count": len(fresh_ids),
        }


def _scenario_gc_archive_delete_recall(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    old_ids: list[Any] = []
    fresh_id: Any = None
    fresh_summary = "Fresh lighthouse protocol target: unique fresh reference."
    old_summaries: list[str] = []
    with _open_system_env(task_dir) as env:
        for index in range(20):
            text = f"Old archived note {index}: " + "alpha beta gamma delta " * 40
            old_summaries.append(text)
            capsule = _put_system_capsule(
                env,
                f"old{index}",
                text,
                timestamp=T0 + timedelta(seconds=index),
                session_id=f"old-session-{index}",
            )
            old_ids.append(capsule.capsule_id)
        fresh = _put_system_capsule(
            env,
            "fresh",
            fresh_summary,
            timestamp=T0 + timedelta(days=25),
            session_id="fresh-session",
        )
        fresh_id = fresh.capsule_id
        env.clock.now = T0 + timedelta(days=31)
        env.gc.run()
        stale_old = sum(1 for index in range(20) if _status_of(env, f"old{index}") == "stale")
        fresh_active = 1 if _status_of(env, "fresh") == "active" else 0
        for index in range(10):
            env.gc.archive(old_ids[index])
    # All SQLite/WAL handles are closed here, so the data_dir size is the real persisted footprint.
    memory_before = _dir_size(task_dir)
    with _open_system_env(task_dir) as env:
        archived_hits = env.repository.find_similar(old_summaries[0], 3)
        archived_excluded = all(
            hit.record.capsule_id != old_ids[0] for hit in archived_hits
        )
        fresh_hits = env.repository.find_similar(fresh_summary, 3)
        fresh_recall = bool(fresh_hits) and fresh_hits[0].record.capsule_id == fresh_id
        stale_hits = env.repository.find_similar(old_summaries[10], 3)
        stale_recallable = (
            bool(stale_hits) and stale_hits[0].record.capsule_id == old_ids[10]
        )
        deleted_count = 0
        for index in range(10):
            env.gc.delete_capsule(old_ids[index], cascade="dangling")
            deleted_count += 1
    memory_after = _dir_size(task_dir)
    return {
        "stale_old": stale_old,
        "fresh_active": fresh_active,
        "fresh_recall": fresh_recall,
        "archived_excluded": archived_excluded,
        "stale_recallable": stale_recallable,
        "deleted_count": deleted_count,
        "memory_decreased": memory_after < memory_before,
        "memory_before_delete": memory_before,
        "memory_after_delete": memory_after,
    }

def _scenario_nsi_rename(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group code.", group_id="code")
        env.nsi_store.rename_entry("code", "programming", now=T0 + timedelta(seconds=1))
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_merge_direct(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group code.", group_id="code")
        env.nsi_store.merge_entries("code", "general", now=T0 + timedelta(seconds=1))
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_merge_chain(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group math.", group_id="math")
        env.nsi_store.merge_entries("math", "general", now=T0 + timedelta(seconds=1))
        env.nsi_store.merge_entries("general", "code", now=T0 + timedelta(seconds=2))
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_split(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group general.", group_id="general")
        env.nsi_store.split_entry(
            "general", ["code", "math"], now=T0 + timedelta(seconds=1)
        )
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_merge_into_split(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group code.", group_id="code")
        env.nsi_store.merge_entries("code", "general", now=T0 + timedelta(seconds=1))
        env.nsi_store.split_entry(
            "general", ["math", "misc"], now=T0 + timedelta(seconds=2)
        )
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_deprecate(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(env, "C", "Capsule in group math.", group_id="math")
        env.nsi_store.deprecate_entry("math", now=T0 + timedelta(seconds=1))
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_missing_entry_fallback(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(
            env, "C", "Capsule with missing group reference.", group_id="legacy-unknown"
        )
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_unknown_version_fallback(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        capsule = _put_system_capsule(
            env, "C", "Capsule with unknown NSI version.", group_id="code", nsi_version=999
        )
        return _resolve_payload(env.repository.resolve_group(capsule.capsule_id))


def _scenario_nsi_assignment_follows_merge(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        env.nsi_store.merge_entries("code", "general", now=T0 + timedelta(seconds=1))
        entry = env.repository.resolve_nsi_entry("code")
        return {
            "resolved_entry_id": entry.entry_id,
            "canonical_name": entry.canonical_name,
            "status": entry.status.value,
        }


def _scenario_nsi_assignment_rejects_split(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    with _open_system_env(task_dir) as env:
        env.nsi_store.split_entry(
            "code", ["general", "math"], now=T0 + timedelta(seconds=1)
        )
        try:
            env.repository.resolve_nsi_entry("code")
        except NsiResolutionError as exc:
            return {"rejected": True, "error_type": type(exc).__name__}
        return {"rejected": False, "error_type": ""}


def _outcome_case(text: str | None, *, expire: bool = False) -> str:
    tracker = OutcomeTracker(
        window_turns=1,
        window_seconds=300.0,
        positive_keywords=DEFAULT_POSITIVE_KEYWORDS,
        negative_keywords=DEFAULT_NEGATIVE_KEYWORDS,
        clock=lambda: T0,
    )
    draft = uuid7()
    tracker.register_draft(draft, created_at=T0)
    if expire:
        transitions = tracker.tick(now=T0 + timedelta(seconds=301))
    else:
        assert text is not None
        transitions = tracker.observe(text, now=T0 + timedelta(seconds=1))
    if len(transitions) != 1:
        raise RuntimeError(f"expected one outcome transition, got {transitions!r}")
    return transitions[0].outcome.value


def _scenario_outcome_tracker_transitions(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task, task_dir
    return {
        "confirmed_outcome": _outcome_case("спасибо"),
        "failed_outcome": _outcome_case("переделай"),
        "inferred_outcome": _outcome_case("обычное продолжение разговора"),
        "unknown_outcome": _outcome_case(None, expire=True),
    }


def _scenario_outcome_prefetch_filter(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    query = "outcome benchmark query"
    overrides = {
        "router_top_k": 1,
        "prefetch_semantic_top_k": 2,
        "prefetch_skip_outcomes": ("failed",),
    }
    with _open_system_env(task_dir, overrides=overrides) as env:
        anchor = _put_system_capsule(
            env,
            "anchor",
            query,
            session_id="outcome-prefetch",
            seq=0,
            outcome=Outcome.CONFIRMED,
        )
        seq_failed = _put_system_capsule(
            env, "seq_failed", "sequence failed target", outcome=Outcome.FAILED
        )
        k_failed1 = _put_system_capsule(
            env, "k_failed1", "failed neighbour one", outcome=Outcome.FAILED
        )
        k_good1 = _put_system_capsule(
            env, "k_good1", "good neighbour one", outcome=Outcome.CONFIRMED
        )
        k_failed2 = _put_system_capsule(
            env, "k_failed2", "failed neighbour two", outcome=Outcome.FAILED
        )
        k_good2 = _put_system_capsule(
            env, "k_good2", "good neighbour two", outcome=Outcome.CONFIRMED
        )
        for edge in env.repository.list_edges(
            src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN
        ):
            env.repository.remove_edge(
                str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN
            )
        for dst, weight in (
            (k_failed1.capsule_id, 0.99),
            (k_good1.capsule_id, 0.95),
            (k_failed2.capsule_id, 0.90),
            (k_good2.capsule_id, 0.85),
        ):
            env.repository.add_edge(
                str(anchor.capsule_id),
                NodeType.CAPSULE,
                str(dst),
                NodeType.CAPSULE,
                EdgeKind.SEMANTIC_KNN,
                weight=weight,
            )
        env.repository.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(seq_failed.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEQ_NEXT,
        )
        cache = PrefetchCache(
            env.settings.prefetch_cache_max_bytes,
            clock=lambda: env.clock().timestamp(),
        )
        prefetch_repo = SqliteIndexRepository.from_settings(env.settings)
        prefetcher = Prefetcher.from_settings(
            prefetch_repo, cache, env.settings, sync=True, clock=lambda: 0.0
        )
        executor = TurnExecutor(
            env.settings,
            clock=env.clock,
            session_id="outcome-prefetch",
            prefetcher=prefetcher,
            prefetch_cache=cache,
        )
        try:
            executor.execute(TurnInput(query))
            cached = set(cache.keys())
            stats = prefetcher.stats()
        finally:
            executor.close()
            prefetcher.close()
            prefetch_repo.close()
        good_ids = {k_good1.capsule_id, k_good2.capsule_id}
        failed_ids = {
            seq_failed.capsule_id,
            k_failed1.capsule_id,
            k_failed2.capsule_id,
        }
        return {
            "prefetch_cached_good": len(cached & good_ids),
            "prefetch_cached_failed": len(cached & failed_ids),
            "prefetch_scheduled": stats.scheduled,
        }


def _scenario_outcome_routing_gap(task: SystemTask, task_dir: Path) -> dict[str, Any]:
    del task
    query = "failed capsule still routed"
    with _open_system_env(task_dir, overrides={"router_top_k": 1}) as env:
        failed = _put_system_capsule(
            env,
            "failed",
            query,
            session_id="seed-failed",
            seq=0,
            outcome=Outcome.FAILED,
        )
        executor = TurnExecutor(env.settings, clock=env.clock, session_id="outcome-gap")
        try:
            output = executor.execute(TurnInput(query))
            routed_ids = [item.capsule_id for item in output.routed]
        finally:
            executor.close()
        return {
            "routed_count": len(routed_ids),
            "failed_routed": failed.capsule_id in routed_ids,
            "outcome_aware_routing": False,
        }


_SYSTEM_HANDLERS: dict[str, Callable[[SystemTask, Path], dict[str, Any]]] = {
    "prov_archive_dangling": _scenario_prov_archive_dangling,
    "prov_delete_dangling_blocked": _scenario_prov_delete_dangling_blocked,
    "prov_delete_archive_cascade": _scenario_prov_delete_archive_cascade,
    "prov_delete_strict_blocked": _scenario_prov_delete_strict_blocked,
    "prov_delete_archive_transitive_chain": _scenario_prov_delete_archive_transitive_chain,
    "gc_ttl_restore": _scenario_gc_ttl_restore,
    "gc_archive_delete_recall": _scenario_gc_archive_delete_recall,
    "nsi_rename": _scenario_nsi_rename,
    "nsi_merge_direct": _scenario_nsi_merge_direct,
    "nsi_merge_chain": _scenario_nsi_merge_chain,
    "nsi_split": _scenario_nsi_split,
    "nsi_merge_into_split": _scenario_nsi_merge_into_split,
    "nsi_deprecate": _scenario_nsi_deprecate,
    "nsi_missing_entry_fallback": _scenario_nsi_missing_entry_fallback,
    "nsi_unknown_version_fallback": _scenario_nsi_unknown_version_fallback,
    "nsi_assignment_follows_merge": _scenario_nsi_assignment_follows_merge,
    "nsi_assignment_rejects_split": _scenario_nsi_assignment_rejects_split,
    "outcome_tracker_transitions": _scenario_outcome_tracker_transitions,
    "outcome_prefetch_filter": _scenario_outcome_prefetch_filter,
    "outcome_routing_gap": _scenario_outcome_routing_gap,
}


def run_system_suite(
    tasks: Sequence[SystemTask],
    *,
    workdir: Path,
) -> dict[str, Any]:
    """Run all system checks under ``workdir/system/<task id>`` and summarize."""
    results: list[dict[str, Any]] = []
    for task in tasks:
        task_dir = workdir / "system" / task.id
        if task_dir.exists():
            shutil.rmtree(task_dir)
        handler = _SYSTEM_HANDLERS[task.scenario]
        error: str | None = None
        try:
            actual = handler(task, task_dir)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            actual = {"error": error}
        if error is not None:
            success, detail = False, error
        else:
            success, detail = _match_expected(task.expected, actual)
        results.append(
            {
                "id": task.id,
                "category": task.category,
                "scenario": task.scenario,
                "description": task.description,
                "success": success,
                "detail": detail,
                "expected": task.expected,
                "actual": actual,
            }
        )
    total = len(results)
    passed = sum(1 for item in results if item["success"])
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({item["category"] for item in results}):
        subset = [item for item in results if item["category"] == category]
        ok = sum(1 for item in subset if item["success"])
        by_category[category] = {
            "passed": ok,
            "total": len(subset),
            "pass_rate": ok / len(subset) if subset else None,
        }
    return {
        "summary": {
            "tasks_total": total,
            "tasks_passed": passed,
            "pass_rate": passed / total if total else None,
            "tasks_failed": total - passed,
            "by_category": by_category,
        },
        "tasks": results,
    }


# ---------------------------------------------------------------------------
# LLM multi-session scenario (C vs persistent-index B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationCall:
    query: str
    context: tuple[str, ...]
    answer: str
    prompt_words: int
    latency_seconds: float


class RecordingBackend:
    """Record prompt-word estimate and generation latency around one backend call."""

    def __init__(self, inner: LLMBackend) -> None:
        self.inner = inner
        self.calls: list[GenerationCall] = []

    @property
    def backend_name(self) -> str:
        return self.inner.backend_name

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    def is_available(self) -> bool:
        return self.inner.is_available()

    def check_available(self) -> None:
        self.inner.check_available()

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
    ) -> str:
        prompt = build_llm_prompt(query, tuple(context))
        prompt_words = len(prompt.split())
        started = time.perf_counter()
        answer = self.inner.generate(
            query, context=tuple(context), context_tokens=tuple(context_tokens)
        )
        elapsed = time.perf_counter() - started
        self.calls.append(
            GenerationCall(
                query=query,
                context=tuple(context),
                answer=answer,
                prompt_words=prompt_words,
                latency_seconds=elapsed,
            )
        )
        return answer


def _embedder_for(embed_backend: str, injected: Embedder | None) -> Embedder:
    if injected is not None:
        return injected
    if embed_backend == "hash":
        return HashEmbedder(dim=64)
    if embed_backend == "fastembed":
        return FastEmbedder(model_name=MULTILINGUAL_FASTEMBED_MODEL)
    raise ValueError(f"unknown embed_backend: {embed_backend!r}")


def _llm_settings(
    data_dir: Path,
    *,
    model: str,
    embed_backend: str,
) -> Settings:
    zstd_dict = REPO_ROOT / "tests" / "fixtures" / "zstd.dict"
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=data_dir,
        ann_backend="brute",
        zstd_dict_path=zstd_dict if zstd_dict.is_file() else None,
        zstd_level=3,
        embedding_dim=64,
        vocab_size=32_000,
        embed_backend=embed_backend,
        fastembed_model=MULTILINGUAL_FASTEMBED_MODEL,
        llm_backend="ollama",
        llm_model=model,
        llm_n_ctx=DEFAULT_LLM_N_CTX,
        llm_max_tokens=DEFAULT_LLM_MAX_TOKENS,
        llm_temperature=0.0,
        llm_timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        router_top_k=3,
        prefetch_enabled=False,
        kv_checkpoints_enabled=False,
        nsi_seed_path=REPO_ROOT / "config" / "nsi_seed.yaml",
        adapter_seed_path=REPO_ROOT / "config" / "adapter_seed.yaml",
        outcome_anchors_path=REPO_ROOT / "config" / "outcome_anchors.yaml",
    )


def _seed_capsule(
    settings: Settings,
    writer: CapsuleWriter,
    repository: SqliteIndexRepository,
    *,
    session_id: str,
    seq: int,
    note: str,
) -> Capsule:
    tokens = tuple(hash_tokens(note, vocab_size=settings.vocab_size))
    chunks: tuple[Chunk, ...] = ()
    if tokens:
        chunks = (
            Chunk(chunk_id=0, token_range=TokenRange(0, len(tokens)), tokens=tokens),
        )
    capsule = Capsule(
        capsule_id=uuid7(),
        timestamp=T0 + timedelta(seconds=seq),
        session_id=session_id,
        seq=seq,
        tokenizer_id=settings.tokenizer_id,
        model_id=settings.model_id,
        nsi_version=repository.nsi_current_version(),
        payload=CapsulePayload(query=note, answer=note),
        chunks=chunks,
        outcome=Outcome.CONFIRMED,
        summary=note,
    )
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    writer.write(capsule, path)
    repository.create_capsule(capsule, file_path=path)
    return capsule


def _llm_summary(tasks: list[dict[str, Any]], memory_growth_bytes: int) -> dict[str, Any]:
    total = len(tasks)
    passed = sum(1 for item in tasks if item["success"])
    latencies = [float(item["latency_seconds"]) for item in tasks]
    token_total = sum(int(item["token_consumption"]) for item in tasks)
    return {
        "tasks_total": total,
        "tasks_passed": passed,
        "task_success": passed / total if total else None,
        "token_consumption": token_total / total if total else None,
        "token_consumption_total": token_total,
        "latency_seconds_mean": sum(latencies) / total if total else None,
        "latency_seconds_median": sorted(latencies)[len(latencies) // 2] if latencies else None,
        "memory_growth_bytes": memory_growth_bytes,
        "cost_per_successful_task": token_total / passed if passed else None,
        "cost_unit": "prompt_words_per_successful_task (conditional unit, not money)",
        "by_category": {
            "multi_session": {
                "passed": passed,
                "total": total,
                "task_success": passed / total if total else None,
            }
        },
        "recall_at_k": "not measured",
        "context_precision": "not measured",
    }


def _rag_global(
    task_set: LLMTaskSet,
    embedder: Embedder,
    index_file: Path,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for session in task_set.sessions:
        for note_index, note in enumerate(session.notes):
            for chunk_index, text in enumerate(
                _chunk_text(
                    note,
                    size=task_set.chunk_chars,
                    overlap=task_set.chunk_overlap,
                )
            ):
                chunk_id = f"{session.id}:note{note_index}:chunk{chunk_index}"
                vector = tuple(float(value) for value in embedder.embed(text))
                chunks.append(
                    {
                        "id": chunk_id,
                        "session": session.id,
                        "text": text,
                        "embedding": list(vector),
                    }
                )
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(
        json.dumps(
            {
                "chunk_chars": task_set.chunk_chars,
                "overlap": task_set.chunk_overlap,
                "chunks": chunks,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return chunks


def _run_llm_config(
    config: str,
    *,
    task_set: LLMTaskSet,
    recording: RecordingBackend,
    workdir: Path,
    model: str,
    embed_backend: str,
    embedder: Embedder | None,
) -> dict[str, Any]:
    config_dir = workdir / "llm" / config
    if config_dir.exists():
        shutil.rmtree(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    warmup_started = time.perf_counter()
    recording.generate("Warmup. Reply with OK.", context=())
    warmup_seconds = time.perf_counter() - warmup_started
    recording.calls.clear()
    results: list[dict[str, Any]] = []

    if config == "B":
        rag_embedder = _embedder_for(embed_backend, embedder)
        chunks = _rag_global(task_set, rag_embedder, config_dir / "index.json")
        for task in task_set.tasks:
            query_vec = tuple(float(value) for value in rag_embedder.embed(task.prompt))
            ranked = sorted(
                chunks,
                key=lambda chunk: (
                    -_cosine(query_vec, chunk["embedding"]),
                    chunk["id"],
                ),
            )
            selected = ranked[: task_set.top_k]
            selected_texts = [chunk["text"] for chunk in selected]
            answer = recording.generate(task.prompt, context=selected_texts)
            call = recording.calls[-1]
            ok, detail = _evaluate_llm(task, answer)
            results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "success": ok,
                    "detail": detail,
                    "latency_seconds": call.latency_seconds,
                    "token_consumption": call.prompt_words,
                    "answer": answer,
                    "selected_context": list(call.context),
                    "selected_chunk_ids": [chunk["id"] for chunk in selected],
                    "memory_growth_bytes": _dir_size(config_dir),
                }
            )
        metadata: dict[str, Any] = {
            "config": "B",
            "strategy": "persistent global fastembed chunk RAG index",
            "chunk_chars": task_set.chunk_chars,
            "overlap": task_set.chunk_overlap,
            "top_k": task_set.top_k,
            "chunk_count": len(chunks),
            "warmup_seconds": warmup_seconds,
            "embed_backend": embed_backend,
        }
    elif config == "C":
        settings = _llm_settings(config_dir, model=model, embed_backend=embed_backend)
        settings.capsules_dir.mkdir(parents=True, exist_ok=True)
        with NsiStore.open(settings.index_db_path) as nsi_store:
            seed_nsi(nsi_store, settings.nsi_seed_path, now=T0)
        repository = SqliteIndexRepository.from_settings(settings)
        writer = CapsuleWriter.from_dict_path(settings.zstd_dict_path, level=settings.zstd_level)
        try:
            for session in task_set.sessions:
                for seq, note in enumerate(session.notes):
                    _seed_capsule(
                        settings,
                        writer,
                        repository,
                        session_id=session.id,
                        seq=seq,
                        note=note,
                    )
        finally:
            repository.close()
        for task in task_set.tasks:
            before = len(recording.calls)
            with TurnExecutor(
                settings, llm_backend=recording, session_id=f"query-{task.id}"
            ) as executor:
                output = executor.execute(TurnInput(task.prompt))
            new_calls = recording.calls[before:]
            if len(new_calls) != 1:
                raise RuntimeError(
                    f"task {task.id}: expected one LLM call in Capsule Memory, got "
                    f"{len(new_calls)}"
                )
            call = new_calls[0]
            ok, detail = _evaluate_llm(task, output.answer)
            results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "success": ok,
                    "detail": detail,
                    "latency_seconds": call.latency_seconds,
                    "token_consumption": call.prompt_words,
                    "answer": output.answer,
                    "selected_context": list(call.context),
                    "memory_growth_bytes": _dir_size(config_dir),
                }
            )
        metadata = {
            "config": "C",
            "strategy": (
                "shared Capsule Memory repository across sessions "
                "(fastembed text retrieval)"
            ),
            "session_count": len(task_set.sessions),
            "note_count": sum(len(session.notes) for session in task_set.sessions),
            "router_top_k": 3,
            "prefetch_enabled": False,
            "kv_checkpoints_enabled": False,
            "ann_backend": "brute",
            "chunk_token_space": "hash",
            "warmup_seconds": warmup_seconds,
            "embed_backend": embed_backend,
        }
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"unknown LLM config: {config!r}")

    memory = _dir_size(config_dir)
    return {
        "summary": _llm_summary(results, memory),
        "metadata": metadata,
        "tasks": results,
    }


def run_llm_suite(
    task_set: LLMTaskSet,
    *,
    workdir: Path,
    model: str = DEFAULT_MODEL,
    backend: LLMBackend | None = None,
    embed_backend: str = "fastembed",
    embedder: Embedder | None = None,
    base_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Run multi-session LLM tasks for B (global RAG index) and C (Capsule Memory)."""
    if embed_backend not in {"fastembed", "hash"}:
        raise ValueError(f"unknown embed_backend: {embed_backend!r}")
    if backend is None:
        backend = OllamaBackend(
            base_url=base_url,
            model=model,
            n_ctx=DEFAULT_LLM_N_CTX,
            max_tokens=DEFAULT_LLM_MAX_TOKENS,
            temperature=0.0,
            timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        )
    backend.check_available()
    recording = RecordingBackend(backend)
    configs: dict[str, Any] = {}
    for config in ("B", "C"):
        configs[config] = _run_llm_config(
            config,
            task_set=task_set,
            recording=recording,
            workdir=workdir,
            model=model,
            embed_backend=embed_backend,
            embedder=embedder,
        )
        recording.calls.clear()
    return {"configs": configs}


# ---------------------------------------------------------------------------
# Top-level runner and CLI
# ---------------------------------------------------------------------------


def run_benchmark2(
    *,
    suite: str = "all",
    system_tasks_file: str | Path = DEFAULT_SYSTEM_TASKS,
    llm_tasks_file: str | Path = DEFAULT_LLM_TASKS,
    model: str = DEFAULT_MODEL,
    seed: int = 0,
    backend: LLMBackend | None = None,
    embedder: Embedder | None = None,
    embed_backend: str = "fastembed",
    workdir: Path | None = None,
    base_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Run Benchmark 2 (system and/or LLM suite) and return a JSON-serializable report."""
    if suite not in {"all", "system", "llm"}:
        raise ValueError(f"suite must be all, system or llm, got {suite!r}")
    if embed_backend not in {"fastembed", "hash"}:
        raise ValueError(f"unknown embed_backend: {embed_backend!r}")
    random.seed(seed)
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if workdir is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="capsule-bench2-")
        root = Path(temp_dir.name)
    else:
        root = Path(workdir)
        root.mkdir(parents=True, exist_ok=True)
    try:
        report: dict[str, Any] = {
            "metadata": {
                "benchmark": "Capsule Memory Benchmark 2 — differentiating features",
                "issue": "#25",
                "seed": seed,
                "model": model,
                "temperature": 0.0,
                "suite": suite,
                "system_tasks_file": _display_path(Path(system_tasks_file)),
                "llm_tasks_file": _display_path(Path(llm_tasks_file)),
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "token_consumption_method": (
                    "word count of the full prompt returned by build_llm_prompt "
                    "(prompt only; not a model tokenizer)"
                ),
                "latency_method": "time.perf_counter around LLMBackend.generate",
                "system_embed_backend": "hash (no model; deterministic system checks)",
                "llm_embed_backend": embed_backend if suite in {"all", "llm"} else None,
            }
        }
        if suite in {"all", "system"}:
            system_tasks = load_system_tasks(system_tasks_file)
            report["system"] = run_system_suite(system_tasks, workdir=root)
        else:
            system_tasks = ()
        if suite in {"all", "llm"}:
            llm_tasks = load_llm_tasks(llm_tasks_file)
            report["llm"] = run_llm_suite(
                llm_tasks,
                workdir=root,
                model=model,
                backend=backend,
                embed_backend=embed_backend,
                embedder=embedder,
                base_url=base_url,
            )
        return report
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capsule Memory Benchmark 2: system checks for provenance/GC/NSI/outcome "
            "and LLM multi-session recall (C vs B)."
        )
    )
    parser.add_argument(
        "--scenario",
        "--suite",
        dest="suite",
        choices=["all", "system", "llm"],
        default="all",
    )
    parser.add_argument("--tasks-file", default=None, help="one system or LLM YAML file")
    parser.add_argument("--system-tasks-file", default=str(DEFAULT_SYSTEM_TASKS))
    parser.add_argument("--llm-tasks-file", default=str(DEFAULT_LLM_TASKS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-url", default="http://localhost:11434")
    return parser


def _infer_suite(tasks_file: str) -> str:
    path = Path(tasks_file)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read tasks file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("tasks file must be a mapping")
    kind = raw.get("kind")
    if kind == "system":
        return "system"
    if kind == "llm_multi_session":
        return "llm"
    raise ValueError(f"unknown tasks file kind: {kind!r}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(level="WARNING", json=False)
    suite = str(args.suite)
    system_file = Path(args.system_tasks_file)
    llm_file = Path(args.llm_tasks_file)
    if args.tasks_file:
        suite = _infer_suite(args.tasks_file)
        if suite == "system":
            system_file = Path(args.tasks_file)
        else:
            llm_file = Path(args.tasks_file)
    out_path = Path(args.out) if args.out else DEFAULT_RESULTS_DIR / "benchmark2.json"
    try:
        report = run_benchmark2(
            suite=suite,
            system_tasks_file=system_file,
            llm_tasks_file=llm_file,
            model=args.model,
            seed=args.seed,
            base_url=args.base_url,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if "system" in report:
        summary = report["system"]["summary"]
        print(f"system checks: {summary['tasks_passed']}/{summary['tasks_total']} passed")
        for category, data in summary["by_category"].items():
            print(f"  {category}: {data['passed']}/{data['total']} passed")
    if "llm" in report:
        for config, data in report["llm"]["configs"].items():
            summary = data["summary"]
            print(
                f"LLM config {config}: {summary['tasks_passed']}/{summary['tasks_total']} "
                f"passed, words/task={summary['token_consumption']:.1f}, "
                f"latency_mean={summary['latency_seconds_mean']:.3f}s, "
                f"memory={summary['memory_growth_bytes']}B"
            )
    print(f"results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
