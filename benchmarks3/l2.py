"""L2 differentiator task loader (synthetic YAML, not comparable to public leaderboards)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from benchmarks3.adapters.base import IngestSession, SessionMessage
from benchmarks3.metrics import abstention_detected

DEFAULT_L2_TASKS = Path(__file__).resolve().parent / "tasks" / "l2_differentiators.yaml"


@dataclass(frozen=True, slots=True)
class L2Task:
    """One synthetic differentiator task: sessions, optional admin ops, question, checks."""

    task_id: str
    category: str
    description: str
    sessions: tuple[IngestSession, ...]
    ops: tuple[Mapping[str, Any], ...]
    question: str
    gold_answer: str
    expected_contains: tuple[str, ...] = ()
    expected_absent: tuple[str, ...] = ()
    expected_abstain: bool = False
    is_abstention: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _parse_messages(raw: object, context: str) -> tuple[SessionMessage, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{context}: messages must be a non-empty list")
    messages: list[SessionMessage] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{context}: message must be a mapping")
        messages.append(
            SessionMessage(
                role=str(item.get("role", "user")),
                content=str(item.get("content", "")),
                message_id=(
                    str(item["message_id"]) if item.get("message_id") is not None else None
                ),
            )
        )
    return tuple(messages)


def _parse_session(raw: object, context: str) -> IngestSession:
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: session must be a mapping")
    session_id = raw.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError(f"{context}: session_id must be a non-empty string")
    metadata = raw.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"{context}: metadata must be a mapping")
    return IngestSession(
        session_id=session_id,
        date=str(raw["date"]) if raw.get("date") is not None else None,
        messages=_parse_messages(raw.get("messages"), f"{context}/{session_id}"),
        metadata=dict(metadata or {}),
    )


def _string_tuple(value: object, context: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{context}: expected a list of strings")
    return tuple(value)


def load_l2_tasks(path: str | Path = DEFAULT_L2_TASKS) -> tuple[L2Task, ...]:
    """Load and validate L2 differentiator scenarios."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("kind") != "l2_differentiators":
        raise ValueError(f"{path}: kind must be 'l2_differentiators'")
    entries = raw.get("tasks")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: tasks must be a non-empty list")
    tasks: list[L2Task] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        context = f"{path}:tasks[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{context}: task must be a mapping")
        task_id = entry.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"{context}: id must be a non-empty string")
        if task_id in seen:
            raise ValueError(f"{context}: duplicate task id {task_id!r}")
        seen.add(task_id)
        sessions_raw = entry.get("sessions")
        if not isinstance(sessions_raw, list) or not sessions_raw:
            raise ValueError(f"{context}: sessions must be a non-empty list")
        sessions = tuple(
            _parse_session(item, f"{context}/{task_id}") for item in sessions_raw
        )
        ops_raw = entry.get("ops") or []
        if not isinstance(ops_raw, list) or not all(isinstance(op, dict) for op in ops_raw):
            raise ValueError(f"{context}: ops must be a list of mappings")
        question = entry.get("question")
        gold_answer = entry.get("gold_answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{context}: question must be a non-empty string")
        if not isinstance(gold_answer, str) or not gold_answer.strip():
            raise ValueError(f"{context}: gold_answer must be a non-empty string")
        tasks.append(
            L2Task(
                task_id=task_id,
                category=str(entry.get("category", "unknown")),
                description=str(entry.get("description", "")),
                sessions=sessions,
                ops=tuple(dict(op) for op in ops_raw),
                question=question,
                gold_answer=gold_answer,
                expected_contains=_string_tuple(entry.get("expected_contains"), context),
                expected_absent=_string_tuple(entry.get("expected_absent"), context),
                expected_abstain=bool(entry.get("expected_abstain", False)),
                is_abstention=bool(entry.get("is_abstention", False)),
                metadata={"synthetic": True},
            )
        )
    return tuple(tasks)


def expected_checks_pass(task: L2Task, answer: str) -> tuple[bool, dict[str, bool]]:
    """Check deterministic expected_contains / expected_absent / expected_abstain."""
    lowered = answer.casefold()
    contains_ok = all(needle.casefold() in lowered for needle in task.expected_contains)
    absent_ok = all(needle.casefold() not in lowered for needle in task.expected_absent)
    abstain_ok = (not task.expected_abstain) or abstention_detected(answer)
    details = {
        "expected_contains": contains_ok,
        "expected_absent": absent_ok,
        "expected_abstain": abstain_ok,
    }
    return contains_ok and absent_ok and abstain_ok, details
