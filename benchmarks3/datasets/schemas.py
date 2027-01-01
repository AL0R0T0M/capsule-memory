"""Dataset-independent evaluation episode/question models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from benchmarks3.adapters.base import IngestSession


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    """One benchmark question with gold answer and evidence ids."""

    task_id: str
    dataset: str
    question: str
    gold_answer: str | None
    category: str
    gold_source_ids: tuple[str, ...] = ()
    is_abstention: bool = False
    is_adversarial: bool = False
    adversarial_answer: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvalEpisode:
    """One memory problem: sessions to ingest and questions to ask."""

    dataset: str
    episode_id: str
    sessions: tuple[IngestSession, ...]
    questions: tuple[EvalQuestion, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)
