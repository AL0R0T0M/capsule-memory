"""LongMemEval loader and deterministic reduced sampler (``longmemeval_s_cleaned`` schema).

Dataset schema (verified against ``xiaowu0162/longmemeval-cleaned``):
``question_id``, ``question_type`` (6 types), ``question``, ``answer`` (str or int),
``question_date``, ``haystack_dates``, ``haystack_session_ids``, ``haystack_sessions``
(list of message lists ``{role, content, has_answer?}``), ``answer_session_ids``.
Abstention questions are marked by the ``_abs`` suffix of ``question_id`` (30 of 500).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks3.adapters.base import IngestSession, SessionMessage

from .schemas import EvalEpisode, EvalQuestion

DATASET = "longmemeval"


def _messages(raw: object) -> tuple[SessionMessage, ...]:
    if not isinstance(raw, list):
        raise ValueError("LongMemEval session messages must be a list")
    messages: list[SessionMessage] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("LongMemEval message must be a mapping")
        role = str(item.get("role", "user"))
        content = str(item.get("content", ""))
        messages.append(SessionMessage(role=role, content=content))
    return tuple(messages)


def _episode_from_record(record: dict[str, Any]) -> EvalEpisode:
    question_id = str(record["question_id"])
    session_ids = record.get("haystack_session_ids")
    session_dates = record.get("haystack_dates")
    session_messages = record.get("haystack_sessions")
    if not isinstance(session_ids, list) or not isinstance(session_messages, list):
        raise ValueError(f"LongMemEval {question_id}: haystack fields must be lists")
    if not isinstance(session_dates, list):
        session_dates = [None] * len(session_ids)
    if not (len(session_ids) == len(session_messages) == len(session_dates)):
        raise ValueError(f"LongMemEval {question_id}: haystack arrays have different lengths")
    sessions: list[IngestSession] = []
    for index, (sid, date, raw_messages) in enumerate(
        zip(session_ids, session_dates, session_messages, strict=True)
    ):
        sessions.append(
            IngestSession(
                session_id=str(sid),
                date=str(date) if date is not None else None,
                messages=_messages(raw_messages),
                metadata={"dataset": DATASET, "session_index": index},
            )
        )
    is_abstention = question_id.endswith("_abs")
    answer = record.get("answer")
    question = EvalQuestion(
        task_id=f"longmemeval:{question_id}",
        dataset=DATASET,
        question=str(record["question"]),
        gold_answer=str(answer) if answer is not None else None,
        category=str(record.get("question_type", "unknown")),
        gold_source_ids=tuple(str(item) for item in record.get("answer_session_ids", ())),
        is_abstention=is_abstention,
        metadata={
            "question_type": str(record.get("question_type", "unknown")),
            "question_date": str(record.get("question_date", "")),
            "question_id": question_id,
        },
    )
    return EvalEpisode(
        dataset=DATASET,
        episode_id=question_id,
        sessions=tuple(sessions),
        questions=(question,),
        metadata={"question_type": question.category, "is_abstention": is_abstention},
    )


def _select_records(
    records: list[dict[str, Any]],
    *,
    answerable_limit: int | None,
    abstention_limit: int | None,
    seed: int,
) -> list[int]:
    rng = random.Random(seed)
    abstention: list[int] = []
    by_type: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        qid = str(record.get("question_id", ""))
        if qid.endswith("_abs"):
            abstention.append(index)
        else:
            by_type[str(record.get("question_type", "unknown"))].append(index)
    selected: set[int] = set()
    if abstention_limit is not None:
        pool = list(abstention)
        rng.shuffle(pool)
        selected.update(pool[: max(0, abstention_limit)])
    if answerable_limit is not None and answerable_limit > 0:
        categories = sorted(by_type)
        for category in categories:
            rng.shuffle(by_type[category])
        cursor = dict.fromkeys(categories, 0)
        remaining = answerable_limit
        while remaining > 0:
            progressed = False
            for category in categories:
                if remaining <= 0:
                    break
                if cursor[category] < len(by_type[category]):
                    selected.add(by_type[category][cursor[category]])
                    cursor[category] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
    return sorted(selected)


def load_longmemeval(
    path: str | Path,
    *,
    answerable_limit: int | None = None,
    abstention_limit: int | None = None,
    seed: int = 0,
) -> tuple[EvalEpisode, ...]:
    """Load LongMemEval records into episodes.

    ``answerable_limit``/``abstention_limit`` select a deterministic reduced sample
    (stratified over the 5 answerable question types round-robin; abstention questions
    sampled separately with the same RNG seed). Defaults load all 500 questions.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("LongMemEval file must contain a non-empty JSON list")
    records = [item for item in data if isinstance(item, dict)]
    if len(records) != len(data):
        raise ValueError("LongMemEval records must all be mappings")
    if answerable_limit is None and abstention_limit is None:
        selected = list(range(len(records)))
    else:
        selected = _select_records(
            records,
            answerable_limit=answerable_limit,
            abstention_limit=abstention_limit,
            seed=seed,
        )
    return tuple(_episode_from_record(records[index]) for index in selected)
