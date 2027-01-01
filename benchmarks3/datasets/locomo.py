"""LoCoMo loader and deterministic reduced sampler (``locomo10.json`` schema).

Dataset schema (verified against ``snap-research/locomo``):
10 dialogues; each has ``sample_id``, ``conversation`` (sessions ``session_1`` ...
``session_N`` as lists of ``{speaker, dia_id, text}`` plus ``session_N_date_time``),
and ``qa`` entries ``{question, answer?, evidence, category, adversarial_answer?}``.
Categories 1–4 are normal questions; category 5 (446 entries) are adversarial questions
with ``adversarial_answer`` and usually no gold ``answer``. Evidence ids look like
``D1:3`` (dialogue-session-turn); recall is computed at dialogue-session granularity
(``D1``) and the original evidence ids are preserved in question metadata.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks3.adapters.base import IngestSession, SessionMessage

from .schemas import EvalEpisode, EvalQuestion

DATASET = "locomo"
_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")


def _conversation_sessions(
    sample_id: str, conversation: dict[str, Any]
) -> tuple[IngestSession, ...]:
    session_numbers = sorted(
        int(match.group(1))
        for key in conversation
        if (match := _SESSION_KEY_RE.match(str(key))) is not None
    )
    sessions: list[IngestSession] = []
    for number in session_numbers:
        raw_messages = conversation.get(f"session_{number}")
        if not isinstance(raw_messages, list):
            raise ValueError(f"LoCoMo {sample_id}: session_{number} must be a list")
        messages: list[SessionMessage] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                raise ValueError(f"LoCoMo {sample_id}: message must be a mapping")
            speaker = str(item.get("speaker", "unknown"))
            dia_id = item.get("dia_id")
            messages.append(
                SessionMessage(
                    role=speaker,
                    content=str(item.get("text", "")),
                    message_id=str(dia_id) if dia_id is not None else None,
                )
            )
        sessions.append(
            IngestSession(
                session_id=f"{sample_id}#D{number}",
                date=(
                    str(conversation[f"session_{number}_date_time"])
                    if f"session_{number}_date_time" in conversation
                    else None
                ),
                messages=tuple(messages),
                metadata={"dataset": DATASET, "dialogue_session": f"D{number}"},
            )
        )
    if not sessions:
        raise ValueError(f"LoCoMo {sample_id}: no conversation sessions found")
    return tuple(sessions)


def _question_from_raw(sample_id: str, index: int, raw: dict[str, Any]) -> EvalQuestion:
    raw_evidence = raw.get("evidence") or ()
    if not isinstance(raw_evidence, (list, tuple)):
        raw_evidence = (raw_evidence,)
    evidence = tuple(str(item) for item in raw_evidence)
    gold_sessions = tuple(
        dict.fromkeys(f"{sample_id}#{item.split(':', 1)[0]}" for item in evidence if item)
    )
    category = raw.get("category")
    try:
        category_int = int(category)
    except (TypeError, ValueError):
        category_int = -1
    is_adversarial = category_int == 5
    answer = raw.get("answer")
    adversarial_answer = raw.get("adversarial_answer")
    return EvalQuestion(
        task_id=f"locomo:{sample_id}:{index}",
        dataset=DATASET,
        question=str(raw.get("question", "")),
        gold_answer=str(answer) if answer is not None else None,
        category="adversarial" if is_adversarial else f"category_{category_int}",
        gold_source_ids=gold_sessions,
        is_adversarial=is_adversarial,
        adversarial_answer=(
            str(adversarial_answer) if adversarial_answer is not None else None
        ),
        metadata={
            "sample_id": sample_id,
            "category": category_int,
            "evidence": evidence,
        },
    )


def _select_qa_indices(
    qa: list[dict[str, Any]],
    *,
    normal_limit: int | None,
    adversarial_limit: int | None,
    seed: int,
) -> list[int]:
    rng = random.Random(seed)
    by_category: dict[int, list[int]] = defaultdict(list)
    adversarial: list[int] = []
    for index, raw in enumerate(qa):
        try:
            category = int(raw.get("category"))
        except (TypeError, ValueError):
            category = -1
        if category == 5:
            adversarial.append(index)
        else:
            by_category[category].append(index)
    selected: set[int] = set()
    if normal_limit is not None and normal_limit > 0:
        categories = sorted(by_category)
        for category in categories:
            rng.shuffle(by_category[category])
        cursor = dict.fromkeys(categories, 0)
        remaining = normal_limit
        while remaining > 0:
            progressed = False
            for category in categories:
                if remaining <= 0:
                    break
                if cursor[category] < len(by_category[category]):
                    selected.add(by_category[category][cursor[category]])
                    cursor[category] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
    if adversarial_limit is not None and adversarial_limit > 0:
        pool = list(adversarial)
        rng.shuffle(pool)
        selected.update(pool[:adversarial_limit])
    return sorted(selected)


def _episode_from_dialogue(
    dialogue: dict[str, Any],
    *,
    normal_limit: int | None,
    adversarial_limit: int | None,
    seed: int,
) -> EvalEpisode:
    sample_id = str(dialogue.get("sample_id", ""))
    if not sample_id:
        raise ValueError("LoCoMo dialogue is missing sample_id")
    conversation = dialogue.get("conversation")
    qa = dialogue.get("qa")
    if not isinstance(conversation, dict) or not isinstance(qa, list):
        raise ValueError(f"LoCoMo {sample_id}: conversation/qa must be dict/list")
    sessions = _conversation_sessions(sample_id, conversation)
    if normal_limit is None and adversarial_limit is None:
        indices = list(range(len(qa)))
    else:
        indices = _select_qa_indices(
            qa,
            normal_limit=normal_limit,
            adversarial_limit=adversarial_limit,
            seed=seed,
        )
    questions = tuple(
        _question_from_raw(sample_id, index, qa[index])
        for index in indices
        if isinstance(qa[index], dict)
    )
    return EvalEpisode(
        dataset=DATASET,
        episode_id=sample_id,
        sessions=sessions,
        questions=questions,
        metadata={
            "sample_id": sample_id,
            "speaker_a": str(conversation.get("speaker_a", "")),
            "speaker_b": str(conversation.get("speaker_b", "")),
        },
    )


def load_locomo(
    path: str | Path,
    *,
    dialogue_limit: int | None = None,
    normal_per_dialogue: int | None = None,
    adversarial_per_dialogue: int | None = None,
    seed: int = 0,
) -> tuple[EvalEpisode, ...]:
    """Load LoCoMo dialogues; optional deterministic reduced sampling per dialogue.

    Defaults (all ``None``) load all 10 dialogues and all 1,986 questions. A reduced run
    passes e.g. ``normal_per_dialogue=10, adversarial_per_dialogue=5`` (≈150 questions).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("LoCoMo file must contain a non-empty JSON list")
    dialogues = [item for item in data if isinstance(item, dict)]
    if len(dialogues) != len(data):
        raise ValueError("LoCoMo dialogues must all be mappings")
    if dialogue_limit is not None:
        rng = random.Random(seed)
        pool = list(dialogues)
        rng.shuffle(pool)
        dialogues = pool[: max(0, dialogue_limit)]
    episodes = [
        _episode_from_dialogue(
            dialogue,
            normal_limit=normal_per_dialogue,
            adversarial_limit=adversarial_per_dialogue,
            seed=seed,
        )
        for dialogue in dialogues
    ]
    return tuple(episodes)
