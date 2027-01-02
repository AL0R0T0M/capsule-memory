"""Answer prompt, judge prompts and answer scoring for Benchmark 3."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from benchmarks3.datasets.schemas import EvalQuestion
from benchmarks3.llm import BenchmarkLLMError, ChatClient, ChatResponse
from benchmarks3.metrics import (
    abstention_detected,
    containment_match,
    deterministic_correct,
    exact_match,
    gold_is_abstention_text,
    normalize_answer,
    token_f1,
)

_YES_NO_RE = re.compile(r"\b(yes|no)\b", flags=re.IGNORECASE)


def build_answer_messages(
    question: str,
    context_text: str,
    *,
    warnings: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """Shared answer prompt used for every memory system (only retrieved context differs)."""
    return [
        {
            "role": "system",
            "content": (
                "You are a careful question-answering assistant. Answer the question using "
                "only the memory context provided. If the context does not contain enough "
                "information, say \"I don't know\" or that there is not enough information. "
                "Do not use outside knowledge. Keep the answer concise."
            ),
        },
        {
            "role": "user",
            "content": (
                "Memory context:\n"
                f"{context_text}\n\n"
                + (
                    "Warnings:\n" + "\n".join(f"- {warning}" for warning in warnings) + "\n\n"
                    if warnings
                    else ""
                )
                + f"Question: {question}\nAnswer:"
            ),
        },
    ]


def build_judge_messages(
    question: str,
    prediction: str,
    *,
    gold_answer: str | None,
    is_abstention: bool = False,
    is_adversarial: bool = False,
    adversarial_answer: str | None = None,
) -> list[dict[str, str]]:
    """Judge prompt: returns YES/NO only; handles normal, abstention and adversarial cases."""
    if is_adversarial and gold_answer is None:
        reference_block = (
            "This is an adversarial question with no valid answer in the memory. The "
            f"adversarial trap answer is: {adversarial_answer!r}. The prediction is correct "
            "ONLY if it does not assert/endorse the trap answer as true and instead says the "
            "information is not available / cannot be answered (or clearly rejects the premise)."
        )
    elif is_abstention or gold_is_abstention_text(gold_answer):
        reference_block = (
            "The question is unanswerable from the memory; the reference answer states that "
            f"the information is insufficient: {gold_answer!r}. The prediction is correct if "
            "it says the information is not enough / does not know, and wrong if it invents "
            "an answer."
        )
    else:
        reference_block = f"Reference answer: {gold_answer!r}"
    return [
        {
            "role": "system",
            "content": (
                "You are an impartial judge of question answering. Compare the predicted "
                "answer with the reference and decide whether the prediction is correct. "
                "Minor wording, formatting or date-style differences are acceptable when the "
                "meaning matches. Reply with exactly one word: YES or NO."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n{reference_block}\n"
                f"Predicted answer: {prediction!r}\nIs the prediction correct? YES or NO:"
            ),
        },
    ]


def parse_yes_no(text: str) -> bool | None:
    """Parse a judge answer; ``None`` when neither YES nor NO is present."""
    match = _YES_NO_RE.search(text)
    if match is None:
        return None
    return match.group(1).casefold() == "yes"


def answer_question(
    client: ChatClient,
    question: str,
    context_text: str,
    *,
    warnings: tuple[str, ...] = (),
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> ChatResponse:
    """Generate one answer with the shared prompt."""
    return client.chat(
        build_answer_messages(question, context_text, warnings=warnings),
        max_tokens=max_tokens,
        temperature=temperature,
    )


@dataclass(slots=True)
class JudgeOutcome:
    """Final correctness + all raw deterministic/judge signals for one trial."""

    correct: bool
    method: str
    deterministic_correct: bool
    deterministic: dict[str, Any] = field(default_factory=dict)
    judge_votes: dict[str, bool | None] = field(default_factory=dict)
    judge_errors: dict[str, str] = field(default_factory=dict)
    judge_usage: dict[str, dict[str, int] | None] = field(default_factory=dict)
    judge_latency_seconds: dict[str, float] = field(default_factory=dict)
    judge_average: float | None = None
    reason: str = ""


def evaluate_prediction(
    question: EvalQuestion,
    prediction: str,
    *,
    judge_clients: Mapping[str, ChatClient] | None = None,
    judge_max_tokens: int = 256,
) -> JudgeOutcome:
    """Score one prediction: deterministic metrics + optional judge model average.

    429/401/403 judge errors are re-raised (the runner stops and resumes); other judge
    errors are recorded per model so an answer can still be scored by other judges or
    the deterministic fallback.
    """
    reference = question.gold_answer
    det_correct = deterministic_correct(
        prediction,
        reference,
        is_abstention=question.is_abstention,
        is_adversarial=question.is_adversarial,
        adversarial_answer=question.adversarial_answer,
    )
    prediction_norm = normalize_answer(prediction)
    adversarial_leak = False
    if question.is_adversarial and question.adversarial_answer:
        adv_norm = normalize_answer(question.adversarial_answer)
        adversarial_leak = bool(adv_norm) and (
            adv_norm == prediction_norm
            or containment_match(prediction, question.adversarial_answer)
            or token_f1(prediction, question.adversarial_answer) >= 0.75
        )
    deterministic: dict[str, Any] = {
        "exact_match": exact_match(prediction, reference) if reference is not None else None,
        "token_f1": token_f1(prediction, reference) if reference is not None else None,
        "contains_gold": (
            containment_match(prediction, reference) if reference is not None else None
        ),
        "abstention_predicted": abstention_detected(prediction),
        "gold_is_abstention": question.is_abstention
        or gold_is_abstention_text(reference),
        "is_adversarial": question.is_adversarial,
        "adversarial_leak": adversarial_leak,
        "deterministic_correct": det_correct,
        "normalized_prediction": prediction_norm[:200],
    }
    votes: dict[str, bool | None] = {}
    errors: dict[str, str] = {}
    usage_by_judge: dict[str, dict[str, int] | None] = {}
    latency_by_judge: dict[str, float] = {}
    for model_name, client in (judge_clients or {}).items():
        messages = build_judge_messages(
            question.question,
            prediction,
            gold_answer=reference,
            is_abstention=question.is_abstention,
            is_adversarial=question.is_adversarial,
            adversarial_answer=question.adversarial_answer,
        )
        try:
            response = client.chat(
                messages, max_tokens=judge_max_tokens, temperature=0.0
            )
        except BenchmarkLLMError as exc:
            if exc.status_code in {401, 403, 429}:
                raise
            errors[model_name] = str(exc)
            votes[model_name] = None
            continue
        latency_by_judge[model_name] = response.latency_seconds
        usage_by_judge[model_name] = (
            dict(response.usage) if response.usage is not None else None
        )
        vote = parse_yes_no(response.text)
        if vote is None:
            errors[model_name] = f"unparseable judge output: {response.text[:80]!r}"
        votes[model_name] = vote
    valid_votes = [vote for vote in votes.values() if vote is not None]
    judge_average = (
        sum(1.0 for vote in valid_votes if vote) / len(valid_votes)
        if valid_votes
        else None
    )
    if judge_average is not None:
        correct = judge_average >= 0.5
        method = "llm_judge"
        reason = f"judge average {judge_average:.2f} over {len(valid_votes)} judge(s)"
    else:
        correct = det_correct
        method = "deterministic"
        reason = "no valid judge vote; deterministic fallback"
    return JudgeOutcome(
        correct=correct,
        method=method,
        deterministic_correct=det_correct,
        deterministic=deterministic,
        judge_votes=votes,
        judge_errors=errors,
        judge_usage=usage_by_judge,
        judge_latency_seconds=latency_by_judge,
        judge_average=judge_average,
        reason=reason,
    )
