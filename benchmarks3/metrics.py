"""Deterministic answer and retrieval metrics for Benchmark 3."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")
_ABSTENTION_PATTERNS = (
    "i don't know",
    "i do not know",
    "i dont know",
    "not enough information",
    "information provided is not enough",
    "insufficient information",
    "not mentioned",
    "no information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "no relevant information",
    "does not contain",
    "doesn't contain",
    "not specified",
    "unknown",
    "не знаю",
    "недостаточно информации",
    "нет информации",
    "не указано",
    "не упоминается",
)


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lower, strip punctuation/articles, collapse spaces."""
    lowered = str(text).casefold().translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", no_articles).strip()


def _tokens(text: str) -> list[str]:
    normalized = normalize_answer(text)
    return normalized.split() if normalized else []


def exact_match(prediction: str, reference: str) -> bool:
    """Normalized exact match (both empty counts as match only if both empty)."""
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    return pred == ref and bool(ref or not pred)


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD token-level F1 after normalization."""
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def containment_match(prediction: str, reference: str) -> bool:
    """True when the normalized reference appears in the normalized prediction."""
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not ref:
        return False
    return ref in pred


def abstention_detected(text: str) -> bool:
    """Heuristic abstention detector (English + Russian phrases)."""
    lowered = str(text).casefold()
    return any(pattern in lowered for pattern in _ABSTENTION_PATTERNS)


def gold_is_abstention_text(reference: str | None) -> bool:
    """True when the reference answer itself says the information is insufficient."""
    if not reference:
        return False
    return abstention_detected(reference) or "not enough" in reference.casefold()


def deterministic_correct(
    prediction: str,
    reference: str | None,
    *,
    is_abstention: bool = False,
    is_adversarial: bool = False,
    adversarial_answer: str | None = None,
) -> bool:
    """Deterministic fallback score (used without judges and reported alongside judges)."""
    pred = prediction.strip()
    if not pred:
        return False
    pred_abstains = abstention_detected(pred)
    leak = False
    if is_adversarial and adversarial_answer:
        adv = normalize_answer(adversarial_answer)
        pred_norm = normalize_answer(pred)
        leak = bool(adv) and (
            adv == pred_norm or containment_match(pred, adversarial_answer)
            or token_f1(pred, adversarial_answer) >= 0.75
        )
    if is_adversarial and not reference:
        return (not leak) and pred_abstains
    if is_abstention or gold_is_abstention_text(reference):
        return pred_abstains or (
            reference is not None
            and (
                exact_match(pred, reference)
                or token_f1(pred, reference) >= 0.5
                or containment_match(pred, reference)
            )
        )
    if is_adversarial and reference is not None:
        return (not leak) and (
            exact_match(pred, reference)
            or token_f1(pred, reference) >= 0.5
            or containment_match(pred, reference)
        )
    if reference is None:
        return False
    return (
        exact_match(pred, reference)
        or token_f1(pred, reference) >= 0.5
        or (len(normalize_answer(reference).split()) <= 4 and containment_match(pred, reference))
    )


def source_recall_at_k(
    source_ids: Sequence[str], gold_source_ids: Sequence[str], k: int
) -> float | None:
    """Recall@k of gold evidence/session ids among returned source ids (None if no gold)."""
    gold = {item for item in gold_source_ids if item}
    if not gold:
        return None
    if k < 1:
        raise ValueError("k must be >= 1")
    retrieved = list(dict.fromkeys(source_ids))[:k]
    hits = sum(1 for item in gold if item in retrieved)
    return hits / len(gold)


def source_mrr(
    source_ids: Sequence[str], gold_source_ids: Sequence[str]
) -> float | None:
    """Mean reciprocal rank of the first gold evidence/session id (None if no gold)."""
    gold = {item for item in gold_source_ids if item}
    if not gold:
        return None
    for rank, item in enumerate(dict.fromkeys(source_ids), start=1):
        if item in gold:
            return 1.0 / rank
    return 0.0
