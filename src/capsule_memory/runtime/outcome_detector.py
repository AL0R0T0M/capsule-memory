"""Anchor-based semantic outcome detector with heuristic fallback (Phase 6, 0.8.0).

``OutcomeDetector.detect(text)`` checks the Phase 1-2 keyword heuristic first (negative
wins), then a question/request guard, and only then cosine similarity between the text
embedding and cached anchor embeddings from ``config/outcome_anchors.yaml``. The semantic
decision is margin-based: the winning side must reach ``min_score`` AND lead the other
side by at least ``min_margin``; otherwise the result is ``None`` (uncertain). Negative
wins an exact tie only when ``min_margin == 0``. The winning path is tracked as
``outcome_signal_source``: ``"heuristic"``, ``"semantic"`` or ``None``.

The anchors are embedded once in ``__init__``. Without an embedder (or without anchors /
file) only the heuristic path works. A missing anchors file is handled by the caller
(warning + heuristic only); a malformed YAML file raises ``ValueError`` (fail fast).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from capsule_memory.config import (
    DEFAULT_NEGATIVE_KEYWORDS,
    DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN,
    DEFAULT_POSITIVE_KEYWORDS,
)
from capsule_memory.core.embedding import Embedder
from capsule_memory.runtime.outcome import Signal, detect_signal

OutcomeSignal = Literal["confirmed", "failed"]
SignalSource = Literal["heuristic", "semantic"] | None

DEFAULT_OUTCOME_ANCHORS_PATH = Path("config/outcome_anchors.yaml")
DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE = 0.55

# Guard lists (heuristic, deliberately simple; RU + EN). A text that looks like a question
# or a new request is not an outcome signal: semantic path returns None after the heuristic
# had its chance. TODO(Post-prototype): make these lists configurable in YAML and calibrate
# them (together with min_margin/min_score) per model and domain.
QUESTION_START_WORDS: frozenset[str] = frozenset(
    {
        # Russian question words
        "как",
        "что",
        "почему",
        "зачем",
        "где",
        "когда",
        "кто",
        "какой",
        "какая",
        "какое",
        "какие",
        "сколько",
        # Russian request imperatives
        "расскажи",
        "объясни",
        "напиши",
        "помоги",
        "покажи",
        "сделай",
        "найди",
        "переведи",
        "посчитай",
        "сравни",
        # English question words
        "how",
        "what",
        "why",
        "where",
        "when",
        "who",
        "which",
        "can",
        "could",
        "is",
        "are",
        "do",
        "does",
        "did",
        "will",
        "would",
        "should",
        # English request imperatives
        "tell",
        "explain",
        "write",
        "help",
        "show",
        "make",
        "find",
        "translate",
        "calculate",
        "compare",
    }
)
QUESTION_PREFIXES: tuple[str, ...] = ("можно ли", "есть ли")
_FIRST_WORD_RE = re.compile(r"^[^\w-]*([\w-]+)", re.UNICODE)
_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(
        r"^[^\w-]*" + r"\s+".join(re.escape(part) for part in prefix.split()) + r"(?:\W|$)",
        re.UNICODE,
    )
    for prefix in QUESTION_PREFIXES
)
_QUESTION_ENDINGS: tuple[str, ...] = ("?", "？")


def looks_like_question_or_request(text: str) -> bool:
    """True when text looks like a question or a new request (RU + EN heuristic guard)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith(_QUESTION_ENDINGS):
        return True
    normalized = stripped.casefold()
    if any(pattern.match(normalized) for pattern in _PREFIX_PATTERNS):
        return True
    first = _FIRST_WORD_RE.match(normalized)
    return first is not None and first.group(1) in QUESTION_START_WORDS


class OutcomeAnchors(BaseModel):
    """Anchor phrases for the semantic outcome detector (loaded from YAML or built)."""

    model_config = ConfigDict(extra="forbid")

    positive: list[str] = Field(default_factory=list)
    negative: list[str] = Field(default_factory=list)
    min_score: float = Field(default=DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE, ge=-1.0, le=1.0)
    min_margin: float = Field(default=DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN, ge=0.0)

    @field_validator("positive", "negative")
    @classmethod
    def _valid_phrases(cls, value: list[str]) -> list[str]:
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("anchor phrases must be non-empty strings")
        return value


def load_outcome_anchors(
    path: Path | str | None,
    *,
    default_min_score: float = DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE,
    default_min_margin: float = DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN,
) -> OutcomeAnchors | None:
    """Load ``OutcomeAnchors`` from YAML; ``None`` if the file does not exist.

    YAML ``min_score`` / ``min_margin`` take precedence over the corresponding settings
    defaults; unknown keys, wrong types, a non-mapping document or invalid values raise
    ``ValueError`` (fail fast, no silent fallback).
    """
    if path is None:
        return None
    file = Path(path)
    if not file.exists():
        return None
    try:
        raw_text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read outcome anchors file {file}: {exc}") from exc
    try:
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in outcome anchors file {file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"outcome anchors file {file} must contain a YAML mapping")
    unknown_keys = set(data) - {"positive", "negative", "min_score", "min_margin"}
    if unknown_keys:
        raise ValueError(
            f"outcome anchors file {file}: unknown keys {sorted(unknown_keys)}"
        )
    positive = data.get("positive", [])
    negative = data.get("negative", [])
    if not isinstance(positive, list) or not isinstance(negative, list):
        raise ValueError(
            f"outcome anchors file {file}: positive and negative must be lists of strings"
        )
    min_score = data.get("min_score", default_min_score)
    if isinstance(min_score, bool) or not isinstance(min_score, int | float):
        raise ValueError(f"outcome anchors file {file}: min_score must be a number")
    min_margin = data.get("min_margin", default_min_margin)
    if isinstance(min_margin, bool) or not isinstance(min_margin, int | float):
        raise ValueError(f"outcome anchors file {file}: min_margin must be a number")
    try:
        return OutcomeAnchors(
            positive=positive,
            negative=negative,
            min_score=float(min_score),
            min_margin=float(min_margin),
        )
    except ValidationError as exc:
        raise ValueError(f"invalid outcome anchors in {file}: {exc}") from exc


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(
            f"embedding dimension mismatch: query {len(left)}, anchor {len(right)}"
        )
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


class OutcomeDetector:
    """Heuristic-first, guarded, margin-based anchor semantic outcome detector.

    ``detect(text) -> "confirmed" | "failed" | None``. With
    ``fallback_to_heuristic=True`` (default) :func:`detect_signal` is checked first using
    ``positive_keywords``/``negative_keywords`` (negative wins). If the heuristic is
    silent (or disabled) and an embedder + anchors are available, questions/requests are
    guarded to ``None`` and otherwise cosine similarity against the cached anchor
    embeddings is used. Semantic decisions are margin-based: the winning side must reach
    ``min_score`` and lead the other side by at least ``min_margin``; near-ties return
    ``None`` (a false outcome is worse than a miss because outcomes drive prefetch and
    capsule metadata). A negative anchor wins an exact tie only when ``min_margin == 0``.
    """

    def __init__(
        self,
        embedder: Embedder | None,
        anchors: OutcomeAnchors,
        *,
        fallback_to_heuristic: bool = True,
        positive_keywords: Sequence[str] = DEFAULT_POSITIVE_KEYWORDS,
        negative_keywords: Sequence[str] = DEFAULT_NEGATIVE_KEYWORDS,
    ) -> None:
        if not isinstance(anchors, OutcomeAnchors):
            raise ValueError("anchors must be an OutcomeAnchors instance")
        if not isinstance(fallback_to_heuristic, bool):
            raise ValueError("fallback_to_heuristic must be a bool")
        self._embedder = embedder
        self._anchors = anchors
        self._fallback_to_heuristic = fallback_to_heuristic
        self._positive_keywords = tuple(positive_keywords)
        self._negative_keywords = tuple(negative_keywords)
        self._last_source: SignalSource = None
        # Anchor embeddings are computed once (lazy import of embedder model already done).
        if embedder is not None:
            self._positive_vectors: tuple[tuple[float, ...], ...] = tuple(
                embedder.embed(text) for text in anchors.positive
            )
            self._negative_vectors: tuple[tuple[float, ...], ...] = tuple(
                embedder.embed(text) for text in anchors.negative
            )
        else:
            self._positive_vectors = ()
            self._negative_vectors = ()

    @property
    def anchors(self) -> OutcomeAnchors:
        """Anchor configuration used by the detector."""
        return self._anchors

    @property
    def embedder(self) -> Embedder | None:
        """Text embedder used for the semantic path (``None`` disables it)."""
        return self._embedder

    @property
    def last_source(self) -> SignalSource:
        """Path that produced the most recent ``detect`` result (``None`` = no signal)."""
        return self._last_source

    def detect(self, text: str) -> OutcomeSignal | None:
        """Return the detected outcome signal (``"confirmed"``/``"failed"``) or ``None``."""
        signal, _source = self.detect_with_source(text)
        return signal

    def detect_with_source(self, text: str) -> tuple[OutcomeSignal | None, SignalSource]:
        """Like :meth:`detect`, also returning the winning path for observability."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if self._fallback_to_heuristic:
            heuristic = detect_signal(
                text,
                positive=self._positive_keywords,
                negative=self._negative_keywords,
            )
            if heuristic is Signal.NEGATIVE:
                self._last_source = "heuristic"
                return "failed", "heuristic"
            if heuristic is Signal.POSITIVE:
                self._last_source = "heuristic"
                return "confirmed", "heuristic"
        if (
            self._embedder is None
            or not text.strip()
            or (not self._positive_vectors and not self._negative_vectors)
        ):
            self._last_source = None
            return None, None
        if looks_like_question_or_request(text):
            self._last_source = None
            return None, None
        query = self._embedder.embed(text)
        pos_score = max(
            (_cosine(query, vector) for vector in self._positive_vectors), default=None
        )
        neg_score = max(
            (_cosine(query, vector) for vector in self._negative_vectors), default=None
        )
        if pos_score is None and neg_score is None:  # pragma: no cover - guarded above
            self._last_source = None
            return None, None
        # A missing side is treated as -1.0 (cosine range [-1, 1]).
        pos_value = pos_score if pos_score is not None else -1.0
        neg_value = neg_score if neg_score is not None else -1.0
        min_score = self._anchors.min_score
        margin = self._anchors.min_margin
        pos_ok = pos_score is not None and pos_score >= min_score and (
            pos_score - neg_value >= margin
        )
        neg_ok = neg_score is not None and neg_score >= min_score and (
            neg_score - pos_value >= margin
        )
        # Negative wins an exact tie only when margin == 0 (both sides pass the checks).
        neg_wins_tie = pos_score is None or (neg_score is not None and neg_score >= pos_score)
        if neg_ok and (not pos_ok or neg_wins_tie):
            self._last_source = "semantic"
            return "failed", "semantic"
        if pos_ok:
            self._last_source = "semantic"
            return "confirmed", "semantic"
        self._last_source = None
        return None, None
