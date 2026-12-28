"""Anchor-based semantic outcome detector with heuristic fallback (Phase 6).

``OutcomeDetector.detect(text)`` checks the Phase 1-2 keyword heuristic first (negative
wins), then falls back to cosine similarity between the text embedding and cached anchor
embeddings from ``config/outcome_anchors.yaml``. Negative wins conflicts/tie;
``min_score`` is the similarity threshold. The winning path is tracked as
``outcome_signal_source``: ``"heuristic"``, ``"semantic"`` or ``None``.

The anchors are embedded once in ``__init__``. Without an embedder (or without anchors /
file) only the heuristic path works. A missing anchors file is handled by the caller
(warning + heuristic only); a malformed YAML file raises ``ValueError`` (fail fast).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from capsule_memory.config import DEFAULT_NEGATIVE_KEYWORDS, DEFAULT_POSITIVE_KEYWORDS
from capsule_memory.core.embedding import Embedder
from capsule_memory.runtime.outcome import Signal, detect_signal

OutcomeSignal = Literal["confirmed", "failed"]
SignalSource = Literal["heuristic", "semantic"] | None

DEFAULT_OUTCOME_ANCHORS_PATH = Path("config/outcome_anchors.yaml")
DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE = 0.55


class OutcomeAnchors(BaseModel):
    """Anchor phrases for the semantic outcome detector (loaded from YAML or built)."""

    model_config = ConfigDict(extra="forbid")

    positive: list[str] = Field(default_factory=list)
    negative: list[str] = Field(default_factory=list)
    min_score: float = Field(default=DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE, ge=-1.0, le=1.0)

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
) -> OutcomeAnchors | None:
    """Load ``OutcomeAnchors`` from YAML; ``None`` if the file does not exist.

    YAML ``min_score`` takes precedence over ``default_min_score`` (``Settings``);
    unknown keys, wrong types, a non-mapping document or invalid values raise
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
    unknown_keys = set(data) - {"positive", "negative", "min_score"}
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
    try:
        return OutcomeAnchors(
            positive=positive,
            negative=negative,
            min_score=float(min_score),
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
    """Heuristic-first anchor-based semantic outcome detector.

    ``detect(text) -> "confirmed" | "failed" | None``. With
    ``fallback_to_heuristic=True`` (default) :func:`detect_signal` is checked first using
    ``positive_keywords``/``negative_keywords`` (negative wins); when it returns no signal
    and an embedder is available, cosine similarity against the cached anchor embeddings
    is used. Both a positive and negative anchor above ``min_score`` on the same text
    resolve to ``"failed"`` (negative wins, consistent with the heuristic).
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
        query = self._embedder.embed(text)
        pos_score = max(
            (_cosine(query, vector) for vector in self._positive_vectors), default=None
        )
        neg_score = max(
            (_cosine(query, vector) for vector in self._negative_vectors), default=None
        )
        candidates = [score for score in (pos_score, neg_score) if score is not None]
        top_score = max(candidates) if candidates else None
        if top_score is None or top_score < self._anchors.min_score:
            self._last_source = None
            return None, None
        if neg_score is not None and (pos_score is None or neg_score >= pos_score):
            self._last_source = "semantic"
            return "failed", "semantic"
        self._last_source = "semantic"
        return "confirmed", "semantic"
