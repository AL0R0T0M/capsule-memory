"""OutcomeTracker: observation window for draft capsules and immutable finalization.

Window closes on whichever comes first:
* ``window_turns`` subsequent user turns have been observed, or
* ``window_seconds`` elapsed since the draft was registered.

Until then the capsule stays ``draft``. At close:
* any negative/rework signal in the window -> ``failed`` (has priority over positive);
* else any positive signal -> ``confirmed``;
* else at least one observed user turn -> ``inferred``;
* else (no turns observed at all) -> ``unknown``.

Phase 6: an optional :class:`~capsule_memory.runtime.outcome_detector.OutcomeDetector`
(heuristic first, anchor-based semantic fallback) can replace the plain heuristic
``detect_signal`` call; without a detector the Phase 1-2 heuristic behavior is unchanged.
``last_signal_source`` exposes which path produced the last signal
(``"heuristic"``/``"semantic"``/``None``) for logs/demo.

Closed outcomes are final; a late "actually that was wrong" is a new turn and a new draft.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

from capsule_memory.core.status import Outcome

if TYPE_CHECKING:
    from capsule_memory.runtime.outcome_detector import OutcomeDetector, SignalSource


class Signal(StrEnum):
    """User feedback signal detected in a turn."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


def detect_signal(
    text: str, *, positive: Sequence[str], negative: Sequence[str]
) -> Signal | None:
    """Heuristic keyword detector: case-insensitive substring match, negative wins.

    Phase 6 keeps this as the fast first path and fallback of :class:`OutcomeDetector`;
    the semantic anchor detector is an additional path (not a replacement).
    TODO(Post-prototype): richer LLM judgment beyond keyword/anchor phrase matching.
    """
    lowered = text.casefold()
    if any(keyword.casefold() in lowered for keyword in negative):
        return Signal.NEGATIVE
    if any(keyword.casefold() in lowered for keyword in positive):
        return Signal.POSITIVE
    return None


@dataclass(frozen=True, slots=True)
class OutcomeTransition:
    """Finalization of one draft capsule."""

    capsule_id: UUID
    outcome: Outcome
    reason: str  # "window_turns" | "window_seconds"


@dataclass(slots=True)
class _Window:
    capsule_id: UUID
    created_at: datetime
    turns_observed: int = 0
    positive: bool = False
    negative: bool = False


class OutcomeTracker:
    """Tracks draft capsules through their observation window."""

    def __init__(
        self,
        *,
        window_turns: int,
        window_seconds: float,
        positive_keywords: Sequence[str],
        negative_keywords: Sequence[str],
        clock: Callable[[], datetime],
        outcome_detector: OutcomeDetector | None = None,
    ) -> None:
        if window_turns < 1:
            raise ValueError(f"window_turns must be >= 1, got {window_turns}")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds}")
        for name, keywords in (
            ("positive_keywords", positive_keywords),
            ("negative_keywords", negative_keywords),
        ):
            if not keywords:
                raise ValueError(f"{name} must not be empty")
            if any(not keyword.strip() for keyword in keywords):
                raise ValueError(f"{name} must contain only non-empty strings")
        self._window_turns = window_turns
        self._window_seconds = window_seconds
        self._positive = tuple(positive_keywords)
        self._negative = tuple(negative_keywords)
        self._clock = clock
        self._outcome_detector = outcome_detector
        self._last_signal_source: SignalSource = None
        self._windows: dict[UUID, _Window] = {}

    @property
    def window_turns(self) -> int:
        """Turn-based window size."""
        return self._window_turns

    @property
    def window_seconds(self) -> float:
        """Time-based window size."""
        return self._window_seconds

    @property
    def outcome_detector(self) -> OutcomeDetector | None:
        """Optional semantic/heuristic detector (``None`` = plain heuristic only)."""
        return self._outcome_detector

    @property
    def last_signal_source(self) -> SignalSource:
        """Winning path of the most recent ``signal_for`` call (observability)."""
        return self._last_signal_source

    def __len__(self) -> int:
        return len(self._windows)

    def open_drafts(self) -> tuple[UUID, ...]:
        """Ids of capsules whose window is still open, in registration order."""
        return tuple(self._windows)

    def signal_for(self, text: str) -> Signal | None:
        """Detect a feedback signal in a user turn."""
        if self._outcome_detector is None:
            signal = detect_signal(text, positive=self._positive, negative=self._negative)
            self._last_signal_source = "heuristic" if signal is not None else None
            return signal
        detected, source = self._outcome_detector.detect_with_source(text)
        self._last_signal_source = source
        if detected == "failed":
            return Signal.NEGATIVE
        if detected == "confirmed":
            return Signal.POSITIVE
        return None

    def observations_for(self, capsule_id: UUID) -> int:
        """How many user turns were observed for an open draft."""
        return self._windows[capsule_id].turns_observed

    def register_draft(self, capsule_id: UUID, *, created_at: datetime | None = None) -> None:
        """Start the observation window for a freshly created draft capsule."""
        if capsule_id in self._windows:
            raise ValueError(f"draft {capsule_id} is already registered")
        created = created_at if created_at is not None else self._clock()
        if created.tzinfo is None or created.utcoffset() is None:
            raise ValueError("created_at must be a timezone-aware datetime")
        self._windows[capsule_id] = _Window(capsule_id=capsule_id, created_at=created)

    def tick(self, *, now: datetime | None = None) -> list[OutcomeTransition]:
        """Close windows expired by time (without counting a new observation)."""
        moment = now if now is not None else self._clock()
        transitions: list[OutcomeTransition] = []
        for window in list(self._windows.values()):
            reason = self._closing_reason(window, moment)
            if reason is not None:
                transitions.append(self._finalize(window, reason))
        return transitions

    def observe(self, text: str, *, now: datetime | None = None) -> list[OutcomeTransition]:
        """Process one user turn: expire old windows, then count this turn as an observation."""
        moment = now if now is not None else self._clock()
        # Windows already expired by time must not count this turn as an observation.
        transitions = self.tick(now=moment)
        signal = self.signal_for(text)
        for window in list(self._windows.values()):
            window.turns_observed += 1
            if signal is Signal.NEGATIVE:
                window.negative = True
            elif signal is Signal.POSITIVE:
                window.positive = True
            reason = self._closing_reason(window, moment)
            if reason is not None:
                transitions.append(self._finalize(window, reason))
        return transitions

    def _closing_reason(self, window: _Window, now: datetime) -> str | None:
        if window.turns_observed >= self._window_turns:
            return "window_turns"
        elapsed = (now - window.created_at).total_seconds()
        if elapsed >= self._window_seconds:
            return "window_seconds"
        return None

    def _finalize(self, window: _Window, reason: str) -> OutcomeTransition:
        del self._windows[window.capsule_id]
        if window.negative:
            outcome = Outcome.FAILED
        elif window.positive:
            outcome = Outcome.CONFIRMED
        elif window.turns_observed >= 1:
            outcome = Outcome.INFERRED
        else:
            outcome = Outcome.UNKNOWN
        return OutcomeTransition(capsule_id=window.capsule_id, outcome=outcome, reason=reason)
