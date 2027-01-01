"""Tests for OutcomeTracker and the keyword signal detector."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.status import Outcome
from capsule_memory.runtime.outcome import (
    OutcomeTracker,
    Signal,
    detect_signal,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
POSITIVE = ("да", "верно", "спасибо", "yes")
NEGATIVE = ("нет", "неверно", "переделай", "wrong")


def make_tracker(clock, *, turns: int = 3, seconds: float = 300.0) -> OutcomeTracker:
    return OutcomeTracker(
        window_turns=turns,
        window_seconds=seconds,
        positive_keywords=POSITIVE,
        negative_keywords=NEGATIVE,
        clock=clock,
    )


# --- signal detector --------------------------------------------------------------------


def test_detect_signal_positive_negative_and_none() -> None:
    assert detect_signal("Да, это верно", positive=POSITIVE, negative=NEGATIVE) is Signal.POSITIVE
    assert detect_signal("СПАСИБО!", positive=POSITIVE, negative=NEGATIVE) is Signal.POSITIVE
    assert detect_signal("нет, переделай", positive=POSITIVE, negative=NEGATIVE) is Signal.NEGATIVE
    assert detect_signal("ок, продолжай", positive=POSITIVE, negative=NEGATIVE) is None
    assert detect_signal("", positive=POSITIVE, negative=NEGATIVE) is None


def test_detect_signal_negative_has_priority() -> None:
    # "неверно" contains "верно", but negative wins
    assert detect_signal("неверно", positive=POSITIVE, negative=NEGATIVE) is Signal.NEGATIVE
    assert (
        detect_signal("спасибо, но переделай", positive=POSITIVE, negative=NEGATIVE)
        is Signal.NEGATIVE
    )


def test_detect_signal_is_substring_based_and_crude() -> None:
    # Documents the known crudeness of the keyword heuristic; the anchor-based semantic
    # detector (runtime/outcome_detector.py) is tested separately.
    assert detect_signal("удача", positive=POSITIVE, negative=NEGATIVE) is Signal.POSITIVE


# --- tracker validation -----------------------------------------------------------------


def test_tracker_constructor_validation(fake_clock) -> None:
    with pytest.raises(ValueError, match="window_turns"):
        make_tracker(fake_clock, turns=0)
    with pytest.raises(ValueError, match="window_seconds"):
        make_tracker(fake_clock, seconds=0.0)
    with pytest.raises(ValueError, match="positive_keywords"):
        OutcomeTracker(
            window_turns=1,
            window_seconds=1.0,
            positive_keywords=(),
            negative_keywords=NEGATIVE,
            clock=fake_clock,
        )
    with pytest.raises(ValueError, match="negative_keywords"):
        OutcomeTracker(
            window_turns=1,
            window_seconds=1.0,
            positive_keywords=POSITIVE,
            negative_keywords=("нет", " "),
            clock=fake_clock,
        )
    tracker = make_tracker(fake_clock)
    assert tracker.window_turns == 3
    assert tracker.window_seconds == 300.0
    assert len(tracker) == 0
    assert tracker.open_drafts() == ()
    assert tracker.signal_for("да") is Signal.POSITIVE


def test_register_draft_validation(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    capsule_id = uuid7()
    tracker.register_draft(capsule_id)
    assert tracker.open_drafts() == (capsule_id,)
    assert tracker.observations_for(capsule_id) == 0
    with pytest.raises(ValueError, match="already registered"):
        tracker.register_draft(capsule_id)
    with pytest.raises(ValueError, match="timezone-aware"):
        tracker.register_draft(uuid7(), created_at=datetime(2026, 1, 1, 12, 0, 0))
    assert len(tracker) == 1


# --- turn window ------------------------------------------------------------------------


def test_window_closes_after_three_turns_with_positive_signal(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)

    assert tracker.observe("расскажи подробнее") == []
    assert tracker.observe("а пример?") == []
    assert tracker.observations_for(draft) == 2
    assert draft in tracker.open_drafts()

    transitions = tracker.observe("спасибо, теперь понятно")  # 3rd turn, positive
    assert len(transitions) == 1
    assert transitions[0].capsule_id == draft
    assert transitions[0].outcome is Outcome.CONFIRMED
    assert transitions[0].reason == "window_turns"
    assert tracker.open_drafts() == ()
    assert tracker.tick() == []  # finalized once, never again
    assert tracker.observe("да") == []


def test_inferred_requires_observations_only(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)
    for _ in range(3):
        transitions = tracker.observe("продолжай")
    assert [t.outcome for t in transitions] == [Outcome.INFERRED]
    assert transitions[0].reason == "window_turns"


def test_positive_signal_confirms(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)
    assert tracker.observe("Да, верно") == []
    assert tracker.observe("ещё вопрос") == []
    transitions = tracker.observe("ок")
    assert [(t.outcome, t.reason) for t in transitions] == [(Outcome.CONFIRMED, "window_turns")]


def test_failed_wins_over_confirmed_regardless_of_order(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    first = uuid7()
    tracker.register_draft(first)
    assert tracker.observe("спасибо, но переделай") == []  # both signals in one turn
    assert tracker.observe("да") == []
    transitions = tracker.observe("верно")
    assert [t.outcome for t in transitions] == [Outcome.FAILED]

    second = uuid7()
    tracker.register_draft(second)
    assert tracker.observe("да, спасибо") == []
    assert tracker.observe("нет") == []
    transitions = tracker.observe("ладно")
    assert [t.outcome for t in transitions] == [Outcome.FAILED]


def test_window_turns_parameter_is_honoured(fake_clock) -> None:
    tracker = make_tracker(fake_clock, turns=1, seconds=100.0)
    draft = uuid7()
    tracker.register_draft(draft)
    transitions = tracker.observe("верно")
    assert [(t.outcome, t.reason) for t in transitions] == [
        (Outcome.CONFIRMED, "window_turns")
    ]


# --- time window ------------------------------------------------------------------------


def test_window_closes_by_time_with_no_observations_as_unknown(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)
    fake_clock.advance(299.0)
    assert tracker.tick() == []
    fake_clock.advance(1.0)  # exactly at the 300s boundary
    transitions = tracker.tick()
    assert [(t.capsule_id, t.outcome, t.reason) for t in transitions] == [
        (draft, Outcome.UNKNOWN, "window_seconds")
    ]
    assert tracker.open_drafts() == ()


def test_turn_after_time_expiry_is_not_an_observation(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)
    fake_clock.advance(301.0)
    transitions = tracker.observe("да, спасибо")
    assert [(t.outcome, t.reason) for t in transitions] == [
        (Outcome.UNKNOWN, "window_seconds")
    ]
    assert tracker.open_drafts() == ()


def test_window_closes_by_time_with_observations_as_inferred(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft)
    fake_clock.advance(100.0)
    assert tracker.observe("продолжай") == []
    fake_clock.advance(250.0)  # total 350 >= 300, only 1 of 3 turns observed
    transitions = tracker.tick()
    assert [(t.outcome, t.reason) for t in transitions] == [
        (Outcome.INFERRED, "window_seconds")
    ]


def test_time_window_hit_inside_observe(fake_clock) -> None:
    tracker = make_tracker(fake_clock, turns=5, seconds=10.0)
    draft = uuid7()
    tracker.register_draft(draft)
    fake_clock.advance(5.0)
    assert tracker.observe("ок") == []  # 1 observation
    fake_clock.advance(6.0)  # 11s elapsed
    transitions = tracker.observe("ок")
    assert [(t.outcome, t.reason) for t in transitions] == [
        (Outcome.INFERRED, "window_seconds")
    ]
    assert tracker.open_drafts() == ()


def test_mixed_windows_expire_independently(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    old = uuid7()
    tracker.register_draft(old)
    fake_clock.advance(200.0)
    fresh = uuid7()
    tracker.register_draft(fresh)
    fake_clock.advance(150.0)  # old: 350s -> expired; fresh: 150s -> open
    transitions = tracker.observe("да")
    assert [(t.capsule_id, t.outcome, t.reason) for t in transitions] == [
        (old, Outcome.UNKNOWN, "window_seconds")
    ]
    assert tracker.open_drafts() == (fresh,)
    assert tracker.observations_for(fresh) == 1
    # fresh got a positive signal and keeps its window open until turn 3
    fake_clock.advance(100.0)  # fresh: 250s < 300
    assert tracker.observe("ок") == []
    fake_clock.advance(100.0)  # fresh: 350s >= 300
    transitions = tracker.observe("ок")
    assert [(t.capsule_id, t.outcome, t.reason) for t in transitions] == [
        (fresh, Outcome.CONFIRMED, "window_seconds")
    ]


def test_tick_uses_injected_clock_and_explicit_now_overrides(fake_clock) -> None:
    tracker = make_tracker(fake_clock)
    draft = uuid7()
    tracker.register_draft(draft, created_at=T0)
    assert tracker.tick(now=T0 + timedelta(seconds=10)) == []
    transitions = tracker.tick(now=T0 + timedelta(seconds=300))
    assert [t.outcome for t in transitions] == [Outcome.UNKNOWN]

    second = uuid7()
    tracker.register_draft(second)  # created_at from clock (still T0)
    fake_clock.advance(300.0)
    assert [t.outcome for t in tracker.tick()] == [Outcome.UNKNOWN]


def test_finalized_outcome_is_immutable(fake_clock) -> None:
    tracker = make_tracker(fake_clock, turns=1, seconds=100.0)
    draft = uuid7()
    tracker.register_draft(draft)
    transitions = tracker.observe("ок")
    assert [t.outcome for t in transitions] == [Outcome.INFERRED]
    # A late correction is just a new turn and a new draft, never a mutation of the old one.
    assert tracker.observe("всё-таки неверно") == []
    assert tracker.tick() == []
    assert len(tracker) == 0
