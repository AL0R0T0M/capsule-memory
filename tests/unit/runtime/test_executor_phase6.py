"""Phase 6 executor tests: OutcomeDetector wiring (anchors YAML, heuristic fallback,
semantic outcome path, outcome_signal_source in turn_completed)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.status import Outcome
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.outcome_detector import (
    OutcomeDetector,
    load_outcome_anchors,
)

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
ANCHORS_PATH = Path(__file__).resolve().parents[3] / "config" / "outcome_anchors.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for record in caplog.records:
        try:
            data = json.loads(record.getMessage())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and data.get("event") == name:
            events.append(data)
    return events


def _settings(
    make_settings: Callable[..., Settings], *, seed: bool = True, **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "vocab_size": 32_000,
        "buffer_max_tokens": 10,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 1000.0,
        "router_top_k": 2,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
        "kv_checkpoints_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
        "outcome_anchors_path": ANCHORS_PATH,
    }
    params.update(overrides)
    settings = make_settings(**params)
    if seed:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _turn(executor: TurnExecutor, clock, text: str) -> Any:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


def test_executor_uses_outcome_detector_and_logs_outcome_signal_source(
    make_settings, fake_clock, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(make_settings)
    with TurnExecutor(settings, clock=fake_clock, session_id="p6") as executor:
        detector = executor.outcome_detector
        assert isinstance(detector, OutcomeDetector)
        anchors = load_outcome_anchors(ANCHORS_PATH)
        assert anchors is not None
        assert detector.anchors == anchors
        assert executor.tracker.outcome_detector is detector

        # turn 1: neutral text, rotates buffer -> draft C0 registered (not observed yet)
        out1 = _turn(executor, fake_clock, "как сварить борщ")
        c0 = out1.rotated_capsule_id
        assert c0 is not None
        assert executor.tracker.last_signal_source is None
        assert _events(caplog, "turn_completed")[-1]["outcome_signal_source"] is None

        # turn 2: "хорошо" is NOT in the heuristic keywords, but is a positive anchor:
        # hash embedding matches it exactly -> semantic confirmed; source is logged
        caplog.clear()
        out2 = _turn(executor, fake_clock, "хорошо")
        assert out2.rotated_capsule_id is not None  # draft C1 (not closed here)
        assert executor.tracker.last_signal_source == "semantic"
        completed2 = _events(caplog, "turn_completed")[-1]
        assert completed2["outcome_signal_source"] == "semantic"
        assert all(t.capsule_id != c0 for t in out2.finalized)

        # turn 3: neutral text -> C0 closes after 2 observed turns as confirmed
        caplog.clear()
        out3 = _turn(executor, fake_clock, "рецепт борща на четыре порции")
        closed = {t.capsule_id: t for t in out3.finalized}
        assert c0 in closed
        assert closed[c0].outcome is Outcome.CONFIRMED
        assert closed[c0].reason == "window_turns"
        assert executor.tracker.last_signal_source is None
        completed3 = _events(caplog, "turn_completed")[-1]
        assert completed3["outcome_signal_source"] is None

        # turn 4: heuristic keyword "спасибо" wins first (source heuristic)
        caplog.clear()
        _turn(executor, fake_clock, "спасибо, всё верно")
        assert executor.tracker.last_signal_source == "heuristic"
        assert _events(caplog, "turn_completed")[-1]["outcome_signal_source"] == "heuristic"


def test_executor_semantic_negative_anchor_closes_as_failed(
    make_settings, fake_clock, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(make_settings, outcome_window_turns=1)
    with TurnExecutor(settings, clock=fake_clock, session_id="p6-neg") as executor:
        # "заново" is a negative anchor but not in the heuristic keyword lists
        out1 = _turn(executor, fake_clock, "как сварить борщ")
        assert out1.rotated_capsule_id is not None
        caplog.clear()
        out2 = _turn(executor, fake_clock, "заново")
        closed = {t.capsule_id: t for t in out2.finalized}
        # draft from turn 1 saw 1 observed turn ("заново") -> failed
        turn2_draft = out2.rotated_capsule_id
        assert turn2_draft is not None
        # out1 draft closed only if it was registered before observe; here out1 draft is
        # observed on turn 2 with window_turns=1 and negative semantic signal
        assert closed[out1.rotated_capsule_id].outcome is Outcome.FAILED  # type: ignore[index]
        assert executor.tracker.last_signal_source == "semantic"
        assert _events(caplog, "turn_completed")[-1]["outcome_signal_source"] == "semantic"


def test_executor_missing_anchors_file_warns_and_heuristic_still_works(
    make_settings, fake_clock, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "no_anchors.yaml"
    settings = _settings(make_settings, outcome_anchors_path=missing)
    caplog.clear()
    with TurnExecutor(settings, clock=fake_clock, session_id="p6-missing") as executor:
        warnings = _events(caplog, "outcome_anchors_unavailable")
        assert len(warnings) == 1
        assert warnings[0]["path"] == str(missing)
        assert warnings[0]["min_score"] == 0.55
        assert warnings[0]["fallback"] == "heuristic"
        detector = executor.outcome_detector
        assert detector.anchors.positive == [] and detector.anchors.negative == []
        assert detector.anchors.min_score == 0.55
        # semantic path disabled (even exact anchor phrase), heuristic fallback works
        assert detector.detect_with_source("хорошо") == (None, None)
        assert detector.detect_with_source("спасибо") == ("confirmed", "heuristic")
        assert detector.detect_with_source("переделай") == ("failed", "heuristic")


def test_executor_malformed_anchors_file_fails_fast_and_closes_repository(
    make_settings, tmp_path: Path
) -> None:
    bad = tmp_path / "bad_anchors.yaml"
    bad.write_text("positive: [unclosed\n", encoding="utf-8")
    settings = _settings(make_settings, outcome_anchors_path=bad)
    with pytest.raises(ValueError, match="invalid YAML"):
        TurnExecutor(settings)
    # repository was closed on the failed constructor: it can be opened again cleanly
    with SqliteIndexRepository.from_settings(settings) as repository:
        assert repository.nsi_current_version() == 1


def test_executor_passes_custom_heuristic_keywords_to_outcome_detector(
    make_settings, fake_clock
) -> None:
    settings = _settings(
        make_settings,
        outcome_positive_keywords=("ура",),
        outcome_negative_keywords=("фу",),
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="p6-words") as executor:
        detector = executor.outcome_detector
        assert detector.detect_with_source("ура") == ("confirmed", "heuristic")
        assert detector.detect_with_source("фу") == ("failed", "heuristic")
        # "спасибо" is no longer a heuristic keyword, but it is a positive anchor:
        # on hash it still matches semantically
        assert detector.detect_with_source("спасибо") == ("confirmed", "semantic")
        _turn(executor, fake_clock, "ура")
        assert executor.tracker.last_signal_source == "heuristic"
