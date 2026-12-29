"""Phase 6 tests: anchor-based OutcomeDetector (heuristic first, semantic fallback,
negative priority, threshold, source tracking, YAML loader fail-fast)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from capsule_memory.config import Settings
from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    Embedder,
    EmbedderUnavailableError,
    FastEmbedder,
    HashEmbedder,
)
from capsule_memory.runtime.outcome_detector import (
    DEFAULT_OUTCOME_ANCHORS_PATH,
    DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN,
    DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE,
    OutcomeAnchors,
    OutcomeDetector,
    load_outcome_anchors,
    looks_like_question_or_request,
)

ANCHORS_PATH = Path(__file__).resolve().parents[3] / "config" / "outcome_anchors.yaml"


class _FakeEmbedder:
    """Explicit vector map; unknown texts fall back to a deterministic vector."""

    def __init__(
        self, dim: int = 2, vectors: dict[str, tuple[float, ...]] | None = None
    ) -> None:
        self._dim = dim
        self._vectors = dict(vectors) if vectors is not None else {}
        self.calls: list[str] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "fake"

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        if text in self._vectors:
            return self._vectors[text]
        idx = sum(ord(ch) for ch in text) % self._dim
        raw = [0.0] * self._dim
        raw[idx] = 1.0
        raw[(idx + 1) % self._dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


def _anchors(
    positive: list[str],
    negative: list[str],
    min_score: float = 0.55,
    *,
    min_margin: float = 0.05,
) -> OutcomeAnchors:
    return OutcomeAnchors(
        positive=positive,
        negative=negative,
        min_score=min_score,
        min_margin=min_margin,
    )


# --- heuristic first ----------------------------------------------------------------------


def test_heuristic_wins_and_semantic_query_is_not_called() -> None:
    # Every text maps to the same vector: semantic alone would be ambiguous, but the
    # heuristic (first path) must answer without embedding the query.
    embedder = _FakeEmbedder(dim=2, vectors={})
    detector = OutcomeDetector(embedder, _anchors(["good"], ["bad"]))
    calls_after_init = list(embedder.calls)
    assert calls_after_init == ["good", "bad"]  # anchors embedded once

    assert detector.detect_with_source("спасибо, всё верно") == ("confirmed", "heuristic")
    assert detector.last_source == "heuristic"
    assert detector.detect("переделай последний ответ") == "failed"
    assert detector.last_source == "heuristic"
    # negative keyword wins inside the heuristic too
    assert detector.detect("спасибо, но переделай") == "failed"
    assert embedder.calls == calls_after_init  # query was never embedded


def test_heuristic_none_falls_through_to_semantics() -> None:
    embedder = _FakeEmbedder(
        dim=2,
        vectors={
            "pos-anchor": (1.0, 0.0),
            "neg-anchor": (0.0, 1.0),
            "хорошо": (1.0, 0.0),
        },
    )
    detector = OutcomeDetector(embedder, _anchors(["pos-anchor"], ["neg-anchor"]))
    signal, source = detector.detect_with_source("хорошо")
    assert (signal, source) == ("confirmed", "semantic")
    assert embedder.calls[-1] == "хорошо"


# --- semantic path ------------------------------------------------------------------------


def test_semantic_positive_negative_margin_and_conflict() -> None:
    vectors = {
        "pos-anchor": (1.0, 0.0),
        "neg-anchor": (0.0, 1.0),
        "close positive": (0.98, 0.2),
        "close negative": (0.2, 0.98),
        "conflict": (1.0, 1.0),
        "negative-lead": (0.6, 0.8),
        "neutral": (0.7, 0.7),
    }
    embedder = _FakeEmbedder(dim=2, vectors=vectors)
    detector = OutcomeDetector(embedder, _anchors(["pos-anchor"], ["neg-anchor"], 0.55))
    assert embedder.calls == ["pos-anchor", "neg-anchor"]  # cached once at init

    assert detector.detect_with_source("close positive") == ("confirmed", "semantic")
    assert detector.last_source == "semantic"
    assert detector.detect_with_source("close negative") == ("failed", "semantic")
    assert detector.detect_with_source("negative-lead") == ("failed", "semantic")
    # 0.8.0: near-tie conflict -> uncertain (None), negative no longer silently wins by default.
    assert detector.detect_with_source("conflict") == (None, None)
    assert detector.last_source is None
    # Legacy tie behavior is preserved only when min_margin == 0: negative wins the tie.
    zero_margin = OutcomeDetector(
        embedder, _anchors(["pos-anchor"], ["neg-anchor"], 0.55, min_margin=0.0)
    )
    assert zero_margin.detect_with_source("conflict") == ("failed", "semantic")
    assert zero_margin.last_source == "semantic"
    # no anchor re-embedding on each detect; only the query text is embedded
    assert embedder.calls == [
        "pos-anchor",
        "neg-anchor",
        "close positive",
        "close negative",
        "negative-lead",
        "conflict",
        "pos-anchor",
        "neg-anchor",
        "conflict",
    ]

    # neutral is above min_score on both sides but fails the margin -> None
    assert detector.detect_with_source("neutral") == (None, None)
    # stricter threshold makes the same neutral-ish vector fall below min_score
    strict = OutcomeDetector(embedder, _anchors(["pos-anchor"], ["neg-anchor"], 0.9))
    assert strict.detect_with_source("neutral") == (None, None)
    assert strict.last_source is None


def test_semantic_margin_boundaries() -> None:
    vectors = {
        "pos-anchor": (1.0, 0.0),
        "neg-anchor": (0.0, 1.0),
        "borderline": (0.8, 0.77),  # cos pos ~0.72, neg ~0.69: diff < 0.05
        "clear positive": (1.0, 0.1),
        "clear negative": (0.1, 1.0),
        "positive with rival": (0.9, 0.6),  # cos pos ~0.83, neg ~0.55; diff ~0.28
    }
    embedder = _FakeEmbedder(dim=2, vectors=vectors)
    detector = OutcomeDetector(embedder, _anchors(["pos-anchor"], ["neg-anchor"], 0.55))
    assert detector.detect_with_source("borderline") == (None, None)
    assert detector.last_source is None
    assert detector.detect_with_source("clear positive") == ("confirmed", "semantic")
    assert detector.detect_with_source("clear negative") == ("failed", "semantic")

    # A larger explicit margin rejects a positive candidate that passes min_score and the
    # default 0.05 margin (diff ~0.28 < 0.5).
    strict_margin = OutcomeDetector(
        embedder, _anchors(["pos-anchor"], ["neg-anchor"], 0.55, min_margin=0.5)
    )
    assert strict_margin.detect_with_source("positive with rival") == (None, None)
    assert detector.detect_with_source("positive with rival") == ("confirmed", "semantic")


def test_semantic_min_score_boundary_and_one_sided_anchors() -> None:
    embedder = _FakeEmbedder(
        dim=2,
        vectors={
            "p": (1.0, 0.0),
            "p-slightly-off": (0.99, 0.141),
        },
    )
    positive_only = OutcomeDetector(embedder, _anchors(["p"], [], min_score=0.55))
    assert positive_only.detect_with_source("p") == ("confirmed", "semantic")
    assert positive_only.detect_with_source("p-slightly-off") == ("confirmed", "semantic")
    # no negative anchors: orthogonal query has no hit
    assert positive_only.detect_with_source("zzz-unmapped-orthogonal") == (None, None)

    exact = OutcomeDetector(embedder, _anchors(["p"], [], min_score=1.0))
    assert exact.detect_with_source("p") == ("confirmed", "semantic")
    assert exact.detect_with_source("p-slightly-off") == (None, None)

    negative_only = OutcomeDetector(embedder, _anchors([], ["p"], min_score=0.55))
    assert negative_only.detect_with_source("p") == ("failed", "semantic")

    # empty anchors: nothing to compare against
    empty_embedder = _FakeEmbedder(dim=2, vectors={"text": (1.0, 0.0)})
    empty = OutcomeDetector(empty_embedder, _anchors([], []))
    assert empty.detect_with_source("text") == (None, None)
    assert empty_embedder.calls == []  # neither anchors nor query embedded


@pytest.mark.parametrize(
    "text",
    [
        "как сварить борщ",
        "как дела?",
        "Как дела",
        "что нового?",
        "почему небо синее",
        "зачем это нужно",
        "где лежит ключ",
        "когда откроется магазин",
        "кто это сделал",
        "какой сегодня день",
        "какая погода",
        "какое решение",
        "какие планы",
        "сколько стоит борщ",
        "можно ли сварить борщ",
        "есть ли суп",
        "расскажи о погоде",
        "объясни, почему борщ — суп",
        "напиши письмо",
        "помоги с задачей",
        "покажи пример",
        "сделай это",
        "найди ошибку",
        "переведи текст",
        "посчитай сумму",
        "сравни варианты",
        "How do I cook borscht?",
        "How do I cook borscht",
        "what is capsule memory",
        "why does it work",
        "where is the file",
        "when is the meeting",
        "who made this",
        "which option is better",
        "can you help",
        "could you check",
        "is it ready",
        "are there updates",
        "do you know",
        "does it work",
        "did it happen",
        "will it rain",
        "would you like tea",
        "should we start",
        "tell me about weather",
        "explain this",
        "write a poem",
        "help me with code",
        "show me the result",
        "make a plan",
        "find the bug",
        "translate this text",
        "calculate the sum",
        "compare these options",
        "Полный вопрос без знака в конце?",
        "Что это",
    ],
)
def test_question_and_request_guard_blocks_semantic(text: str) -> None:
    assert looks_like_question_or_request(text) is True
    embedder = _FakeEmbedder(dim=2, vectors={"pos-anchor": (1.0, 0.0), "neg": (0.0, 1.0)})
    # Empty keyword lists isolate the guard from substring matches of the default heuristic.
    detector = OutcomeDetector(
        embedder,
        _anchors(["pos-anchor"], ["neg"]),
        positive_keywords=(),
        negative_keywords=(),
    )
    calls_after_init = list(embedder.calls)
    assert detector.detect_with_source(text) == (None, None)
    assert detector.last_source is None
    assert embedder.calls == calls_after_init  # guard runs before embedding the query


def test_question_guard_keeps_heuristic_priority() -> None:
    embedder = _FakeEmbedder(dim=2, vectors={"pos": (1.0, 0.0), "neg": (0.0, 1.0)})
    detector = OutcomeDetector(embedder, _anchors(["pos"], ["neg"]))
    calls_after_init = list(embedder.calls)

    # heuristic runs before the guard
    assert detector.detect_with_source("спасибо, всё верно?") == ("confirmed", "heuristic")
    assert detector.detect_with_source("спасибо, помоги с проектом") == (
        "confirmed",
        "heuristic",
    )
    assert detector.detect_with_source("переделай, как в прошлый раз") == (
        "failed",
        "heuristic",
    )
    assert detector.detect_with_source("напиши, что неверно") == ("failed", "heuristic")
    assert detector.last_source == "heuristic"
    assert embedder.calls == calls_after_init

    # heuristic silent -> guard wins even though the text is an imperative/request
    assert detector.detect_with_source("помоги с проектом") == (None, None)
    assert detector.detect_with_source("объясни, почему борщ — суп") == (None, None)
    assert detector.last_source is None
    assert embedder.calls == calls_after_init


def test_question_guard_applies_when_heuristic_disabled() -> None:
    embedder = _FakeEmbedder(
        dim=2,
        vectors={
            "pos": (1.0, 0.0),
            "neg": (0.0, 1.0),
            "хорошо": (1.0, 0.0),
            "как дела?": (1.0, 0.0),
        },
    )
    detector = OutcomeDetector(
        embedder, _anchors(["pos"], ["neg"]), fallback_to_heuristic=False
    )
    assert detector.detect_with_source("как дела?") == (None, None)
    assert detector.last_source is None
    assert detector.detect_with_source("хорошо") == ("confirmed", "semantic")


def test_guard_helper_and_non_question_texts() -> None:
    for text in ("", "   ", "хорошо", "заново", "спасибо", "ok", "great", "не так", "просто текст"):
        assert looks_like_question_or_request(text) is False
    assert looks_like_question_or_request("  Как дела?  ") is True
    assert looks_like_question_or_request("«Что нового?»") is True
    assert looks_like_question_or_request("？") is True
    with pytest.raises(ValueError, match="text must be a string"):
        looks_like_question_or_request(123)  # type: ignore[arg-type]


def test_fallback_disabled_uses_semantics_only() -> None:
    embedder = _FakeEmbedder(
        dim=3,
        vectors={
            "pos": (1.0, 0.0, 0.0),
            "neg": (0.0, 1.0, 0.0),
            "спасибо": (1.0, 0.0, 0.0),
            "переделай": (0.0, 0.0, 1.0),
        },
    )
    detector = OutcomeDetector(
        embedder, _anchors(["pos"], ["neg"]), fallback_to_heuristic=False
    )
    # "спасибо" would be positive by heuristic, but heuristic is disabled -> semantic
    assert detector.detect_with_source("спасибо") == ("confirmed", "semantic")
    # negative heuristic keyword ignored, orthogonal vector -> None
    assert detector.detect_with_source("переделай") == (None, None)


def test_embedder_none_is_heuristic_only() -> None:
    detector = OutcomeDetector(None, _anchors(["хорошо"], ["заново"]))
    assert detector.embedder is None
    assert detector.anchors.positive == ["хорошо"]
    assert detector.detect_with_source("спасибо") == ("confirmed", "heuristic")
    assert detector.detect_with_source("переделай") == ("failed", "heuristic")
    # anchor-only phrase cannot be detected without an embedder
    assert detector.detect_with_source("хорошо") == (None, None)
    assert detector.last_source is None
    assert detector.detect_with_source("заново") == (None, None)


def test_hash_backend_exact_anchor_is_reproducible() -> None:
    embedder = HashEmbedder(dim=64)
    assert isinstance(embedder, Embedder)
    detector = OutcomeDetector(
        embedder, _anchors(["хорошо", "отлично"], ["заново", "не так"], 0.55)
    )
    # "хорошо"/"отлично"/"заново" are not in the default heuristic keyword lists
    assert detector.detect_with_source("хорошо") == ("confirmed", "semantic")
    assert detector.detect_with_source("отлично") == ("confirmed", "semantic")
    assert detector.detect_with_source("заново") == ("failed", "semantic")
    assert detector.detect_with_source("не так") == ("failed", "semantic")
    # unrelated Russian text -> no anchor hit under hash (no random hit)
    assert detector.detect_with_source("как сварить борщ") == (None, None)
    # deterministic on repeat
    assert detector.detect_with_source("хорошо") == ("confirmed", "semantic")
    assert detector.last_source == "semantic"


@pytest.mark.slow
def test_fastembed_semantic_if_installed() -> None:
    pytest.importorskip("fastembed")
    anchors = load_outcome_anchors(ANCHORS_PATH)
    assert anchors is not None
    detector = OutcomeDetector(FastEmbedder(), anchors)
    # "perfect" is an anchor phrase but not in the default heuristic keyword lists
    assert detector.detect_with_source("perfect") == ("confirmed", "semantic")
    assert detector.detect_with_source("try again") == ("failed", "semantic")
    # Unrelated English text (short anchor phrases can otherwise score above min_score).
    assert detector.detect_with_source("How do I cook borscht?") == (None, None)


@pytest.mark.slow
def test_multilingual_fastembed_outcome_semantic_if_available() -> None:
    pytest.importorskip("fastembed")
    anchors = load_outcome_anchors(ANCHORS_PATH)
    assert anchors is not None
    try:
        embedder = FastEmbedder(model_name=MULTILINGUAL_FASTEMBED_MODEL)
    except EmbedderUnavailableError as exc:
        pytest.skip(f"multilingual fastembed model is unavailable: {exc}")
    detector = OutcomeDetector(embedder, anchors)
    # Exact anchor phrases not present in the heuristic keyword lists -> semantic path.
    assert detector.detect_with_source("хорошо") == ("confirmed", "semantic")
    assert detector.detect_with_source("заново") == ("failed", "semantic")
    assert detector.detect_with_source("спасибо") == ("confirmed", "heuristic")
    # 0.8.0 guard: questions/requests never reach the semantic path (no false positives).
    for text in ("как сварить борщ", "как дела?", "How do I cook borscht?", "расскажи о погоде"):
        assert detector.detect_with_source(text) == (None, None)


# --- validation ---------------------------------------------------------------------------


def test_detector_and_anchor_validation() -> None:
    for bad in (1.5, -1.5, float("nan")):
        with pytest.raises(ValidationError):
            OutcomeAnchors(positive=["a"], negative=["b"], min_score=bad)
    for bad_margin in (-0.1, -1.0, float("nan")):
        with pytest.raises(ValidationError):
            OutcomeAnchors(positive=["a"], negative=["b"], min_margin=bad_margin)
    for bad_phrase in ("", "   "):
        with pytest.raises(ValidationError):
            OutcomeAnchors(positive=[bad_phrase], negative=[], min_score=0.5)
    with pytest.raises(ValidationError):
        OutcomeAnchors(positive=[5], negative=[], min_score=0.5)  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        OutcomeAnchors(positive=["a"], extra_field="x")  # type: ignore[call-arg]

    anchors = _anchors(["a"], ["b"])
    with pytest.raises(ValueError, match="anchors"):
        OutcomeDetector(None, {"positive": ["a"]})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fallback_to_heuristic"):
        OutcomeDetector(None, anchors, fallback_to_heuristic="yes")  # type: ignore[arg-type]
    detector = OutcomeDetector(None, anchors)
    with pytest.raises(ValueError, match="text must be a string"):
        detector.detect(123)  # type: ignore[arg-type]


def test_default_anchors_yaml_and_settings_defaults() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.outcome_anchors_path == DEFAULT_OUTCOME_ANCHORS_PATH
    assert settings.outcome_semantic_min_score == DEFAULT_OUTCOME_SEMANTIC_MIN_SCORE == 0.55
    assert settings.outcome_semantic_min_margin == DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN == 0.05
    anchors = load_outcome_anchors(ANCHORS_PATH)
    assert anchors is not None
    assert anchors.min_score == 0.55
    assert anchors.min_margin == 0.05
    assert anchors.positive == [
        "да, верно",
        "спасибо",
        "правильно",
        "хорошо",
        "отлично",
        "то, что нужно",
        "yes, correct",
        "thanks",
        "perfect",
    ]
    assert anchors.negative == [
        "переделай",
        "не то",
        "неправильно",
        "неверно",
        "заново",
        "не так",
        "redo",
        "wrong",
        "try again",
    ]


def test_load_outcome_anchors_yaml_precedence_and_missing(tmp_path: Path) -> None:
    yaml_file = tmp_path / "anchors.yaml"
    yaml_file.write_text(
        "positive:\n  - хорошо\nnegative:\n  - заново\nmin_score: 0.8\nmin_margin: 0.2\n",
        encoding="utf-8",
    )
    loaded = load_outcome_anchors(
        yaml_file, default_min_score=0.4, default_min_margin=0.3
    )
    assert loaded is not None
    assert loaded.min_score == 0.8  # YAML min_score has priority over Settings default
    assert loaded.min_margin == 0.2  # YAML min_margin has priority over Settings default
    assert loaded.positive == ["хорошо"] and loaded.negative == ["заново"]

    no_min = tmp_path / "no_min.yaml"
    no_min.write_text("positive:\n  - хорошо\n", encoding="utf-8")
    loaded_default = load_outcome_anchors(
        no_min, default_min_score=0.42, default_min_margin=0.07
    )
    assert loaded_default is not None
    assert loaded_default.min_score == 0.42  # Settings default when YAML has no min_score
    assert loaded_default.min_margin == 0.07  # Settings default when YAML has no min_margin
    assert loaded_default.negative == []

    assert load_outcome_anchors(tmp_path / "missing.yaml") is None
    assert load_outcome_anchors(None) is None


@pytest.mark.parametrize(
    "content",
    [
        "positive: [unclosed",
        "- just\n- a list\n",
        "",
        "positive: not-a-list\n",
        "positive:\n  - ''\n",
        "positive:\n  - 123\n",
        "positive:\n  - ok\nunknown_key: 1\n",
        "positive:\n  - ok\nmin_score: 1.5\n",
        "positive:\n  - ok\nmin_score: nope\n",
        "positive:\n  - ok\nmin_score: true\n",
        "positive:\n  - ok\nmin_margin: -0.1\n",
        "positive:\n  - ok\nmin_margin: nope\n",
        "positive:\n  - ok\nmin_margin: true\n",
    ],
)
def test_load_outcome_anchors_invalid_yaml_fails_fast(tmp_path: Path, content: str) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_outcome_anchors(bad_file)


def test_load_outcome_anchors_unreadable_column_types(tmp_path: Path) -> None:
    # positive is a mapping instead of a list
    bad_file = tmp_path / "mapping.yaml"
    bad_file.write_text("positive:\n  key: value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lists of strings"):
        load_outcome_anchors(bad_file)
    # path is a directory -> OSError wrapped into ValueError
    directory = tmp_path / "dir.yaml"
    directory.mkdir()
    with pytest.raises((ValueError, IsADirectoryError)):
        load_outcome_anchors(directory)


def test_cosine_dimension_mismatch_raises() -> None:
    class _BrokenEmbedder:
        dim = 2
        model_name = "broken"

        def embed(self, text: str) -> tuple[float, ...]:
            return (1.0, 0.0) if text == "anchor" else (1.0, 0.0, 0.0)

    detector = OutcomeDetector(
        _BrokenEmbedder(), _anchors(["anchor"], [])  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        detector.detect("query")


# --- OutcomeTracker integration (Phase 6) ------------------------------------------------


def _tracker(detector: OutcomeDetector | None, *, window_turns: int = 1) -> Any:
    from datetime import UTC, datetime

    from capsule_memory.config import DEFAULT_NEGATIVE_KEYWORDS, DEFAULT_POSITIVE_KEYWORDS
    from capsule_memory.runtime.outcome import OutcomeTracker

    return OutcomeTracker(
        window_turns=window_turns,
        window_seconds=100.0,
        positive_keywords=DEFAULT_POSITIVE_KEYWORDS,
        negative_keywords=DEFAULT_NEGATIVE_KEYWORDS,
        clock=lambda: datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
        outcome_detector=detector,
    )


def test_tracker_without_detector_keeps_heuristic_behavior() -> None:
    from capsule_memory.runtime.outcome import Signal

    tracker = _tracker(None)
    assert tracker.outcome_detector is None
    assert tracker.signal_for("спасибо") is Signal.POSITIVE
    assert tracker.last_signal_source == "heuristic"
    assert tracker.signal_for("переделай") is Signal.NEGATIVE
    assert tracker.last_signal_source == "heuristic"
    assert tracker.signal_for("совершенно нейтрально") is None
    assert tracker.last_signal_source is None


def test_tracker_with_semantic_detector_maps_signals_and_source() -> None:
    from datetime import UTC, datetime

    from capsule_memory.core.status import Outcome
    from capsule_memory.runtime.outcome import Signal

    vectors = {
        "good-anchor": (1.0, 0.0),
        "bad-anchor": (0.0, 1.0),
        "semantic good": (1.0, 0.0),
        "semantic bad": (0.0, 1.0),
        "neutral": (0.0, 0.0),
        "conflict": (1.0, 1.0),
    }
    embedder = _FakeEmbedder(dim=2, vectors=vectors)
    detector = OutcomeDetector(embedder, _anchors(["good-anchor"], ["bad-anchor"], 0.55))
    tracker = _tracker(detector)
    assert tracker.outcome_detector is detector
    assert tracker.signal_for("semantic good") is Signal.POSITIVE
    assert tracker.last_signal_source == "semantic"
    assert tracker.signal_for("semantic bad") is Signal.NEGATIVE
    assert tracker.last_signal_source == "semantic"
    assert tracker.signal_for("neutral") is None
    assert tracker.last_signal_source is None
    # near-tie conflict: both anchors above threshold but margin < 0.05 -> uncertain
    assert tracker.signal_for("conflict") is None
    assert tracker.last_signal_source is None
    # heuristic still wins first and reports its source
    assert tracker.signal_for("спасибо") is Signal.POSITIVE
    assert tracker.last_signal_source == "heuristic"

    # window finalization uses the mapped semantic signals
    created = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    tracker.register_draft(UUID(int=7), created_at=created)
    transitions = tracker.observe("semantic bad", now=created)
    assert len(transitions) == 1
    assert transitions[0].outcome is Outcome.FAILED
    assert transitions[0].reason == "window_turns"
    assert tracker.last_signal_source == "semantic"

    tracker.register_draft(UUID(int=8), created_at=created)
    transitions_none = tracker.observe("neutral", now=created)
    assert len(transitions_none) == 1
    assert transitions_none[0].outcome is Outcome.INFERRED
    assert tracker.last_signal_source is None


def test_tracker_with_embedder_none_detector_and_no_file_is_heuristic_only() -> None:
    from capsule_memory.runtime.outcome import Signal

    detector = OutcomeDetector(None, _anchors(["хорошо"], ["заново"]))
    tracker = _tracker(detector)
    assert tracker.signal_for("спасибо") is Signal.POSITIVE
    assert tracker.last_signal_source == "heuristic"
    assert tracker.signal_for("переделай") is Signal.NEGATIVE
    assert tracker.last_signal_source == "heuristic"
    # no embedder: even exact anchor phrases stay undetected -> inferred/unknown by window
    assert tracker.signal_for("хорошо") is None
    assert tracker.last_signal_source is None
    assert tracker.signal_for("заново") is None
    assert tracker.last_signal_source is None
