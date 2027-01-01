"""Outcome-aware routing tests (issue #28): opt-in failed filter + confirmed/inferred tie-break."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.status import Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
QUERY = "outcome routing test query"


def _settings(
    make_settings: Callable[..., Settings],
    *,
    outcome_aware_routing: bool | None = None,
    router_top_k: int = 3,
) -> Settings:
    overrides: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 8,
        "vocab_size": 200,
        "zstd_dict_path": None,
        "buffer_max_tokens": 10_000,
        "slice_fallback_tokens": 64,
        "prefetch_enabled": False,
        "kv_checkpoints_enabled": False,
        "router_top_k": router_top_k,
    }
    if outcome_aware_routing is not None:
        overrides["outcome_aware_routing"] = outcome_aware_routing
    settings = make_settings(**overrides)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _put_capsule(executor: TurnExecutor, capsule: Capsule) -> None:
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)


def test_outcome_aware_routing_defaults_false_and_keeps_old_behavior(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings, router_top_k=1)
    assert settings.outcome_aware_routing is False
    with TurnExecutor(settings, clock=fake_clock, session_id="legacy") as executor:
        failed = capsule_factory(
            session_id="legacy",
            seq=0,
            summary=QUERY,
            outcome=Outcome.FAILED,
        )
        _put_capsule(executor, failed)
        output = executor.execute(TurnInput(QUERY))
        # Default False preserves the historical routing: failed can still be selected.
        assert [item.capsule_id for item in output.routed] == [failed.capsule_id]


def test_outcome_aware_routing_excludes_failed_from_history_and_ann(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings, outcome_aware_routing=True, router_top_k=3)
    with TurnExecutor(settings, clock=fake_clock, session_id="aware") as executor:
        failed = capsule_factory(
            session_id="aware",
            seq=0,
            summary=QUERY,
            outcome=Outcome.FAILED,
        )
        _put_capsule(executor, failed)
        output = executor.execute(TurnInput(QUERY))
        assert output.routed == ()


def test_outcome_aware_routing_excludes_failed_semantic_knn_neighbor(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings, outcome_aware_routing=True, router_top_k=2)
    with TurnExecutor(settings, clock=fake_clock, session_id="aware-knn") as executor:
        anchor = capsule_factory(
            session_id="anchor",
            seq=0,
            summary=QUERY,
            outcome=Outcome.CONFIRMED,
        )
        failed = capsule_factory(
            session_id="failed-neighbor",
            seq=0,
            summary="unrelated failed neighbor",
            outcome=Outcome.FAILED,
        )
        good = capsule_factory(
            session_id="good-neighbor",
            seq=0,
            summary="unrelated good neighbor",
            outcome=Outcome.CONFIRMED,
        )
        for capsule in (anchor, failed, good):
            _put_capsule(executor, capsule)
        # Deterministic SEMANTIC_KNN: anchor -> failed (high), anchor -> good (lower).
        for edge in executor.repository.list_edges(
            src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN
        ):
            executor.repository.remove_edge(
                str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN
            )
        executor.repository.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(failed.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEMANTIC_KNN,
            weight=0.99,
        )
        executor.repository.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(good.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEMANTIC_KNN,
            weight=0.10,
        )
        output = executor.execute(TurnInput(QUERY))
        routed = {item.capsule_id for item in output.routed}
        assert failed.capsule_id not in routed
        assert anchor.capsule_id in routed


@pytest.mark.parametrize("preferred_outcome", [Outcome.CONFIRMED, Outcome.INFERRED])
def test_outcome_aware_routing_prefers_confirmed_or_inferred_on_equal_score(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    preferred_outcome: Outcome,
) -> None:
    settings = _settings(make_settings, outcome_aware_routing=True, router_top_k=1)
    with TurnExecutor(settings, clock=fake_clock, session_id="fresh") as executor:
        draft = capsule_factory(
            session_id="draft-session",
            seq=0,
            summary=QUERY,
            outcome=Outcome.DRAFT,
        )
        preferred = capsule_factory(
            session_id="preferred-session",
            seq=0,
            summary=QUERY,
            outcome=preferred_outcome,
        )
        _put_capsule(executor, draft)
        _put_capsule(executor, preferred)
        output = executor.execute(TurnInput(QUERY))
        assert [item.capsule_id for item in output.routed] == [preferred.capsule_id]


def test_outcome_aware_routing_does_not_let_lower_score_confirmed_beat_draft(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings, outcome_aware_routing=True, router_top_k=1)
    with TurnExecutor(settings, clock=fake_clock, session_id="fresh") as executor:
        # Exact query summary (score 1.0) vs partial overlap with much lower score.
        draft = capsule_factory(
            session_id="draft-exact",
            seq=0,
            summary=QUERY,
            outcome=Outcome.DRAFT,
        )
        weaker_confirmed = capsule_factory(
            session_id="confirmed-partial",
            seq=0,
            summary="outcome routing",
            outcome=Outcome.CONFIRMED,
        )
        _put_capsule(executor, draft)
        _put_capsule(executor, weaker_confirmed)
        output = executor.execute(TurnInput(QUERY))
        assert [item.capsule_id for item in output.routed] == [draft.capsule_id]
