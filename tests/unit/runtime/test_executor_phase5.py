"""Phase 5 executor tests: FakeEncoder text embedder vs hash token space (fastembed-like
backend keeps hash slice selection working), semantic routing in the turn pipeline
(``TurnOutput.routing_source``, capsule meta), and ``prefetch_skip_outcomes`` filtering."""

from __future__ import annotations

import json
import logging
import sys
import types
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import (
    FastEmbedder,
    HashEmbedder,
    embed_tokens,
    hash_tokens,
)
from capsule_memory.core.status import Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import (
    FakeEncoder,
    SliceSelection,
    TurnExecutor,
    TurnInput,
)
from capsule_memory.runtime.prefetch import Prefetcher

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
QUERY = "уникальный запрос про борщ"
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


def _p5_settings(
    make_settings: Callable[..., Settings], *, seed: bool = True, **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "vocab_size": 32_000,
        "buffer_max_tokens": 10_000,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
        "prefetch_min_score": 0.5,
        "prefetch_semantic_top_k": 2,
        "kv_checkpoints_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
    }
    params.update(overrides)
    settings = make_settings(**params)
    if seed:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _put_capsule(executor: TurnExecutor, capsule: Capsule) -> Path:
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return path


def _turn(executor: TurnExecutor, clock, text: str = QUERY) -> Any:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


class _SyncHarness:
    """Executor + synchronous prefetcher sharing one PrefetchCache."""

    def __init__(self, settings: Settings, clock, session_id: str = "p5") -> None:
        self.settings = settings
        self.cache = PrefetchCache(
            settings.prefetch_cache_max_bytes, clock=lambda: clock().timestamp()
        )
        self.prefetch_repo = SqliteIndexRepository.from_settings(settings)
        self.prefetcher = Prefetcher.from_settings(
            self.prefetch_repo, self.cache, settings, sync=True, clock=lambda: 0.0
        )
        self.executor = TurnExecutor(
            settings,
            clock=clock,
            session_id=session_id,
            prefetcher=self.prefetcher,
            prefetch_cache=self.cache,
        )

    def close(self) -> None:
        self.executor.close()
        self.prefetcher.close()
        self.prefetch_repo.close()


# --- FakeEncoder: text embedder vs hash token space --------------------------------------


class _TinyEmbedder:
    def __init__(self, dim: int = 3, *, model_name: str = "fake") -> None:
        self._dim = dim
        self._model_name = model_name
        self.calls: list[str] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return (1.0, *([0.0] * (self._dim - 1)))


def test_fake_encoder_defaults_to_hash_embedder() -> None:
    encoder = FakeEncoder(vocab_size=500, embedding_dim=8)
    assert isinstance(encoder.embedder, HashEmbedder)
    assert encoder.embedder.dim == 8
    assert encoder.embedding_dim == 8
    vector = encoder.embed("капсульная память")
    assert isinstance(vector, list) and len(vector) == 8
    # hash backend: embed == embed_tokens(encode(text)) (Phase 1-4 compatibility)
    assert encoder.embed_tokens(encoder.encode("капсульная память")) == pytest.approx(vector)


def test_fake_encoder_custom_embedder_is_text_space_embed_tokens_stays_hash() -> None:
    embedder = _TinyEmbedder(dim=3)
    encoder = FakeEncoder(vocab_size=500, embedding_dim=8, embedder=embedder)
    assert encoder.embedder is embedder
    assert encoder.embedding_dim == 8
    vector = encoder.embed("текст")
    assert isinstance(vector, list)
    assert vector == [1.0, 0.0, 0.0]
    assert embedder.calls == ["текст"]
    # embed_tokens ignores the text embedder and stays in the 8-dim hash space
    tokens = encoder.encode("текст")
    hash_vector = encoder.embed_tokens(tokens)
    assert len(hash_vector) == 8
    assert hash_vector == pytest.approx(embed_tokens(tokens, 8))
    assert len(vector) != len(hash_vector)


# --- fastembed-like backend: text space for capsules, hash space for slices --------------


class _FixedFastEmbedding:
    """Fake fastembed.TextEmbedding: every text -> the same 4-dim vector."""

    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs

    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        for _text in texts:
            yield [1.0, 0.0, 0.0, 0.0]


def test_executor_with_fastembed_backend_keeps_hash_slice_selection(
    make_settings, fake_clock, capsule_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = _FixedFastEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)

    query_ann = "запрос для точного среза"
    query_other = "другой запрос без совпадения срезов"
    vocab = 500
    chunk_tokens = tuple(hash_tokens(query_ann, vocab_size=vocab))
    settings = _p5_settings(
        make_settings,
        embed_backend="fastembed",
        fastembed_model="fake/model",
        embedding_dim=8,
        vocab_size=vocab,
        router_top_k=1,
        slice_top_k=1,
        slice_fallback_tokens=16,
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="p5") as executor:
        # repository owns the FastEmbedder (text dim 4); FakeEncoder shares it
        assert isinstance(executor.repository.embedder, FastEmbedder)
        assert executor.repository.embedder.dim == 4
        assert executor.encoder.embedder is executor.repository.embedder
        assert executor.encoder.embedding_dim == 8
        assert executor.encoder.embed("anything") == [1.0, 0.0, 0.0, 0.0]

        capsule = capsule_factory(
            session_id="seed",
            seq=0,
            summary="alpha summary",
            chunks=(
                Chunk(
                    chunk_id=0,
                    token_range=TokenRange(0, len(chunk_tokens)),
                    tokens=chunk_tokens,
                ),
            ),
        )
        _put_capsule(executor, capsule)
        # two vector spaces in SQLite: capsule in text space (4), chunk in hash space (8)
        row = executor.repository.get_capsule(capsule.capsule_id)
        assert row is not None and len(row.embedding) == 4 * 4
        chunks = executor.repository.store.list_chunks(capsule.capsule_id)
        assert [len(chunk.embedding or b"") for chunk in chunks] == [8 * 4]

        # Turn 1: the text space routes to the capsule (all texts share the fake vector);
        # the hash-space slice query matches chunk 0 -> ANN_CHUNK (no dim mixing)
        out1 = _turn(executor, fake_clock, query_ann)
        assert [c.capsule_id for c in out1.routed] == [capsule.capsule_id]
        assert out1.slice_uses
        use1 = out1.slice_uses[0]
        assert use1.selection is SliceSelection.ANN_CHUNK
        assert use1.chunk_id == 0
        assert use1.score == pytest.approx(1.0, abs=1e-6)
        assert use1.slice_range == TokenRange(0, len(chunk_tokens))
        assert out1.cache_misses == 1 and out1.cache_hits == 0

        # Turn 2: same routed capsule, but the hash tokens differ -> fallback tail works
        out2 = _turn(executor, fake_clock, query_other)
        assert [c.capsule_id for c in out2.routed] == [capsule.capsule_id]
        use2 = out2.slice_uses[0]
        assert use2.selection is SliceSelection.FALLBACK_TAIL
        assert use2.chunk_id is None and use2.score is None
        assert use2.slice_range == TokenRange(0, len(chunk_tokens))


# --- semantic routing through the executor ------------------------------------------------


def test_executor_routing_source_semantic_explicit_agent_none_and_capsule_meta(
    make_settings, fake_clock, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _p5_settings(make_settings, buffer_max_tokens=10, router_top_k=2)
    with TurnExecutor(settings, clock=fake_clock, session_id="p5") as executor:
        review = executor.adapter_bank.create(name="code-reviewer", role="code-review")
        other = executor.adapter_bank.create(name="other-helper", role="helper")
        agent_adapter = executor.adapter_bank.create(
            name="agent-helper", role="role", agent_ids=("code-agent",)
        )

        # 1. semantic: exact hash match of the adapter text -> routing_source="semantic"
        caplog.clear()
        out1 = _turn(executor, fake_clock, "code-reviewer code-review")
        assert out1.routing_source == "semantic"
        assert out1.applied_adapters == (str(review.adapter_id),)
        assert out1.rotated_capsule_id is not None
        row1 = executor.repository.get_capsule(out1.rotated_capsule_id)
        assert row1 is not None
        assert row1.adapter_ids == (str(review.adapter_id),)
        assert row1.agent_id is None
        assert executor.repository.get_adapter(review.adapter_id).access_count == 1  # type: ignore[union-attr]
        completed = _events(caplog, "turn_completed")
        assert completed[-1]["routing_source"] == "semantic"
        assert completed[-1]["adapter_source"] == "semantic"
        assert completed[-1]["adapters"] == [str(review.adapter_id)]
        applied = _events(caplog, "adapter_applied")
        assert applied[-1]["source"] == "semantic"
        routing = _events(caplog, "adapter_routing")
        assert routing[-1]["source"] == "semantic"
        assert routing[-1]["scores"] == [pytest.approx(1.0, abs=1e-5)]

        # 2. explicit wins over semantic; agent_id is still validated and stored as meta
        caplog.clear()
        fake_clock.advance(1.0)
        out2 = executor.execute(
            TurnInput(
                "code-reviewer code-review",
                adapter_ids=(str(other.adapter_id),),
                agent_id="code-agent",
            )
        )
        assert out2.routing_source == "explicit"
        assert out2.applied_adapters == (str(other.adapter_id),)
        assert out2.rotated_capsule_id is not None
        row2 = executor.repository.get_capsule(out2.rotated_capsule_id)
        assert row2 is not None
        assert row2.adapter_ids == (str(other.adapter_id),)
        assert row2.agent_id == "code-agent"
        assert _events(caplog, "turn_completed")[-1]["routing_source"] == "explicit"
        assert _events(caplog, "adapter_routing")[-1]["source"] == "explicit"

        # 3. agent wins over semantic (text is semantic-matchable, agent has its own adapter)
        caplog.clear()
        fake_clock.advance(1.0)
        out3 = executor.execute(
            TurnInput("code-reviewer code-review", agent_id="code-agent")
        )
        assert out3.routing_source == "agent"
        assert out3.applied_adapters == (str(agent_adapter.adapter_id),)
        assert out3.rotated_capsule_id is not None
        row3 = executor.repository.get_capsule(out3.rotated_capsule_id)
        assert row3 is not None
        assert row3.adapter_ids == (str(agent_adapter.adapter_id),)
        assert row3.agent_id == "code-agent"
        assert _events(caplog, "turn_completed")[-1]["routing_source"] == "agent"

        # 4. none: unrelated text -> no semantic hits, warning, no adapters
        caplog.clear()
        out4 = _turn(executor, fake_clock, "совершенно посторонний запрос про борщ")
        assert out4.routing_source == "none"
        assert out4.applied_adapters == ()
        assert out4.rotated_capsule_id is not None
        row4 = executor.repository.get_capsule(out4.rotated_capsule_id)
        assert row4 is not None
        assert row4.adapter_ids == ()
        assert row4.agent_id is None
        assert _events(caplog, "semantic_routing_no_hits")
        assert _events(caplog, "turn_completed")[-1]["routing_source"] == "none"


# --- prefetch_skip_outcomes ---------------------------------------------------------------


def _build_outcome_scenario(
    executor: TurnExecutor,
    capsule_factory: Callable[..., Capsule],
    *,
    anchor_outcome: Outcome = Outcome.FAILED,
) -> dict[str, Any]:
    repo = executor.repository
    anchor = capsule_factory(session_id="p5", seq=0, summary=QUERY, outcome=anchor_outcome)
    _put_capsule(executor, anchor)
    seq_failed = capsule_factory(
        session_id="n1", seq=0, summary="seq failed", outcome=Outcome.FAILED
    )
    k_failed1 = capsule_factory(
        session_id="n2", seq=0, summary="k failed one", outcome=Outcome.FAILED
    )
    k_good1 = capsule_factory(
        session_id="n3", seq=0, summary="k good one", outcome=Outcome.DRAFT
    )
    k_failed2 = capsule_factory(
        session_id="n4", seq=0, summary="k failed two", outcome=Outcome.FAILED
    )
    k_good2 = capsule_factory(
        session_id="n5", seq=0, summary="k good two", outcome=Outcome.DRAFT
    )
    for capsule in (seq_failed, k_failed1, k_good1, k_failed2, k_good2):
        _put_capsule(executor, capsule)
    for edge in repo.list_edges(src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN):
        repo.remove_edge(str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN)
    for dst, weight in (
        (k_failed1.capsule_id, 0.99),
        (k_good1.capsule_id, 0.95),
        (k_failed2.capsule_id, 0.90),
        (k_good2.capsule_id, 0.85),
    ):
        repo.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(dst),
            NodeType.CAPSULE,
            EdgeKind.SEMANTIC_KNN,
            weight=weight,
        )
    repo.add_edge(
        str(anchor.capsule_id),
        NodeType.CAPSULE,
        str(seq_failed.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.SEQ_NEXT,
    )
    return {
        "anchor": anchor,
        "seq_failed": seq_failed,
        "k_failed1": k_failed1,
        "k_good1": k_good1,
        "k_failed2": k_failed2,
        "k_good2": k_good2,
    }


def test_prefetch_skip_outcomes_filters_targets_before_top_k_and_logs(
    make_settings,
    fake_clock,
    capsule_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _p5_settings(
        make_settings,
        router_top_k=1,
        prefetch_skip_outcomes=("failed",),
    )
    harness = _SyncHarness(settings, fake_clock)
    try:
        executor = harness.executor
        c = _build_outcome_scenario(executor, capsule_factory, anchor_outcome=Outcome.FAILED)
        caplog.clear()
        out = _turn(executor, fake_clock)
        assert [item.capsule_id for item in out.routed] == [c["anchor"].capsule_id]
        # the anchor itself is not filtered by outcome: its failed neighbours are skipped,
        # and the KNN top-k (2) is filled with good1 + good2 AFTER skipping failed1/failed2
        assert out.prefetched == (c["k_good1"].capsule_id, c["k_good2"].capsule_id)
        assert harness.cache.keys() == [
            c["k_good1"].capsule_id,
            c["k_good2"].capsule_id,
        ]
        for name in ("seq_failed", "k_failed1", "k_failed2", "anchor"):
            assert c[name].capsule_id not in harness.cache
        stats = harness.prefetcher.stats()
        assert (stats.scheduled, stats.completed, stats.failed) == (2, 2, 0)

        requested = _events(caplog, "prefetch_requested")
        assert len(requested) == 1
        assert requested[0]["candidates"] == 2
        assert requested[0]["scheduled"] == [
            str(c["k_good1"].capsule_id),
            str(c["k_good2"].capsule_id),
        ]
        # three distinct targets skipped by outcome: seq_failed, k_failed1, k_failed2
        assert requested[0]["skipped_by_outcome"] == 3
    finally:
        harness.close()


def test_prefetch_skip_outcomes_empty_keeps_phase4_behavior(
    make_settings,
    fake_clock,
    capsule_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _p5_settings(
        make_settings,
        router_top_k=1,
        prefetch_semantic_top_k=2,
        prefetch_skip_outcomes=(),
    )
    harness = _SyncHarness(settings, fake_clock)
    try:
        executor = harness.executor
        c = _build_outcome_scenario(executor, capsule_factory)
        caplog.clear()
        out = _turn(executor, fake_clock)
        # Phase 4 behavior: SEQ_NEXT first, then the two highest-weight KNN targets,
        # regardless of their outcome (failed capsules are prefetched too)
        assert out.prefetched == (
            c["seq_failed"].capsule_id,
            c["k_failed1"].capsule_id,
            c["k_good1"].capsule_id,
        )
        requested = _events(caplog, "prefetch_requested")
        assert len(requested) == 1
        assert requested[0]["candidates"] == 3
        assert requested[0]["skipped_by_outcome"] == 0
    finally:
        harness.close()


def test_prefetch_all_targets_skipped_by_outcome_logs_zero_candidates(
    make_settings,
    fake_clock,
    capsule_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _p5_settings(
        make_settings,
        router_top_k=1,
        prefetch_semantic_top_k=1,
        prefetch_skip_outcomes=("failed", "unknown"),
    )
    harness = _SyncHarness(settings, fake_clock)
    try:
        executor = harness.executor
        repo = executor.repository
        anchor = capsule_factory(session_id="p5", seq=0, summary=QUERY)
        _put_capsule(executor, anchor)
        failed = capsule_factory(
            session_id="n1", seq=0, summary="only failed", outcome=Outcome.FAILED
        )
        unknown = capsule_factory(
            session_id="n2", seq=0, summary="only unknown", outcome=Outcome.UNKNOWN
        )
        _put_capsule(executor, failed)
        _put_capsule(executor, unknown)
        for edge in repo.list_edges(src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN):
            repo.remove_edge(str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN)
        repo.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(failed.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEMANTIC_KNN,
            weight=0.9,
        )
        repo.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(unknown.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEQ_NEXT,
        )
        caplog.clear()
        out = _turn(executor, fake_clock)
        assert out.prefetched == ()
        assert len(harness.cache) == 0
        assert harness.prefetcher.stats().scheduled == 0
        requested = _events(caplog, "prefetch_requested")
        assert len(requested) == 1
        assert requested[0]["candidates"] == 0
        assert requested[0]["scheduled"] == []
        assert requested[0]["skipped_by_outcome"] == 2
    finally:
        harness.close()
