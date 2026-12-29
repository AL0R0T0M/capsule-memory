"""End-to-end Phase 6 scenario (real SQLite / capsule files / zstd).

Covers: transitive strict delete (A <- B <- C active -> error listing B and C; archive
cascades only direct B, C stays active); embedding rebuild after a backend/dim change
(warnings on open, rebuild via repository --all equivalent, ANN rebuilt, second run
no-op); anchor-based semantic outcome detector through TurnExecutor on hash.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.adapter import make_adapter
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.embedding import embed_tokens
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcTransitionError
from capsule_memory.index.repository import (
    EmbeddingRebuildReport,
    SqliteIndexRepository,
    decode_embedding,
)
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput, TurnOutput
from capsule_memory.runtime.outcome_detector import OutcomeDetector, load_outcome_anchors

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
ANCHORS_PATH = Path(__file__).resolve().parents[2] / "config" / "outcome_anchors.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Any:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


def _settings(
    make_settings: Callable[..., Settings],
    *,
    data_dir: Path,
    seed: bool = True,
    **overrides: Any,
) -> Settings:
    params: dict[str, Any] = {
        "data_dir": data_dir,
        "ann_backend": "brute",
        "embedding_dim": 8,
        "buffer_max_tokens": 10,
        "cache_capacity_bytes": 100_000,
        "outcome_window_turns": 1,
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


def _prov(source_id: UUID) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source_id, slice_range=TokenRange(0, 2), reason="ann_chunk"
    )


def _turn(executor: TurnExecutor, clock, text: str) -> TurnOutput:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


def test_phase6_strict_transitive_and_rebuild_scenario(
    tmp_path: Path,
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(make_settings, data_dir=tmp_path / "data")
    writer = CapsuleWriter.from_dict_path(settings.zstd_dict_path)

    # --- A <- B <- C, all active ------------------------------------------------------
    a = capsule_factory(session_id="p6-a", seq=0, summary="capsule a")
    b = capsule_factory(
        session_id="p6-b", seq=0, summary="capsule b", provenance_edges=(_prov(a.capsule_id),)
    )
    c = capsule_factory(
        session_id="p6-c", seq=0, summary="capsule c", provenance_edges=(_prov(b.capsule_id),)
    )
    paths: dict[UUID, Path] = {}
    with SqliteIndexRepository.from_settings(settings) as repository:
        for capsule in (a, b, c):
            path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer.write(capsule, path)
            repository.create_capsule(capsule, file_path=path)
            paths[capsule.capsule_id] = path
        adapter = make_adapter(
            name="code-helper",
            role="role",
            rank=2,
            alpha=4.0,
            d_model=3,
            created_at=T0,
            nsi_version=1,
        )
        repository.create_adapter(adapter, file_path=tmp_path / "code-helper.adpt")
        gc = GarbageCollector.from_settings(repository, settings, clock=fake_clock)
        caplog.clear()

        # strict checks the whole transitive chain -> error lists B and C (all live)
        with pytest.raises(GcTransitionError, match="strict") as strict_exc:
            gc.delete_capsule(a.capsule_id, cascade="strict")
        message = str(strict_exc.value)
        assert str(b.capsule_id) in message and str(c.capsule_id) in message
        assert repository.get_capsule(a.capsule_id) is not None
        blocked = _events(caplog, "gc_delete_strict_blocked")
        assert len(blocked) == 1
        assert blocked[0]["count"] == 2

        # dangling stays direct-only: only B is reported, C is not checked
        with pytest.raises(GcTransitionError, match="live PROVENANCE") as dangling_exc:
            gc.delete_capsule(a.capsule_id, cascade="dangling")
        assert str(b.capsule_id) in str(dangling_exc.value)
        assert str(c.capsule_id) not in str(dangling_exc.value)
        assert repository.get_capsule(a.capsule_id) is not None

        # archive deletes A and archives only direct B; C stays active
        archived = gc.delete_capsule(a.capsule_id, cascade="archive")
        assert archived == (b.capsule_id,)
        assert repository.get_capsule(a.capsule_id) is None
        assert not paths[a.capsule_id].exists()
        assert paths[b.capsule_id].exists() and paths[c.capsule_id].exists()
        b_row = repository.get_capsule(b.capsule_id)
        c_row = repository.get_capsule(c.capsule_id)
        assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
        assert c_row is not None and c_row.content_status is ContentStatus.ACTIVE
        dangling_c = repository.dangling_provenance(c.capsule_id)
        assert [
            (e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling_c
        ] == [(b.capsule_id, True, ContentStatus.ARCHIVED)]
        old_chunk_lengths = [
            len(chunk.embedding or b"")
            for row in (b_row, c_row)
            for chunk in repository.store.list_chunks(row.capsule_id)
        ]
        assert old_chunk_lengths == [8 * 4, 8 * 4, 8 * 4, 8 * 4]

    # --- embedding rebuild after changing embedding_dim (backend/dim change) -----------
    new_settings = settings.model_copy(update={"embedding_dim": 16})
    caplog.clear()
    with SqliteIndexRepository.from_settings(new_settings) as repository:
        # startup warnings (no auto-recompute for capsules/chunks; adapters auto-healed)
        capsule_warn = _events(caplog, "capsule_embeddings_dim_mismatch")
        chunk_warn = _events(caplog, "chunk_embeddings_dim_mismatch")
        assert capsule_warn and capsule_warn[0]["count"] == 2
        assert capsule_warn[0]["expected"] == 16
        assert chunk_warn and chunk_warn[0]["count"] == 4
        assert chunk_warn[0]["expected"] == 16
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is True
        assert repository.find_similar("capsule c", 5) == []
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 16), 5) == []
        adapter_row = repository.get_adapter(adapter.adapter_id)
        assert adapter_row is not None and adapter_row.embedding is not None
        assert len(adapter_row.embedding) == 16 * 4  # auto-healed on open (Phase 5)

        report = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report == EmbeddingRebuildReport(
            capsules_rebuilt=2, chunks_rebuilt=4, adapters_rebuilt=0
        )
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False

        b_after = repository.get_capsule(b.capsule_id)
        c_after = repository.get_capsule(c.capsule_id)
        assert b_after is not None and c_after is not None
        assert len(b_after.embedding) == 16 * 4 and len(c_after.embedding) == 16 * 4
        assert decode_embedding(c_after.embedding, 16) == pytest.approx(
            list(repository.embedder.embed("capsule c"))
        )
        chunks_c = repository.store.list_chunks(c.capsule_id)
        assert [len(chunk.embedding or b"") for chunk in chunks_c] == [16 * 4, 16 * 4]
        assert decode_embedding(chunks_c[0].embedding or b"", 16) == pytest.approx(
            embed_tokens((1, 2, 3), 16), abs=1e-6
        )
        adapter_after = repository.get_adapter(adapter.adapter_id)
        assert adapter_after is not None and adapter_after.embedding is not None
        assert len(adapter_after.embedding) == 16 * 4

        # ANN indexes were rebuilt: active C found by capsule ANN, chunks and adapter too
        hits = repository.find_similar("capsule c", 5)
        assert [hit.capsule_id for hit in hits] == [c.capsule_id]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        chunk_hits = repository.find_similar_chunks(embed_tokens((1, 2, 3), 16), 5)
        assert chunk_hits and chunk_hits[0].score == pytest.approx(1.0, abs=1e-6)
        adapter_hits = repository.find_similar_adapters(
            repository.embedder.embed("code-helper role"), 1
        )
        assert [hit.adapter_id for hit in adapter_hits] == [adapter.adapter_id]

        # repeated rebuild --all is a strict no-op (all counters 0)
        assert repository.rebuild_embeddings(
            capsules=True, chunks=True, adapters=True
        ) == EmbeddingRebuildReport()


def test_phase6_semantic_outcome_detector_scenario(
    tmp_path: Path,
    make_settings: Callable[..., Settings],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(
        make_settings,
        data_dir=tmp_path / "outcome-data",
        buffer_max_tokens=10,
        embedding_dim=64,  # hash noise ~1/sqrt(dim): no random semantic anchor hits
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="p6-outcome") as executor:
        detector = executor.outcome_detector
        assert isinstance(detector, OutcomeDetector)
        assert detector.detect_with_source("хорошо") == ("confirmed", "semantic")
        assert detector.detect_with_source("заново") == ("failed", "semantic")
        assert detector.detect_with_source("спасибо") == ("confirmed", "heuristic")
        assert detector.detect_with_source("как сварить борщ") == (None, None)

        # turn 1 creates draft C0 (neutral text); turn 2 "хорошо" is heuristic-neutral but
        # semantically confirmed by the positive anchor; window_turns=1 closes C0
        out1 = _turn(executor, fake_clock, "как сварить борщ")
        c0 = out1.rotated_capsule_id
        assert c0 is not None
        caplog.clear()
        out2 = _turn(executor, fake_clock, "хорошо")
        closed = {t.capsule_id: t for t in out2.finalized}
        assert c0 in closed
        assert closed[c0].outcome is Outcome.CONFIRMED
        assert closed[c0].reason == "window_turns"
        assert executor.tracker.last_signal_source == "semantic"
        completed = _events(caplog, "turn_completed")
        assert completed[-1]["outcome_signal_source"] == "semantic"

        # negative semantic anchor closes the next draft as failed
        c1 = out2.rotated_capsule_id
        assert c1 is not None
        caplog.clear()
        out3 = _turn(executor, fake_clock, "заново")
        closed3 = {t.capsule_id: t for t in out3.finalized}
        assert c1 in closed3
        assert closed3[c1].outcome is Outcome.FAILED
        assert executor.tracker.last_signal_source == "semantic"
        assert _events(caplog, "turn_completed")[-1]["outcome_signal_source"] == "semantic"


@pytest.mark.slow
def test_phase6_fastembed_outcome_detector_optional() -> None:
    pytest.importorskip("fastembed")
    anchors = load_outcome_anchors(ANCHORS_PATH)
    assert anchors is not None
    from capsule_memory.core.embedding import FastEmbedder

    detector = OutcomeDetector(FastEmbedder(), anchors)
    assert detector.detect_with_source("perfect") == ("confirmed", "semantic")
    assert detector.detect_with_source("try again") == ("failed", "semantic")
    assert detector.detect_with_source("How do I cook borscht?") == (None, None)
