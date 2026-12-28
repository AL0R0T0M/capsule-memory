"""Tests for SqliteIndexRepository (graph edges, ANN search, access stats)."""

from __future__ import annotations

import importlib.util
import math
import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.core.capsule import Capsule, CapsulePayload, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.index.ann import embed_text
from capsule_memory.index.repository import (
    IndexRepository,
    SimilarHit,
    SqliteIndexRepository,
    decode_embedding,
    encode_embedding,
)
from capsule_memory.index.sqlite_store import EdgeKind, NodeType, chunk_node_id

HAS_FAISS = importlib.util.find_spec("faiss") is not None
BACKENDS = ["brute"] + (["faiss"] if HAS_FAISS else [])
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 1, 1, 12, 1, 0, tzinfo=UTC)


@pytest.fixture(params=BACKENDS)
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SqliteIndexRepository]:
    repository = SqliteIndexRepository(
        tmp_path / "index.db",
        embedding_dim=8,
        ann_backend=request.param,
        semantic_knn_k=6,
        attention_ema_alpha=0.3,
        ann_max_elements=8,
    )
    try:
        yield repository
    finally:
        repository.close()


def _capsule(
    capsule_factory: Callable[..., Capsule],
    *,
    summary: str,
    seq: int = 0,
    session_id: str = "session-1",
    **overrides: Any,
) -> Capsule:
    return capsule_factory(summary=summary, seq=seq, session_id=session_id, **overrides)


def test_repository_satisfies_protocol(repo: SqliteIndexRepository) -> None:
    assert isinstance(repo, IndexRepository)
    assert repo.ann_backend in {"BruteForceIndex", "FaissIndex", "HnswIndex"}


def test_create_capsule_persists_node_chunks_and_chunk_of_edges(
    repo: SqliteIndexRepository,
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    capsule = _capsule(capsule_factory, summary="первая капсула")
    file_path = tmp_path / "capsules" / f"{capsule.capsule_id}.capsule"
    repo.create_capsule(capsule, file_path=file_path)

    record = repo.get_capsule(capsule.capsule_id)
    assert record is not None
    assert record.outcome is Outcome.DRAFT
    assert record.content_status is ContentStatus.ACTIVE
    # cache_status is not persisted at all
    assert not hasattr(record, "cache_status")
    assert record.file_path == file_path
    assert record.token_count == 5
    assert record.content_hash == capsule.content_hash
    assert record.access_count == 0
    assert record.attention_ema == 0.0
    assert record.created_at == capsule.timestamp
    assert len(record.embedding) == 8 * 4
    embedding = decode_embedding(record.embedding, 8)
    assert math.isclose(math.sqrt(sum(v * v for v in embedding)), 1.0, rel_tol=1e-5)
    assert embedding == pytest.approx(embed_text("первая капсула", 8), abs=1e-6)

    chunks = repo.store.list_chunks(capsule.capsule_id)
    assert [(c.chunk_id, c.token_start, c.token_end) for c in chunks] == [(0, 0, 3), (1, 3, 5)]

    chunk_of = repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.CHUNK_OF)
    assert {edge.dst_id for edge in chunk_of} == {
        chunk_node_id(capsule.capsule_id, 0),
        chunk_node_id(capsule.capsule_id, 1),
    }
    assert all(edge.src_type is NodeType.CAPSULE for edge in chunk_of)
    assert all(edge.dst_type is NodeType.CHUNK for edge in chunk_of)
    assert repo.get_capsule(uuid7()) is None
    assert repo.get_capsule(capsule.capsule_id) == repo.find_by_session_seq("session-1", 0)
    assert repo.get_capsule(capsule.capsule_id) == repo.latest_in_session("session-1")
    assert repo.next_seq("session-1") == 1
    assert [row.capsule_id for row in repo.list_session("session-1")] == [capsule.capsule_id]


def test_create_capsule_without_chunks(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _capsule(capsule_factory, summary="пустая", chunks=())
    repo.create_capsule(capsule)
    record = repo.get_capsule(capsule.capsule_id)
    assert record is not None and record.file_path is None and record.token_count == 0
    assert repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.CHUNK_OF) == []


def test_duplicate_capsule_raises_integrity_error(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _capsule(capsule_factory, summary="дубль")
    repo.create_capsule(capsule)
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_capsule(capsule)
    assert len(repo.list_session("session-1")) == 1


def test_sequence_edges_between_consecutive_capsules(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    c0 = _capsule(capsule_factory, summary="ноль", seq=0)
    c1 = _capsule(capsule_factory, summary="один", seq=1)
    c2 = _capsule(capsule_factory, summary="два", seq=2)
    other = _capsule(capsule_factory, summary="другая сессия", seq=0, session_id="session-2")
    for capsule in (c0, other, c1, c2):
        repo.create_capsule(capsule)

    assert repo.neighbors(c0.capsule_id, EdgeKind.SEQ_NEXT) == [c1.capsule_id]
    assert repo.neighbors(c1.capsule_id, EdgeKind.SEQ_NEXT) == [c2.capsule_id]
    assert repo.neighbors(c2.capsule_id, EdgeKind.SEQ_NEXT) == []
    assert repo.neighbors(c0.capsule_id, EdgeKind.SEQ_PREV) == []
    assert repo.neighbors(c1.capsule_id, EdgeKind.SEQ_PREV) == [c0.capsule_id]
    assert repo.neighbors(c2.capsule_id, EdgeKind.SEQ_PREV) == [c1.capsule_id]
    assert repo.neighbors(other.capsule_id, EdgeKind.SEQ_NEXT) == []
    assert repo.neighbors(other.capsule_id, EdgeKind.SEQ_PREV) == []
    assert repo.next_seq("session-1") == 3
    assert repo.latest_in_session("session-1", before_seq=2) == repo.get_capsule(c1.capsule_id)


def test_provenance_edges_are_written_with_metadata(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    source = uuid7()
    other_source = uuid7()
    capsule = _capsule(
        capsule_factory,
        summary="наследник",
        provenance_edges=(
            ProvenanceEdge(
                source_capsule_id=source,
                slice_range=TokenRange(1, 5),
                reason="slice_extracted",
            ),
            ProvenanceEdge(
                source_capsule_id=other_source,
                slice_range=TokenRange(0, 2),
                reason="rotation_carry",
            ),
        ),
    )
    repo.create_capsule(capsule)
    edges = repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.PROVENANCE)
    by_dst = {edge.dst_id: edge for edge in edges}
    assert by_dst[str(source)].metadata == {"slice_range": [1, 5], "reason": "slice_extracted"}
    assert by_dst[str(other_source)].metadata == {"slice_range": [0, 2], "reason": "rotation_carry"}
    assert by_dst[str(source)].weight is None
    assert set(repo.neighbors(capsule.capsule_id, EdgeKind.PROVENANCE)) == {source, other_source}


def test_multiple_provenance_records_between_same_pair_are_preserved(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    source = uuid7()
    capsule = _capsule(
        capsule_factory,
        summary="наследник с несколькими записями",
        provenance_edges=(
            ProvenanceEdge(source, TokenRange(0, 2), "rotation_carry"),
            ProvenanceEdge(source, TokenRange(0, 2), "rotation_carry"),
            ProvenanceEdge(source, TokenRange(2, 4), "slice_extracted"),
        ),
    )
    repo.create_capsule(capsule)
    edges = repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.ordinal for edge in edges] == [0, 1, 2]
    assert [edge.metadata["reason"] for edge in edges if edge.metadata is not None] == [
        "rotation_carry",
        "rotation_carry",
        "slice_extracted",
    ]
    # neighbors() collapses parallel records into one neighbor.
    assert repo.neighbors(capsule.capsule_id, EdgeKind.PROVENANCE) == [source]
    assert repo.remove_edge(str(capsule.capsule_id), str(source), EdgeKind.PROVENANCE, ordinal=1)
    remaining = repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.ordinal for edge in remaining] == [0, 2]
    assert repo.remove_edge(str(capsule.capsule_id), str(source), EdgeKind.PROVENANCE)
    assert repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.PROVENANCE) == []
    assert not repo.remove_edge(str(capsule.capsule_id), str(source), EdgeKind.PROVENANCE)


def test_semantic_knn_edges_are_bounded_bidirectional_and_weighted(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    repository = SqliteIndexRepository(
        tmp_path / "knn.db", embedding_dim=8, ann_backend="brute", semantic_knn_k=2
    )
    try:
        capsules = [
            _capsule(capsule_factory, summary=f"тема номер {i}", seq=i) for i in range(6)
        ]
        for capsule in capsules:
            repository.create_capsule(capsule)
        seq_by_id = {capsule.capsule_id: capsule.seq for capsule in capsules}
        for capsule in capsules:
            out_edges = repository.list_edges(
                str(capsule.capsule_id), kind=EdgeKind.SEMANTIC_KNN
            )
            # At creation a capsule links to at most k existing (earlier) capsules.
            backward = [
                edge for edge in out_edges if seq_by_id[UUID(edge.dst_id)] < capsule.seq
            ]
            assert len(backward) <= 2
            if capsule.seq >= 2:
                assert len(backward) == 2
            for edge in out_edges:
                assert edge.dst_type is NodeType.CAPSULE
                assert edge.weight is not None and -1.0001 <= edge.weight <= 1.0001
                reverse = repository.list_edges(edge.dst_id, kind=EdgeKind.SEMANTIC_KNN)
                matching = [back for back in reverse if back.dst_id == str(capsule.capsule_id)]
                assert len(matching) == 1
                assert matching[0].weight == pytest.approx(edge.weight)

        # neighbors() returns the best weight first and honours limit.
        third = capsules[2]
        third_edges = repository.list_edges(str(third.capsule_id), kind=EdgeKind.SEMANTIC_KNN)
        best_edge = max(third_edges, key=lambda edge: edge.weight or 0.0)
        assert repository.neighbors(third.capsule_id, EdgeKind.SEMANTIC_KNN)[0] == UUID(
            best_edge.dst_id
        )
        assert len(repository.neighbors(third.capsule_id, EdgeKind.SEMANTIC_KNN, limit=1)) == 1
    finally:
        repository.close()


def test_find_similar_ranks_identical_summary_first(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    assert repo.find_similar("что угодно", 3) == []
    a = _capsule(capsule_factory, summary="рецепт борща", seq=0)
    b = _capsule(capsule_factory, summary="устройство двигателя", seq=1)
    c = _capsule(capsule_factory, summary="история рима", seq=2)
    for capsule in (a, b, c):
        repo.create_capsule(capsule)

    hits = repo.find_similar("рецепт борща", 1)
    assert len(hits) == 1
    assert isinstance(hits[0], SimilarHit)
    assert hits[0].capsule_id == a.capsule_id
    assert hits[0].record.capsule_id == a.capsule_id
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert len(repo.find_similar("рецепт борща", 2)) == 2
    assert len(repo.find_similar("рецепт борща", 10)) == 3
    with pytest.raises(ValueError, match="positive"):
        repo.find_similar("x", 0)


def test_find_similar_excludes_archived_by_default(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    archived = _capsule(capsule_factory, summary="архивный документ", seq=0)
    active = _capsule(capsule_factory, summary="актуальный документ", seq=1)
    repo.create_capsule(archived)
    repo.create_capsule(active)
    assert repo.update_content_status(archived.capsule_id, ContentStatus.ARCHIVED)

    hits = repo.find_similar("архивный документ", 1)
    assert [hit.capsule_id for hit in hits] == [active.capsule_id]
    all_hits = repo.find_similar("архивный документ", 2, exclude_archived=False)
    assert all_hits[0].capsule_id == archived.capsule_id
    assert len(all_hits) == 2
    assert repo.update_content_status(archived.capsule_id, ContentStatus.STALE)
    assert repo.find_similar("архивный документ", 1)[0].capsule_id == archived.capsule_id


def test_record_access_updates_count_and_attention_ema(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _capsule(capsule_factory, summary="доступ")
    repo.create_capsule(capsule)

    expected_ema = 0.0
    for step in range(1, 4):
        assert repo.record_access(capsule.capsule_id, attention_alpha=0.5, now=T1)
        expected_ema = 0.5 * 1.0 + 0.5 * expected_ema
        record = repo.get_capsule(capsule.capsule_id)
        assert record is not None
        assert record.access_count == step
        assert record.attention_ema == pytest.approx(expected_ema)
        assert record.updated_at == T1

    # default alpha comes from the repository configuration (0.3)
    assert repo.record_access(capsule.capsule_id, now=T1)
    record = repo.get_capsule(capsule.capsule_id)
    assert record is not None
    assert record.access_count == 4
    assert record.attention_ema == pytest.approx(0.3 + 0.7 * expected_ema)
    assert not repo.record_access(uuid7())
    with pytest.raises(ValueError, match="attention_alpha"):
        repo.record_access(capsule.capsule_id, attention_alpha=0.0)
    with pytest.raises(ValueError, match="attention_alpha"):
        repo.record_access(capsule.capsule_id, attention_alpha=1.5)


def test_update_outcome_and_content_status(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _capsule(capsule_factory, summary="статусы")
    repo.create_capsule(capsule)
    assert repo.update_outcome(capsule.capsule_id, Outcome.CONFIRMED)
    assert repo.update_content_status(capsule.capsule_id, ContentStatus.STALE)
    record = repo.get_capsule(capsule.capsule_id)
    assert record is not None and record.outcome is Outcome.CONFIRMED
    assert record.content_status is ContentStatus.STALE
    assert record.updated_at.tzinfo is UTC
    assert not repo.update_outcome(uuid7(), Outcome.FAILED)
    assert not repo.update_content_status(uuid7(), ContentStatus.ARCHIVED)


def test_manual_edges_and_neighbors_ordering(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    center = _capsule(capsule_factory, summary="центр", seq=0)
    low = _capsule(capsule_factory, summary="низкий вес", seq=1)
    high = _capsule(capsule_factory, summary="высокий вес", seq=2)
    for capsule in (center, low, high):
        repo.create_capsule(capsule)

    repo.add_edge(
        str(center.capsule_id),
        NodeType.CAPSULE,
        str(low.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.SEMANTIC_KNN,
        weight=0.1,
        now=T1,
    )
    repo.add_edge(
        str(center.capsule_id),
        NodeType.CAPSULE,
        str(high.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.SEMANTIC_KNN,
        weight=0.9,
    )
    # A capsule-type edge with a non-UUID destination is ignored by neighbors().
    repo.add_edge(
        str(center.capsule_id),
        NodeType.CAPSULE,
        "not-a-uuid",
        NodeType.CAPSULE,
        EdgeKind.SEMANTIC_KNN,
    )
    assert repo.neighbors(center.capsule_id, EdgeKind.SEMANTIC_KNN) == [
        high.capsule_id,
        low.capsule_id,
    ]
    assert repo.neighbors(center.capsule_id, EdgeKind.SEMANTIC_KNN, limit=1) == [high.capsule_id]
    assert repo.remove_edge(str(center.capsule_id), str(low.capsule_id), EdgeKind.SEMANTIC_KNN)
    assert not repo.remove_edge(str(center.capsule_id), str(low.capsule_id), EdgeKind.SEMANTIC_KNN)
    assert len(repo.list_edges(str(center.capsule_id), kind=EdgeKind.SEMANTIC_KNN)) == 2


def test_ann_is_rebuilt_from_sqlite_on_reopen(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path = tmp_path / "persist.db"
    first = SqliteIndexRepository(db_path, embedding_dim=8, ann_backend="brute")
    capsule = _capsule(capsule_factory, summary="переживёт перезапуск")
    first.create_capsule(capsule)
    first.close()

    second = SqliteIndexRepository(db_path, embedding_dim=8, ann_backend="brute")
    try:
        hits = second.find_similar("переживёт перезапуск", 1)
        assert [hit.capsule_id for hit in hits] == [capsule.capsule_id]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        second.create_capsule(_capsule(capsule_factory, summary="второй", seq=1))
        assert len(second.find_similar("второй", 5)) == 2
    finally:
        second.close()


def test_from_settings_wires_configuration(make_settings: Callable[..., Any]) -> None:
    settings = make_settings(
        embedding_dim=8, ann_backend="brute", semantic_knn_k=3, vocab_size=1234
    )
    repository = SqliteIndexRepository.from_settings(settings)
    try:
        assert repository.ann_backend == "BruteForceIndex"
        assert repository.store.get_capsule(uuid7()) is None
    finally:
        repository.close()


def test_embedding_encode_decode() -> None:
    raw = encode_embedding([0.5, -0.25, 1.0])
    assert decode_embedding(raw, 3) == pytest.approx([0.5, -0.25, 1.0])
    with pytest.raises(ValueError, match="bytes"):
        decode_embedding(raw, 4)
    with pytest.raises(ValueError, match="positive"):
        SqliteIndexRepository(":memory:", embedding_dim=0)


def test_token_count_and_summary_used_for_embedding(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(
        summary="",
        payload=CapsulePayload(query="запрос без summary", answer="ответ"),
    )
    repo.create_capsule(capsule)
    record = repo.get_capsule(capsule.capsule_id)
    assert record is not None
    assert record.summary == ""
    assert record.token_count == 5
    assert decode_embedding(record.embedding, 8) == pytest.approx(
        embed_text("запрос без summary", 8), abs=1e-6
    )
