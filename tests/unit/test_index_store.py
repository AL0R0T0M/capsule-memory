"""Tests for SqliteIndex (schema, CRUD, transactions)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.index.sqlite_store import (
    CapsuleRow,
    ChunkRow,
    EdgeKind,
    EdgeRow,
    NodeType,
    SqliteIndex,
    chunk_node_id,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 1, 1, 12, 5, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SqliteIndex]:
    db = SqliteIndex(tmp_path / "index.db")
    try:
        yield db
    finally:
        db.close()


def make_capsule_row(**overrides: Any) -> CapsuleRow:
    params: dict[str, Any] = {
        "capsule_id": uuid7(),
        "session_id": "session-1",
        "seq": 0,
        "timestamp": T0,
        "content_hash": "a" * 64,
        "tokenizer_id": "tok",
        "model_id": "model",
        "nsi_version": "nsi-0.1",
        "outcome": Outcome.DRAFT,
        "content_status": ContentStatus.ACTIVE,
        "summary": "summary",
        "file_path": Path("capsules") / "x.capsule",
        "token_count": 7,
        "embedding": b"\x00\x00\x80\x3f" * 4,
        "access_count": 0,
        "attention_ema": 0.0,
        "created_at": T0,
        "updated_at": T0,
        "last_accessed_at": T0,
    }
    params.update(overrides)
    return CapsuleRow(**params)


def make_edge(**overrides: Any) -> EdgeRow:
    src, dst = uuid7(), uuid7()
    params: dict[str, Any] = {
        "src_id": str(src),
        "src_type": NodeType.CAPSULE,
        "dst_id": str(dst),
        "dst_type": NodeType.CAPSULE,
        "kind": EdgeKind.SEMANTIC_KNN,
        "weight": 0.5,
        "metadata": None,
        "created_at": T0,
    }
    params.update(overrides)
    return EdgeRow(**params)


def test_schema_has_required_tables_indexes_and_no_cache_status(store: SqliteIndex) -> None:
    conn = store._conn  # white-box schema check
    tables = {
        row["name"]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert {"capsules", "chunks", "edges", "nsi_versions", "nsi_entries_versioned"} <= tables
    assert "nsi_entries" not in tables  # Phase 1 stub was removed in Phase 2

    index_names = {row["name"] for row in conn.execute("PRAGMA index_list(capsules)")}
    assert {
        "idx_capsules_session_id",
        "idx_capsules_session_seq",
        "idx_capsules_seq",
        "idx_capsules_content_status",
        "idx_capsules_outcome",
    } <= index_names

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(capsules)")}
    assert "content_status" in columns
    assert "cache_status" not in columns  # ephemeral, owned by the RAM cache
    assert "attention_ema" in columns  # reserved for real attention in Phase 4
    assert "embedding_model" in columns  # 0.8.0 embedding metadata
    chunk_columns = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
    adapter_columns = {row["name"] for row in conn.execute("PRAGMA table_info(adapters)")}
    assert "embedding_model" in chunk_columns
    assert "embedding_model" in adapter_columns

    edge_columns = {row["name"] for row in conn.execute("PRAGMA table_info(edges)")}
    assert {"src_id", "dst_id", "kind", "weight", "metadata", "ordinal"} <= edge_columns


def test_insert_and_get_capsule_roundtrip(store: SqliteIndex) -> None:
    row = make_capsule_row(nsi_version=42, file_path=None)
    store.insert_capsule(row)
    loaded = store.get_capsule(row.capsule_id)
    assert loaded == row
    assert loaded is not None and loaded.file_path is None
    assert store.get_capsule(uuid7()) is None
    assert store.get_capsule(str(row.capsule_id)) == row


def test_duplicate_capsule_and_seq_violate_constraints(store: SqliteIndex) -> None:
    row = make_capsule_row(seq=1)
    store.insert_capsule(row)
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_capsule(make_capsule_row(capsule_id=row.capsule_id, seq=2))
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_capsule(make_capsule_row(session_id=row.session_id, seq=1))
    # same seq in another session is fine
    store.insert_capsule(make_capsule_row(session_id="session-2", seq=1))
    assert store.next_seq("session-1") == 2
    assert store.next_seq("empty-session") == 0


def test_find_by_session_seq_list_and_latest(store: SqliteIndex) -> None:
    rows = [make_capsule_row(session_id="s1", seq=seq, summary=f"c{seq}") for seq in (0, 1, 2)]
    rows.append(make_capsule_row(session_id="s2", seq=0))
    for row in rows:
        store.insert_capsule(row)

    assert store.find_by_session_seq("s1", 1) == rows[1]
    assert store.find_by_session_seq("s1", 9) is None
    assert [row.seq for row in store.list_session("s1")] == [0, 1, 2]
    assert store.latest_in_session("s1") == rows[2]
    assert store.latest_in_session("s1", before_seq=2) == rows[1]
    assert store.latest_in_session("s1", before_seq=0) is None
    assert store.latest_in_session("missing") is None


def test_list_capsules_filters_and_orders(store: SqliteIndex) -> None:
    first = make_capsule_row(seq=0, created_at=T0, outcome=Outcome.CONFIRMED)
    second = make_capsule_row(
        seq=1,
        created_at=T1,
        outcome=Outcome.FAILED,
        content_status=ContentStatus.ARCHIVED,
    )
    store.insert_capsule(second)  # inserted out of chronological order on purpose
    store.insert_capsule(first)
    assert [row.capsule_id for row in store.list_capsules()] == [
        first.capsule_id,
        second.capsule_id,
    ]
    assert [row.capsule_id for row in store.list_capsules(outcome=Outcome.FAILED)] == [
        second.capsule_id
    ]
    assert [
        row.capsule_id
        for row in store.list_capsules(content_status=ContentStatus.ARCHIVED)
    ] == [second.capsule_id]
    assert store.list_capsules(outcome=Outcome.UNKNOWN) == []


def test_update_methods_and_unknown_ids(store: SqliteIndex) -> None:
    row = make_capsule_row()
    store.insert_capsule(row)
    assert store.update_outcome(row.capsule_id, Outcome.CONFIRMED, updated_at=T1)
    assert store.update_content_status(row.capsule_id, ContentStatus.STALE, updated_at=T1)
    assert store.update_access(row.capsule_id, 3, 0.25, updated_at=T1)
    loaded = store.get_capsule(row.capsule_id)
    assert loaded is not None
    assert loaded.outcome is Outcome.CONFIRMED
    assert loaded.content_status is ContentStatus.STALE
    assert loaded.access_count == 3
    assert loaded.attention_ema == 0.25
    assert loaded.updated_at == T1

    unknown = uuid7()
    assert not store.update_outcome(unknown, Outcome.FAILED, updated_at=T1)
    assert not store.update_content_status(unknown, ContentStatus.ARCHIVED, updated_at=T1)
    assert not store.update_access(unknown, 1, 0.1, updated_at=T1)


def test_check_constraints_reject_bad_enum_values(store: SqliteIndex) -> None:
    conn = store._conn
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, file_path, "
            "token_count, embedding, access_count, attention_ema, created_at, updated_at) "
            "VALUES ('x', 's', 0, 't', 'h', 't', 'm', 'n', 'bogus', 'active', '', NULL, 0, "
            "X'00', 0, 0, 't', 't')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, created_at) "
            "VALUES ('a', 'capsule', 'b', 'capsule', 'BOGUS', 't')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, created_at) "
            "VALUES ('a', 'bogus', 'b', 'capsule', 'SEQ_NEXT', 't')"
        )


def test_chunks_crud_cascade_and_foreign_key(store: SqliteIndex) -> None:
    row = make_capsule_row()
    store.insert_capsule(row)
    chunks = [
        ChunkRow(row.capsule_id, 1, 3, 5),
        ChunkRow(row.capsule_id, 0, 0, 3),
    ]
    store.insert_chunks(chunks)
    listed = store.list_chunks(row.capsule_id)
    assert [(c.chunk_id, c.token_start, c.token_end) for c in listed] == [(0, 0, 3), (1, 3, 5)]

    orphan_id = uuid7()
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_chunks([ChunkRow(orphan_id, 0, 0, 0)])

    store.delete_capsule(row.capsule_id)
    assert store.list_chunks(row.capsule_id) == []
    assert store.get_capsule(row.capsule_id) is None
    assert not store.delete_capsule(row.capsule_id)


def test_delete_capsule_removes_touching_edges_only(store: SqliteIndex) -> None:
    first = make_capsule_row(session_id="s", seq=0)
    second = make_capsule_row(session_id="s", seq=1)
    store.insert_capsule(first)
    store.insert_capsule(second)
    chunk_ref = chunk_node_id(first.capsule_id, 0)
    store.upsert_edge(
        make_edge(
            src_id=str(first.capsule_id),
            dst_id=chunk_ref,
            dst_type=NodeType.CHUNK,
            kind=EdgeKind.CHUNK_OF,
        )
    )
    store.upsert_edge(
        make_edge(
            src_id=str(second.capsule_id),
            dst_id=str(first.capsule_id),
            kind=EdgeKind.SEQ_PREV,
        )
    )
    store.upsert_edge(
        make_edge(src_id=chunk_ref, dst_id=str(first.capsule_id), kind=EdgeKind.PROVENANCE)
    )
    keep = make_edge(src_id=str(second.capsule_id), dst_id=str(uuid7()))
    store.upsert_edge(keep)

    assert store.delete_capsule(first.capsule_id)
    remaining = store.list_edges()
    assert remaining == [keep]
    assert store.get_capsule(second.capsule_id) == second


def test_edges_upsert_list_remove(store: SqliteIndex) -> None:
    a, b, c = uuid7(), uuid7(), uuid7()
    edge = make_edge(
        src_id=str(a),
        dst_id=str(b),
        weight=0.25,
        metadata={"slice_range": [0, 4], "reason": "slice_extracted"},
    )
    store.upsert_edge(edge)
    loaded = store.list_edges(src_id=str(a))
    assert loaded == [edge]
    assert loaded[0].metadata == {"slice_range": [0, 4], "reason": "slice_extracted"}
    assert loaded[0].weight == 0.25

    # Upsert on the same (src, dst, kind) replaces weight/metadata.
    updated = make_edge(
        src_id=str(a),
        dst_id=str(b),
        kind=EdgeKind.PROVENANCE,
        weight=0.9,
        metadata=None,
        created_at=T1,
    )
    store.upsert_edge(updated)
    store.upsert_edge(make_edge(src_id=str(a), dst_id=str(b), kind=EdgeKind.SEMANTIC_KNN))
    store.upsert_edge(make_edge(src_id=str(b), dst_id=str(c), kind=EdgeKind.SEQ_NEXT))
    assert len(store.list_edges()) == 3
    assert len(store.list_edges(src_id=str(a))) == 2
    only_kind = store.list_edges(kind=EdgeKind.PROVENANCE)
    assert only_kind == [updated]
    assert only_kind[0].metadata is None

    assert store.remove_edge(str(a), str(b), EdgeKind.PROVENANCE)
    assert not store.remove_edge(str(a), str(b), EdgeKind.PROVENANCE)
    assert len(store.list_edges(src_id=str(a))) == 1


def test_edge_ordinal_allows_parallel_provenance_records(store: SqliteIndex) -> None:
    src, dst = str(uuid7()), str(uuid7())
    first = make_edge(
        src_id=src,
        dst_id=dst,
        kind=EdgeKind.PROVENANCE,
        metadata={"slice_range": [0, 2], "reason": "rotation_carry"},
        ordinal=0,
    )
    second = make_edge(
        src_id=src,
        dst_id=dst,
        kind=EdgeKind.PROVENANCE,
        metadata={"slice_range": [2, 5], "reason": "slice_extracted"},
        ordinal=1,
    )
    store.upsert_edge(first)
    store.upsert_edge(second)
    assert store.list_edges(src_id=src, kind=EdgeKind.PROVENANCE) == [first, second]

    assert store.remove_edge(src, dst, EdgeKind.PROVENANCE, ordinal=0)
    assert store.list_edges(src_id=src) == [second]
    assert not store.remove_edge(src, dst, EdgeKind.PROVENANCE, ordinal=0)
    assert store.remove_edge(src, dst, EdgeKind.PROVENANCE)  # ordinal=None removes the rest
    assert store.list_edges() == []
    with pytest.raises(ValueError, match="ordinal"):
        store.upsert_edge(make_edge(ordinal=-1))
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute(  # CHECK (ordinal >= 0) constraint
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES ('a', 'capsule', 'b', 'capsule', 'SEQ_NEXT', -1, 't')"
        )


def test_metadata_json_is_canonical() -> None:
    edge = make_edge(metadata={"b": 1, "a": [1, 2]})
    assert edge.metadata_json() == '{"a":[1,2],"b":1}'
    assert make_edge(metadata=None).metadata_json() is None


def test_transaction_commit_and_rollback(store: SqliteIndex) -> None:
    good = make_capsule_row()
    with store.transaction():
        store.insert_capsule(good)
    assert store.get_capsule(good.capsule_id) == good

    bad = make_capsule_row(seq=1)
    with pytest.raises(RuntimeError, match="boom"), store.transaction():
        store.insert_capsule(bad)
        store.insert_chunks([ChunkRow(bad.capsule_id, 0, 0, 1)])
        raise RuntimeError("boom")
    assert store.get_capsule(bad.capsule_id) is None
    assert store.list_chunks(bad.capsule_id) == []


def test_nested_transaction_rolls_back_with_outer(store: SqliteIndex) -> None:
    outer = make_capsule_row(seq=10)
    inner = make_capsule_row(seq=11)
    with pytest.raises(RuntimeError), store.transaction():
        store.insert_capsule(outer)
        with store.transaction():  # joins the outer transaction, does not commit
            store.insert_capsule(inner)
        raise RuntimeError("outer failed")
    assert store.get_capsule(outer.capsule_id) is None
    assert store.get_capsule(inner.capsule_id) is None


def test_memory_database_and_context_manager() -> None:
    with SqliteIndex(":memory:") as db:
        row = make_capsule_row()
        db.insert_capsule(row)
        assert db.get_capsule(row.capsule_id) == row


def test_chunk_node_id_is_stable() -> None:
    capsule_id = UUID("0195b7a0-0000-7000-8000-000000000001")
    assert chunk_node_id(capsule_id, 3) == f"{capsule_id}#3"
    assert chunk_node_id(str(capsule_id), 3) == chunk_node_id(capsule_id, 3)
