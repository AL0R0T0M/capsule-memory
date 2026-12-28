"""Phase 4 index tests: chunks.kv_checkpoint_* link, Phase 3 -> 4 migration (and Phase 1
-> 4 chain), adapter access transitions, live PROVENANCE check and checked delete_capsule."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.core.adapter import Adapter, make_adapter
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.embedding import embed_tokens
from capsule_memory.core.status import ContentStatus
from capsule_memory.index.repository import (
    ProvenanceDependentsError,
    SqliteIndexRepository,
    encode_embedding,
)
from capsule_memory.index.sqlite_store import ChunkRow, EdgeKind, NodeType, SqliteIndex
from capsule_memory.nsi.seed import seed_nsi

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=5)
DIM = 8
SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[SqliteIndexRepository]:
    repository = SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute"
    )
    try:
        yield repository
    finally:
        repository.close()


def _seed(repository: SqliteIndexRepository) -> None:
    seed_nsi(repository.nsi_store, SEED_PATH, now=T0)


def _adapter(name: str = "code-helper") -> Adapter:
    return make_adapter(
        name=name,
        role="code-assistant",
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=T0,
        nsi_version=1,
    )


def _provenance(source_id: Any, start: int, end: int, reason: str) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source_id, slice_range=TokenRange(start, end), reason=reason
    )


# --- migration: Phase 3 -> Phase 4 -------------------------------------------------------

_PHASE3_SCHEMA = """
CREATE TABLE capsules (
    capsule_id     TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    seq            INTEGER NOT NULL,
    timestamp      TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    tokenizer_id   TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    nsi_version    TEXT NOT NULL,
    outcome        TEXT NOT NULL CHECK (outcome IN ('confirmed', 'inferred', 'unknown',
                                                    'failed', 'draft')),
    content_status TEXT NOT NULL CHECK (content_status IN ('active', 'stale', 'archived')),
    summary        TEXT NOT NULL DEFAULT '',
    file_path      TEXT,
    token_count    INTEGER NOT NULL DEFAULT 0,
    embedding      BLOB NOT NULL,
    access_count   INTEGER NOT NULL DEFAULT 0,
    attention_ema  REAL NOT NULL DEFAULT 0.0,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL,
    adapter_ids    TEXT NOT NULL DEFAULT '[]',
    agent_id       TEXT,
    UNIQUE (session_id, seq)
);
CREATE TABLE chunks (
    capsule_id  TEXT NOT NULL REFERENCES capsules(capsule_id) ON DELETE CASCADE,
    chunk_id    INTEGER NOT NULL,
    token_start INTEGER NOT NULL,
    token_end   INTEGER NOT NULL,
    embedding   BLOB,
    PRIMARY KEY (capsule_id, chunk_id),
    CHECK (token_end >= token_start)
);
CREATE TABLE nsi_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    comment    TEXT NOT NULL DEFAULT ''
);
CREATE TABLE nsi_entries_versioned (
    version_id     INTEGER NOT NULL REFERENCES nsi_versions(version_id),
    entry_id       TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    aliases        TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('active', 'deprecated', 'merged', 'split')),
    entry_kind     TEXT NOT NULL DEFAULT 'group' CHECK (entry_kind IN ('group', 'agent')),
    merged_into_id TEXT,
    split_into_ids TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (version_id, entry_id)
);
CREATE TABLE adapters (
    adapter_id       TEXT PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE,
    role             TEXT NOT NULL,
    rank             INTEGER NOT NULL CHECK (rank > 0),
    alpha            REAL NOT NULL,
    d_model          INTEGER NOT NULL CHECK (d_model > 0),
    dtype            TEXT NOT NULL,
    target_modules   TEXT NOT NULL,
    file_path        TEXT,
    content_hash     TEXT NOT NULL,
    nsi_version      INTEGER NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    content_status   TEXT NOT NULL DEFAULT 'active'
                     CHECK (content_status IN ('active', 'stale', 'archived')),
    last_accessed_at TEXT NOT NULL,
    access_count     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_adapters_content_status ON adapters(content_status);
CREATE TABLE edges (
    src_id     TEXT NOT NULL,
    src_type   TEXT NOT NULL CHECK (src_type IN ('capsule', 'chunk', 'nsi_entry', 'adapter')),
    dst_id     TEXT NOT NULL,
    dst_type   TEXT NOT NULL CHECK (dst_type IN ('capsule', 'chunk', 'nsi_entry', 'adapter')),
    kind       TEXT NOT NULL CHECK (kind IN ('SEQ_NEXT', 'SEQ_PREV', 'SEMANTIC_KNN',
                                             'PROVENANCE', 'CHUNK_OF', 'IN_GROUP', 'AGENT_USES')),
    ordinal    INTEGER NOT NULL DEFAULT 0 CHECK (ordinal >= 0),
    weight     REAL,
    metadata   TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, kind, ordinal)
);
CREATE INDEX idx_edges_src ON edges(src_id, kind);
CREATE INDEX idx_edges_dst ON edges(dst_id, kind);
"""


def _write_phase3_db(db_path: Path, capsule: Capsule, adapter: Adapter) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_PHASE3_SCHEMA)
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, "
            "file_path, token_count, embedding, access_count, attention_ema, created_at, "
            "updated_at, last_accessed_at, adapter_ids, agent_id) "
            "VALUES (?, 's', 0, ?, ?, 't', 'm', '1', 'draft', 'active', 'old', NULL, 5, ?, "
            "2, 0.5, ?, ?, ?, ?, 'code-agent')",
            (
                str(capsule.capsule_id),
                T0.isoformat(),
                capsule.content_hash,
                encode_embedding([1.0] + [0.0] * (DIM - 1)),
                T0.isoformat(),
                T0.isoformat(),
                T1.isoformat(),
                f'["{adapter.adapter_id}"]',
            ),
        )
        for chunk in ((0, 0, 3), (1, 3, 5)):
            conn.execute(
                "INSERT INTO chunks (capsule_id, chunk_id, token_start, token_end, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(capsule.capsule_id),
                    chunk[0],
                    chunk[1],
                    chunk[2],
                    encode_embedding(embed_tokens((1, 2, 3), DIM)),
                ),
            )
        conn.execute(
            "INSERT INTO nsi_versions (version_id, created_at, comment) VALUES (1, ?, 'seed')",
            (T0.isoformat(),),
        )
        for entry_id, kind in (("misc", "group"), ("general", "group"), ("code-agent", "agent")):
            conn.execute(
                "INSERT INTO nsi_entries_versioned (version_id, entry_id, canonical_name, "
                "aliases, status, entry_kind, merged_into_id, split_into_ids, created_at) "
                "VALUES (1, ?, ?, '[]', 'active', ?, NULL, '[]', ?)",
                (entry_id, entry_id, kind, T0.isoformat()),
            )
        conn.execute(
            "INSERT INTO adapters (adapter_id, name, role, rank, alpha, d_model, dtype, "
            "target_modules, file_path, content_hash, nsi_version, created_at, updated_at, "
            "content_status, last_accessed_at, access_count) "
            "VALUES (?, ?, ?, 2, 4.0, 3, 'float32', '[\"q_proj\"]', 'x.adpt', ?, 1, ?, ?, "
            "'stale', ?, 3)",
            (
                str(adapter.adapter_id),
                adapter.name,
                adapter.role,
                adapter.content_hash,
                T0.isoformat(),
                T0.isoformat(),
                T0.isoformat(),
            ),
        )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES (?, 'capsule', 'misc', 'nsi_entry', 'IN_GROUP', 0, ?)",
            (str(capsule.capsule_id), T0.isoformat()),
        )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES (?, 'capsule', ?, 'chunk', 'CHUNK_OF', 0, ?)",
            (str(capsule.capsule_id), f"{capsule.capsule_id}#0", T0.isoformat()),
        )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES ('code-agent', 'nsi_entry', ?, 'adapter', 'AGENT_USES', 0, ?)",
            (str(adapter.adapter_id), T0.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def test_phase3_database_is_migrated_to_phase4(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path = tmp_path / "index.db"
    old_capsule = capsule_factory(seq=0, nsi_version=1, summary="old")
    adapter = _adapter()
    _write_phase3_db(db_path, old_capsule, adapter)

    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as repository:
        conn = repository.store.connection
        chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
        assert {"embedding", "kv_checkpoint_path", "kv_checkpoint_created_at"} <= chunk_cols

        # old chunk rows have NULL checkpoint columns; Phase 3 fields are preserved
        chunks = repository.store.list_chunks(old_capsule.capsule_id)
        assert [(c.chunk_id, c.kv_checkpoint_path, c.kv_checkpoint_created_at) for c in chunks] == [
            (0, None, None),
            (1, None, None),
        ]
        old_row = repository.get_capsule(old_capsule.capsule_id)
        assert old_row is not None
        assert old_row.adapter_ids == (str(adapter.adapter_id),)
        assert old_row.agent_id == "code-agent"
        assert old_row.access_count == 2
        assert old_row.last_accessed_at == T1
        assert repository.list_kv_checkpoints(old_capsule.capsule_id) == []
        assert repository.kv_checkpoint_path(old_capsule.capsule_id, 0) is None

        # Phase 3 adapter row survived; its 'stale' status is revived by access (Phase 4 rule)
        adapter_row = repository.get_adapter(adapter.adapter_id)
        assert adapter_row is not None
        assert adapter_row.content_status is ContentStatus.STALE
        assert adapter_row.access_count == 3
        assert repository.record_adapter_access(adapter.adapter_id, now=T1) is True
        revived = repository.get_adapter(adapter.adapter_id)
        assert revived is not None
        assert revived.content_status is ContentStatus.ACTIVE
        assert revived.access_count == 4

        # edges survived the migration (IN_GROUP, CHUNK_OF, AGENT_USES)
        assert sorted(edge.kind.value for edge in repository.list_edges()) == [
            "AGENT_USES",
            "CHUNK_OF",
            "IN_GROUP",
        ]
        # old NSI snapshot is intact; agents keep entry_kind='agent'
        assert [
            (item.entry_id, item.entry_kind.value)
            for item in repository.nsi_store.list_current_entries()
        ] == [("code-agent", "agent"), ("general", "group"), ("misc", "group")]

        # Phase 4 features work in the migrated database
        kv_path = tmp_path / "kv" / f"{old_capsule.capsule_id}.0.kvpt"
        assert repository.set_kv_checkpoint(old_capsule.capsule_id, 0, kv_path, now=T1) is True
        assert repository.kv_checkpoint_path(old_capsule.capsule_id, 0) == kv_path
        assert repository.list_kv_checkpoints(old_capsule.capsule_id) == [
            (0, kv_path, T1)
        ]
        reloaded = repository.store.list_chunks(old_capsule.capsule_id)
        assert reloaded[0].kv_checkpoint_path == kv_path
        assert reloaded[0].kv_checkpoint_created_at == T1
        assert reloaded[1].kv_checkpoint_path is None

    # reopening the migrated database is a no-op and keeps the data
    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as reopened:
        assert reopened.kv_checkpoint_path(old_capsule.capsule_id, 0) == kv_path
        assert reopened.list_kv_checkpoints(old_capsule.capsule_id) == [(0, kv_path, T1)]
        assert reopened.get_adapter(adapter.adapter_id) is not None


def test_phase1_database_chain_reaches_phase4(tmp_path: Path) -> None:
    """Phase 1 -> 2 -> 3 -> 4: chunk table gets embedding AND kv_checkpoint_* columns."""
    db_path = tmp_path / "phase1.db"
    capsule_id = "0195b7a0-0000-7000-8000-00000000000a"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE capsules (
                capsule_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
                timestamp TEXT NOT NULL, content_hash TEXT NOT NULL, tokenizer_id TEXT NOT NULL,
                model_id TEXT NOT NULL, nsi_version TEXT NOT NULL, outcome TEXT NOT NULL,
                content_status TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
                file_path TEXT, token_count INTEGER NOT NULL DEFAULT 0, embedding BLOB NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0, attention_ema REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE (session_id, seq)
            );
            CREATE TABLE chunks (
                capsule_id TEXT NOT NULL REFERENCES capsules(capsule_id) ON DELETE CASCADE,
                chunk_id INTEGER NOT NULL, token_start INTEGER NOT NULL, token_end INTEGER NOT NULL,
                PRIMARY KEY (capsule_id, chunk_id)
            );
            CREATE TABLE edges (
                src_id TEXT NOT NULL, src_type TEXT NOT NULL, dst_id TEXT NOT NULL,
                dst_type TEXT NOT NULL, kind TEXT NOT NULL, ordinal INTEGER NOT NULL DEFAULT 0,
                weight REAL, metadata TEXT, created_at TEXT NOT NULL,
                PRIMARY KEY (src_id, dst_id, kind, ordinal)
            );
            """
        )
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, file_path, "
            "token_count, embedding, created_at, updated_at) "
            "VALUES (?, 's', 0, ?, ?, 't', 'm', '\"nsi-0.1\"', 'draft', 'active', 'p1', NULL, "
            "3, ?, ?, ?)",
            (
                capsule_id,
                T0.isoformat(),
                "a" * 64,
                encode_embedding([1.0] + [0.0] * (DIM - 1)),
                T0.isoformat(),
                T0.isoformat(),
            ),
        )
        conn.execute(
            "INSERT INTO chunks (capsule_id, chunk_id, token_start, token_end) "
            "VALUES (?, 0, 0, 3)",
            (capsule_id,),
        )
        conn.commit()
    finally:
        conn.close()

    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as repository:
        capsule_pragma = repository.store.connection.execute("PRAGMA table_info(capsules)")
        capsule_cols = {row["name"] for row in capsule_pragma}
        assert {"last_accessed_at", "adapter_ids", "agent_id"} <= capsule_cols
        chunk_pragma = repository.store.connection.execute("PRAGMA table_info(chunks)")
        chunk_cols = {row["name"] for row in chunk_pragma}
        assert {"embedding", "kv_checkpoint_path", "kv_checkpoint_created_at"} <= chunk_cols
        edge_sql = repository.store.connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'edges'"
        ).fetchone()["sql"]
        assert "AGENT_USES" in edge_sql and "'adapter'" in edge_sql and "IN_GROUP" in edge_sql

        # the Phase 1 chunk has no embedding yet (backfill skipped: no file) and no KV link
        cid = UUID(capsule_id)
        chunks = repository.store.list_chunks(cid)
        assert len(chunks) == 1
        assert chunks[0].embedding is None
        assert chunks[0].kv_checkpoint_path is None
        assert chunks[0].kv_checkpoint_created_at is None
        # Phase 4 link can be set on the migrated chunk
        kv_path = tmp_path / "kv" / f"{capsule_id}.0.kvpt"
        assert repository.set_kv_checkpoint(cid, 0, kv_path, now=T1) is True
        assert repository.kv_checkpoint_path(cid, 0) == kv_path

    # migration is idempotent
    with SqliteIndex(db_path) as index:
        chunk_pragma = index.connection.execute("PRAGMA table_info(chunks)")
        assert "kv_checkpoint_path" in {row["name"] for row in chunk_pragma}


# --- chunk KV checkpoint link ------------------------------------------------------------


def test_store_chunk_kv_checkpoint_methods(repo: SqliteIndexRepository) -> None:
    capsule_id = "0195b7a0-0000-7000-8000-00000000000b"
    repo.store._conn.execute(
        "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
        "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, token_count, "
        "embedding, created_at, updated_at, last_accessed_at) "
        "VALUES (?, 's', 0, ?, ?, 't', 'm', '1', 'draft', 'active', '', 5, ?, ?, ?, ?)",
        (
            capsule_id,
            T0.isoformat(),
            "b" * 64,
            encode_embedding([1.0] + [0.0] * (DIM - 1)),
            T0.isoformat(),
            T0.isoformat(),
            T0.isoformat(),
        ),
    )
    cid = UUID(capsule_id)
    repo.store.insert_chunks(
        [
            # ChunkRow positional-compatible: new fields default to None
            ChunkRow(
                capsule_id=cid,
                chunk_id=0,
                token_start=0,
                token_end=2,
                embedding=encode_embedding([0.0] * DIM),
            ),
            ChunkRow(
                capsule_id=cid,
                chunk_id=1,
                token_start=2,
                token_end=5,
                embedding=encode_embedding([0.0] * DIM),
            ),
        ]
    )

    path = Path("kv/test.kvpt")
    assert repo.store.get_chunk_kv_checkpoint(cid, 0) is None
    assert repo.store.set_chunk_kv_checkpoint(cid, 1, path, T1) is True
    assert repo.store.get_chunk_kv_checkpoint(cid, 1) == (path, T1)
    assert repo.store.get_chunk_kv_checkpoint(cid, 0) is None
    # unknown chunk / capsule
    assert repo.store.set_chunk_kv_checkpoint(cid, 9, path, T1) is False
    assert repo.store.get_chunk_kv_checkpoint(cid, 9) is None
    assert repo.store.clear_chunk_kv_checkpoint(cid, 9) is False

    # list_chunks exposes the link; other chunks stay None
    chunks = repo.store.list_chunks(cid)
    assert [(c.chunk_id, c.kv_checkpoint_path, c.kv_checkpoint_created_at) for c in chunks] == [
        (0, None, None),
        (1, path, T1),
    ]
    # clear resets both columns
    assert repo.store.clear_chunk_kv_checkpoint(cid, 1) is True
    assert repo.store.get_chunk_kv_checkpoint(cid, 1) is None
    cleared = repo.store.list_chunks(cid)[1]
    assert cleared.kv_checkpoint_path is None and cleared.kv_checkpoint_created_at is None


def test_repository_kv_checkpoint_methods(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(seq=0)  # two chunks: 0 and 1
    repo.create_capsule(capsule)
    cid = capsule.capsule_id
    p0 = Path("kv") / f"{cid}.0.kvpt"
    p1 = Path("kv") / f"{cid}.1.kvpt"

    assert repo.kv_checkpoint_path(cid, 0) is None
    assert repo.list_kv_checkpoints(cid) == []

    assert repo.set_kv_checkpoint(cid, 1, p1, now=T1) is True
    assert repo.set_kv_checkpoint(cid, 0, str(p0), now=T0) is True  # str accepted
    assert repo.kv_checkpoint_path(cid, 0) == p0
    assert repo.kv_checkpoint_path(cid, 1) == p1
    # ordered by chunk_id, with (path, created_at)
    assert repo.list_kv_checkpoints(cid) == [(0, p0, T0), (1, p1, T1)]
    # the chunk link is reflected in ChunkRow
    chunks = repo.store.list_chunks(cid)
    assert [chunk.kv_checkpoint_path for chunk in chunks] == [p0, p1]

    # default clock is "now" (aware UTC)
    before = datetime.now(UTC)
    assert repo.set_kv_checkpoint(cid, 1, p1) is True
    after = datetime.now(UTC)
    link = repo.store.get_chunk_kv_checkpoint(cid, 1)
    assert link is not None
    assert before <= link[1] <= after
    assert link[1].tzinfo is not None

    # unknown chunk and naive clock
    assert repo.set_kv_checkpoint(cid, 9, p0, now=T1) is False
    assert repo.kv_checkpoint_path(cid, 9) is None
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.set_kv_checkpoint(cid, 0, p0, now=datetime(2026, 1, 1))

    # clearing one chunk leaves the other intact
    assert repo.clear_kv_checkpoint(cid, 1) is True
    assert repo.clear_kv_checkpoint(cid, 9) is False
    assert repo.kv_checkpoint_path(cid, 1) is None
    assert repo.kv_checkpoint_path(cid, 0) == p0
    assert repo.list_kv_checkpoints(cid) == [(0, p0, T0)]
    assert repo.clear_kv_checkpoint(cid, 0) is True
    assert repo.list_kv_checkpoints(cid) == []


# --- adapter access: stale -> active, archived stays archived ----------------------------


def test_record_adapter_access_revives_stale_but_not_archived(repo: SqliteIndexRepository) -> None:
    adapter = _adapter()
    repo.create_adapter(adapter, file_path=Path("x.adpt"), agent_ids=("code-agent",))

    def _set_status(status: str) -> None:
        repo.store._conn.execute(
            "UPDATE adapters SET content_status = ? WHERE adapter_id = ?",
            (status, str(adapter.adapter_id)),
        )

    _set_status("stale")
    assert repo.record_adapter_access(adapter.adapter_id, now=T1) is True
    row = repo.get_adapter(adapter.adapter_id)
    assert row is not None
    assert row.content_status is ContentStatus.ACTIVE  # stale -> active inside UPDATE
    assert row.access_count == 1
    assert row.last_accessed_at == T1 and row.updated_at == T1

    _set_status("archived")
    assert repo.record_adapter_access(adapter.adapter_id, now=T1) is True
    archived = repo.get_adapter(adapter.adapter_id)
    assert archived is not None
    assert archived.content_status is ContentStatus.ARCHIVED  # never resurrected by access
    assert archived.access_count == 2
    assert archived.last_accessed_at == T1

    assert repo.record_adapter_access(_adapter("ghost").adapter_id) is False


# --- live PROVENANCE sources + delete_capsule --------------------------------------------


def test_live_provenance_sources_and_delete_capsule(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(
        seq=0, session_id="s1", summary="alpha", content_status=ContentStatus.ACTIVE
    )
    # archived dependent directly follows the source in the session: it has a SEQ_PREV
    # edge to the source (operational link, must be removed with the source) in addition
    # to its PROVENANCE edge (audit link, must survive as dangling)
    archived_dep = capsule_factory(
        seq=1,
        session_id="s1",
        summary="gamma",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_provenance(source.capsule_id, 3, 5, "ann_chunk"),),
    )
    active_dep = capsule_factory(
        seq=2,
        session_id="s1",
        summary="beta",
        provenance_edges=(_provenance(source.capsule_id, 0, 3, "ann_chunk"),),
    )
    for capsule in (source, archived_dep, active_dep):
        repo.create_capsule(capsule)
    sid, bid, cid = source.capsule_id, active_dep.capsule_id, archived_dep.capsule_id

    # before delete: only active/stale dependents are "live" references
    assert repo.live_provenance_sources(sid) == [str(bid)]
    assert repo.live_provenance_sources(bid) == []
    # the archived dependent's PROVENANCE edge to the (still active) source is not dangling
    assert repo.dangling_provenance(cid)[0].dangling is False

    # the source is visible to both ANN indexes before deletion
    hits = repo.find_similar("alpha", 10, exclude_archived=False)
    assert sid in {hit.capsule_id for hit in hits}
    chunk_vec = embed_tokens((1, 2, 3), DIM)
    chunk_hits = repo.find_similar_chunks(chunk_vec, 10)
    assert sid in {hit.capsule_id for hit in chunk_hits}

    # edges touching the source before deletion: SEQ_NEXT/SEQ_PREV, SEMANTIC_KNN, CHUNK_OF,
    # IN_GROUP, PROVENANCE from B and from archived C
    before_edges = repo.list_edges()
    assert any(
        e.src_id == str(cid) and e.dst_id == str(sid) and e.kind.value == "SEQ_PREV"
        for e in before_edges
    )

    # Phase 5: the default dangling cascade refuses to delete while active B references
    # the source (ProvenanceDependentsError; nothing changes) ...
    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(sid)
    assert excinfo.value.capsule_id == sid
    assert excinfo.value.dependent_ids == (str(bid),)
    assert excinfo.value.cascade == "dangling"
    assert str(bid) in str(excinfo.value)
    assert repo.get_capsule(sid) is not None

    # ... and the archive cascade archives B in the same transaction, then deletes A.
    assert repo.delete_capsule(sid, cascade="archive", now=T1) is True
    assert repo.get_capsule(sid) is None
    assert repo.store.list_chunks(sid) == []
    archived_b = repo.get_capsule(bid)
    assert archived_b is not None
    assert archived_b.content_status is ContentStatus.ARCHIVED
    assert archived_b.updated_at == T1
    # already archived C is left untouched by the cascade
    assert repo.get_capsule(cid).updated_at == archived_dep.timestamp  # type: ignore[union-attr]

    # edges: everything touching the source is gone EXCEPT the incoming PROVENANCE from the
    # archived dependents B and C (dangling audit records; survive deletion of the source)
    touching = [
        e
        for e in repo.list_edges()
        if e.src_id in {str(sid), f"{sid}#0", f"{sid}#1"}
        or e.dst_id in {str(sid), f"{sid}#0", f"{sid}#1"}
    ]
    assert sorted((e.src_id, e.dst_id, e.kind.value) for e in touching) == sorted(
        [(str(bid), str(sid), "PROVENANCE"), (str(cid), str(sid), "PROVENANCE")]
    )
    # archived C's operational edges to A (SEQ_PREV) and A's outgoing SEQ_NEXT were removed
    assert not any(
        e.src_id == str(cid) and e.dst_id == str(sid) and e.kind.value != "PROVENANCE"
        for e in repo.list_edges()
    )

    # dangling_provenance detects the missing source as dangling for both dependents
    for dependent_id in (bid, cid):
        dangling = repo.dangling_provenance(dependent_id)
        assert len(dangling) == 1
        assert dangling[0].source_capsule_id == sid
        assert dangling[0].dangling is True
        assert dangling[0].source_content_status is None  # source row is missing
        assert str(dependent_id) in repo.capsules_with_dangling_provenance()

    # in-memory ANN indexes were cleaned: the deleted capsule/chunks are not returned
    assert all(
        hit.capsule_id != sid for hit in repo.find_similar("alpha", 10, exclude_archived=False)
    )
    assert all(hit.capsule_id != sid for hit in repo.find_similar_chunks(chunk_vec, 10))
    # deleting again reports False
    assert repo.delete_capsule(sid) is False
    # dependents themselves are kept (archived, not deleted)
    assert repo.get_capsule(bid) is not None and repo.get_capsule(cid) is not None


def test_delete_capsule_with_only_archived_dependents(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s2", summary="src")
    archived_dep = capsule_factory(
        seq=1,
        session_id="s2",
        summary="dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_provenance(source.capsule_id, 0, 2, "fallback_tail"),),
    )
    for capsule in (source, archived_dep):
        repo.create_capsule(capsule)
    assert repo.live_provenance_sources(source.capsule_id) == []
    assert repo.delete_capsule(source.capsule_id) is True
    dangling = repo.dangling_provenance(archived_dep.capsule_id)
    assert [(edge.source_capsule_id, edge.dangling) for edge in dangling] == [
        (source.capsule_id, True)
    ]
    assert repo.capsules_with_dangling_provenance() == [str(archived_dep.capsule_id)]


def test_delete_capsule_without_provenance_and_missing(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    solo = capsule_factory(seq=0, session_id="s3", summary="solo")
    repo.create_capsule(solo)
    assert repo.live_provenance_sources(solo.capsule_id) == []
    assert repo.delete_capsule(solo.capsule_id) is True
    assert repo.list_edges() == []
    assert repo.delete_capsule(solo.capsule_id) is False
    assert repo.store.list_capsules() == []


def test_delete_capsule_with_stale_dependent_is_blocked_by_live_check(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s4", summary="src")
    stale_dep = capsule_factory(
        seq=1,
        session_id="s4",
        summary="stale-dep",
        provenance_edges=(_provenance(source.capsule_id, 0, 2, "ann_chunk"),),
    )
    repo.create_capsule(source)
    repo.create_capsule(stale_dep)
    repo.update_content_status(stale_dep.capsule_id, ContentStatus.STALE, now=T1)
    # stale is still a live reference: the repository refuses the default dangling delete
    assert repo.live_provenance_sources(source.capsule_id) == [str(stale_dep.capsule_id)]
    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(source.capsule_id)
    assert excinfo.value.dependent_ids == (str(stale_dep.capsule_id),)
    assert repo.get_capsule(source.capsule_id) is not None
    assert repo.dangling_provenance(stale_dep.capsule_id)[0].dangling is False
    # archive cascade turns the stale dependent into archived and keeps it alive
    assert repo.delete_capsule(source.capsule_id, cascade="archive", now=T1) is True
    assert repo.get_capsule(stale_dep.capsule_id) is not None
    archived = repo.get_capsule(stale_dep.capsule_id)
    assert archived is not None and archived.content_status is ContentStatus.ARCHIVED
    dangling = repo.dangling_provenance(stale_dep.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling] == [
        (source.capsule_id, True)
    ]


def test_live_provenance_ignores_missing_source_and_non_capsule_src(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    target = capsule_factory(seq=0, session_id="s5", summary="t")
    repo.create_capsule(target)
    # an edge row pointing to a capsule that no longer exists (not live)
    repo.add_edge(
        "0195b7a0-0000-7000-8000-0000000000ff",
        NodeType.CAPSULE,
        str(target.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    # a PROVENANCE edge whose src_type is not a capsule node is ignored too
    repo.add_edge(
        "0195b7a0-0000-7000-8000-0000000000fe",
        NodeType.ADAPTER,
        str(target.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    # a non-UUID src_id is skipped defensively
    repo.add_edge(
        "not-a-uuid",
        NodeType.CAPSULE,
        str(target.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    assert repo.live_provenance_sources(target.capsule_id) == []
