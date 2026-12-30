"""Phase 3 index tests: adapters CRUD, AGENT_USES edges, capsule adapter meta mirror,
kind checks in group resolution, migration of a Phase 2 database."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.core.adapter import Adapter, AdapterDtype, make_adapter
from capsule_memory.core.capsule import Capsule, uuid7
from capsule_memory.core.embedding import (
    HashEmbedder,
    adapter_embedding_text,
    embed_tokens,
)
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.index.repository import (
    SqliteIndexRepository,
    encode_embedding,
)
from capsule_memory.index.sqlite_store import (
    AdapterRow,
    EdgeKind,
    EdgeRow,
    NodeType,
    SqliteIndex,
)
from capsule_memory.nsi.models import (
    NsiEntryKind,
    NsiKindMismatchError,
    NsiNotSeededError,
)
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


def _adapter(name: str = "code-helper", **overrides: Any) -> Adapter:
    params: dict[str, Any] = {
        "name": name,
        "role": "code-assistant",
        "rank": 2,
        "alpha": 4.0,
        "d_model": 3,
        "target_modules": ("q_proj", "v_proj"),
        "created_at": T0,
        "nsi_version": 1,
    }
    params.update(overrides)
    return make_adapter(**params)


def _register(
    repo: SqliteIndexRepository, adapter: Adapter, agent_ids: tuple[str, ...] = ()
) -> Adapter:
    repo.create_adapter(
        adapter, file_path=Path(f"{adapter.adapter_id}.adpt"), agent_ids=agent_ids
    )
    return adapter


# --- adapters CRUD -----------------------------------------------------------------------


def test_adapter_float16_index_roundtrip_and_dtype_validation(
    repo: SqliteIndexRepository,
) -> None:
    adapter = _adapter("f16-helper", dtype=AdapterDtype.FLOAT16)
    _register(repo, adapter)
    row = repo.get_adapter(adapter.adapter_id)
    assert row is not None
    assert row.dtype == "float16"
    assert row.content_hash == adapter.content_hash
    by_name = repo.get_adapter_by_name("f16-helper")
    assert by_name is not None and by_name.dtype == "float16"
    # store rejects unsupported dtype values defensively (no row is written)
    assert row is not None
    bad = replace(row, adapter_id=uuid7(), name="bad-dtype", dtype="bfloat16")
    with pytest.raises(ValueError, match="dtype"):
        repo.store.insert_adapter(bad)
    assert repo.get_adapter_by_name("bad-dtype") is None


def test_create_and_get_adapter_with_agent_uses(repo: SqliteIndexRepository) -> None:
    adapter = _adapter()
    path = Path("adapters") / f"{adapter.adapter_id}.adpt"
    repo.create_adapter(
        adapter, file_path=path, agent_ids=["math-agent", "code-agent", "code-agent"]
    )

    row = repo.get_adapter(adapter.adapter_id)
    expected_embedding = encode_embedding(
        HashEmbedder(dim=DIM).embed(adapter_embedding_text("code-helper", "code-assistant"))
    )
    assert row == AdapterRow(
        adapter_id=adapter.adapter_id,
        name="code-helper",
        role="code-assistant",
        rank=2,
        alpha=4.0,
        d_model=3,
        dtype="float32",
        target_modules=("q_proj", "v_proj"),
        file_path=path,
        content_hash=adapter.content_hash,
        nsi_version=1,
        created_at=T0,
        updated_at=T0,
        content_status=ContentStatus.ACTIVE,
        last_accessed_at=T0,
        access_count=0,
        embedding=expected_embedding,
        embedding_model="hash",
    )
    assert repo.get_adapter_by_name("code-helper") == row
    assert repo.get_adapter_by_name("missing") is None
    assert repo.get_adapter(_adapter("other").adapter_id) is None

    # AGENT_USES edges: agent entry -> adapter, deduplicated, stored once per agent
    edges = repo.list_edges(kind=EdgeKind.AGENT_USES)
    assert {(edge.src_id, edge.dst_id) for edge in edges} == {
        ("code-agent", str(adapter.adapter_id)),
        ("math-agent", str(adapter.adapter_id)),
    }
    assert all(edge.src_type is NodeType.NSI_ENTRY for edge in edges)
    assert all(edge.dst_type is NodeType.ADAPTER for edge in edges)
    assert repo.agents_of_adapter(adapter.adapter_id) == ["code-agent", "math-agent"]

    # adapters_of_agent is ordered by adapter name and includes only its own edges
    other = _register(repo, _adapter("alpha-helper"), ("code-agent",))
    second = _register(repo, _adapter("zeta-helper"), ("code-agent",))
    only_math = _register(repo, _adapter("math-reasoner"), ("math-agent",))
    assert [item.adapter_id for item in repo.adapters_of_agent("code-agent")] == [
        other.adapter_id,
        adapter.adapter_id,
        second.adapter_id,
    ]
    assert [item.adapter_id for item in repo.adapters_of_agent("math-agent")] == [
        adapter.adapter_id,
        only_math.adapter_id,
    ]
    assert repo.adapters_of_agent("unknown-agent") == []
    assert repo.agents_of_adapter(other.adapter_id) == ["code-agent"]


def test_list_adapters_ordered_and_filtered(repo: SqliteIndexRepository) -> None:
    b = _register(repo, _adapter("beta"))
    a = _register(repo, _adapter("alpha"))
    c = _register(repo, _adapter("gamma"))
    assert [row.name for row in repo.list_adapters()] == ["alpha", "beta", "gamma"]

    # adapter GC is not part of Phase 3; flip the status directly to test the filter
    repo.store._conn.execute(
        "UPDATE adapters SET content_status = 'stale' WHERE adapter_id = ?",
        (str(b.adapter_id),),
    )
    assert [row.adapter_id for row in repo.list_adapters(content_status=ContentStatus.STALE)] == [
        b.adapter_id
    ]
    assert [row.adapter_id for row in repo.list_adapters(content_status=ContentStatus.ACTIVE)] == [
        a.adapter_id,
        c.adapter_id,
    ]
    assert repo.list_adapters(content_status=ContentStatus.ARCHIVED) == []


def test_create_adapter_conflicts_and_validation(repo: SqliteIndexRepository) -> None:
    adapter = _adapter()
    repo.create_adapter(adapter, file_path=Path("x.adpt"), agent_ids=["code-agent"])
    # duplicate name -> UNIQUE constraint on adapters.name
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_adapter(_adapter(), file_path=Path("y.adpt"))
    # duplicate adapter_id -> PRIMARY KEY constraint
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_adapter(
            _adapter("other", adapter_id=adapter.adapter_id), file_path=Path("z.adpt")
        )
    # the failed inserts left no extra rows/edges behind
    assert len(repo.list_adapters()) == 1
    assert len(repo.list_edges(kind=EdgeKind.AGENT_USES)) == 1
    with pytest.raises(ValueError, match="agent_ids"):
        repo.create_adapter(
            _adapter("bad-agent"), file_path=Path("b.adpt"), agent_ids=["ok", " "]
        )
    assert len(repo.list_adapters()) == 1


def test_add_agent_uses_and_delete_adapter(repo: SqliteIndexRepository) -> None:
    first = _register(repo, _adapter("first"), ("code-agent",))
    second = _register(repo, _adapter("second"), ("code-agent",))
    # add another agent link after creation
    assert repo.add_agent_uses("math-agent", first.adapter_id) is True
    assert repo.add_agent_uses("code-agent", first.adapter_id) is True  # idempotent upsert
    assert repo.agents_of_adapter(first.adapter_id) == ["code-agent", "math-agent"]
    assert repo.add_agent_uses("code-agent", _adapter("ghost").adapter_id) is False
    with pytest.raises(ValueError, match="agent_id"):
        repo.add_agent_uses(" ", first.adapter_id)
    # repeated add keeps a single edge per (agent, adapter)
    edges = [
        edge for edge in repo.list_edges(kind=EdgeKind.AGENT_USES) if edge.src_id == "code-agent"
    ]
    assert len(edges) == 2

    # delete removes the row and its incoming AGENT_USES edges only
    assert repo.delete_adapter(first.adapter_id) is True
    assert repo.get_adapter(first.adapter_id) is None
    assert repo.agents_of_adapter(first.adapter_id) == []
    assert [row.adapter_id for row in repo.adapters_of_agent("code-agent")] == [second.adapter_id]
    assert [row.adapter_id for row in repo.adapters_of_agent("math-agent")] == []
    assert all(edge.dst_id == str(second.adapter_id) for edge in repo.list_edges())
    assert repo.delete_adapter(first.adapter_id) is False
    assert [row.adapter_id for row in repo.list_adapters()] == [second.adapter_id]


def test_delete_adapter_keeps_unrelated_edges(repo: SqliteIndexRepository) -> None:
    adapter = _register(repo, _adapter("keep-edges"), ("code-agent",))
    other_id = str(_adapter("other").adapter_id)
    repo.add_edge(
        "capsule-1",
        NodeType.CAPSULE,
        other_id,
        NodeType.ADAPTER,
        EdgeKind.AGENT_USES,
    )
    assert repo.delete_adapter(adapter.adapter_id) is True
    remaining = repo.list_edges()
    assert [(edge.src_id, edge.dst_id) for edge in remaining] == [("capsule-1", other_id)]


def test_record_adapter_access(repo: SqliteIndexRepository) -> None:
    adapter = _register(repo, _adapter("accessed"))
    assert repo.record_adapter_access(adapter.adapter_id, now=T1) is True
    row = repo.get_adapter(adapter.adapter_id)
    assert row is not None
    assert row.access_count == 1
    assert row.last_accessed_at == T1 and row.updated_at == T1
    assert row.content_status is ContentStatus.ACTIVE  # status is not touched
    assert repo.record_adapter_access(adapter.adapter_id, now=T1) is True
    row = repo.get_adapter(adapter.adapter_id)
    assert row is not None and row.access_count == 2
    assert repo.record_adapter_access(_adapter("ghost").adapter_id) is False
    # default clock is "now": the anchor moves forward
    assert repo.record_adapter_access(adapter.adapter_id) is True
    row = repo.get_adapter(adapter.adapter_id)
    assert row is not None and row.access_count == 3
    assert row.last_accessed_at > T1


def test_repository_satisfies_protocol(repo: SqliteIndexRepository) -> None:
    from capsule_memory.index.repository import IndexRepository

    assert isinstance(repo, IndexRepository)


# --- capsules: adapter_ids / agent_id mirror --------------------------------------------


def test_create_capsule_stores_adapter_ids_and_agent_id(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(
        seq=0, adapter_ids=["adapter-1", "adapter-2"], agent_id="code-agent"
    )
    repo.create_capsule(capsule)
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.adapter_ids == ("adapter-1", "adapter-2")
    assert row.agent_id == "code-agent"
    stored = repo.store.connection.execute(
        "SELECT adapter_ids, agent_id FROM capsules WHERE capsule_id = ?",
        (str(capsule.capsule_id),),
    ).fetchone()
    assert stored["adapter_ids"] == '["adapter-1", "adapter-2"]'
    assert stored["agent_id"] == "code-agent"
    assert repo.list_capsules()[0].adapter_ids == ("adapter-1", "adapter-2")

    plain = capsule_factory(seq=1)
    repo.create_capsule(plain)
    plain_row = repo.get_capsule(plain.capsule_id)
    assert plain_row is not None
    assert plain_row.adapter_ids == () and plain_row.agent_id is None


# --- kind checks in group resolution -----------------------------------------------------


def test_resolve_group_rejects_agent_and_accepts_groups(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    seed_nsi(repo.nsi_store, SEED_PATH, now=T0)
    version = repo.nsi_current_version()

    # agent entry as IN_GROUP -> kind mismatch
    bad = capsule_factory(seq=0, nsi_version=version)
    repo.create_capsule(bad, group_id="code-agent")
    assert repo.capsule_group_entry_id(bad.capsule_id) == "code-agent"
    with pytest.raises(NsiKindMismatchError, match="agent"):
        repo.resolve_group(bad.capsule_id)

    good = capsule_factory(seq=1, nsi_version=version)
    repo.create_capsule(good, group_id="code")
    resolved = repo.resolve_group(good.capsule_id)
    assert resolved.entry_id == "code" and resolved.entry_kind is NsiEntryKind.GROUP

    # resolve_nsi_entry honours expected_kind
    assert repo.resolve_nsi_entry("code-agent", expected_kind=NsiEntryKind.AGENT).entry_id == (
        "code-agent"
    )
    with pytest.raises(NsiKindMismatchError, match="group was expected"):
        repo.resolve_nsi_entry("code-agent")
    with pytest.raises(NsiKindMismatchError, match="agent was expected"):
        repo.resolve_nsi_entry("code", expected_kind=NsiEntryKind.AGENT)


def test_resolve_group_fallback_still_works_with_agents_in_nsi(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    seed_nsi(repo.nsi_store, SEED_PATH, now=T0)
    legacy = capsule_factory(seq=0, nsi_version="nsi-0.1")
    repo.create_capsule(legacy)
    resolved = repo.resolve_group(legacy.capsule_id)
    assert resolved.entry_id == "misc" and resolved.entry_kind is NsiEntryKind.GROUP
    assert resolved.dangling is True and resolved.fallback_used is True


def test_create_adapter_requires_seeded_nsi_only_for_bank_not_repository(
    repo: SqliteIndexRepository,
) -> None:
    # repository.create_adapter is low-level: it does not require NSI at all
    with pytest.raises(NsiNotSeededError):
        repo.nsi_current_version()
    adapter = _register(repo, _adapter("no-nsi"), ("code-agent",))
    assert repo.get_adapter(adapter.adapter_id) is not None


# --- migration: Phase 2 database -> Phase 3 ---------------------------------------------

_PHASE2_SCHEMA = """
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
    merged_into_id TEXT,
    split_into_ids TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (version_id, entry_id)
);
CREATE TABLE edges (
    src_id     TEXT NOT NULL,
    src_type   TEXT NOT NULL CHECK (src_type IN ('capsule', 'chunk', 'nsi_entry')),
    dst_id     TEXT NOT NULL,
    dst_type   TEXT NOT NULL CHECK (dst_type IN ('capsule', 'chunk', 'nsi_entry')),
    kind       TEXT NOT NULL CHECK (kind IN ('SEQ_NEXT', 'SEQ_PREV', 'SEMANTIC_KNN',
                                              'PROVENANCE', 'CHUNK_OF', 'IN_GROUP')),
    ordinal    INTEGER NOT NULL DEFAULT 0 CHECK (ordinal >= 0),
    weight     REAL,
    metadata   TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, kind, ordinal)
);
CREATE INDEX idx_edges_src ON edges(src_id, kind);
CREATE INDEX idx_edges_dst ON edges(dst_id, kind);
"""


def test_phase2_database_is_migrated_to_phase3(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path = tmp_path / "index.db"
    old_capsule = capsule_factory(seq=0, nsi_version=1, summary="старая капсула")
    embedding = encode_embedding([1.0] + [0.0] * (DIM - 1))
    chunk_embedding = encode_embedding(embed_tokens((1, 2, 3), DIM))
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_PHASE2_SCHEMA)
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, file_path, "
            "token_count, embedding, access_count, attention_ema, created_at, updated_at, "
            "last_accessed_at) VALUES (?, 's', 0, ?, ?, 't', 'm', '1', 'draft', 'active', "
            "'old', NULL, 5, ?, 2, 0.5, ?, ?, ?)",
            (
                str(old_capsule.capsule_id),
                T0.isoformat(),
                old_capsule.content_hash,
                embedding,
                T0.isoformat(),
                T0.isoformat(),
                T1.isoformat(),
            ),
        )
        for chunk in ((0, 0, 3), (1, 3, 5)):
            conn.execute(
                "INSERT INTO chunks (capsule_id, chunk_id, token_start, token_end, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(old_capsule.capsule_id), chunk[0], chunk[1], chunk[2], chunk_embedding),
            )
        conn.execute(
            "INSERT INTO nsi_versions (version_id, created_at, comment) VALUES (1, ?, 'seed')",
            (T0.isoformat(),),
        )
        for entry_id in ("misc", "general"):
            conn.execute(
                "INSERT INTO nsi_entries_versioned (version_id, entry_id, canonical_name, "
                "aliases, status, merged_into_id, split_into_ids, created_at) "
                "VALUES (1, ?, ?, '[]', 'active', NULL, '[]', ?)",
                (entry_id, entry_id, T0.isoformat()),
            )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES (?, 'capsule', 'misc', 'nsi_entry', 'IN_GROUP', 0, ?)",
            (str(old_capsule.capsule_id), T0.isoformat()),
        )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, created_at) "
            "VALUES (?, 'capsule', ?, 'chunk', 'CHUNK_OF', 0, ?)",
            (str(old_capsule.capsule_id), f"{old_capsule.capsule_id}#0", T0.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()

    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as repository:
        conn = repository.store.connection
        capsule_cols = {row["name"] for row in conn.execute("PRAGMA table_info(capsules)")}
        assert {"adapter_ids", "agent_id"} <= capsule_cols
        nsi_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(nsi_entries_versioned)")
        }
        assert "entry_kind" in nsi_cols
        edge_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'edges'"
        ).fetchone()["sql"]
        assert "AGENT_USES" in edge_sql and "'adapter'" in edge_sql
        assert "IN_GROUP" in edge_sql
        tables = {
            row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "adapters" in tables

        # old capsule row: columns added with defaults, everything else preserved
        old_row = repository.get_capsule(old_capsule.capsule_id)
        assert old_row is not None
        assert old_row.adapter_ids == () and old_row.agent_id is None
        assert old_row.summary == "old"
        assert old_row.access_count == 2 and old_row.attention_ema == pytest.approx(0.5)
        assert old_row.last_accessed_at == T1
        # old edges survived the rebuild, old NSI snapshot reads as groups
        kinds = sorted(edge.kind.value for edge in repository.list_edges())
        assert kinds == ["CHUNK_OF", "IN_GROUP"]
        assert repository.resolve_group(old_capsule.capsule_id).entry_id == "misc"
        assert [item.entry_id for item in repository.nsi_store.list_current_entries()] == [
            "general",
            "misc",
        ]
        assert repository.nsi_store.list_current_agents() == []

        # Phase 3 entities can now be created in the migrated database
        added = repository.nsi_store.add_entry(
            "code-agent", entry_id="code-agent", entry_kind=NsiEntryKind.AGENT, now=T1
        )
        assert added.version_id == 2 and added.entry.entry_kind is NsiEntryKind.AGENT
        adapter = make_adapter(
            name="code-helper",
            role="code-assistant",
            rank=2,
            alpha=4.0,
            d_model=3,
            created_at=T1,
            nsi_version=repository.nsi_current_version(),
        )
        repository.create_adapter(
            adapter, file_path=tmp_path / "adapters" / "code-helper.adpt", agent_ids=["code-agent"]
        )
        assert [row.adapter_id for row in repository.adapters_of_agent("code-agent")] == [
            adapter.adapter_id
        ]
        new_capsule = capsule_factory(
            seq=1,
            nsi_version=repository.nsi_current_version(),
            adapter_ids=[str(adapter.adapter_id)],
            agent_id="code-agent",
        )
        repository.create_capsule(new_capsule, group_id="general")
        new_row = repository.get_capsule(new_capsule.capsule_id)
        assert new_row is not None
        assert new_row.adapter_ids == (str(adapter.adapter_id),)
        assert new_row.agent_id == "code-agent"
        assert repository.resolve_group(new_capsule.capsule_id).entry_id == "general"

    # reopening the migrated database is a no-op and keeps the data
    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as reopened:
        assert reopened.get_capsule(old_capsule.capsule_id).adapter_ids == ()  # type: ignore[union-attr]
        assert reopened.get_adapter(adapter.adapter_id) is not None
        assert reopened.agents_of_adapter(adapter.adapter_id) == ["code-agent"]
        assert len(reopened.list_edges(kind=EdgeKind.AGENT_USES)) == 1


def test_migrated_phase1_database_also_gets_phase3_columns(tmp_path: Path) -> None:
    """The Phase 1 -> current chain (existing migration test) also adds Phase 3 columns."""
    db_path = tmp_path / "phase1.db"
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
        conn.commit()
    finally:
        conn.close()
    with SqliteIndex(db_path) as index:
        capsule_pragma = index.connection.execute("PRAGMA table_info(capsules)")
        capsule_cols = {row["name"] for row in capsule_pragma}
        assert {"last_accessed_at", "adapter_ids", "agent_id"} <= capsule_cols
        chunk_pragma = index.connection.execute("PRAGMA table_info(chunks)")
        chunk_cols = {row["name"] for row in chunk_pragma}
        assert "embedding" in chunk_cols
        edge_sql = index.connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'edges'"
        ).fetchone()["sql"]
        assert "AGENT_USES" in edge_sql and "'adapter'" in edge_sql
        tables = {
            row["name"]
            for row in index.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"adapters", "nsi_versions", "nsi_entries_versioned"} <= tables
        # the rebuilt edges table accepts an AGENT_USES edge between the new node kinds
        index.upsert_edge(
            EdgeRow(
                src_id="code-agent",
                src_type=NodeType.NSI_ENTRY,
                dst_id="adapter-1",
                dst_type=NodeType.ADAPTER,
                kind=EdgeKind.AGENT_USES,
                weight=None,
                metadata=None,
                created_at=T0,
            )
        )
        assert len(index.list_edges(kind=EdgeKind.AGENT_USES)) == 1


def test_adapter_row_defaults_and_status_enum() -> None:
    adapter = _adapter()
    row = AdapterRow(
        adapter_id=adapter.adapter_id,
        name="x",
        role="y",
        rank=2,
        alpha=4.0,
        d_model=3,
        dtype="float32",
        target_modules=("q_proj",),
        file_path=None,
        content_hash=adapter.content_hash,
        nsi_version=1,
        created_at=T0,
        updated_at=T0,
        content_status=ContentStatus.ARCHIVED,
        last_accessed_at=T0,
    )
    assert row.access_count == 0
    assert row.content_status is ContentStatus.ARCHIVED
    assert UUID(str(adapter.adapter_id)).version == 7
    assert Outcome.DRAFT.value == "draft"
