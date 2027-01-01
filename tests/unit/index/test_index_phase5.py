"""Phase 5 index tests: Embedder ownership and two vector spaces, adapters.embedding
migration (4 -> 5) with backfill/recompute, adapter ANN + semantic adapter search,
skipping mismatched capsule/chunk vectors, provenance_dependents and cascade delete."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter, make_adapter
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.embedding import (
    Embedder,
    HashEmbedder,
    adapter_embedding_text,
    embed_text,
    embed_tokens,
    hash_tokens,
)
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.ann import AdapterAnnIndex, BruteForceIndex
from capsule_memory.index.repository import (
    AdapterHit,
    ProvenanceDependentsError,
    SqliteIndexRepository,
    decode_embedding,
    encode_embedding,
)
from capsule_memory.index.sqlite_store import (
    AdapterRow,
    EdgeKind,
    NodeType,
    SqliteIndex,
)
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
T2 = T0 + timedelta(hours=2)
DIM = 8
SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"


class _FakeEmbedder:
    """Deterministic text embedder with a custom dim and optional explicit vectors."""

    def __init__(
        self,
        dim: int = 4,
        vectors: dict[str, tuple[float, ...]] | None = None,
        *,
        model_name: str = "fake",
    ) -> None:
        self._dim = dim
        self._vectors = dict(vectors) if vectors is not None else {}
        self._model_name = model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        if text in self._vectors:
            return self._vectors[text]
        idx = sum(ord(ch) for ch in text) % self._dim
        raw = [0.0] * self._dim
        raw[idx] = 1.0
        raw[(idx + 1) % self._dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Configure structlog JSON output per test (stdlib caplog captures the records)."""
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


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


def _adapter(name: str = "code-helper", role: str = "role") -> Adapter:
    return make_adapter(
        name=name,
        role=role,
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=T0,
        nsi_version=1,
    )


def _register(
    repository: SqliteIndexRepository, name: str = "code-helper", role: str = "role"
) -> Adapter:
    adapter = _adapter(name, role)
    repository.create_adapter(adapter, file_path=Path(f"{adapter.adapter_id}.adpt"))
    return adapter


def _prov(
    source_id: Any, start: int = 0, end: int = 2, reason: str = "ann_chunk"
) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source_id, slice_range=TokenRange(start, end), reason=reason
    )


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


# --- Phase 4 -> Phase 5 migration --------------------------------------------------------

_PHASE4_SCHEMA = """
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
    kv_checkpoint_path TEXT,
    kv_checkpoint_created_at TEXT,
    PRIMARY KEY (capsule_id, chunk_id),
    CHECK (token_end >= token_start)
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
"""


def _write_phase4_db(db_path: Path, capsule: Capsule, adapter: Adapter) -> None:
    # A real Phase 4 DB references a capsule file on disk; chunks rebuild needs its tokens.
    capsule_path = db_path.parent / "capsules" / f"{capsule.capsule_id}.capsule"
    capsule_path.parent.mkdir(parents=True, exist_ok=True)
    CapsuleWriter().write(capsule, capsule_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_PHASE4_SCHEMA)
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, "
            "file_path, token_count, embedding, access_count, attention_ema, created_at, "
            "updated_at, last_accessed_at, adapter_ids, agent_id) "
            "VALUES (?, 's', 0, ?, ?, 't', 'm', '\"1\"', 'draft', 'active', ?, ?, 5, ?, "
            "0, 0.0, ?, ?, ?, '[]', NULL)",
            (
                str(capsule.capsule_id),
                T0.isoformat(),
                capsule.content_hash,
                capsule.summary,
                str(capsule_path),
                encode_embedding(embed_text(capsule.summary, DIM)),
                T0.isoformat(),
                T0.isoformat(),
                T0.isoformat(),
            ),
        )
        for chunk_id, token_start, token_end, tokens in ((0, 0, 3, (1, 2, 3)), (1, 3, 5, (4, 5))):
            conn.execute(
                "INSERT INTO chunks (capsule_id, chunk_id, token_start, token_end, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(capsule.capsule_id),
                    chunk_id,
                    token_start,
                    token_end,
                    encode_embedding(embed_tokens(tokens, DIM)),
                ),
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
            "VALUES (?, 'capsule', ?, 'chunk', 'CHUNK_OF', 0, ?)",
            (str(capsule.capsule_id), f"{capsule.capsule_id}#0", T0.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def test_phase4_database_migrates_adapters_embedding_and_backfills(
    tmp_path: Path,
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "index.db"
    capsule = capsule_factory(seq=0, nsi_version=1, summary="alpha capsule")
    adapter = _adapter("code-helper", "code-assistant")
    _write_phase4_db(db_path, capsule, adapter)

    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as repository:
        conn = repository.store.connection
        adapter_cols = {row["name"] for row in conn.execute("PRAGMA table_info(adapters)")}
        assert "embedding" in adapter_cols

        expected = repository.embedder.embed(
            adapter_embedding_text(adapter.name, adapter.role)
        )
        assert expected == HashEmbedder(dim=DIM).embed("code-helper code-assistant")
        row = repository.get_adapter(adapter.adapter_id)
        assert row is not None
        assert row.embedding == encode_embedding(expected)
        assert row.content_status is ContentStatus.STALE  # status preserved
        assert repository.store.list_adapters_without_embedding() == []

        # warning logged on backfill; the adapter is searchable in the text space
        rebuilt = _events(caplog, "adapter_embeddings_rebuilt")
        assert len(rebuilt) == 1
        assert rebuilt[0]["backfilled"] == 1
        assert rebuilt[0]["dim_mismatch"] == 0
        assert rebuilt[0]["adapter_ids"] == [str(adapter.adapter_id)]
        assert row.embedding_model == "hash"
        hits = repository.find_similar_adapters(expected, 5)
        assert [hit.adapter_id for hit in hits] == [adapter.adapter_id]  # stale participates
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)

        # 0.8.0: migrated capsule/chunk rows have NULL embedding_model -> warnings, excluded
        # from the ANN until an explicit rebuild fills the metadata.
        assert _events(caplog, "capsule_embeddings_model_mismatch")[0]["count"] == 1
        assert _events(caplog, "chunk_embeddings_model_mismatch")[0]["count"] == 2
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is True
        assert repository.adapter_embeddings_need_rebuild is False
        assert repository.find_similar("alpha capsule", 5) == []
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), DIM), 5) == []

        report = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report.capsules_rebuilt == 1
        assert report.chunks_rebuilt == 2
        assert report.adapters_rebuilt == 0  # adapter was auto-healed on open
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False
        assert [h.capsule_id for h in repository.find_similar("alpha capsule", 5)] == [
            capsule.capsule_id
        ]
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), DIM), 5)
        rebuilt_capsule = repository.get_capsule(capsule.capsule_id)
        assert rebuilt_capsule is not None and rebuilt_capsule.embedding_model == "hash"
        chunks = repository.store.list_chunks(capsule.capsule_id)
        assert [chunk.embedding_model for chunk in chunks] == ["hash", "hash"]

    # reopening after rebuild is idempotent: no warnings, no backfill, embeddings untouched
    caplog.clear()
    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as reopened:
        assert _events(caplog, "adapter_embeddings_rebuilt") == []
        assert _events(caplog, "capsule_embeddings_model_mismatch") == []
        assert _events(caplog, "chunk_embeddings_model_mismatch") == []
        row = reopened.get_adapter(adapter.adapter_id)
        assert row is not None and row.embedding == encode_embedding(expected)
        assert row.embedding_model == "hash"


def test_phase1_chain_adds_adapters_embedding_column(tmp_path: Path) -> None:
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
        adapter_pragma = index.connection.execute("PRAGMA table_info(adapters)")
        assert "embedding" in {row["name"] for row in adapter_pragma}
        capsule_pragma = index.connection.execute("PRAGMA table_info(capsules)")
        assert {"last_accessed_at", "adapter_ids", "agent_id"} <= {
            row["name"] for row in capsule_pragma
        }


# --- embedder ownership and two vector spaces --------------------------------------------


def test_from_settings_owns_embedder(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(
        embedding_dim=12,
        vocab_size=500,
        ann_backend="brute",
        embed_backend="hash",
    )
    with SqliteIndexRepository.from_settings(settings) as repository:
        assert isinstance(repository.embedder, HashEmbedder)
        assert repository.embedder.dim == 12
        assert repository.embedder.embed("текст") == tuple(
            embed_text("текст", 12, vocab_size=500)
        )
    injected = _FakeEmbedder(dim=3)
    with SqliteIndexRepository.from_settings(settings, embedder=injected) as repository:
        assert repository.embedder is injected


def test_capsule_text_space_and_chunk_hash_space_do_not_mix(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
) -> None:
    settings = make_settings(embedding_dim=DIM, ann_backend="brute")
    embedder = _FakeEmbedder(
        dim=3,
        vectors={
            "alpha": (1.0, 0.0, 0.0),
            "beta": (0.0, 1.0, 0.0),
            "gamma": (0.0, 0.0, 1.0),
        },
    )
    with SqliteIndexRepository.from_settings(settings, embedder=embedder) as repository:
        alpha = capsule_factory(seq=0, session_id="s", summary="alpha")
        beta = capsule_factory(seq=1, session_id="s", summary="beta")
        repository.create_capsule(alpha)
        repository.create_capsule(beta)

        # capsule embeddings live in the text space (embedder.dim = 3)
        row = repository.get_capsule(alpha.capsule_id)
        assert row is not None
        assert len(row.embedding) == 3 * 4
        assert decode_embedding(row.embedding, 3) == pytest.approx([1.0, 0.0, 0.0])
        # chunk embeddings stay in the hash space (embedding_dim = 8)
        chunks = repository.store.list_chunks(alpha.capsule_id)
        assert [len(chunk.embedding or b"") for chunk in chunks] == [DIM * 4, DIM * 4]
        assert decode_embedding(chunks[0].embedding or b"", DIM) == pytest.approx(
            embed_tokens((1, 2, 3), DIM), abs=1e-6
        )

        hits = repository.find_similar("beta", 1)
        assert [hit.capsule_id for hit in hits] == [beta.capsule_id]
        assert hits[0].score == pytest.approx(1.0)
        assert [hit.capsule_id for hit in repository.find_similar("alpha", 1)] == [
            alpha.capsule_id
        ]
        # a text-space query vector is not a valid chunk-space query (different dims)
        with pytest.raises(ValueError, match="dimension"):
            repository.find_similar_chunks(embedder.embed("beta"), 1)
        chunk_hits = repository.find_similar_chunks(embed_tokens((1, 2, 3), DIM), 5)
        assert chunk_hits and chunk_hits[0].score == pytest.approx(1.0, abs=1e-6)
        assert chunk_hits[0].capsule_id in {alpha.capsule_id, beta.capsule_id}

        # adapters use the same text embedder
        adapter = _adapter("code-helper", "role")
        repository.create_adapter(adapter, file_path=Path("a.adpt"))
        adapter_row = repository.get_adapter(adapter.adapter_id)
        assert adapter_row is not None and adapter_row.embedding is not None
        assert decode_embedding(adapter_row.embedding, 3) == pytest.approx(
            list(embedder.embed("code-helper role"))
        )
        assert [
            hit.adapter_id
            for hit in repository.find_similar_adapters(
                embedder.embed("code-helper role"), 5
            )
        ] == [adapter.adapter_id]


def test_switching_embedder_skips_incompatible_vectors_and_keeps_blobs(
    tmp_path: Path,
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "index.db"
    old_text = capsule_factory(seq=0, session_id="s", summary="alpha capsule")
    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as first:
        first.create_capsule(old_text)
        old_capsule_blob = first.get_capsule(old_text.capsule_id).embedding  # type: ignore[union-attr]
        old_chunk_blobs = [
            chunk.embedding for chunk in first.store.list_chunks(old_text.capsule_id)
        ]

    # switch to a different text dim (4) AND a different hash/chunk dim (16)
    caplog.clear()
    new_embedder = _FakeEmbedder(dim=4)
    with SqliteIndexRepository(
        db_path, embedding_dim=16, ann_backend="brute", embedder=new_embedder
    ) as switched:
        skipped = _events(caplog, "ann_vectors_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_vectors"] == 1
        assert skipped[0]["chunk_vectors"] == 2
        assert skipped[0]["adapter_vectors"] == 0
        assert switched.find_similar("alpha capsule", 5) == []
        assert switched.find_similar_chunks(embed_tokens((1, 2, 3), 16), 5) == []
        # old BLOBs stay in SQLite untouched
        assert switched.get_capsule(old_text.capsule_id).embedding == old_capsule_blob  # type: ignore[union-attr]
        assert [
            chunk.embedding for chunk in switched.store.list_chunks(old_text.capsule_id)
        ] == old_chunk_blobs

        # new capsules/chunks are written with the current spaces
        new_text = capsule_factory(seq=1, session_id="s", summary="новый текст")
        switched.create_capsule(new_text)
        new_row = switched.get_capsule(new_text.capsule_id)
        assert new_row is not None and len(new_row.embedding) == 4 * 4
        assert decode_embedding(new_row.embedding, 4) == pytest.approx(
            list(new_embedder.embed("новый текст"))
        )
        new_chunks = switched.store.list_chunks(new_text.capsule_id)
        assert [len(chunk.embedding or b"") for chunk in new_chunks] == [16 * 4, 16 * 4]
        assert [hit.capsule_id for hit in switched.find_similar("новый текст", 5)] == [
            new_text.capsule_id
        ]
        assert switched.find_similar_chunks(embed_tokens((1, 2, 3), 16), 5)

    # returning to the original backend makes the old vectors searchable again
    caplog.clear()
    with SqliteIndexRepository(db_path, embedding_dim=DIM, ann_backend="brute") as back:
        skipped = _events(caplog, "ann_vectors_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_vectors"] == 1  # the new (4-dim) capsule is skipped
        assert skipped[0]["chunk_vectors"] == 2  # the new (16-dim) chunks are skipped
        assert [hit.capsule_id for hit in back.find_similar("alpha capsule", 5)] == [
            old_text.capsule_id
        ]
        assert back.find_similar_chunks(embed_tokens((1, 2, 3), DIM), 5)


# --- adapter ANN, create/delete, find_similar_adapters, rebuild --------------------------


def test_adapter_ann_index_wrapper() -> None:
    index = AdapterAnnIndex(BruteForceIndex(2))
    adapter_id = _adapter().adapter_id
    assert AdapterAnnIndex.item_id(adapter_id) == str(adapter_id)
    index.add_adapter(adapter_id, (1.0, 0.0))
    assert len(index) == 1
    found = index.search_adapters((1.0, 0.0), 3)
    assert found[0][0] == str(adapter_id) and found[0][1] == pytest.approx(1.0)
    index.add_adapter(adapter_id, (0.0, 1.0))  # replace
    assert len(index) == 1
    assert index.search_adapters((0.0, 1.0), 1)[0][1] == pytest.approx(1.0)
    index.delete_adapter(adapter_id)
    assert len(index) == 0
    index.delete_adapter("missing")  # no-op


def test_create_adapter_embeddings_validation_and_ann_updates(tmp_path: Path) -> None:
    embedder = _FakeEmbedder(dim=4)
    db_path = tmp_path / "index.db"
    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", embedder=embedder
    ) as repository:
        computed = _adapter("code-helper", "role")
        repository.create_adapter(computed, file_path=Path("computed.adpt"))
        computed_row = repository.get_adapter(computed.adapter_id)
        assert computed_row is not None
        expected = embedder.embed("code-helper role")
        assert computed_row.embedding == encode_embedding(expected)
        assert len(repository._adapter_ann) == 1
        hits = repository.find_similar_adapters(expected, 5)
        assert hits and isinstance(hits[0], AdapterHit)
        assert hits[0].adapter_id == computed.adapter_id
        assert (hits[0].name, hits[0].role) == ("code-helper", "role")
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)

        # explicit embedding is validated, stored and indexed
        explicit_vec = (0.0, 1.0, 0.0, 0.0)
        explicit = _adapter("explicit-one", "role")
        repository.create_adapter(
            explicit,
            file_path=Path("explicit.adpt"),
            agent_ids=("code-agent",),
            embedding=explicit_vec,
        )
        explicit_row = repository.get_adapter(explicit.adapter_id)
        assert explicit_row is not None
        assert explicit_row.embedding == encode_embedding(explicit_vec)
        assert repository.agents_of_adapter(explicit.adapter_id) == ["code-agent"]
        explicit_hits = repository.find_similar_adapters(explicit_vec, 1)
        assert explicit_hits[0].adapter_id == explicit.adapter_id
        assert explicit_hits[0].score == pytest.approx(1.0, abs=1e-5)

        # an already packed float32 BLOB is accepted too (AdapterBank/test callers)
        packed_vec = (0.0, 0.0, 1.0, 0.0)
        packed = _adapter("packed-one", "role")
        repository.create_adapter(
            packed,
            file_path=Path("packed.adpt"),
            embedding=encode_embedding(packed_vec),
        )
        packed_row = repository.get_adapter(packed.adapter_id)
        assert packed_row is not None
        assert packed_row.embedding == encode_embedding(packed_vec)
        assert repository.find_similar_adapters(packed_vec, 1)[0].adapter_id == packed.adapter_id
        with pytest.raises(ValueError, match="wrong dimension"):
            repository.create_adapter(
                _adapter("packed-bad", "role"),
                file_path=Path("packed-bad.adpt"),
                embedding=b"short",
            )
        assert len(repository.list_adapters()) == 3
        assert len(repository._adapter_ann) == 3

        # validation happens before any state change (no row, no ANN entry)
        bad_cases: list[tuple[dict[str, Any], str]] = [
            ({"embedding": (1.0, 0.0, 0.0)}, "dimension"),
            ({"embedding": (0.0, 0.0, 0.0, 0.0)}, "zero vector"),
            ({"embedding": (1.0, float("nan"), 0.0, 0.0)}, "non-finite"),
            ({"embedding": (float("inf"), 0.0, 0.0, 0.0)}, "non-finite"),
            ({"agent_ids": ["ok", "  "]}, "agent_ids"),
        ]
        for index, (kwargs, message) in enumerate(bad_cases):
            with pytest.raises(ValueError, match=message):
                repository.create_adapter(
                    _adapter(f"bad-{index}", "role"), file_path=Path("bad.adpt"), **kwargs
                )
        assert len(repository.list_adapters()) == 3
        assert len(repository._adapter_ann) == 3

        # duplicate name: transaction rolls back and the failed adapter is not indexed
        duplicate = _adapter("code-helper", "role")
        with pytest.raises(sqlite3.IntegrityError):
            repository.create_adapter(duplicate, file_path=Path("dup.adpt"))
        assert len(repository.list_adapters()) == 3
        assert len(repository._adapter_ann) == 3
        assert all(
            hit.adapter_id != duplicate.adapter_id
            for hit in repository.find_similar_adapters(embedder.embed("code-helper role"), 5)
        )

        # delete removes the row and the ANN vector
        assert repository.delete_adapter(computed.adapter_id) is True
        assert len(repository._adapter_ann) == 2
        assert all(
            hit.adapter_id != computed.adapter_id
            for hit in repository.find_similar_adapters(expected, 5)
        )
        assert repository.delete_adapter(computed.adapter_id) is False
        assert len(repository._adapter_ann) == 2


def test_rebuild_adapter_ann_recomputes_corrupt_and_null_embeddings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder = _FakeEmbedder(dim=4)
    db_path = tmp_path / "index.db"
    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", embedder=embedder
    ) as repository:
        first = _register(repository, "code-helper", "role")
        second = _register(repository, "math-helper", "role")
        conn = repository.store.connection
        conn.execute(
            "UPDATE adapters SET embedding = ? WHERE adapter_id = ?",
            (b"short", str(first.adapter_id)),
        )
        conn.execute(
            "UPDATE adapters SET embedding = NULL WHERE adapter_id = ?",
            (str(second.adapter_id),),
        )
        assert [row.adapter_id for row in repository.store.list_adapters_without_embedding()] == [
            second.adapter_id
        ]
        assert repository.store.set_adapter_embedding(
            UUID(int=0), b"12345678abcdefgh", "fake"
        ) is False
        caplog.clear()

        repository.rebuild_adapter_ann()
        rebuilt = _events(caplog, "adapter_embeddings_rebuilt")
        assert len(rebuilt) == 1
        assert rebuilt[0]["count"] == 2
        assert rebuilt[0]["backfilled"] == 1
        assert rebuilt[0]["dim_mismatch"] == 1
        assert rebuilt[0]["adapter_ids"] == sorted(
            [str(first.adapter_id), str(second.adapter_id)]
        )
        for adapter, text in ((first, "code-helper role"), (second, "math-helper role")):
            row = repository.get_adapter(adapter.adapter_id)
            assert row is not None
            assert row.embedding == encode_embedding(embedder.embed(text))
            hits = repository.find_similar_adapters(embedder.embed(text), 1)
            assert hits and hits[0].adapter_id == adapter.adapter_id


def test_find_similar_adapters_skips_archived_grows_batches_and_filters_score(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    vectors = {
        "arch1 role": (1.0, 0.0),
        "arch2 role": (1.0, 0.1),
        "arch3 role": (1.0, 0.2),
        "arch4 role": (1.0, 0.3),
        "stale1 role": (1.0, 0.4),
        "keep1 role": (1.0, 0.5),
        "keep2 role": (1.0, 1.0),
        "far role": (0.0, 1.0),
    }
    embedder = _FakeEmbedder(dim=2, vectors=vectors)
    with SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute", embedder=embedder
    ) as repository:
        adapters: dict[str, Adapter] = {}
        for name in vectors:
            adapter = _register(repository, name.removesuffix(" role"), "role")
            adapters[name] = adapter
        for name in ("arch1 role", "arch2 role", "arch3 role", "arch4 role"):
            repository.update_adapter_content_status(
                adapters[name].adapter_id, ContentStatus.ARCHIVED, now=T0
            )
        repository.update_adapter_content_status(
            adapters["stale1 role"].adapter_id, ContentStatus.STALE, now=T0
        )
        query = (1.0, 0.0)

        # top_k=1: the first batch (4) is all archived, the lookup grows and finds stale1
        caplog.clear()
        hits = repository.find_similar_adapters(query, 1)
        assert [hit.adapter_id for hit in hits] == [adapters["stale1 role"].adapter_id]
        assert hits[0].score == pytest.approx(1.0 / math.sqrt(1.0 + 0.16), abs=1e-4)
        skipped = _events(caplog, "adapter_archived_skipped")
        assert len(skipped) == 1
        assert skipped[0]["source"] == "semantic"
        assert skipped[0]["count"] == 4
        assert skipped[0]["adapter_ids"] == sorted(
            str(adapters[name].adapter_id)
            for name in ("arch1 role", "arch2 role", "arch3 role", "arch4 role")
        )

        # top_k=2 returns stale1 and keep1 (stale participates, archived skipped)
        caplog.clear()
        hits = repository.find_similar_adapters(query, 2)
        assert [hit.adapter_id for hit in hits] == [
            adapters["stale1 role"].adapter_id,
            adapters["keep1 role"].adapter_id,
        ]
        assert hits[1].score == pytest.approx(1.0 / math.sqrt(1.0 + 0.25), abs=1e-4)
        assert _events(caplog, "adapter_archived_skipped")[0]["count"] == 4

        # min_score filters hits below the threshold (0.9285 >= 0.9 > 0.8944)
        caplog.clear()
        hits = repository.find_similar_adapters(query, 3, min_score=0.9)
        assert [hit.adapter_id for hit in hits] == [adapters["stale1 role"].adapter_id]
        assert _events(caplog, "adapter_archived_skipped")

        # threshold above every score: nothing is returned and archived ones are not "skipped"
        caplog.clear()
        assert repository.find_similar_adapters(query, 3, min_score=1.01) == []
        assert _events(caplog, "adapter_archived_skipped") == []

        with pytest.raises(ValueError, match="top_k"):
            repository.find_similar_adapters(query, 0)
        with pytest.raises(ValueError, match="dimension"):
            repository.find_similar_adapters((1.0, 0.0, 0.0), 1)


def test_find_similar_adapters_empty_index(
    tmp_path: Path,
) -> None:
    with SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute"
    ) as repository:
        assert repository.find_similar_adapters((1.0, 0.0), 2) == []
        assert repository.rebuild_adapter_ann() is None


# --- provenance dependents + cascade delete ----------------------------------------------


def test_provenance_dependents_dedupes_sorts_and_ignores_non_capsules(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s", summary="source")
    repo.create_capsule(source)
    dep_active = capsule_factory(
        seq=1,
        session_id="s",
        summary="dep-active",
        provenance_edges=(
            _prov(source.capsule_id, 0, 2, "ann_chunk"),
            _prov(source.capsule_id, 2, 4, "rotation_carry"),
        ),
    )
    dep_stale = capsule_factory(
        seq=2,
        session_id="s",
        summary="dep-stale",
        provenance_edges=(_prov(source.capsule_id),),
    )
    dep_archived = capsule_factory(
        seq=3,
        session_id="s",
        summary="dep-archived",
        provenance_edges=(_prov(source.capsule_id),),
    )
    for capsule in (dep_active, dep_stale, dep_archived):
        repo.create_capsule(capsule)
    repo.update_content_status(dep_stale.capsule_id, ContentStatus.STALE, now=T1)
    repo.update_content_status(dep_archived.capsule_id, ContentStatus.ARCHIVED, now=T1)
    # edges from a missing capsule and from a non-capsule node are ignored
    missing_id = "0195b7a0-0000-7000-8000-0000000000ff"
    repo.add_edge(
        missing_id, NodeType.CAPSULE, str(source.capsule_id), NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    repo.add_edge(
        missing_id, NodeType.ADAPTER, str(source.capsule_id), NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )

    dependents = repo.provenance_dependents(source.capsule_id)
    expected_ids = sorted(
        [dep_active.capsule_id, dep_stale.capsule_id, dep_archived.capsule_id], key=str
    )
    assert [row.capsule_id for row in dependents] == expected_ids
    statuses = {row.capsule_id: row.content_status for row in dependents}
    assert statuses == {
        dep_active.capsule_id: ContentStatus.ACTIVE,
        dep_stale.capsule_id: ContentStatus.STALE,
        dep_archived.capsule_id: ContentStatus.ARCHIVED,
    }
    assert repo.provenance_dependents(dep_active.capsule_id) == []
    assert repo.provenance_dependents(UUID(int=0)) == []


def test_delete_capsule_cascade_dangling_blocks_live_and_keeps_archived(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s", summary="src")
    active_dep = capsule_factory(
        seq=1,
        session_id="s",
        summary="active-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    stale_dep = capsule_factory(
        seq=2,
        session_id="s",
        summary="stale-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    archived_dep = capsule_factory(
        seq=3,
        session_id="s",
        summary="archived-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    for capsule in (source, active_dep, stale_dep, archived_dep):
        repo.create_capsule(capsule)
    repo.update_content_status(stale_dep.capsule_id, ContentStatus.STALE, now=T1)
    repo.update_content_status(archived_dep.capsule_id, ContentStatus.ARCHIVED, now=T1)

    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(source.capsule_id)
    assert excinfo.value.capsule_id == source.capsule_id
    assert excinfo.value.cascade == "dangling"
    assert excinfo.value.dependent_ids == tuple(
        sorted([str(active_dep.capsule_id), str(stale_dep.capsule_id)])
    )
    # nothing changed when the delete is blocked
    assert repo.get_capsule(source.capsule_id) is not None
    assert repo.get_capsule(active_dep.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert repo.get_capsule(stale_dep.capsule_id).content_status is ContentStatus.STALE  # type: ignore[union-attr]
    assert len(repo.list_edges(dst_id=str(source.capsule_id), kind=EdgeKind.PROVENANCE)) == 3

    # unknown cascade mode / naive now / missing target
    with pytest.raises(ValueError, match="unknown cascade"):
        repo.delete_capsule(source.capsule_id, cascade="explode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.delete_capsule(source.capsule_id, cascade="archive", now=datetime(2026, 1, 1))
    assert repo.delete_capsule(UUID(int=0), cascade="strict") is False

    # a source whose only dependent is archived can be deleted with the default cascade
    solo_source = capsule_factory(seq=10, session_id="s2", summary="solo-src")
    repo.create_capsule(solo_source)
    archived_child = capsule_factory(
        seq=11,
        session_id="s2",
        summary="archived-child",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(solo_source.capsule_id),),
    )
    repo.create_capsule(archived_child)
    assert repo.delete_capsule(solo_source.capsule_id) is True
    assert repo.get_capsule(solo_source.capsule_id) is None
    assert repo.get_capsule(archived_child.capsule_id) is not None
    dangling = repo.dangling_provenance(archived_child.capsule_id)
    assert [(edge.source_capsule_id, edge.dangling) for edge in dangling] == [
        (solo_source.capsule_id, True)
    ]

    # explicit keep_provenance_sources keeps an incoming PROVENANCE edge from a missing row
    kept_id = "0195b7a0-0000-7000-8000-0000000000aa"
    plain_source = capsule_factory(seq=20, session_id="s3", summary="plain-src")
    repo.create_capsule(plain_source)
    repo.add_edge(
        kept_id, NodeType.CAPSULE, str(plain_source.capsule_id), NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    assert repo.delete_capsule(plain_source.capsule_id, keep_provenance_sources=[kept_id]) is True
    remaining = repo.list_edges(dst_id=str(plain_source.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.src_id for edge in remaining] == [kept_id]


def test_delete_capsule_cascade_archive_archives_direct_dependents(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s", summary="source")
    active_dep = capsule_factory(
        seq=1,
        session_id="s",
        summary="active-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    stale_dep = capsule_factory(
        seq=2,
        session_id="s",
        summary="stale-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    archived_dep = capsule_factory(
        seq=3,
        session_id="s",
        summary="archived-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    grandchild = capsule_factory(
        seq=4,
        session_id="s",
        summary="grandchild",
        provenance_edges=(_prov(active_dep.capsule_id),),
    )
    for capsule in (source, active_dep, stale_dep, archived_dep, grandchild):
        repo.create_capsule(capsule)
    repo.update_content_status(stale_dep.capsule_id, ContentStatus.STALE, now=T1)
    repo.update_content_status(archived_dep.capsule_id, ContentStatus.ARCHIVED, now=T1)
    archived_before = repo.get_capsule(archived_dep.capsule_id)
    assert archived_before is not None and archived_before.updated_at == T1

    chunk_vec = embed_tokens((1, 2, 3), DIM)
    assert any(hit.capsule_id == source.capsule_id for hit in repo.find_similar("source", 10))
    assert any(
        hit.capsule_id == source.capsule_id
        for hit in repo.find_similar_chunks(chunk_vec, 10)
    )

    assert repo.delete_capsule(source.capsule_id, cascade="archive", now=T2) is True
    assert repo.get_capsule(source.capsule_id) is None
    assert repo.store.list_chunks(source.capsule_id) == []

    # active + stale dependents were archived in the same transaction with updated_at=now
    for dep in (active_dep, stale_dep):
        row = repo.get_capsule(dep.capsule_id)
        assert row is not None
        assert row.content_status is ContentStatus.ARCHIVED
        assert row.updated_at == T2
    # the already archived dependent is untouched
    archived_after = repo.get_capsule(archived_dep.capsule_id)
    assert archived_after is not None
    assert archived_after.content_status is ContentStatus.ARCHIVED
    assert archived_after.updated_at == T1
    # direct-only cascade: transitive dependents are not followed (Phase 6 adds
    # archive_transitive/strict)
    child_row = repo.get_capsule(grandchild.capsule_id)
    assert child_row is not None and child_row.content_status is ContentStatus.ACTIVE
    # ... its PROVENANCE edge to the now archived dependent became dangling on the fly
    child_dangling = repo.dangling_provenance(grandchild.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in child_dangling] == [
        (active_dep.capsule_id, True)
    ]

    # PROVENANCE edges of the direct dependents stay as dangling audit records
    for dep in (active_dep, stale_dep, archived_dep):
        dangling = repo.dangling_provenance(dep.capsule_id)
        assert [(e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling] == [
            (source.capsule_id, True, None)
        ]
    assert len(repo.list_edges(dst_id=str(source.capsule_id), kind=EdgeKind.PROVENANCE)) == 3

    # ANN indexes were cleaned up; deleting the source again reports False
    assert all(
        hit.capsule_id != source.capsule_id
        for hit in repo.find_similar("source", 10, exclude_archived=False)
    )
    assert all(
        hit.capsule_id != source.capsule_id
        for hit in repo.find_similar_chunks(chunk_vec, 10)
    )
    assert repo.delete_capsule(source.capsule_id, cascade="archive", now=T2) is False


def test_delete_capsule_cascade_archive_is_atomic(
    repo: SqliteIndexRepository,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s", summary="src")
    dep = capsule_factory(
        seq=1,
        session_id="s",
        summary="dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    repo.create_capsule(source)
    repo.create_capsule(dep)

    def _boom(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("delete failed")

    monkeypatch.setattr(repo.store, "delete_capsule", _boom)
    with pytest.raises(RuntimeError, match="delete failed"):
        repo.delete_capsule(source.capsule_id, cascade="archive", now=T2)
    # the dependent's archive was rolled back together with the failed delete
    source_row = repo.get_capsule(source.capsule_id)
    dep_row = repo.get_capsule(dep.capsule_id)
    assert source_row is not None
    assert dep_row is not None
    assert dep_row.content_status is ContentStatus.ACTIVE
    assert dep_row.updated_at == T0


def test_delete_capsule_cascade_strict_blocks_live_direct_dependents(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seed(repo)
    source = capsule_factory(seq=0, session_id="s", summary="src")
    active_dep = capsule_factory(
        seq=1,
        session_id="s",
        summary="active-dep",
        provenance_edges=(_prov(source.capsule_id),),
    )
    archived_dep = capsule_factory(
        seq=2,
        session_id="s",
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source.capsule_id),),
    )
    for capsule in (source, active_dep, archived_dep):
        repo.create_capsule(capsule)

    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(source.capsule_id, cascade="strict")
    assert excinfo.value.cascade == "strict"
    # Phase 6: only active/stale dependents block strict; archived ones do not
    assert excinfo.value.dependent_ids == (str(active_dep.capsule_id),)
    assert repo.get_capsule(source.capsule_id) is not None
    assert repo.get_capsule(active_dep.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert repo.get_capsule(archived_dep.capsule_id).content_status is ContentStatus.ARCHIVED  # type: ignore[union-attr]

    # archived-only dependents do not block strict (breaking change vs Phase 5)
    archived_only_source = capsule_factory(seq=10, session_id="s2", summary="src2")
    archived_child = capsule_factory(
        seq=11,
        session_id="s2",
        summary="child2",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(archived_only_source.capsule_id),),
    )
    repo.create_capsule(archived_only_source)
    repo.create_capsule(archived_child)
    assert repo.delete_capsule(archived_only_source.capsule_id, cascade="strict") is True
    assert repo.get_capsule(archived_only_source.capsule_id) is None
    assert repo.get_capsule(archived_child.capsule_id) is not None
    dangling_child = repo.dangling_provenance(archived_child.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_child] == [
        (archived_only_source.capsule_id, True)
    ]

    # without dependents strict deletes normally
    lonely = capsule_factory(seq=20, session_id="s3", summary="lonely")
    repo.create_capsule(lonely)
    assert repo.delete_capsule(lonely.capsule_id, cascade="strict") is True
    assert repo.get_capsule(lonely.capsule_id) is None


def test_hash_tokens_helpers_still_exported() -> None:
    # embed_text / hash_tokens are still available for the chunk/hash space
    tokens = hash_tokens("some text")
    assert tokens and len(embed_tokens(tokens, DIM)) == DIM
    assert isinstance(HashEmbedder(dim=DIM), Embedder)


def test_adapter_row_embedding_defaults_to_none() -> None:
    adapter = _adapter()
    row = AdapterRow(
        adapter_id=adapter.adapter_id,
        name=adapter.name,
        role=adapter.role,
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
        content_status=ContentStatus.ACTIVE,
        last_accessed_at=T0,
    )
    assert row.embedding is None
