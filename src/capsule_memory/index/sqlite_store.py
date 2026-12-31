"""SqliteIndex: low-level CRUD for graph nodes and edges with explicit transactions."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID

from capsule_memory.core.adapter import AdapterDtype
from capsule_memory.core.status import ContentStatus, Outcome

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class EdgeKind(StrEnum):
    """Edge kinds of the capsule graph."""

    SEQ_NEXT = "SEQ_NEXT"
    SEQ_PREV = "SEQ_PREV"
    SEMANTIC_KNN = "SEMANTIC_KNN"
    PROVENANCE = "PROVENANCE"
    CHUNK_OF = "CHUNK_OF"
    IN_GROUP = "IN_GROUP"  # capsule -> nsi_entry (the capsule's NSI group)
    AGENT_USES = "AGENT_USES"  # nsi_entry (agent) -> adapter (source of truth)


class NodeType(StrEnum):
    """Node types referenced by edges."""

    CAPSULE = "capsule"
    CHUNK = "chunk"
    NSI_ENTRY = "nsi_entry"
    ADAPTER = "adapter"


def chunk_node_id(capsule_id: UUID | str, chunk_id: int) -> str:
    """Stable node id for a chunk node used as a CHUNK_OF edge target."""
    return f"{capsule_id}#{chunk_id}"


@dataclass(frozen=True, slots=True)
class CapsuleRow:
    """Persisted capsule node (one row of ``capsules``)."""

    capsule_id: UUID
    session_id: str
    seq: int
    timestamp: datetime
    content_hash: str
    tokenizer_id: str
    model_id: str
    nsi_version: str | int
    outcome: Outcome
    content_status: ContentStatus
    summary: str
    file_path: Path | None
    token_count: int
    embedding: bytes
    access_count: int
    attention_ema: float
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime
    # Phase 3: applied LoRA stack (ordered) and the agent the answer was produced for.
    adapter_ids: tuple[str, ...] = ()
    agent_id: str | None = None
    # 0.8.0: text embedder model_name; None = legacy row migrated from <= 0.7.0.
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class AdapterRow:
    """Persisted adapter node (one row of ``adapters``). Matrices live in the .adpt file."""

    adapter_id: UUID
    name: str
    role: str
    rank: int
    alpha: float
    d_model: int
    dtype: str
    target_modules: tuple[str, ...]
    file_path: Path | None
    content_hash: str
    nsi_version: int
    created_at: datetime
    updated_at: datetime
    content_status: ContentStatus
    last_accessed_at: datetime
    access_count: int = 0
    # Phase 5: text-space embedding of adapter_embedding_text(name, role); None only for
    # rows migrated from a pre-Phase-5 database before the repository backfills them.
    embedding: bytes | None = None
    # 0.8.0: text embedder model_name; None = legacy row migrated from <= 0.7.0.
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class ChunkRow:
    """Persisted chunk node (one row of ``chunks``).

    ``embedding`` is ``None`` only for rows migrated from a Phase 1 database before the
    repository backfills them from the capsule files. ``kv_checkpoint_path`` and
    ``kv_checkpoint_created_at`` (Phase 4) are ``None`` while the chunk has no KV checkpoint.
    """

    capsule_id: UUID
    chunk_id: int
    token_start: int
    token_end: int
    embedding: bytes | None = None
    kv_checkpoint_path: Path | None = None
    kv_checkpoint_created_at: datetime | None = None
    # 0.8.0: always "hash" for the chunk/hash space; None = legacy row from <= 0.7.0.
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class EdgeRow:
    """Persisted edge (one row of ``edges``)."""

    src_id: str
    src_type: NodeType
    dst_id: str
    dst_type: NodeType
    kind: EdgeKind
    weight: float | None
    metadata: dict[str, Any] | None
    created_at: datetime
    # Disambiguates several edges of the same kind between the same pair of nodes.
    ordinal: int = 0

    def metadata_json(self) -> str | None:
        """Canonical JSON representation of edge metadata."""
        if self.metadata is None:
            return None
        return json.dumps(self.metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class SqliteIndex:
    """SQLite-backed graph store. All writes are explicit or wrapped in :meth:`transaction`."""

    def __init__(self, db_path: Path | str) -> None:
        db_str = str(db_path)
        if db_str != ":memory:":
            Path(db_str).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None -> autocommit; transactions are managed explicitly below.
        self._conn = sqlite3.connect(db_str, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if db_str != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self._in_transaction = False
        self._migrate()

    # --- migrations ----------------------------------------------------------------------

    def _migrate(self) -> None:
        """Upgrade older databases in place (Phase 1/2 -> current); idempotent."""
        with self.transaction():
            conn = self._conn
            capsule_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(capsules)")
            }
            if "last_accessed_at" not in capsule_cols:
                # Phase 1 databases: add the GC anchor and backfill it from updated_at.
                conn.execute("ALTER TABLE capsules ADD COLUMN last_accessed_at TEXT")
            conn.execute(
                "UPDATE capsules SET last_accessed_at = updated_at "
                "WHERE last_accessed_at IS NULL OR last_accessed_at = ''"
            )
            if "adapter_ids" not in capsule_cols:
                # Phase 1/2 capsules were produced without LoRA adapters/agents.
                conn.execute(
                    "ALTER TABLE capsules ADD COLUMN adapter_ids TEXT NOT NULL DEFAULT '[]'"
                )
            if "agent_id" not in capsule_cols:
                conn.execute("ALTER TABLE capsules ADD COLUMN agent_id TEXT")
            if "embedding_model" not in capsule_cols:
                # 0.8.0: old rows keep NULL (model unknown) and trigger a warning/rebuild.
                conn.execute("ALTER TABLE capsules ADD COLUMN embedding_model TEXT")
            chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "embedding" not in chunk_cols:
                # NULL embeddings are backfilled with tokens from the capsule files by
                # SqliteIndexRepository on open (see _backfill_chunk_embeddings).
                conn.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")
            if "embedding_model" not in chunk_cols:
                # 0.8.0: old rows keep NULL (model unknown) and trigger a warning/rebuild.
                conn.execute("ALTER TABLE chunks ADD COLUMN embedding_model TEXT")
            if "kv_checkpoint_path" not in chunk_cols:
                # Phase 1-3 chunks have no KV checkpoint yet (NULL default).
                conn.execute("ALTER TABLE chunks ADD COLUMN kv_checkpoint_path TEXT")
            if "kv_checkpoint_created_at" not in chunk_cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN kv_checkpoint_created_at TEXT")
            adapter_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(adapters)")
            }
            if adapter_cols and "embedding" not in adapter_cols:
                # Phase 5: adapters get a text-space embedding; NULL rows are backfilled
                # from name + role by SqliteIndexRepository on open.
                conn.execute("ALTER TABLE adapters ADD COLUMN embedding BLOB")
            if adapter_cols and "embedding_model" not in adapter_cols:
                # 0.8.0: old rows keep NULL (model unknown) and trigger a warning/rebuild.
                conn.execute("ALTER TABLE adapters ADD COLUMN embedding_model TEXT")
            nsi_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(nsi_entries_versioned)")
            }
            if nsi_cols and "entry_kind" not in nsi_cols:
                # Phase 2 snapshots: every pre-Phase-3 entry was a group; the ALTER default
                # keeps the append-only history semantically correct without rewriting rows.
                conn.execute(
                    "ALTER TABLE nsi_entries_versioned ADD COLUMN entry_kind TEXT NOT NULL "
                    "DEFAULT 'group'"
                )
            edge_sql_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'edges'"
            ).fetchone()
            edge_sql = edge_sql_row["sql"] if edge_sql_row is not None else ""
            if edge_sql_row is not None and (
                "AGENT_USES" not in edge_sql or "'adapter'" not in edge_sql
            ):
                self._rebuild_edges()

    def _rebuild_edges(self) -> None:
        """Recreate ``edges`` with the current CHECK constraints (old rows are kept)."""
        conn = self._conn
        conn.execute("DROP INDEX IF EXISTS idx_edges_src")
        conn.execute("DROP INDEX IF EXISTS idx_edges_dst")
        conn.execute("ALTER TABLE edges RENAME TO edges_previous")
        conn.execute(
            "CREATE TABLE edges ("
            " src_id TEXT NOT NULL,"
            " src_type TEXT NOT NULL CHECK (src_type IN ('capsule', 'chunk', 'nsi_entry',"
            " 'adapter')),"
            " dst_id TEXT NOT NULL,"
            " dst_type TEXT NOT NULL CHECK (dst_type IN ('capsule', 'chunk', 'nsi_entry',"
            " 'adapter')),"
            " kind TEXT NOT NULL CHECK (kind IN ('SEQ_NEXT', 'SEQ_PREV', 'SEMANTIC_KNN',"
            " 'PROVENANCE', 'CHUNK_OF', 'IN_GROUP', 'AGENT_USES')),"
            " ordinal INTEGER NOT NULL DEFAULT 0 CHECK (ordinal >= 0),"
            " weight REAL, metadata TEXT, created_at TEXT NOT NULL,"
            " PRIMARY KEY (src_id, dst_id, kind, ordinal))"
        )
        conn.execute(
            "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, weight, "
            "metadata, created_at) SELECT src_id, src_type, dst_id, dst_type, kind, ordinal, "
            "weight, metadata, created_at FROM edges_previous"
        )
        conn.execute("DROP TABLE edges_previous")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id, kind)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id, kind)")

    # --- lifecycle -----------------------------------------------------------------------

    @property
    def connection(self) -> sqlite3.Connection:
        """Shared SQLite connection (autocommit; wrap writes in :meth:`transaction`).

        Exposed so that sibling stores (e.g. :class:`capsule_memory.nsi.store.NsiStore`)
        reuse the same connection and therefore the same transactions.
        """
        return self._conn

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()

    def __enter__(self) -> SqliteIndex:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """ACID transaction. Nested calls join the outer transaction."""
        if self._in_transaction:
            yield
            return
        self._in_transaction = True
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            self._in_transaction = False

    # --- capsules ------------------------------------------------------------------------

    def insert_capsule(self, row: CapsuleRow) -> None:
        """Insert a new capsule node. Raises sqlite3.IntegrityError on duplicate ids/seq."""
        self._conn.execute(
            """
            INSERT INTO capsules (
                capsule_id, session_id, seq, timestamp, content_hash, tokenizer_id, model_id,
                nsi_version, outcome, content_status, summary, file_path, token_count,
                embedding, embedding_model, access_count, attention_ema, created_at, updated_at,
                last_accessed_at, adapter_ids, agent_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row.capsule_id),
                row.session_id,
                row.seq,
                row.timestamp.isoformat(),
                row.content_hash,
                row.tokenizer_id,
                row.model_id,
                json.dumps(row.nsi_version, ensure_ascii=False),
                row.outcome.value,
                row.content_status.value,
                row.summary,
                str(row.file_path) if row.file_path is not None else None,
                row.token_count,
                sqlite3.Binary(row.embedding),
                row.embedding_model,
                row.access_count,
                row.attention_ema,
                row.created_at.isoformat(),
                row.updated_at.isoformat(),
                row.last_accessed_at.isoformat(),
                json.dumps(list(row.adapter_ids), ensure_ascii=False),
                row.agent_id,
            ),
        )

    def _capsule_from_row(self, row: sqlite3.Row) -> CapsuleRow:
        nsi_version = json.loads(row["nsi_version"])
        file_path = row["file_path"]
        return CapsuleRow(
            capsule_id=UUID(row["capsule_id"]),
            session_id=row["session_id"],
            seq=row["seq"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            content_hash=row["content_hash"],
            tokenizer_id=row["tokenizer_id"],
            model_id=row["model_id"],
            nsi_version=nsi_version,
            outcome=Outcome(row["outcome"]),
            content_status=ContentStatus(row["content_status"]),
            summary=row["summary"],
            file_path=Path(file_path) if file_path is not None else None,
            token_count=row["token_count"],
            embedding=bytes(row["embedding"]),
            access_count=row["access_count"],
            attention_ema=float(row["attention_ema"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            adapter_ids=tuple(json.loads(row["adapter_ids"])),
            agent_id=row["agent_id"],
            embedding_model=row["embedding_model"],
        )

    def get_capsule(self, capsule_id: UUID | str) -> CapsuleRow | None:
        """Fetch one capsule node by id."""
        cursor = self._conn.execute(
            "SELECT * FROM capsules WHERE capsule_id = ?", (str(capsule_id),)
        )
        row = cursor.fetchone()
        return self._capsule_from_row(row) if row is not None else None

    def find_by_session_seq(self, session_id: str, seq: int) -> CapsuleRow | None:
        """Fetch a capsule by its position in a session sequence."""
        cursor = self._conn.execute(
            "SELECT * FROM capsules WHERE session_id = ? AND seq = ?", (session_id, seq)
        )
        row = cursor.fetchone()
        return self._capsule_from_row(row) if row is not None else None

    def list_session(self, session_id: str) -> list[CapsuleRow]:
        """All capsules of a session ordered by ``seq``."""
        cursor = self._conn.execute(
            "SELECT * FROM capsules WHERE session_id = ? ORDER BY seq ASC", (session_id,)
        )
        return [self._capsule_from_row(row) for row in cursor.fetchall()]

    def latest_in_session(
        self, session_id: str, *, before_seq: int | None = None
    ) -> CapsuleRow | None:
        """Latest capsule of a session, optionally restricted to ``seq < before_seq``."""
        if before_seq is None:
            cursor = self._conn.execute(
                "SELECT * FROM capsules WHERE session_id = ? ORDER BY seq DESC LIMIT 1",
                (session_id,),
            )
        else:
            cursor = self._conn.execute(
                "SELECT * FROM capsules WHERE session_id = ? AND seq < ? "
                "ORDER BY seq DESC LIMIT 1",
                (session_id, before_seq),
            )
        row = cursor.fetchone()
        return self._capsule_from_row(row) if row is not None else None

    def next_seq(self, session_id: str) -> int:
        """Next free sequence number in a session (0 for an empty session)."""
        cursor = self._conn.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM capsules WHERE session_id = ?",
            (session_id,),
        )
        return int(cursor.fetchone()["next_seq"])

    def list_capsules(
        self,
        *,
        content_status: ContentStatus | None = None,
        outcome: Outcome | None = None,
    ) -> list[CapsuleRow]:
        """List capsule nodes with optional filters, oldest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if content_status is not None:
            clauses.append("content_status = ?")
            params.append(content_status.value)
        if outcome is not None:
            clauses.append("outcome = ?")
            params.append(outcome.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = self._conn.execute(
            f"SELECT * FROM capsules {where} ORDER BY created_at ASC, capsule_id ASC", params
        )
        return [self._capsule_from_row(row) for row in cursor.fetchall()]

    def update_outcome(self, capsule_id: UUID, outcome: Outcome, *, updated_at: datetime) -> bool:
        """Set the outcome; returns False if the capsule does not exist."""
        cursor = self._conn.execute(
            "UPDATE capsules SET outcome = ?, updated_at = ? WHERE capsule_id = ?",
            (outcome.value, updated_at.isoformat(), str(capsule_id)),
        )
        return cursor.rowcount > 0

    def update_content_status(
        self,
        capsule_id: UUID,
        status: ContentStatus,
        *,
        updated_at: datetime,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Set the content status; optionally refresh ``last_accessed_at`` (e.g. restore)."""
        if last_accessed_at is None:
            cursor = self._conn.execute(
                "UPDATE capsules SET content_status = ?, updated_at = ? WHERE capsule_id = ?",
                (status.value, updated_at.isoformat(), str(capsule_id)),
            )
        else:
            cursor = self._conn.execute(
                "UPDATE capsules SET content_status = ?, updated_at = ?, last_accessed_at = ? "
                "WHERE capsule_id = ?",
                (
                    status.value,
                    updated_at.isoformat(),
                    last_accessed_at.isoformat(),
                    str(capsule_id),
                ),
            )
        return cursor.rowcount > 0

    def update_access(
        self,
        capsule_id: UUID,
        access_count: int,
        attention_ema: float,
        *,
        updated_at: datetime,
        last_accessed_at: datetime | None = None,
        content_status: ContentStatus | None = None,
    ) -> bool:
        """Persist access statistics; returns False if the capsule does not exist.

        ``last_accessed_at`` and ``content_status`` are updated in the same statement when
        given (an access refreshes the GC anchor and re-activates a ``stale`` capsule).
        """
        assignments = ["access_count = ?", "attention_ema = ?", "updated_at = ?"]
        params: list[Any] = [access_count, attention_ema, updated_at.isoformat()]
        if last_accessed_at is not None:
            assignments.append("last_accessed_at = ?")
            params.append(last_accessed_at.isoformat())
        if content_status is not None:
            assignments.append("content_status = ?")
            params.append(content_status.value)
        params.append(str(capsule_id))
        cursor = self._conn.execute(
            f"UPDATE capsules SET {', '.join(assignments)} WHERE capsule_id = ?", params
        )
        return cursor.rowcount > 0

    def delete_capsule(
        self, capsule_id: UUID, *, keep_provenance_sources: Collection[str] = ()
    ) -> bool:
        """Delete a capsule node, its chunks (FK cascade) and touching edges (one transaction).

        Incoming ``PROVENANCE`` edges from capsules in ``keep_provenance_sources`` (the
        archived dependents, Phase 4 Q5) are kept: they stay as dangling audit records
        pointing to the now-missing capsule and ``dangling_provenance`` reports them as
        dangling (missing source). Every other edge touching the capsule or its chunk nodes
        (outgoing edges, ``CHUNK_OF``, ``IN_GROUP``, ``SEQ_NEXT``/``SEQ_PREV``,
        ``SEMANTIC_KNN``, incoming ``PROVENANCE`` from non-archived sources) is removed.
        There is no cascade to derived capsules: their rows/files stay as they are.

        Returns False if the capsule did not exist.
        """
        cid = str(capsule_id)
        prefix = f"{cid}#%"
        keep = sorted(set(keep_provenance_sources))
        with self.transaction():
            where = "(src_id = ? OR dst_id = ? OR src_id LIKE ? OR dst_id LIKE ?)"
            params: list[object] = [cid, cid, prefix, prefix]
            if keep:
                placeholders = ", ".join("?" for _ in keep)
                where += (
                    " AND NOT (kind = 'PROVENANCE' AND dst_id = ? "
                    f"AND src_id IN ({placeholders}))"
                )
                params.extend([cid, *keep])
            self._conn.execute(f"DELETE FROM edges WHERE {where}", params)
            cursor = self._conn.execute("DELETE FROM capsules WHERE capsule_id = ?", (cid,))
        return cursor.rowcount > 0

    # --- chunks --------------------------------------------------------------------------

    def insert_chunks(self, rows: Sequence[ChunkRow]) -> None:
        """Insert chunk nodes (with optional embeddings and their embedding metadata)."""
        self._conn.executemany(
            "INSERT INTO chunks "
            "(capsule_id, chunk_id, token_start, token_end, embedding, embedding_model) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    str(row.capsule_id),
                    row.chunk_id,
                    row.token_start,
                    row.token_end,
                    sqlite3.Binary(row.embedding) if row.embedding is not None else None,
                    row.embedding_model,
                )
                for row in rows
            ],
        )

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> ChunkRow:
        embedding = row["embedding"]
        kv_path = row["kv_checkpoint_path"]
        kv_created = row["kv_checkpoint_created_at"]
        return ChunkRow(
            capsule_id=UUID(row["capsule_id"]),
            chunk_id=row["chunk_id"],
            token_start=row["token_start"],
            token_end=row["token_end"],
            embedding=bytes(embedding) if embedding is not None else None,
            kv_checkpoint_path=Path(kv_path) if kv_path else None,
            kv_checkpoint_created_at=(
                datetime.fromisoformat(kv_created) if kv_created else None
            ),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _validated_embedding_model(embedding_model: str) -> str:
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string")
        return embedding_model

    def set_capsule_embedding(
        self, capsule_id: UUID | str, embedding: bytes, embedding_model: str
    ) -> bool:
        """Store one capsule's text-space embedding and model name; False if absent."""
        model = self._validated_embedding_model(embedding_model)
        cursor = self._conn.execute(
            "UPDATE capsules SET embedding = ?, embedding_model = ? WHERE capsule_id = ?",
            (sqlite3.Binary(embedding), model, str(capsule_id)),
        )
        return cursor.rowcount > 0

    def count_capsules_with_wrong_embedding_length(self, expected_bytes: int) -> int:
        """Capsules whose text-space embedding BLOB length differs from ``expected_bytes``."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM capsules WHERE length(embedding) != ?",
            (expected_bytes,),
        ).fetchone()
        return int(row["n"])

    def count_capsules_with_wrong_embedding_model(self, expected_model: str) -> int:
        """Capsules with a non-NULL embedding whose model is NULL or differs from expected."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM capsules WHERE embedding IS NOT NULL "
            "AND (embedding_model IS NULL OR embedding_model != ?)",
            (expected_model,),
        ).fetchone()
        return int(row["n"])

    def count_chunks_with_wrong_embedding_length(self, expected_bytes: int) -> int:
        """Chunks with a non-NULL embedding BLOB whose length differs from ``expected_bytes``."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM chunks "
            "WHERE embedding IS NOT NULL AND length(embedding) != ?",
            (expected_bytes,),
        ).fetchone()
        return int(row["n"])

    def count_chunks_with_wrong_embedding_model(self, expected_model: str) -> int:
        """Chunks with a non-NULL embedding whose model is NULL or differs from expected."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE embedding IS NOT NULL "
            "AND (embedding_model IS NULL OR embedding_model != ?)",
            (expected_model,),
        ).fetchone()
        return int(row["n"])

    def list_chunks(self, capsule_id: UUID) -> list[ChunkRow]:
        """Chunk nodes of a capsule ordered by token_start."""
        cursor = self._conn.execute(
            "SELECT * FROM chunks WHERE capsule_id = ? ORDER BY token_start ASC, chunk_id ASC",
            (str(capsule_id),),
        )
        return [self._chunk_from_row(row) for row in cursor.fetchall()]

    def list_all_chunks(self) -> list[ChunkRow]:
        """All chunk nodes ordered by capsule and token_start (used to rebuild the ANN)."""
        cursor = self._conn.execute(
            "SELECT * FROM chunks ORDER BY capsule_id ASC, token_start ASC, chunk_id ASC"
        )
        return [self._chunk_from_row(row) for row in cursor.fetchall()]

    def list_chunks_without_embedding(self) -> list[ChunkRow]:
        """Chunks whose embedding is missing (rows migrated from a Phase 1 database)."""
        cursor = self._conn.execute(
            "SELECT * FROM chunks WHERE embedding IS NULL "
            "ORDER BY capsule_id ASC, token_start ASC, chunk_id ASC"
        )
        return [self._chunk_from_row(row) for row in cursor.fetchall()]

    def count_chunks_without_embedding(self) -> int:
        """Number of chunks that still have no embedding."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE embedding IS NULL"
        ).fetchone()
        return int(row["n"])

    def set_chunk_embedding(
        self, capsule_id: UUID, chunk_id: int, embedding: bytes, embedding_model: str
    ) -> bool:
        """Store one chunk's embedding and model name; False if the chunk does not exist."""
        model = self._validated_embedding_model(embedding_model)
        cursor = self._conn.execute(
            "UPDATE chunks SET embedding = ?, embedding_model = ? "
            "WHERE capsule_id = ? AND chunk_id = ?",
            (sqlite3.Binary(embedding), model, str(capsule_id), chunk_id),
        )
        return cursor.rowcount > 0

    def set_chunk_kv_checkpoint(
        self,
        capsule_id: UUID,
        chunk_id: int,
        path: Path | str,
        created_at: datetime,
    ) -> bool:
        """Link a chunk to its KV checkpoint file; False if the chunk does not exist."""
        cursor = self._conn.execute(
            "UPDATE chunks SET kv_checkpoint_path = ?, kv_checkpoint_created_at = ? "
            "WHERE capsule_id = ? AND chunk_id = ?",
            (str(path), created_at.isoformat(), str(capsule_id), chunk_id),
        )
        return cursor.rowcount > 0

    def get_chunk_kv_checkpoint(
        self, capsule_id: UUID, chunk_id: int
    ) -> tuple[Path, datetime] | None:
        """Return ``(path, created_at)`` of a chunk's KV checkpoint, or ``None``."""
        row = self._conn.execute(
            "SELECT kv_checkpoint_path, kv_checkpoint_created_at FROM chunks "
            "WHERE capsule_id = ? AND chunk_id = ?",
            (str(capsule_id), chunk_id),
        ).fetchone()
        if row is None:
            return None
        path = row["kv_checkpoint_path"]
        created = row["kv_checkpoint_created_at"]
        if not path or not created:
            return None
        return Path(path), datetime.fromisoformat(created)

    def clear_chunk_kv_checkpoint(self, capsule_id: UUID, chunk_id: int) -> bool:
        """Reset a chunk's KV checkpoint link; False if the chunk does not exist."""
        cursor = self._conn.execute(
            "UPDATE chunks SET kv_checkpoint_path = NULL, kv_checkpoint_created_at = NULL "
            "WHERE capsule_id = ? AND chunk_id = ?",
            (str(capsule_id), chunk_id),
        )
        return cursor.rowcount > 0

    def list_chunk_kv_checkpoints(
        self, capsule_id: UUID
    ) -> list[tuple[int, Path, datetime]]:
        """``(chunk_id, path, created_at)`` for every chunk of a capsule with a checkpoint."""
        cursor = self._conn.execute(
            "SELECT chunk_id, kv_checkpoint_path, kv_checkpoint_created_at FROM chunks "
            "WHERE capsule_id = ? AND kv_checkpoint_path IS NOT NULL "
            "AND kv_checkpoint_created_at IS NOT NULL ORDER BY chunk_id ASC",
            (str(capsule_id),),
        )
        return [
            (
                int(row["chunk_id"]),
                Path(row["kv_checkpoint_path"]),
                datetime.fromisoformat(row["kv_checkpoint_created_at"]),
            )
            for row in cursor.fetchall()
        ]

    # --- edges ---------------------------------------------------------------------------

    def upsert_edge(self, row: EdgeRow) -> None:
        """Insert an edge or replace weight/metadata of an existing (src, dst, kind, ordinal)."""
        if row.ordinal < 0:
            raise ValueError(f"edge ordinal must be >= 0, got {row.ordinal}")
        self._conn.execute(
            """
            INSERT INTO edges (
                src_id, src_type, dst_id, dst_type, kind, ordinal, weight, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (src_id, dst_id, kind, ordinal) DO UPDATE SET
                src_type = excluded.src_type,
                dst_type = excluded.dst_type,
                weight = excluded.weight,
                metadata = excluded.metadata,
                created_at = excluded.created_at
            """,
            (
                row.src_id,
                row.src_type.value,
                row.dst_id,
                row.dst_type.value,
                row.kind.value,
                row.ordinal,
                row.weight,
                row.metadata_json(),
                row.created_at.isoformat(),
            ),
        )

    def remove_edge(
        self, src_id: str, dst_id: str, kind: EdgeKind, *, ordinal: int | None = None
    ) -> bool:
        """Delete edges matching (src, dst, kind); ``ordinal=None`` deletes all of them."""
        if ordinal is None:
            cursor = self._conn.execute(
                "DELETE FROM edges WHERE src_id = ? AND dst_id = ? AND kind = ?",
                (src_id, dst_id, kind.value),
            )
        else:
            cursor = self._conn.execute(
                "DELETE FROM edges WHERE src_id = ? AND dst_id = ? AND kind = ? AND ordinal = ?",
                (src_id, dst_id, kind.value, ordinal),
            )
        return cursor.rowcount > 0

    @staticmethod
    def _edge_from_row(row: sqlite3.Row) -> EdgeRow:
        metadata_raw = row["metadata"]
        weight_raw = row["weight"]
        return EdgeRow(
            src_id=row["src_id"],
            src_type=NodeType(row["src_type"]),
            dst_id=row["dst_id"],
            dst_type=NodeType(row["dst_type"]),
            kind=EdgeKind(row["kind"]),
            weight=float(weight_raw) if weight_raw is not None else None,
            metadata=json.loads(metadata_raw) if metadata_raw is not None else None,
            created_at=datetime.fromisoformat(row["created_at"]),
            ordinal=int(row["ordinal"]),
        )

    def list_edges(
        self,
        *,
        src_id: str | None = None,
        dst_id: str | None = None,
        kind: EdgeKind | None = None,
    ) -> list[EdgeRow]:
        """List edges filtered by source node, destination node and/or kind."""
        clauses: list[str] = []
        params: list[Any] = []
        if src_id is not None:
            clauses.append("src_id = ?")
            params.append(src_id)
        if dst_id is not None:
            clauses.append("dst_id = ?")
            params.append(dst_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = self._conn.execute(
            f"SELECT * FROM edges {where} ORDER BY kind ASC, src_id ASC, dst_id ASC, ordinal ASC",
            params,
        )
        return [self._edge_from_row(row) for row in cursor.fetchall()]

    def dangling_provenance_sources(self) -> list[str]:
        """Capsule ids that own a PROVENANCE edge whose source is archived or missing.

        Dangling state is never stored on edges: it is derived on the fly from the
        ``content_status`` of the referenced capsule (``archived`` or no such capsule).
        """
        cursor = self._conn.execute(
            """
            SELECT DISTINCT e.src_id AS src_id
            FROM edges AS e
            LEFT JOIN capsules AS c ON c.capsule_id = e.dst_id
            WHERE e.kind = 'PROVENANCE'
              AND e.src_type = 'capsule'
              AND (c.capsule_id IS NULL OR c.content_status = 'archived')
            ORDER BY e.src_id ASC
            """
        )
        return [row["src_id"] for row in cursor.fetchall()]

    # --- adapters (Phase 3) --------------------------------------------------------------

    def insert_adapter(self, row: AdapterRow) -> None:
        """Insert a new adapter node.

        Raises ``ValueError`` for an unsupported ``dtype`` (only ``float32``, ``float16`` or
        ``bfloat16``) and ``sqlite3.IntegrityError`` on duplicate id/name.
        """
        try:
            dtype = AdapterDtype(row.dtype).value
        except ValueError as exc:
            raise ValueError(f"unsupported adapter dtype: {row.dtype!r}") from exc
        self._conn.execute(
            """
            INSERT INTO adapters (
                adapter_id, name, role, rank, alpha, d_model, dtype, target_modules,
                file_path, content_hash, nsi_version, created_at, updated_at,
                content_status, last_accessed_at, access_count, embedding, embedding_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row.adapter_id),
                row.name,
                row.role,
                row.rank,
                row.alpha,
                row.d_model,
                dtype,
                json.dumps(list(row.target_modules), ensure_ascii=False),
                str(row.file_path) if row.file_path is not None else None,
                row.content_hash,
                row.nsi_version,
                row.created_at.isoformat(),
                row.updated_at.isoformat(),
                row.content_status.value,
                row.last_accessed_at.isoformat(),
                row.access_count,
                sqlite3.Binary(row.embedding) if row.embedding is not None else None,
                row.embedding_model,
            ),
        )

    @staticmethod
    def _adapter_from_row(row: sqlite3.Row) -> AdapterRow:
        file_path = row["file_path"]
        embedding = row["embedding"]
        return AdapterRow(
            adapter_id=UUID(row["adapter_id"]),
            name=row["name"],
            role=row["role"],
            rank=int(row["rank"]),
            alpha=float(row["alpha"]),
            d_model=int(row["d_model"]),
            dtype=row["dtype"],
            target_modules=tuple(json.loads(row["target_modules"])),
            file_path=Path(file_path) if file_path is not None else None,
            content_hash=row["content_hash"],
            nsi_version=int(row["nsi_version"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            content_status=ContentStatus(row["content_status"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            access_count=int(row["access_count"]),
            embedding=bytes(embedding) if embedding is not None else None,
            embedding_model=row["embedding_model"],
        )

    def get_adapter(self, adapter_id: UUID | str) -> AdapterRow | None:
        """Fetch one adapter node by id."""
        cursor = self._conn.execute(
            "SELECT * FROM adapters WHERE adapter_id = ?", (str(adapter_id),)
        )
        row = cursor.fetchone()
        return self._adapter_from_row(row) if row is not None else None

    def get_adapter_by_name(self, name: str) -> AdapterRow | None:
        """Fetch one adapter node by its unique name."""
        cursor = self._conn.execute("SELECT * FROM adapters WHERE name = ?", (name,))
        row = cursor.fetchone()
        return self._adapter_from_row(row) if row is not None else None

    def list_adapters(self, *, content_status: ContentStatus | None = None) -> list[AdapterRow]:
        """List adapter nodes ordered by name (optionally filtered by content status)."""
        if content_status is None:
            cursor = self._conn.execute(
                "SELECT * FROM adapters ORDER BY name ASC, adapter_id ASC"
            )
        else:
            cursor = self._conn.execute(
                "SELECT * FROM adapters WHERE content_status = ? "
                "ORDER BY name ASC, adapter_id ASC",
                (content_status.value,),
            )
        return [self._adapter_from_row(row) for row in cursor.fetchall()]

    def list_adapters_without_embedding(self) -> list[AdapterRow]:
        """Adapters whose embedding is missing (rows migrated from a pre-Phase-5 database)."""
        cursor = self._conn.execute(
            "SELECT * FROM adapters WHERE embedding IS NULL ORDER BY name ASC, adapter_id ASC"
        )
        return [self._adapter_from_row(row) for row in cursor.fetchall()]

    def set_adapter_embedding(
        self, adapter_id: UUID | str, embedding: bytes, embedding_model: str
    ) -> bool:
        """Store one adapter's embedding and model name; False if the adapter is absent."""
        model = self._validated_embedding_model(embedding_model)
        cursor = self._conn.execute(
            "UPDATE adapters SET embedding = ?, embedding_model = ? WHERE adapter_id = ?",
            (sqlite3.Binary(embedding), model, str(adapter_id)),
        )
        return cursor.rowcount > 0

    def count_adapters_with_wrong_embedding_length(self, expected_bytes: int) -> int:
        """Adapters with a non-NULL embedding BLOB of a different length than expected."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM adapters "
            "WHERE embedding IS NOT NULL AND length(embedding) != ?",
            (expected_bytes,),
        ).fetchone()
        return int(row["n"])

    def count_adapters_without_embedding(self) -> int:
        """Number of adapter rows whose embedding is NULL."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM adapters WHERE embedding IS NULL"
        ).fetchone()
        return int(row["n"])

    def count_adapters_with_wrong_embedding_model(self, expected_model: str) -> int:
        """Adapters with a non-NULL embedding whose model is NULL or differs from expected."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM adapters WHERE embedding IS NOT NULL "
            "AND (embedding_model IS NULL OR embedding_model != ?)",
            (expected_model,),
        ).fetchone()
        return int(row["n"])

    def delete_adapter(self, adapter_id: UUID | str) -> bool:
        """Delete an adapter node and its incoming AGENT_USES edges (one transaction).

        Returns False if the adapter did not exist. Other edges are not touched.
        """
        aid = str(adapter_id)
        with self.transaction():
            self._conn.execute(
                "DELETE FROM edges WHERE dst_id = ? AND dst_type = 'adapter' "
                "AND kind = 'AGENT_USES'",
                (aid,),
            )
            cursor = self._conn.execute("DELETE FROM adapters WHERE adapter_id = ?", (aid,))
        return cursor.rowcount > 0

    def update_adapter_access(
        self,
        adapter_id: UUID | str,
        access_count: int,
        *,
        last_accessed_at: datetime,
        updated_at: datetime,
    ) -> bool:
        """Persist adapter access stats; returns False if the adapter does not exist.

        Phase 4: access revives ``stale -> active`` like capsules; ``archived`` stays
        ``archived`` (only an explicit restore brings an archived adapter back).
        """
        cursor = self._conn.execute(
            "UPDATE adapters SET access_count = ?, last_accessed_at = ?, updated_at = ?, "
            "content_status = CASE WHEN content_status = 'stale' THEN 'active' "
            "ELSE content_status END WHERE adapter_id = ?",
            (
                access_count,
                last_accessed_at.isoformat(),
                updated_at.isoformat(),
                str(adapter_id),
            ),
        )
        return cursor.rowcount > 0

    def update_adapter_content_status(
        self,
        adapter_id: UUID | str,
        status: ContentStatus,
        *,
        updated_at: datetime,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Set an adapter's content status; optionally refresh ``last_accessed_at``."""
        if last_accessed_at is None:
            cursor = self._conn.execute(
                "UPDATE adapters SET content_status = ?, updated_at = ? WHERE adapter_id = ?",
                (status.value, updated_at.isoformat(), str(adapter_id)),
            )
        else:
            cursor = self._conn.execute(
                "UPDATE adapters SET content_status = ?, updated_at = ?, last_accessed_at = ? "
                "WHERE adapter_id = ?",
                (
                    status.value,
                    updated_at.isoformat(),
                    last_accessed_at.isoformat(),
                    str(adapter_id),
                ),
            )
        return cursor.rowcount > 0

    def list_adapters_of_agent(self, agent_id: str) -> list[AdapterRow]:
        """Adapters used by an agent (via AGENT_USES edges), ordered by name."""
        cursor = self._conn.execute(
            """
            SELECT a.* FROM adapters AS a
            JOIN edges AS e ON e.dst_id = a.adapter_id
            WHERE e.src_id = ? AND e.src_type = 'nsi_entry'
              AND e.dst_type = 'adapter' AND e.kind = 'AGENT_USES'
            ORDER BY a.name ASC, a.adapter_id ASC
            """,
            (agent_id,),
        )
        return [self._adapter_from_row(row) for row in cursor.fetchall()]

    def list_agents_of_adapter(self, adapter_id: UUID | str) -> list[str]:
        """Agent entry ids that use the adapter (incoming AGENT_USES edges), sorted."""
        cursor = self._conn.execute(
            "SELECT src_id FROM edges WHERE dst_id = ? AND dst_type = 'adapter' "
            "AND kind = 'AGENT_USES' ORDER BY src_id ASC",
            (str(adapter_id),),
        )
        return [row["src_id"] for row in cursor.fetchall()]
