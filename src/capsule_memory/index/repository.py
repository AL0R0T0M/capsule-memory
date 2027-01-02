"""High-level index repository: Protocol + SQLite/ANN implementation (Phase 2).

SQLite is the source of truth. In-memory ANN indexes are derivations rebuilt from SQLite
on construction: capsules (text space, ``embedder.dim``), adapters (text space,
``embedder.dim``) and chunks (hash space, ``embedding_dim``). The two vector spaces are
never compared with each other.

Phase 5: the repository owns the text :class:`Embedder` (``repository.embedder``) and
implements semantic adapter search, the adapter ANN, the ``adapters.embedding`` migration
backfill, and cascading ``delete_capsule`` (``dangling`` / ``archive`` /
``archive_transitive`` / ``strict``).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter
from capsule_memory.core.attention import validate_attention_value
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.embedding import (
    DEFAULT_VOCAB_SIZE,
    HASH_MODEL_NAME,
    Embedder,
    HashEmbedder,
    adapter_embedding_text,
    create_embedder,
    embed_tokens,
)
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.header import FormatError
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.index.ann import (
    AdapterAnnIndex,
    AnnIndex,
    ChunkAnnIndex,
    create_ann_index,
)
from capsule_memory.index.sqlite_store import (
    AdapterRow,
    CapsuleRow,
    ChunkRow,
    EdgeKind,
    EdgeRow,
    NodeType,
    SqliteIndex,
    chunk_node_id,
)
from capsule_memory.logging import get_logger
from capsule_memory.nsi.models import (
    DEFAULT_GROUP_ID,
    NsiEntry,
    NsiEntryKind,
    NsiKindMismatchError,
    NsiNotSeededError,
    ResolvedEntry,
)
from capsule_memory.nsi.resolver import NsiResolver
from capsule_memory.nsi.store import NsiStore

_log = get_logger(__name__)

#: Allowed ``delete_capsule`` cascade modes (Phase 5; ``archive_transitive`` 0.9.0).
CascadeMode = Literal["dangling", "archive", "archive_transitive", "strict"]
CASCADE_MODES: frozenset[str] = frozenset(
    ("dangling", "archive", "archive_transitive", "strict")
)


class CapsuleNotFoundError(LookupError):
    """The requested capsule is not present in the index."""


class ProvenanceDependentsError(RuntimeError):
    """A capsule cannot be deleted under the requested cascade mode (Phase 5).

    Attributes:
        capsule_id: the capsule whose deletion was blocked;
        dependent_ids: direct PROVENANCE dependents that block the delete, sorted by id
            (any existing dependent for ``strict``, active/stale ones for ``dangling``);
        cascade: the requested cascade mode.
    """

    def __init__(self, capsule_id: UUID, dependent_ids: Sequence[str], cascade: str) -> None:
        self.capsule_id = capsule_id
        self.dependent_ids = tuple(dependent_ids)
        self.cascade = cascade
        ids = ", ".join(self.dependent_ids)
        super().__init__(
            f"cannot delete capsule {capsule_id} with cascade={cascade!r}: "
            f"still referenced by PROVENANCE from capsule(s): {ids}"
        )


@dataclass(frozen=True, slots=True)
class SimilarHit:
    """A capsule found by the ANN index with its cosine similarity score."""

    record: CapsuleRow
    score: float

    @property
    def capsule_id(self) -> UUID:
        """Id of the found capsule."""
        return self.record.capsule_id


@dataclass(frozen=True, slots=True)
class ChunkHit:
    """A chunk found by the chunk ANN with its token range and cosine similarity."""

    capsule_id: UUID
    chunk_id: int
    token_range: TokenRange
    score: float


@dataclass(frozen=True, slots=True)
class AdapterHit:
    """An adapter found by the adapter ANN with its cosine similarity score."""

    adapter_id: UUID
    name: str
    role: str
    score: float


@dataclass(frozen=True, slots=True)
class EmbeddingRebuildReport:
    """Result of :meth:`IndexRepository.rebuild_embeddings` (Phase 6).

    Capsules and adapters live in the text space (``embedder.dim * 4`` bytes BLOB);
    chunks live in the hash space (``embedding_dim * 4`` bytes). ``*_skipped`` count rows
    that could not be rebuilt (missing capsule file/query/dictionary, unreadable file).
    """

    capsules_rebuilt: int = 0
    chunks_rebuilt: int = 0
    adapters_rebuilt: int = 0
    capsules_skipped: int = 0
    chunks_skipped: int = 0
    adapters_skipped: int = 0


@dataclass(frozen=True, slots=True)
class ProvenanceEdgeWithStatus:
    """A PROVENANCE edge of a capsule with the on-the-fly dangling status of its source.

    Dangling is never stored on the edge: it is derived when read from the source capsule's
    ``content_status`` (archived or missing source => dangling).
    """

    source_capsule_id: UUID
    slice_range: TokenRange
    reason: str
    ordinal: int
    dangling: bool
    source_content_status: ContentStatus | None


@runtime_checkable
class IndexRepository(Protocol):
    """High-level index API used by the runtime, GC and CLI."""

    def create_capsule(
        self, capsule: Capsule, *, file_path: Path | None = None, group_id: str | None = None
    ) -> None:
        """Persist a capsule node, chunks, and derived edges in one transaction.

        ``group_id`` is the NSI entry id of the capsule's group (``IN_GROUP`` edge);
        ``None`` means the default group ``misc``.
        """
        ...

    def get_capsule(self, capsule_id: UUID) -> CapsuleRow | None:
        """Fetch a capsule record."""
        ...

    def find_by_session_seq(self, session_id: str, seq: int) -> CapsuleRow | None:
        """Fetch a capsule by session and sequence number."""
        ...

    def list_session(self, session_id: str) -> list[CapsuleRow]:
        """All capsules of a session ordered by seq."""
        ...

    def latest_in_session(
        self, session_id: str, *, before_seq: int | None = None
    ) -> CapsuleRow | None:
        """Latest capsule of a session (optionally with seq < before_seq)."""
        ...

    def next_seq(self, session_id: str) -> int:
        """Next free sequence number in a session."""
        ...

    def list_capsules(
        self,
        *,
        content_status: ContentStatus | None = None,
        outcome: Outcome | None = None,
    ) -> list[CapsuleRow]:
        """List capsule records with optional filters, oldest first."""
        ...

    def find_similar(
        self, query_text: str, k: int, *, exclude_archived: bool = True
    ) -> list[SimilarHit]:
        """ANN search over capsule summary embeddings."""
        ...

    def find_similar_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        capsule_id: UUID | None = None,
        min_score: float | None = None,
    ) -> list[ChunkHit]:
        """ANN search over chunk embeddings (optionally restricted to one capsule)."""
        ...

    def add_edge(
        self,
        src_id: str,
        src_type: NodeType,
        dst_id: str,
        dst_type: NodeType,
        kind: EdgeKind,
        *,
        weight: float | None = None,
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
        ordinal: int = 0,
    ) -> None:
        """Insert or update one edge."""
        ...

    def remove_edge(
        self, src_id: str, dst_id: str, kind: EdgeKind, *, ordinal: int | None = None
    ) -> bool:
        """Remove edge(s) between two nodes; ``ordinal=None`` removes all of them."""
        ...

    def list_edges(
        self,
        src_id: str | None = None,
        *,
        kind: EdgeKind | None = None,
        dst_id: str | None = None,
    ) -> list[EdgeRow]:
        """List edges filtered by source node, destination node and/or kind."""
        ...

    def neighbors(
        self, capsule_id: UUID, kind: EdgeKind, *, limit: int | None = None
    ) -> list[UUID]:
        """Capsule neighbors of ``capsule_id`` along edges of the given kind."""
        ...

    def update_outcome(self, capsule_id: UUID, outcome: Outcome) -> bool:
        """Persist the finalized outcome."""
        ...

    def update_content_status(
        self,
        capsule_id: UUID,
        status: ContentStatus,
        *,
        now: datetime | None = None,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Persist the content status (optionally refreshing ``last_accessed_at``)."""
        ...

    def record_access(
        self,
        capsule_id: UUID,
        *,
        attention_alpha: float | None = None,
        attention_value: float | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Register an access: access stats, ``last_accessed_at``, ``stale -> active``."""
        ...

    @property
    def nsi_store(self) -> NsiStore:
        """NSI store sharing the repository's SQLite connection."""
        ...

    @property
    def embedder(self) -> Embedder:
        """Text embedder owned by the repository (capsules, queries, adapters)."""
        ...

    def nsi_current_version(self) -> int:
        """Current NSI version id; raises ``NsiNotSeededError`` for an empty dictionary."""
        ...

    def capsule_group_entry_id(self, capsule_id: UUID) -> str | None:
        """Target entry id of the capsule's ``IN_GROUP`` edge (``None`` if there is none)."""
        ...

    def resolve_group(self, capsule_id: UUID) -> ResolvedEntry:
        """Resolve the capsule's NSI group (redirects + ``misc`` fallback)."""
        ...

    def resolve_nsi_entry(
        self, entry_id: str, *, expected_kind: NsiEntryKind = NsiEntryKind.GROUP
    ) -> NsiEntry:
        """Resolve an explicit reference to an active NSI entry of the expected kind."""
        ...

    def dangling_provenance(self, capsule_id: UUID) -> list[ProvenanceEdgeWithStatus]:
        """PROVENANCE edges of a capsule with dangling flags computed on the fly."""
        ...

    def capsules_with_dangling_provenance(self) -> list[str]:
        """Ids of capsules that have at least one dangling PROVENANCE edge."""
        ...

    # --- adapters (Phase 3) --------------------------------------------------------------

    def create_adapter(
        self,
        adapter: Adapter,
        *,
        file_path: Path,
        agent_ids: Sequence[str] = (),
        embedding: Sequence[float] | bytes | None = None,
    ) -> None:
        """Persist an adapter node and its AGENT_USES edges in one transaction.

        ``embedding`` (text space, ``embedder.dim``; a vector or already-packed float32
        BLOB) is validated and stored in ``adapters.embedding`` plus the adapter ANN;
        ``None`` lets the repository compute it from ``adapter_embedding_text(name, role)``
        itself.
        """
        ...

    def get_adapter(self, adapter_id: UUID) -> AdapterRow | None:
        """Fetch an adapter row by id."""
        ...

    def get_adapter_by_name(self, name: str) -> AdapterRow | None:
        """Fetch an adapter row by its unique name."""
        ...

    def list_adapters(
        self, *, content_status: ContentStatus | None = None
    ) -> list[AdapterRow]:
        """List adapter rows ordered by name."""
        ...

    def delete_adapter(self, adapter_id: UUID) -> bool:
        """Delete an adapter row and its AGENT_USES edges; False if it did not exist."""
        ...

    def add_agent_uses(
        self, agent_id: str, adapter_id: UUID, *, now: datetime | None = None
    ) -> bool:
        """Add AGENT_USES (agent -> adapter); False if the adapter does not exist."""
        ...

    def adapters_of_agent(self, agent_id: str) -> list[AdapterRow]:
        """Adapters used by an agent (AGENT_USES), ordered by adapter name."""
        ...

    def agents_of_adapter(self, adapter_id: UUID) -> list[str]:
        """Agent entry ids that use the adapter (incoming AGENT_USES), sorted."""
        ...

    def record_adapter_access(
        self, adapter_id: UUID, *, now: datetime | None = None
    ) -> bool:
        """Increment access_count, refresh last_accessed_at, ``stale -> active``."""
        ...

    def update_adapter_content_status(
        self,
        adapter_id: UUID,
        status: ContentStatus,
        *,
        now: datetime | None = None,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Persist an adapter's content status (optionally refreshing last_accessed_at)."""
        ...

    def find_similar_adapters(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        min_score: float | None = None,
    ) -> list[AdapterHit]:
        """ANN search over adapter embeddings; archived adapters are skipped."""
        ...

    def rebuild_adapter_ann(self) -> None:
        """Backfill/recompute adapter embeddings and rebuild the adapter ANN index."""
        ...

    @property
    def capsule_embeddings_need_rebuild(self) -> bool:
        """True when capsule vectors mismatch dim/model or lack a model name."""
        ...

    @property
    def chunk_embeddings_need_rebuild(self) -> bool:
        """True when chunk vectors mismatch dim/model or lack a model name."""
        ...

    @property
    def adapter_embeddings_need_rebuild(self) -> bool:
        """True when adapter vectors mismatch dim/model or lack a model name."""
        ...

    def rebuild_embeddings(
        self, *, capsules: bool = True, chunks: bool = True, adapters: bool = True
    ) -> EmbeddingRebuildReport:
        """Rebuild vectors whose BLOB is NULL/wrong-size or whose model name mismatches.

        Capsules/adapters use the text space (``embedder.dim`` + ``embedder.model_name``);
        chunks use the hash space (``embedding_dim`` + ``"hash"``, tokens read from the
        capsule files). Rebuilds the in-memory ANN indexes afterwards; rows already matching
        the expected dimension and model name are a no-op.
        """
        ...

    # --- KV checkpoints + checked delete (Phase 4) ---------------------------------------

    def kv_checkpoint_path(self, capsule_id: UUID, chunk_id: int) -> Path | None:
        """Index path of the chunk's KV checkpoint (``None`` if the chunk has none)."""
        ...

    def set_kv_checkpoint(
        self,
        capsule_id: UUID,
        chunk_id: int,
        path: Path | str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Link a chunk to its KV checkpoint file; False if the chunk does not exist."""
        ...

    def clear_kv_checkpoint(self, capsule_id: UUID, chunk_id: int) -> bool:
        """Reset the chunk's KV checkpoint link; False if the chunk does not exist."""
        ...

    def list_kv_checkpoints(self, capsule_id: UUID) -> list[tuple[int, Path, datetime]]:
        """``(chunk_id, path, created_at)`` for chunks of a capsule with checkpoints."""
        ...

    def live_provenance_sources(self, capsule_id: UUID) -> list[str]:
        """Ids of active/stale capsules that have a PROVENANCE edge to ``capsule_id``."""
        ...

    def provenance_dependents(
        self, capsule_id: UUID, *, recursive: bool = False
    ) -> list[CapsuleRow]:
        """PROVENANCE dependents of a capsule (any content status, sorted by id).

        ``recursive=False`` returns direct dependents; ``recursive=True`` returns all
        transitively reachable dependents (iterative BFS/DFS with cycle protection).
        """
        ...

    def provenance_dependents_transitive(self, capsule_id: UUID) -> list[CapsuleRow]:
        """All PROVENANCE dependents reachable from ``capsule_id`` at any depth."""
        ...

    def delete_capsule(
        self,
        capsule_id: UUID,
        *,
        cascade: CascadeMode = "dangling",
        keep_provenance_sources: Sequence[str] = (),
        now: datetime | None = None,
    ) -> bool:
        """Delete a capsule row/chunks/edges with the requested PROVENANCE cascade mode.

        ``dangling``/``archive``/``strict`` behave as in Phases 5-6; the opt-in
        ``archive_transitive`` (0.9.0) archives every reachable ``active``/``stale``
        dependent (walking through already archived nodes without touching them) and
        deletes the capsule in one transaction.
        """
        ...

    def close(self) -> None:
        """Release resources."""
        ...


def encode_embedding(vector: Sequence[float]) -> bytes:
    """Pack a float vector as little-endian float32 bytes."""
    return struct.pack(f"<{len(vector)}f", *vector)


def decode_embedding(raw: bytes, dim: int) -> list[float]:
    """Unpack a float32 vector and verify its dimension."""
    if len(raw) != dim * 4:
        raise ValueError(f"embedding blob has {len(raw)} bytes, expected {dim * 4}")
    return list(struct.unpack(f"<{dim}f", raw))


def _provenance_metadata(metadata: dict[str, Any] | None) -> tuple[TokenRange, str]:
    """Parse ``slice_range`` and ``reason`` from PROVENANCE edge metadata defensively."""
    data = metadata if isinstance(metadata, dict) else {}
    raw_range = data.get("slice_range")
    token_range = TokenRange(0, 0)
    if isinstance(raw_range, list | tuple) and len(raw_range) == 2:
        start, end = raw_range
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and not isinstance(start, bool)
            and not isinstance(end, bool)
            and 0 <= start <= end
        ):
            token_range = TokenRange(start, end)
    reason = data.get("reason")
    return token_range, reason if isinstance(reason, str) and reason.strip() else "unknown"


class SqliteIndexRepository:
    """SQLite graph + capsule ANN + adapter ANN (text space) + chunk ANN (hash space).

    On open the repository runs the schema migration, backfills missing chunk embeddings
    from the capsule files (Phase 1 databases), backfills/recomputes adapter embeddings
    from ``name + role`` (Phase 4 -> 5 databases), and rebuilds all ANN indexes from
    SQLite. Vectors whose blob length does not match the active space (e.g. after
    switching ``embed_backend``) are skipped with an ``ann_vectors_skipped`` warning and
    stay in SQLite untouched.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedding_dim: int,
        ann_backend: str = "faiss",
        semantic_knn_k: int = 6,
        attention_ema_alpha: float = 0.3,
        ann_max_elements: int = 10_000,
        ann_ef_construction: int = 200,
        ann_m: int = 16,
        ann_ef_search: int = 50,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        zstd_dict_path: Path | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        self._store = SqliteIndex(db_path)
        self._embedding_dim = embedding_dim
        self._embedder: Embedder = (
            embedder
            if embedder is not None
            else HashEmbedder(dim=embedding_dim, vocab_size=vocab_size)
        )
        self._semantic_knn_k = semantic_knn_k
        self._attention_alpha = attention_ema_alpha
        self._zstd_dict_path = zstd_dict_path
        self._ann_backend = ann_backend
        self._ann_params: dict[str, int] = {
            "max_elements": ann_max_elements,
            "ef_construction": ann_ef_construction,
            "m": ann_m,
            "ef_search": ann_ef_search,
        }
        self._nsi_store = NsiStore(self._store)
        self._resolver = NsiResolver(self._nsi_store)
        self._ann: AnnIndex = self._new_ann(self._embedder.dim)
        self._chunk_ann: ChunkAnnIndex = ChunkAnnIndex(self._new_ann(self._embedding_dim))
        self._adapter_ann: AdapterAnnIndex = AdapterAnnIndex(
            self._new_ann(self._embedder.dim)
        )
        self._chunk_ranges: dict[str, tuple[UUID, int, TokenRange]] = {}
        self._capsule_embeddings_need_rebuild = False
        self._chunk_embeddings_need_rebuild = False
        self._adapter_embeddings_need_rebuild = False
        self._backfill_chunk_embeddings()
        self._backfill_adapter_embeddings()
        self._check_embedding_mismatches(log=True)
        self._rebuild_ann()

    @classmethod
    def from_settings(
        cls, settings: Settings, embedder: Embedder | None = None
    ) -> SqliteIndexRepository:
        """Build a repository from application settings; owns the text embedder.

        ``embedder`` lets a caller inject an already created embedder (e.g. a shared one);
        otherwise :func:`create_embedder` builds it from ``settings.embed_backend``.
        """
        return cls(
            settings.index_db_path,
            embedding_dim=settings.embedding_dim,
            ann_backend=settings.ann_backend,
            semantic_knn_k=settings.semantic_knn_k,
            attention_ema_alpha=settings.attention_ema_alpha,
            ann_max_elements=settings.ann_max_elements,
            ann_ef_construction=settings.ann_ef_construction,
            ann_m=settings.ann_m,
            ann_ef_search=settings.ann_ef_search,
            vocab_size=settings.vocab_size,
            zstd_dict_path=settings.zstd_dict_path,
            embedder=embedder if embedder is not None else create_embedder(settings),
        )

    @property
    def store(self) -> SqliteIndex:
        """Underlying SQLite store (low-level access for tests/tools)."""
        return self._store

    @property
    def nsi_store(self) -> NsiStore:
        """NSI store sharing the same SQLite connection."""
        return self._nsi_store

    @property
    def embedder(self) -> Embedder:
        """Text embedder owned by this repository (capsules, queries, adapters)."""
        return self._embedder

    @property
    def ann_backend(self) -> str:
        """Name of the live ANN backend class."""
        return type(self._ann).__name__

    @property
    def capsule_embeddings_need_rebuild(self) -> bool:
        """True on dim/model mismatch or NULL model for existing capsule vectors."""
        return self._capsule_embeddings_need_rebuild

    @property
    def chunk_embeddings_need_rebuild(self) -> bool:
        """True on dim/model mismatch or NULL model for existing chunk vectors."""
        return self._chunk_embeddings_need_rebuild

    @property
    def adapter_embeddings_need_rebuild(self) -> bool:
        """True on dim/model mismatch or NULL model for existing adapter vectors."""
        return self._adapter_embeddings_need_rebuild

    def close(self) -> None:
        """Close the SQLite connection."""
        self._store.close()

    def __enter__(self) -> SqliteIndexRepository:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _new_ann(self, dim: int) -> AnnIndex:
        return create_ann_index(self._ann_backend, dim, **self._ann_params)

    # --- ANN maintenance -----------------------------------------------------------------

    def _backfill_chunk_embeddings(self) -> None:
        """Compute embeddings for chunks that have none (rows migrated from Phase 1).

        Tokens are read from the capsule files next to the index, so old chunks become
        searchable by the chunk ANN without rewriting any capsule.
        """
        missing_rows = self._store.list_chunks_without_embedding()
        if not missing_rows:
            return
        try:
            reader = CapsuleReader.from_dict_path(self._zstd_dict_path)
        except FormatError as exc:
            _log.warning(
                "chunk_embedding_backfill_skipped", reason=str(exc), chunks=len(missing_rows)
            )
            return
        by_capsule: dict[UUID, list[ChunkRow]] = {}
        for row in missing_rows:
            by_capsule.setdefault(row.capsule_id, []).append(row)
        backfilled = 0
        for capsule_id, rows in by_capsule.items():
            record = self._store.get_capsule(capsule_id)
            if record is None or record.file_path is None or not record.file_path.exists():
                _log.warning(
                    "chunk_embedding_backfill_skipped",
                    capsule_id=str(capsule_id),
                    reason="capsule_file_missing",
                    chunks=len(rows),
                )
                continue
            try:
                updates = [
                    (
                        encode_embedding(
                            embed_tokens(
                                reader.read_chunk_tokens(record.file_path, row.chunk_id),
                                self._embedding_dim,
                            )
                        ),
                        row.chunk_id,
                    )
                    for row in rows
                ]
            except (FormatError, OSError) as exc:
                _log.warning(
                    "chunk_embedding_backfill_skipped",
                    capsule_id=str(capsule_id),
                    reason=str(exc),
                    chunks=len(rows),
                )
                continue
            with self._store.transaction():
                for blob, chunk_id in updates:
                    self._store.set_chunk_embedding(
                        capsule_id, chunk_id, blob, HASH_MODEL_NAME
                    )
            backfilled += len(updates)
        remaining = self._store.count_chunks_without_embedding()
        if remaining:
            _log.warning(
                "chunk_embeddings_missing", missing=remaining, backfilled=backfilled
            )

    def _add_chunk_vector(self, chunk: ChunkRow) -> None:
        assert chunk.embedding is not None  # ensured by callers
        vector = decode_embedding(chunk.embedding, self._embedding_dim)
        self._chunk_ann.add_chunk(chunk.capsule_id, chunk.chunk_id, vector)
        item_id = ChunkAnnIndex.item_id(chunk.capsule_id, chunk.chunk_id)
        self._chunk_ranges[item_id] = (
            chunk.capsule_id,
            chunk.chunk_id,
            TokenRange(chunk.token_start, chunk.token_end),
        )

    def _backfill_adapter_embeddings(self) -> None:
        """Backfill NULL adapter embeddings and recompute ones of a wrong dimension.

        Phase 4 databases have ``adapters.embedding`` NULL: the embedding is computed from
        the stored ``name`` + ``role`` (always available). Rows whose blob length does not
        match the current text embedder (``embed_backend`` changed) are recomputed from
        the same stored text, so the adapter ANN is always consistent with the embedder.
        A same-dimension model-name mismatch is deliberately NOT auto-healed here: it
        triggers ``adapter_embeddings_model_mismatch`` + ``adapter_embeddings_need_rebuild``
        and the explicit ``embedding rebuild --adapters-only`` path.
        """
        dim = self._embedder.dim
        expected = dim * 4
        model_name = self._embedder.model_name
        backfilled: list[AdapterRow] = []
        rebuilt: list[AdapterRow] = []
        for row in self._store.list_adapters():
            if row.embedding is None:
                backfilled.append(row)
            elif len(row.embedding) != expected:
                rebuilt.append(row)
        if not backfilled and not rebuilt:
            return
        with self._store.transaction():
            for row in (*backfilled, *rebuilt):
                vector = self._embedder.embed(
                    adapter_embedding_text(row.name, row.role)
                )
                self._store.set_adapter_embedding(
                    row.adapter_id, encode_embedding(vector), model_name
                )
        _log.warning(
            "adapter_embeddings_rebuilt",
            count=len(backfilled) + len(rebuilt),
            backfilled=len(backfilled),
            dim_mismatch=len(rebuilt),
            embedder_dim=dim,
            adapter_ids=sorted(str(row.adapter_id) for row in (*backfilled, *rebuilt)),
        )

    def _check_embedding_mismatches(self, *, log: bool) -> None:
        """Detect embeddings with foreign dim/model or unknown (NULL) model metadata.

        Dim mismatches are compared against the space dimensions (capsules/adapters:
        ``embedder.dim * 4``; chunks: ``embedding_dim * 4``). Model mismatches compare
        ``embedding_model`` against the expected names (capsules/adapters:
        ``embedder.model_name``; chunks: ``"hash"``) for rows with a non-NULL embedding.
        Logs separate warnings per scope and sets the three ``need_rebuild`` flags.
        """
        text_dim = self._embedder.dim
        text_expected = text_dim * 4
        text_model = self._embedder.model_name
        chunk_expected = self._embedding_dim * 4

        capsule_dim = self._store.count_capsules_with_wrong_embedding_length(text_expected)
        capsule_model = self._store.count_capsules_with_wrong_embedding_model(text_model)
        self._capsule_embeddings_need_rebuild = capsule_dim > 0 or capsule_model > 0
        if log and capsule_dim:
            _log.warning(
                "capsule_embeddings_dim_mismatch",
                count=capsule_dim,
                expected=text_dim,
                expected_bytes=text_expected,
                hint="run `capsule-memory embedding rebuild --capsules-only`",
            )
        if log and capsule_model:
            _log.warning(
                "capsule_embeddings_model_mismatch",
                count=capsule_model,
                expected=text_model,
                hint="run `capsule-memory embedding rebuild --capsules-only`",
            )

        chunk_dim = self._store.count_chunks_with_wrong_embedding_length(chunk_expected)
        chunk_model = self._store.count_chunks_with_wrong_embedding_model(HASH_MODEL_NAME)
        self._chunk_embeddings_need_rebuild = chunk_dim > 0 or chunk_model > 0
        if log and chunk_dim:
            _log.warning(
                "chunk_embeddings_dim_mismatch",
                count=chunk_dim,
                expected=self._embedding_dim,
                expected_bytes=chunk_expected,
                hint="run `capsule-memory embedding rebuild --chunks-only`",
            )
        if log and chunk_model:
            _log.warning(
                "chunk_embeddings_model_mismatch",
                count=chunk_model,
                expected=HASH_MODEL_NAME,
                hint="run `capsule-memory embedding rebuild --chunks-only`",
            )

        adapter_dim = self._store.count_adapters_with_wrong_embedding_length(text_expected)
        adapter_missing = self._store.count_adapters_without_embedding()
        adapter_model = self._store.count_adapters_with_wrong_embedding_model(text_model)
        self._adapter_embeddings_need_rebuild = (
            adapter_dim > 0 or adapter_missing > 0 or adapter_model > 0
        )
        if log and adapter_model:
            _log.warning(
                "adapter_embeddings_model_mismatch",
                count=adapter_model,
                expected=text_model,
                hint="run `capsule-memory embedding rebuild --adapters-only`",
            )

    def rebuild_embeddings(
        self, *, capsules: bool = True, chunks: bool = True, adapters: bool = True
    ) -> EmbeddingRebuildReport:
        """Rebuild vectors whose BLOB is NULL/wrong-size or whose model name mismatches.

        * capsules — text space (``embedder.dim`` + ``embedder.model_name``): text =
          ``summary`` or, if empty, ``payload.query`` read from the capsule file; missing
          file/query is skipped;
        * chunks — hash space (``embedding_dim`` + ``"hash"``): tokens read from the capsule
          file and embedded with :func:`embed_tokens` (never the text embedder);
        * adapters — text space (``embedder.dim`` + ``embedder.model_name``):
          ``adapter_embedding_text(name, role)``.

        Rows already matching the expected dimension and model name are untouched, so a
        second call is a no-op (all counters 0). Updates are committed in one SQLite
        transaction; the in-memory ANN indexes are rebuilt afterwards. Skipped rows are
        reported/logged. Adapters are normally already healed on repository open by
        ``_backfill_adapter_embeddings`` for NULL/dim mismatch; a same-dimension model
        mismatch is only fixed here (explicit rebuild), so ``adapters_rebuilt`` can be > 0.
        """
        text_dim = self._embedder.dim
        text_expected = text_dim * 4
        text_model = self._embedder.model_name
        chunk_expected = self._embedding_dim * 4
        capsule_rows = (
            [
                row
                for row in self._store.list_capsules()
                if len(row.embedding) != text_expected or row.embedding_model != text_model
            ]
            if capsules
            else []
        )
        chunk_rows = (
            [
                chunk
                for chunk in self._store.list_all_chunks()
                if chunk.embedding is None
                or len(chunk.embedding) != chunk_expected
                or chunk.embedding_model != HASH_MODEL_NAME
            ]
            if chunks
            else []
        )
        adapter_rows = (
            [
                row
                for row in self._store.list_adapters()
                if row.embedding is None
                or len(row.embedding) != text_expected
                or row.embedding_model != text_model
            ]
            if adapters
            else []
        )
        capsules_rebuilt = 0
        chunks_rebuilt = 0
        adapters_rebuilt = 0
        capsules_skipped = 0
        chunks_skipped = 0

        need_reader = bool(chunk_rows) or any(not row.summary for row in capsule_rows)
        reader: CapsuleReader | None = None
        reader_error: str | None = None
        if need_reader:
            try:
                reader = CapsuleReader.from_dict_path(self._zstd_dict_path)
            except FormatError as exc:
                reader_error = str(exc)
                _log.warning("embedding_rebuild_reader_unavailable", reason=reader_error)

        capsule_updates: list[tuple[UUID, bytes]] = []
        for row in capsule_rows:
            text = row.summary
            if not text:
                if reader is None:
                    capsules_skipped += 1
                    _log.warning(
                        "capsule_embedding_rebuild_skipped",
                        capsule_id=str(row.capsule_id),
                        reason=reader_error or "capsule_file_missing",
                    )
                    continue
                path = row.file_path
                if path is None or not path.exists():
                    capsules_skipped += 1
                    _log.warning(
                        "capsule_embedding_rebuild_skipped",
                        capsule_id=str(row.capsule_id),
                        reason="capsule_file_missing",
                    )
                    continue
                try:
                    text = reader.read_payload(path).query
                except (FormatError, OSError) as exc:
                    capsules_skipped += 1
                    _log.warning(
                        "capsule_embedding_rebuild_skipped",
                        capsule_id=str(row.capsule_id),
                        reason=str(exc),
                    )
                    continue
                if not text:
                    capsules_skipped += 1
                    _log.warning(
                        "capsule_embedding_rebuild_skipped",
                        capsule_id=str(row.capsule_id),
                        reason="empty_summary_and_query",
                    )
                    continue
            capsule_updates.append(
                (row.capsule_id, encode_embedding(self._embedder.embed(text)))
            )

        chunk_updates: list[tuple[UUID, int, bytes]] = []
        chunks_by_capsule: dict[UUID, list[ChunkRow]] = {}
        for chunk in chunk_rows:
            chunks_by_capsule.setdefault(chunk.capsule_id, []).append(chunk)
        for capsule_id, rows in chunks_by_capsule.items():
            record = self._store.get_capsule(capsule_id)
            file_path = record.file_path if record is not None else None
            if reader is None or file_path is None or not file_path.exists():
                chunks_skipped += len(rows)
                _log.warning(
                    "chunk_embedding_rebuild_skipped",
                    capsule_id=str(capsule_id),
                    reason=reader_error or "capsule_file_missing",
                    chunks=len(rows),
                )
                continue
            try:
                capsule_chunk_updates = [
                    (
                        capsule_id,
                        chunk.chunk_id,
                        encode_embedding(
                            embed_tokens(
                                reader.read_chunk_tokens(file_path, chunk.chunk_id),
                                self._embedding_dim,
                            )
                        ),
                    )
                    for chunk in rows
                ]
            except (FormatError, OSError) as exc:
                chunks_skipped += len(rows)
                _log.warning(
                    "chunk_embedding_rebuild_skipped",
                    capsule_id=str(capsule_id),
                    reason=str(exc),
                    chunks=len(rows),
                )
                continue
            chunk_updates.extend(capsule_chunk_updates)

        adapter_updates: list[tuple[UUID, bytes]] = []
        for adapter in adapter_rows:
            vector = self._embedder.embed(
                adapter_embedding_text(adapter.name, adapter.role)
            )
            adapter_updates.append((adapter.adapter_id, encode_embedding(vector)))

        if capsule_updates or chunk_updates or adapter_updates:
            with self._store.transaction():
                for capsule_id, blob in capsule_updates:
                    self._store.set_capsule_embedding(capsule_id, blob, text_model)
                for capsule_id, chunk_id, blob in chunk_updates:
                    self._store.set_chunk_embedding(
                        capsule_id, chunk_id, blob, HASH_MODEL_NAME
                    )
                for adapter_id, blob in adapter_updates:
                    self._store.set_adapter_embedding(adapter_id, blob, text_model)
            capsules_rebuilt = len(capsule_updates)
            chunks_rebuilt = len(chunk_updates)
            adapters_rebuilt = len(adapter_updates)
            self._rebuild_ann()
        self._check_embedding_mismatches(log=False)
        report = EmbeddingRebuildReport(
            capsules_rebuilt=capsules_rebuilt,
            chunks_rebuilt=chunks_rebuilt,
            adapters_rebuilt=adapters_rebuilt,
            capsules_skipped=capsules_skipped,
            chunks_skipped=chunks_skipped,
            adapters_skipped=0,
        )
        _log.info(
            "embeddings_rebuilt",
            capsules_rebuilt=capsules_rebuilt,
            chunks_rebuilt=chunks_rebuilt,
            adapters_rebuilt=adapters_rebuilt,
            capsules_skipped=capsules_skipped,
            chunks_skipped=chunks_skipped,
            adapters_skipped=0,
        )
        return report

    def _rebuild_ann(self) -> None:
        self._ann = self._new_ann(self._embedder.dim)
        self._chunk_ann = ChunkAnnIndex(self._new_ann(self._embedding_dim))
        self._adapter_ann = AdapterAnnIndex(self._new_ann(self._embedder.dim))
        self._chunk_ranges.clear()

        text_dim = self._embedder.dim
        text_expected = text_dim * 4
        text_model = self._embedder.model_name
        skipped_capsules: list[str] = []
        capsule_count = 0
        for row in self._store.list_capsules():
            if len(row.embedding) != text_expected or row.embedding_model != text_model:
                skipped_capsules.append(str(row.capsule_id))
                continue
            self._ann.add(str(row.capsule_id), decode_embedding(row.embedding, text_dim))
            capsule_count += 1

        skipped_adapters: list[str] = []
        adapter_count = 0
        for adapter in self._store.list_adapters():
            if (
                adapter.embedding is None
                or len(adapter.embedding) != text_expected
                or adapter.embedding_model != text_model
            ):
                # NULL/dim mismatch is healed by backfill; a same-dim model mismatch is
                # excluded from the ANN until an explicit embedding rebuild.
                skipped_adapters.append(str(adapter.adapter_id))
                continue
            self._adapter_ann.add_adapter(
                adapter.adapter_id, decode_embedding(adapter.embedding, text_dim)
            )
            adapter_count += 1

        skipped_chunks: list[str] = []
        chunk_count = 0
        chunk_expected = self._embedding_dim * 4
        for chunk in self._store.list_all_chunks():
            if chunk.embedding is None:
                continue
            if (
                len(chunk.embedding) != chunk_expected
                or chunk.embedding_model != HASH_MODEL_NAME
            ):
                skipped_chunks.append(ChunkAnnIndex.item_id(chunk.capsule_id, chunk.chunk_id))
                continue
            self._add_chunk_vector(chunk)
            chunk_count += 1

        if skipped_capsules or skipped_adapters or skipped_chunks:
            _log.warning(
                "ann_vectors_skipped",
                capsule_vectors=len(skipped_capsules),
                chunk_vectors=len(skipped_chunks),
                adapter_vectors=len(skipped_adapters),
                capsule_ids=skipped_capsules,
                chunk_ids=skipped_chunks,
                adapter_ids=skipped_adapters,
                text_dim=text_dim,
                chunk_dim=self._embedding_dim,
            )
        _log.info(
            "ann_rebuilt",
            capsule_vectors=capsule_count,
            chunk_vectors=chunk_count,
            adapter_vectors=adapter_count,
            backend=self.ann_backend,
        )

    # --- capsules ------------------------------------------------------------------------

    def create_capsule(
        self, capsule: Capsule, *, file_path: Path | None = None, group_id: str | None = None
    ) -> None:
        """Persist capsule + chunks + edges atomically, then add vectors to the ANNs.

        Edges written in the same transaction:
        CHUNK_OF (capsule -> chunk), IN_GROUP (capsule -> NSI entry; ``group_id`` or the
        default group ``misc``), PROVENANCE (capsule -> source capsule, with slice_range and
        reason in metadata), SEQ_NEXT/SEQ_PREV (to the previous capsule of the session),
        SEMANTIC_KNN (bidirectional, k <= semantic_knn_k, weighted by cosine similarity).
        Chunk embeddings are computed from the chunk tokens and stored in ``chunks.embedding``.
        """
        cid = str(capsule.capsule_id)
        now = capsule.timestamp
        group_entry_id = group_id if group_id is not None else DEFAULT_GROUP_ID
        vector = self._embedder.embed(capsule.embedding_text)
        chunk_blobs = [
            (chunk, encode_embedding(embed_tokens(chunk.tokens, self._embedding_dim)))
            for chunk in capsule.chunks
        ]

        # ANN neighbors are looked up BEFORE the new vector is added.
        ann_neighbors: list[tuple[str, float]] = []
        if len(self._ann) > 0:
            for neighbor_id, score in self._ann.search(vector, self._semantic_knn_k):
                if neighbor_id == cid:
                    continue
                if self._store.get_capsule(neighbor_id) is not None:
                    ann_neighbors.append((neighbor_id, score))

        prev = self._store.latest_in_session(capsule.session_id, before_seq=capsule.seq)
        row = CapsuleRow(
            capsule_id=capsule.capsule_id,
            session_id=capsule.session_id,
            seq=capsule.seq,
            timestamp=capsule.timestamp,
            content_hash=capsule.content_hash,
            tokenizer_id=capsule.tokenizer_id,
            model_id=capsule.model_id,
            nsi_version=capsule.nsi_version,
            outcome=capsule.outcome,
            content_status=capsule.content_status,
            summary=capsule.summary,
            file_path=file_path,
            token_count=capsule.token_count,
            embedding=encode_embedding(vector),
            embedding_model=self._embedder.model_name,
            access_count=0,
            attention_ema=0.0,
            created_at=now,
            updated_at=now,
            last_accessed_at=now,
            adapter_ids=capsule.adapter_ids,
            agent_id=capsule.agent_id,
        )

        def edge(
            src_id: str,
            src_type: NodeType,
            dst_id: str,
            dst_type: NodeType,
            kind: EdgeKind,
            weight: float | None = None,
            metadata: dict[str, Any] | None = None,
            ordinal: int = 0,
        ) -> EdgeRow:
            return EdgeRow(
                src_id=src_id,
                src_type=src_type,
                dst_id=dst_id,
                dst_type=dst_type,
                kind=kind,
                weight=weight,
                metadata=metadata,
                created_at=now,
                ordinal=ordinal,
            )

        with self._store.transaction():
            self._store.insert_capsule(row)
            self._store.insert_chunks(
                [
                    ChunkRow(
                        capsule_id=capsule.capsule_id,
                        chunk_id=chunk.chunk_id,
                        token_start=chunk.token_range.start,
                        token_end=chunk.token_range.end,
                        embedding=blob,
                        embedding_model=HASH_MODEL_NAME,
                    )
                    for chunk, blob in chunk_blobs
                ]
            )
            for chunk in capsule.chunks:
                self._store.upsert_edge(
                    edge(
                        cid,
                        NodeType.CAPSULE,
                        chunk_node_id(cid, chunk.chunk_id),
                        NodeType.CHUNK,
                        EdgeKind.CHUNK_OF,
                    )
                )
            self._store.upsert_edge(
                edge(
                    cid,
                    NodeType.CAPSULE,
                    group_entry_id,
                    NodeType.NSI_ENTRY,
                    EdgeKind.IN_GROUP,
                )
            )
            # One PROVENANCE edge per meta record; ordinal keeps several records between
            # the same pair of capsules (e.g. rotation_carry + ann_chunk).
            for ordinal, prov in enumerate(capsule.provenance_edges):
                self._store.upsert_edge(
                    edge(
                        cid,
                        NodeType.CAPSULE,
                        str(prov.source_capsule_id),
                        NodeType.CAPSULE,
                        EdgeKind.PROVENANCE,
                        metadata={
                            "slice_range": [prov.slice_range.start, prov.slice_range.end],
                            "reason": prov.reason,
                        },
                        ordinal=ordinal,
                    )
                )
            if prev is not None:
                prev_id = str(prev.capsule_id)
                self._store.upsert_edge(
                    edge(prev_id, NodeType.CAPSULE, cid, NodeType.CAPSULE, EdgeKind.SEQ_NEXT)
                )
                self._store.upsert_edge(
                    edge(cid, NodeType.CAPSULE, prev_id, NodeType.CAPSULE, EdgeKind.SEQ_PREV)
                )
            for neighbor_id, score in ann_neighbors:
                self._store.upsert_edge(
                    edge(
                        cid,
                        NodeType.CAPSULE,
                        neighbor_id,
                        NodeType.CAPSULE,
                        EdgeKind.SEMANTIC_KNN,
                        weight=score,
                    )
                )
                self._store.upsert_edge(
                    edge(
                        neighbor_id,
                        NodeType.CAPSULE,
                        cid,
                        NodeType.CAPSULE,
                        EdgeKind.SEMANTIC_KNN,
                        weight=score,
                    )
                )
        # In-memory ANN updates only after the transaction committed.
        self._ann.add(cid, vector)
        for chunk, blob in chunk_blobs:
            self._add_chunk_vector(
                ChunkRow(
                    capsule_id=capsule.capsule_id,
                    chunk_id=chunk.chunk_id,
                    token_start=chunk.token_range.start,
                    token_end=chunk.token_range.end,
                    embedding=blob,
                    embedding_model=HASH_MODEL_NAME,
                )
            )

    def get_capsule(self, capsule_id: UUID) -> CapsuleRow | None:
        """Fetch a capsule record by id."""
        return self._store.get_capsule(capsule_id)

    def find_by_session_seq(self, session_id: str, seq: int) -> CapsuleRow | None:
        """Fetch a capsule by session and sequence number."""
        return self._store.find_by_session_seq(session_id, seq)

    def list_session(self, session_id: str) -> list[CapsuleRow]:
        """All capsules of a session ordered by seq."""
        return self._store.list_session(session_id)

    def latest_in_session(
        self, session_id: str, *, before_seq: int | None = None
    ) -> CapsuleRow | None:
        """Latest capsule of a session (optionally with seq < before_seq)."""
        return self._store.latest_in_session(session_id, before_seq=before_seq)

    def next_seq(self, session_id: str) -> int:
        """Next free sequence number in a session."""
        return self._store.next_seq(session_id)

    def list_capsules(
        self,
        *,
        content_status: ContentStatus | None = None,
        outcome: Outcome | None = None,
    ) -> list[CapsuleRow]:
        """List capsule records with optional filters, oldest first."""
        return self._store.list_capsules(content_status=content_status, outcome=outcome)

    # --- search / graph ------------------------------------------------------------------

    def find_similar(
        self, query_text: str, k: int, *, exclude_archived: bool = True
    ) -> list[SimilarHit]:
        """ANN search by cosine similarity over capsule summary embeddings (text space)."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        total = len(self._ann)
        if total == 0:
            return []
        vector = self._embedder.embed(query_text)
        # When filtering archived capsules we may need to look deeper than k.
        fetch = total if exclude_archived else min(total, k)
        hits: list[SimilarHit] = []
        for item_id, score in self._ann.search(vector, fetch):
            try:
                capsule_id = UUID(item_id)
            except ValueError:  # pragma: no cover - ids are always UUID strings
                continue
            record = self._store.get_capsule(capsule_id)
            if record is None:
                continue
            if exclude_archived and record.content_status is ContentStatus.ARCHIVED:
                continue
            hits.append(SimilarHit(record=record, score=score))
            if len(hits) >= k:
                break
        return hits

    def find_similar_chunks(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        capsule_id: UUID | None = None,
        min_score: float | None = None,
    ) -> list[ChunkHit]:
        """ANN search over chunk embeddings; best first, archived capsules skipped.

        ``capsule_id`` restricts the search to one capsule's chunks; ``min_score`` drops
        hits below the cosine threshold. The ANN is searched in growing batches because
        archived/filtered entries are skipped after the lookup.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        total = len(self._chunk_ann)
        if total == 0:
            return []
        if capsule_id is not None and self._store.get_capsule(capsule_id) is None:
            return []
        fetch = top_k if capsule_id is None else min(total, max(top_k * 4, 16))
        while True:
            raw = self._chunk_ann.search_chunks(query_embedding, fetch)
            hits: list[ChunkHit] = []
            for capsule_part, chunk_id, score in raw:
                if min_score is not None and score < min_score:
                    continue
                item_id = ChunkAnnIndex.item_id(capsule_part, chunk_id)
                info = self._chunk_ranges.get(item_id)
                if info is None:
                    continue
                hit_capsule, hit_chunk, token_range = info
                if capsule_id is not None and hit_capsule != capsule_id:
                    continue
                record = self._store.get_capsule(hit_capsule)
                if record is None or record.content_status is ContentStatus.ARCHIVED:
                    continue
                hits.append(
                    ChunkHit(
                        capsule_id=hit_capsule,
                        chunk_id=hit_chunk,
                        token_range=token_range,
                        score=score,
                    )
                )
                if len(hits) >= top_k:
                    break
            if len(hits) >= top_k or fetch >= total:
                return hits
            fetch = min(total, fetch * 2)

    def add_edge(
        self,
        src_id: str,
        src_type: NodeType,
        dst_id: str,
        dst_type: NodeType,
        kind: EdgeKind,
        *,
        weight: float | None = None,
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
        ordinal: int = 0,
    ) -> None:
        """Insert or update one edge."""
        self._store.upsert_edge(
            EdgeRow(
                src_id=src_id,
                src_type=src_type,
                dst_id=dst_id,
                dst_type=dst_type,
                kind=kind,
                weight=weight,
                metadata=metadata,
                created_at=now if now is not None else datetime.now(UTC),
                ordinal=ordinal,
            )
        )

    def remove_edge(
        self, src_id: str, dst_id: str, kind: EdgeKind, *, ordinal: int | None = None
    ) -> bool:
        """Remove edge(s) between two nodes; ``ordinal=None`` removes all of them."""
        return self._store.remove_edge(src_id, dst_id, kind, ordinal=ordinal)

    def list_edges(
        self,
        src_id: str | None = None,
        *,
        kind: EdgeKind | None = None,
        dst_id: str | None = None,
    ) -> list[EdgeRow]:
        """List edges filtered by source node, destination node and/or kind."""
        return self._store.list_edges(src_id=src_id, dst_id=dst_id, kind=kind)

    def neighbors(
        self, capsule_id: UUID, kind: EdgeKind, *, limit: int | None = None
    ) -> list[UUID]:
        """Capsule neighbors along edges of the given kind (best weight first)."""
        edges = self._store.list_edges(src_id=str(capsule_id), kind=kind)
        edges.sort(
            key=lambda item: (
                item.weight is None,
                -(item.weight or 0.0),
                item.dst_id,
                item.ordinal,
            )
        )
        result: list[UUID] = []
        seen: set[UUID] = set()
        for item in edges:
            if item.dst_type is not NodeType.CAPSULE:
                continue
            try:
                neighbor = UUID(item.dst_id)
            except ValueError:  # pragma: no cover - capsule node ids are UUIDs
                continue
            if neighbor in seen:  # several PROVENANCE records may point to the same capsule
                continue
            seen.add(neighbor)
            result.append(neighbor)
            if limit is not None and len(result) >= limit:
                break
        return result

    # --- status / statistics -------------------------------------------------------------

    def update_outcome(self, capsule_id: UUID, outcome: Outcome) -> bool:
        """Persist the finalized outcome."""
        return self._store.update_outcome(capsule_id, outcome, updated_at=datetime.now(UTC))

    def update_content_status(
        self,
        capsule_id: UUID,
        status: ContentStatus,
        *,
        now: datetime | None = None,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Persist the content status (optionally refreshing ``last_accessed_at``)."""
        moment = now if now is not None else datetime.now(UTC)
        return self._store.update_content_status(
            capsule_id,
            status,
            updated_at=moment,
            last_accessed_at=last_accessed_at,
        )

    def record_access(
        self,
        capsule_id: UUID,
        *,
        attention_alpha: float | None = None,
        attention_value: float | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Register an access to a capsule.

        Increments ``access_count``, updates ``attention_ema`` (``attention_value`` in
        ``[0, 1]`` when given, otherwise the historical proxy value ``1.0``) and
        ``last_accessed_at``. A ``stale`` capsule becomes ``active`` again in the same
        UPDATE; an ``archived`` capsule stays archived (only an explicit GC restore revives
        it). Invalid ``attention_value`` raises ``ValueError`` before touching the row.
        """
        alpha = self._attention_alpha if attention_alpha is None else attention_alpha
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"attention_alpha must be in (0, 1], got {alpha}")
        value = 1.0 if attention_value is None else validate_attention_value(attention_value)
        moment = now if now is not None else datetime.now(UTC)
        with self._store.transaction():
            row = self._store.get_capsule(capsule_id)
            if row is None:
                return False
            new_count = row.access_count + 1
            new_ema = alpha * value + (1.0 - alpha) * row.attention_ema
            new_status = (
                ContentStatus.ACTIVE
                if row.content_status is ContentStatus.STALE
                else row.content_status
            )
            return self._store.update_access(
                capsule_id,
                new_count,
                new_ema,
                updated_at=moment,
                last_accessed_at=moment,
                content_status=new_status,
            )

    # --- NSI / groups --------------------------------------------------------------------

    def nsi_current_version(self) -> int:
        """Current NSI version id; raises ``NsiNotSeededError`` for an empty dictionary."""
        version = self._nsi_store.current_version()
        if version is None:
            raise NsiNotSeededError(
                "NSI dictionary is empty: run scripts/seed_nsi.py first"
            )
        return version

    def capsule_group_entry_id(self, capsule_id: UUID) -> str | None:
        """Target entry id of the capsule's ``IN_GROUP`` edge (``None`` if there is none)."""
        for edge in self._store.list_edges(src_id=str(capsule_id), kind=EdgeKind.IN_GROUP):
            if edge.dst_type is NodeType.NSI_ENTRY:
                return edge.dst_id
        return None

    def resolve_group(self, capsule_id: UUID) -> ResolvedEntry:
        """Resolve the capsule's NSI group via IN_GROUP + resolver redirects/fallback.

        ``IN_GROUP`` is only valid for groups: if the reference resolves to an agent (or
        the fallback/default group did), :class:`NsiKindMismatchError` is raised.
        """
        row = self._store.get_capsule(capsule_id)
        if row is None:
            raise CapsuleNotFoundError(f"capsule not found: {capsule_id}")
        entry_id = self.capsule_group_entry_id(capsule_id)
        resolved = self._resolver.resolve(row.nsi_version, entry_id)
        if resolved.entry_kind is not NsiEntryKind.GROUP:
            raise NsiKindMismatchError(
                f"capsule {capsule_id}: IN_GROUP points to {resolved.entry_kind.value} "
                f"{resolved.entry_id!r}; a capsule group must be a group entry"
            )
        return resolved

    def resolve_nsi_entry(
        self, entry_id: str, *, expected_kind: NsiEntryKind = NsiEntryKind.GROUP
    ) -> NsiEntry:
        """Resolve an explicit reference to an active NSI entry of the expected kind."""
        return self._resolver.resolve_for_assignment(entry_id, expected_kind=expected_kind)

    # --- provenance dangling -------------------------------------------------------------

    def dangling_provenance(self, capsule_id: UUID) -> list[ProvenanceEdgeWithStatus]:
        """PROVENANCE edges of a capsule with dangling flags computed on the fly."""
        if self._store.get_capsule(capsule_id) is None:
            raise CapsuleNotFoundError(f"capsule not found: {capsule_id}")
        result: list[ProvenanceEdgeWithStatus] = []
        edges = self._store.list_edges(src_id=str(capsule_id), kind=EdgeKind.PROVENANCE)
        for edge in edges:
            if edge.dst_type is not NodeType.CAPSULE:
                continue
            try:
                source_id = UUID(edge.dst_id)
            except ValueError:  # pragma: no cover - PROVENANCE targets are capsule UUIDs
                continue
            source = self._store.get_capsule(source_id)
            status = source.content_status if source is not None else None
            token_range, reason = _provenance_metadata(edge.metadata)
            result.append(
                ProvenanceEdgeWithStatus(
                    source_capsule_id=source_id,
                    slice_range=token_range,
                    reason=reason,
                    ordinal=edge.ordinal,
                    dangling=source is None or status is ContentStatus.ARCHIVED,
                    source_content_status=status,
                )
            )
        return result

    def capsules_with_dangling_provenance(self) -> list[str]:
        """Ids of capsules that have at least one dangling PROVENANCE edge."""
        return self._store.dangling_provenance_sources()

    # --- adapters (Phase 3) --------------------------------------------------------------

    def _validated_adapter_vector(
        self, adapter: Adapter, embedding: Sequence[float] | bytes | None
    ) -> list[float]:
        """Compute (when ``None``) and validate an adapter text-space embedding."""
        dim = self._embedder.dim
        if embedding is None:
            vector = list(
                self._embedder.embed(adapter_embedding_text(adapter.name, adapter.role))
            )
        elif isinstance(embedding, bytes | bytearray | memoryview):
            raw = bytes(embedding)
            try:
                vector = decode_embedding(raw, dim)
            except ValueError as exc:
                raise ValueError(
                    f"adapter embedding has wrong dimension: {len(raw)} bytes, expected "
                    f"{dim * 4} bytes (embedder dim {dim})"
                ) from exc
        else:
            vector = [float(value) for value in embedding]
        if len(vector) != dim:
            raise ValueError(
                f"adapter embedding has dimension {len(vector)}, expected {dim} "
                "(embedder dim)"
            )
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("adapter embedding contains non-finite values")
        if not any(vector):
            raise ValueError("adapter embedding must not be a zero vector")
        return vector

    def create_adapter(
        self,
        adapter: Adapter,
        *,
        file_path: Path,
        agent_ids: Sequence[str] = (),
        embedding: Sequence[float] | bytes | None = None,
    ) -> None:
        """Persist an adapter row plus AGENT_USES edges (agent -> adapter) atomically.

        ``agent_ids`` are stored as ``AGENT_USES`` edges (the source of truth for the
        agent-adapter link); ``agents_of_adapter`` reads them back. ``embedding`` is the
        adapter's text-space vector (a float sequence or an already packed float32 BLOB):
        when ``None`` it is computed by the repository's embedder from
        ``adapter_embedding_text(name, role)``; it is validated, stored in
        ``adapters.embedding`` and added to the adapter ANN after commit.
        """
        unique_agents = list(dict.fromkeys(agent_ids))
        for agent_id in unique_agents:
            if not isinstance(agent_id, str) or not agent_id.strip():
                raise ValueError("agent_ids must be non-empty strings")
        vector = self._validated_adapter_vector(adapter, embedding)
        row = AdapterRow(
            adapter_id=adapter.adapter_id,
            name=adapter.name,
            role=adapter.role,
            rank=adapter.rank,
            alpha=adapter.alpha,
            d_model=adapter.d_model,
            dtype=adapter.dtype.value,
            target_modules=adapter.target_modules,
            file_path=file_path,
            content_hash=adapter.content_hash,
            nsi_version=adapter.nsi_version,
            created_at=adapter.created_at,
            updated_at=adapter.created_at,
            content_status=ContentStatus.ACTIVE,
            last_accessed_at=adapter.created_at,
            access_count=0,
            embedding=encode_embedding(vector),
            embedding_model=self._embedder.model_name,
        )
        with self._store.transaction():
            self._store.insert_adapter(row)
            for agent_id in unique_agents:
                self._store.upsert_edge(
                    EdgeRow(
                        src_id=agent_id,
                        src_type=NodeType.NSI_ENTRY,
                        dst_id=str(adapter.adapter_id),
                        dst_type=NodeType.ADAPTER,
                        kind=EdgeKind.AGENT_USES,
                        weight=None,
                        metadata=None,
                        created_at=adapter.created_at,
                        ordinal=0,
                    )
                )
        # In-memory adapter ANN updates only after the transaction committed.
        self._adapter_ann.add_adapter(adapter.adapter_id, vector)

    def get_adapter(self, adapter_id: UUID) -> AdapterRow | None:
        """Fetch an adapter row by id."""
        return self._store.get_adapter(adapter_id)

    def get_adapter_by_name(self, name: str) -> AdapterRow | None:
        """Fetch an adapter row by its unique name."""
        return self._store.get_adapter_by_name(name)

    def list_adapters(
        self, *, content_status: ContentStatus | None = None
    ) -> list[AdapterRow]:
        """List adapter rows ordered by name."""
        return self._store.list_adapters(content_status=content_status)

    def delete_adapter(self, adapter_id: UUID) -> bool:
        """Delete an adapter row, its AGENT_USES edges and its ANN vector; False if absent."""
        deleted = self._store.delete_adapter(adapter_id)
        if deleted:
            self._adapter_ann.delete_adapter(adapter_id)
        return deleted

    def add_agent_uses(
        self, agent_id: str, adapter_id: UUID, *, now: datetime | None = None
    ) -> bool:
        """Add AGENT_USES (agent -> adapter); False if the adapter does not exist."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if self._store.get_adapter(adapter_id) is None:
            return False
        self._store.upsert_edge(
            EdgeRow(
                src_id=agent_id,
                src_type=NodeType.NSI_ENTRY,
                dst_id=str(adapter_id),
                dst_type=NodeType.ADAPTER,
                kind=EdgeKind.AGENT_USES,
                weight=None,
                metadata=None,
                created_at=now if now is not None else datetime.now(UTC),
                ordinal=0,
            )
        )
        return True

    def adapters_of_agent(self, agent_id: str) -> list[AdapterRow]:
        """Adapters used by an agent (AGENT_USES), ordered by adapter name."""
        return self._store.list_adapters_of_agent(agent_id)

    def agents_of_adapter(self, adapter_id: UUID) -> list[str]:
        """Agent entry ids that use the adapter (incoming AGENT_USES), sorted."""
        return self._store.list_agents_of_adapter(adapter_id)

    def record_adapter_access(
        self, adapter_id: UUID, *, now: datetime | None = None
    ) -> bool:
        """Increment access_count, refresh last_accessed_at, ``stale -> active``.

        Like capsule ``record_access``: an archived adapter keeps its status (only an
        explicit ``GarbageCollector.restore_adapter`` brings it back).
        """
        moment = now if now is not None else datetime.now(UTC)
        with self._store.transaction():
            row = self._store.get_adapter(adapter_id)
            if row is None:
                return False
            return self._store.update_adapter_access(
                adapter_id,
                row.access_count + 1,
                last_accessed_at=moment,
                updated_at=moment,
            )

    def update_adapter_content_status(
        self,
        adapter_id: UUID,
        status: ContentStatus,
        *,
        now: datetime | None = None,
        last_accessed_at: datetime | None = None,
    ) -> bool:
        """Persist an adapter's content status (optionally refreshing last_accessed_at)."""
        moment = now if now is not None else datetime.now(UTC)
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        return self._store.update_adapter_content_status(
            adapter_id, status, updated_at=moment, last_accessed_at=last_accessed_at
        )

    def find_similar_adapters(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        min_score: float | None = None,
    ) -> list[AdapterHit]:
        """ANN search over adapter embeddings (text space); archived adapters skipped.

        Archived adapters are skipped inside the search: batches of the ANN lookup grow
        until ``top_k`` non-archived hits above ``min_score`` are collected or the index
        is exhausted. Skipped archived adapters are logged with
        ``adapter_archived_skipped`` (``source="semantic"``). ``stale`` adapters
        participate (the runtime revives them via ``record_adapter_access``).
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        total = len(self._adapter_ann)
        if total == 0:
            return []
        fetch = min(total, max(top_k * 2, 4))
        archived_skipped: list[str] = []
        while True:
            raw = self._adapter_ann.search_adapters(query_embedding, fetch)
            hits: list[AdapterHit] = []
            for adapter_id_str, score in raw:
                if min_score is not None and score < min_score:
                    continue
                row = self._store.get_adapter(adapter_id_str)
                if row is None:  # pragma: no cover - ANN is derived from adapter rows
                    continue
                if row.content_status is ContentStatus.ARCHIVED:
                    if adapter_id_str not in archived_skipped:
                        archived_skipped.append(adapter_id_str)
                    continue
                hits.append(
                    AdapterHit(
                        adapter_id=row.adapter_id,
                        name=row.name,
                        role=row.role,
                        score=score,
                    )
                )
                if len(hits) >= top_k:
                    break
            if len(hits) >= top_k or fetch >= total:
                if archived_skipped:
                    _log.warning(
                        "adapter_archived_skipped",
                        source="semantic",
                        adapter_ids=sorted(archived_skipped),
                        count=len(archived_skipped),
                    )
                return hits
            fetch = min(total, fetch * 2)

    def rebuild_adapter_ann(self) -> None:
        """Backfill/recompute adapter embeddings and rebuild the adapter ANN index."""
        self._backfill_adapter_embeddings()
        self._adapter_ann = AdapterAnnIndex(self._new_ann(self._embedder.dim))
        for row in self._store.list_adapters():
            if row.embedding is None:  # pragma: no cover - backfill filled them all
                continue
            self._adapter_ann.add_adapter(
                row.adapter_id, decode_embedding(row.embedding, self._embedder.dim)
            )

    # --- KV checkpoints + checked delete (Phase 4) ---------------------------------------

    def kv_checkpoint_path(self, capsule_id: UUID, chunk_id: int) -> Path | None:
        """Index path of the chunk's KV checkpoint (``None`` if the chunk has none)."""
        link = self._store.get_chunk_kv_checkpoint(capsule_id, chunk_id)
        return link[0] if link is not None else None

    def set_kv_checkpoint(
        self,
        capsule_id: UUID,
        chunk_id: int,
        path: Path | str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Link a chunk to its KV checkpoint file; False if the chunk does not exist."""
        moment = now if now is not None else datetime.now(UTC)
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        return self._store.set_chunk_kv_checkpoint(capsule_id, chunk_id, path, moment)

    def clear_kv_checkpoint(self, capsule_id: UUID, chunk_id: int) -> bool:
        """Reset the chunk's KV checkpoint link; False if the chunk does not exist."""
        return self._store.clear_chunk_kv_checkpoint(capsule_id, chunk_id)

    def list_kv_checkpoints(self, capsule_id: UUID) -> list[tuple[int, Path, datetime]]:
        """``(chunk_id, path, created_at)`` for chunks of a capsule with checkpoints."""
        return self._store.list_chunk_kv_checkpoints(capsule_id)

    def live_provenance_sources(self, capsule_id: UUID) -> list[str]:
        """Ids of active/stale capsules that have a PROVENANCE edge to ``capsule_id``.

        Archived dependents (and sources whose row is missing) are not "live": their
        provenance edge is an audit record, not a blocker for deleting the capsule.
        """
        edges = self._store.list_edges(dst_id=str(capsule_id), kind=EdgeKind.PROVENANCE)
        live: set[str] = set()
        for edge in edges:
            if edge.src_type is not NodeType.CAPSULE:
                continue
            try:
                source_id = UUID(edge.src_id)
            except ValueError:  # pragma: no cover - capsule ids are always UUID strings
                continue
            source = self._store.get_capsule(source_id)
            if source is not None and source.content_status is not ContentStatus.ARCHIVED:
                live.add(edge.src_id)
        return sorted(live)

    def provenance_dependents(
        self, capsule_id: UUID, *, recursive: bool = False
    ) -> list[CapsuleRow]:
        """PROVENANCE dependents of a capsule (any content status), sorted by id.

        Direct dependents (``recursive=False``): several PROVENANCE edges between the
        same pair (different ordinals, e.g. ``rotation_carry`` + ``ann_chunk``) yield one
        row; dependents whose capsule row is missing and non-capsule source nodes are
        ignored. With ``recursive=True`` the reverse PROVENANCE graph is traversed
        iteratively (BFS/DFS with a ``seen`` set, so cycles cannot loop): all capsules
        reachable from ``capsule_id`` at any depth are returned, without duplicates and
        without the target itself.
        """
        if recursive:
            return self.provenance_dependents_transitive(capsule_id)
        edges = self._store.list_edges(dst_id=str(capsule_id), kind=EdgeKind.PROVENANCE)
        seen: set[UUID] = set()
        dependents: list[CapsuleRow] = []
        for edge in edges:
            if edge.src_type is not NodeType.CAPSULE:
                continue
            try:
                source_id = UUID(edge.src_id)
            except ValueError:  # pragma: no cover - capsule ids are always UUID strings
                continue
            if source_id in seen:
                continue
            seen.add(source_id)
            row = self._store.get_capsule(source_id)
            if row is not None:
                dependents.append(row)
        dependents.sort(key=lambda row: str(row.capsule_id))
        return dependents

    def provenance_dependents_transitive(self, capsule_id: UUID) -> list[CapsuleRow]:
        """All PROVENANCE dependents reachable from ``capsule_id`` at any depth.

        Iterative DFS over reverse ``PROVENANCE`` edges (dependent -> source): cycles are
        broken by the ``seen`` set; single-reverse-pass rows are sorted by capsule id.
        Missing rows and non-capsule sources are ignored (and not traversed through).
        """
        visited: set[UUID] = {capsule_id}
        stack: list[UUID] = [capsule_id]
        found: dict[UUID, CapsuleRow] = {}
        while stack:
            current = stack.pop()
            edges = self._store.list_edges(
                dst_id=str(current), kind=EdgeKind.PROVENANCE
            )
            for edge in edges:
                if edge.src_type is not NodeType.CAPSULE:
                    continue
                try:
                    source_id = UUID(edge.src_id)
                except ValueError:  # pragma: no cover - capsule ids are UUID strings
                    continue
                if source_id in visited:
                    continue
                visited.add(source_id)
                row = self._store.get_capsule(source_id)
                if row is None:
                    continue
                found[source_id] = row
                stack.append(source_id)
        return sorted(found.values(), key=lambda row: str(row.capsule_id))

    def delete_capsule(
        self,
        capsule_id: UUID,
        *,
        cascade: CascadeMode = "dangling",
        keep_provenance_sources: Sequence[str] = (),
        now: datetime | None = None,
    ) -> bool:
        """Delete a capsule row, its chunks and touching edges (Phase 4 Q5 + Phases 5-6 + 0.9.0).

        ``cascade`` selects what happens to PROVENANCE dependents:

        * ``dangling`` (default, Phase 4 behavior): direct active/stale dependents block
          the delete with :class:`ProvenanceDependentsError`; archived dependents keep
          their PROVENANCE edge as a dangling audit record;
        * ``archive``: direct active/stale dependents are archived in the same transaction
          (``updated_at = now``) and then the capsule is deleted; their PROVENANCE edges
          stay as dangling audit records (already archived dependents are left untouched);
        * ``archive_transitive`` (0.9.0, opt-in): every reachable dependent at any depth
          that is ``active``/``stale`` is archived (``updated_at = now``) in the same
          transaction and then the capsule is deleted. The reverse PROVENANCE walk
          continues through already ``archived`` nodes without modifying them (status and
          ``updated_at`` stay untouched); cycles are broken by the ``seen`` set. This mode
          never blocks and never raises :class:`ProvenanceDependentsError`;
        * ``strict`` (Phase 6): every reachable dependent at any depth is checked; any
          reachable ``active``/``stale`` capsule raises :class:`ProvenanceDependentsError`
          with the list of all such ids. ``archived`` reachable dependents are not
          blockers (breaking change vs Phase 5, where any direct dependent including
          archived blocked). The check is transitive; the delete itself still archives
          nothing.

        ``keep_provenance_sources`` keeps incoming PROVENANCE edges from additional
        capsule ids (on top of archived direct dependents; for ``archive_transitive`` on
        top of every reachable archived or archived-by-cascade dependent). Incoming
        PROVENANCE edges from those sources stay as dangling audit records; all other
        touching edges are removed. Explicit ids only preserve edges: they never exempt a
        reachable active/stale dependent from archiving. The in-memory ANN indexes are
        updated (they are derived from SQLite and rebuilt on open anyway). File unlink /
        cache invalidation are done by the GC, not here.
        """
        if cascade not in CASCADE_MODES:
            raise ValueError(
                f"unknown cascade mode {cascade!r}; expected one of {sorted(CASCADE_MODES)}"
            )
        if now is not None and (now.tzinfo is None or now.utcoffset() is None):
            raise ValueError("now must be a timezone-aware datetime")
        if self._store.get_capsule(capsule_id) is None:
            return False
        dependents = self.provenance_dependents(capsule_id)
        reachable: list[CapsuleRow] = []
        to_archive: list[CapsuleRow]
        if cascade == "strict":
            reachable = self.provenance_dependents_transitive(capsule_id)
            reachable_live = [
                row
                for row in reachable
                if row.content_status is not ContentStatus.ARCHIVED
            ]
            if reachable_live:
                raise ProvenanceDependentsError(
                    capsule_id,
                    [str(row.capsule_id) for row in reachable_live],
                    cascade,
                )
            to_archive = []
        elif cascade == "archive_transitive":
            reachable = self.provenance_dependents_transitive(capsule_id)
            to_archive = [
                row
                for row in reachable
                if row.content_status is not ContentStatus.ARCHIVED
            ]
        elif cascade == "dangling":
            live = [
                row
                for row in dependents
                if row.content_status is not ContentStatus.ARCHIVED
            ]
            if live:
                raise ProvenanceDependentsError(
                    capsule_id, [str(row.capsule_id) for row in live], cascade
                )
            to_archive = []
        else:  # archive
            to_archive = [
                row
                for row in dependents
                if row.content_status is not ContentStatus.ARCHIVED
            ]
        keep_rows = reachable if cascade == "archive_transitive" else dependents
        to_archive_ids = {row.capsule_id for row in to_archive}
        keep: set[str] = {
            str(row.capsule_id)
            for row in keep_rows
            if row.content_status is ContentStatus.ARCHIVED
            or row.capsule_id in to_archive_ids
        }
        keep.update(str(source) for source in keep_provenance_sources)
        moment = now if now is not None else datetime.now(UTC)
        chunk_ids = [chunk.chunk_id for chunk in self._store.list_chunks(capsule_id)]
        with self._store.transaction():
            for row in to_archive:
                self._store.update_content_status(
                    row.capsule_id, ContentStatus.ARCHIVED, updated_at=moment
                )
            if not self._store.delete_capsule(capsule_id, keep_provenance_sources=sorted(keep)):
                return False  # pragma: no cover - row existed a moment ago
        # ANN indexes are in-memory derivatives of SQLite: drop the deleted vectors now.
        self._ann.delete(str(capsule_id))
        for chunk_id in chunk_ids:
            self._chunk_ann.delete_chunk(capsule_id, chunk_id)
            self._chunk_ranges.pop(chunk_node_id(capsule_id, chunk_id), None)
        return True
