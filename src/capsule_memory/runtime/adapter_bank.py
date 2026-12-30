"""AdapterBank: creates, loads (through AdapterCache) and deletes LoRA adapter artifacts.

The bank orchestrates the layers for the adapter lifecycle:

* ``create``: check the name is free, require a seeded NSI (the adapter records the current
  NSI version), resolve every requested agent to an active NSI agent entry, generate the
  deterministic fake adapter (``core.adapter.make_adapter``), write ``<adapters_dir>/
  <adapter_id>.adpt`` (``format.adapter.AdapterWriter``) and persist the row + ``AGENT_USES``
  edges via ``IndexRepository.create_adapter`` (the file is removed if the DB write fails).
  Phase 5: ``create`` also embeds ``adapter_embedding_text(name, role)`` with the
  repository's text embedder and passes the vector to ``create_adapter`` (validated, stored
  in ``adapters.embedding`` and indexed in the adapter ANN).
* ``load``: the DB row must exist (otherwise :class:`AdapterNotFoundError`); a cache hit
  returns the in-memory adapter, a miss reads the artifact with ``pread`` + decompression
  (``AdapterReader.read_all``, verifying checksums and content hash) and caches it.
* ``delete``: removes the DB row and its incoming ``AGENT_USES`` edges, invalidates the
  cache entry and unlinks the artifact file.

Adapter GC (``content_status`` TTL/archive/restore) lives in
``GarbageCollector`` (Phase 4); this bank stays create/load/delete.
TODO(Post-prototype): real training / real LoRA weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from capsule_memory.cache.adapter_cache import AdapterCache
from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter, AdapterDtype, make_adapter
from capsule_memory.core.embedding import adapter_embedding_text
from capsule_memory.format.adapter import AdapterReader, AdapterWriter
from capsule_memory.format.header import CorruptDataError
from capsule_memory.index.repository import IndexRepository
from capsule_memory.logging import get_logger
from capsule_memory.nsi.models import NsiEntryKind
from capsule_memory.runtime.router import AdapterNotFoundError

_log = get_logger(__name__)


class AdapterBankError(Exception):
    """Base class for adapter bank errors."""


class AdapterNameConflictError(AdapterBankError):
    """An adapter with the same name already exists (names are unique)."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AdapterBank:
    """Adapter lifecycle service used by the executor, CLI, seed script and demo."""

    def __init__(
        self,
        repository: IndexRepository,
        *,
        adapters_dir: Path,
        writer: AdapterWriter,
        reader: AdapterReader,
        cache: AdapterCache,
        clock: Callable[[], datetime] = _utc_now,
        default_rank: int = 8,
        default_alpha: float = 8.0,
        default_d_model: int = 64,
        default_target_modules: Sequence[str] = ("q_proj", "v_proj"),
        default_dtype: AdapterDtype = AdapterDtype.FLOAT32,
    ) -> None:
        if default_rank < 1 or default_d_model < 1:
            raise ValueError("default_rank and default_d_model must be >= 1")
        if default_alpha <= 0:
            raise ValueError("default_alpha must be positive")
        modules = tuple(default_target_modules)
        if not modules or any(not item.strip() for item in modules):
            raise ValueError("default_target_modules must be non-empty module names")
        try:
            validated_dtype = (
                default_dtype
                if isinstance(default_dtype, AdapterDtype)
                else AdapterDtype(default_dtype)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported adapter dtype: {default_dtype!r}") from exc
        self._repository = repository
        self._adapters_dir = adapters_dir
        self._writer = writer
        self._reader = reader
        self._cache = cache
        self._clock = clock
        self._default_rank = default_rank
        self._default_alpha = float(default_alpha)
        self._default_d_model = default_d_model
        self._default_target_modules = modules
        self._default_dtype = validated_dtype

    @classmethod
    def from_settings(
        cls,
        repository: IndexRepository,
        settings: Settings,
        *,
        cache: AdapterCache | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> AdapterBank:
        """Build a bank from settings (writer/reader use ``zstd_dict_path``)."""
        return cls(
            repository,
            adapters_dir=settings.adapters_dir,
            writer=AdapterWriter.from_dict_path(
                settings.zstd_dict_path, level=settings.zstd_level
            ),
            reader=AdapterReader.from_dict_path(settings.zstd_dict_path),
            cache=cache if cache is not None else AdapterCache(settings.adapter_cache_max_adapters),
            clock=clock,
            default_rank=settings.adapter_rank,
            default_alpha=settings.adapter_alpha,
            default_d_model=settings.adapter_d_model,
            default_target_modules=settings.adapter_target_modules,
            default_dtype=settings.adapter_dtype,
        )

    @property
    def repository(self) -> IndexRepository:
        """Repository the bank persists into."""
        return self._repository

    @property
    def adapters_dir(self) -> Path:
        """Directory with ``<adapter_id>.adpt`` artifacts."""
        return self._adapters_dir

    @property
    def cache(self) -> AdapterCache:
        """Adapter cache used by :meth:`load`."""
        return self._cache

    # --- embedding -----------------------------------------------------------------------

    def embed_adapter_text(self, name: str, role: str) -> tuple[float, ...]:
        """Text-space embedding of an adapter: ``embedder.embed(f"{name} {role}")``.

        Uses the repository's embedder (the single embedder instance of the process) and
        the canonical :func:`adapter_embedding_text` format.
        """
        return self._repository.embedder.embed(adapter_embedding_text(name, role))

    # --- lifecycle -----------------------------------------------------------------------

    def create(
        self,
        *,
        name: str,
        role: str,
        agent_ids: Sequence[str] = (),
        adapter_id: UUID | None = None,
        rank: int | None = None,
        alpha: float | None = None,
        d_model: int | None = None,
        target_modules: Sequence[str] | None = None,
        dtype: AdapterDtype | None = None,
        now: datetime | None = None,
    ) -> Adapter:
        """Create an adapter artifact and register it in the index.

        Raises :class:`AdapterNameConflictError` for a duplicate name,
        ``NsiNotSeededError`` for an empty NSI dictionary and the NSI resolution errors
        (``NsiEntryNotFoundError`` / ``NsiKindMismatchError`` / ``NsiResolutionError``) when
        an agent id does not resolve to an active agent.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("adapter name must be a non-empty string")
        if self._repository.get_adapter_by_name(name) is not None:
            raise AdapterNameConflictError(f"adapter with name {name!r} already exists")
        moment = now if now is not None else self._clock()
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        nsi_version = self._repository.nsi_current_version()
        resolved_agents: list[str] = []
        for agent_id in dict.fromkeys(agent_ids):
            entry = self._repository.resolve_nsi_entry(
                agent_id, expected_kind=NsiEntryKind.AGENT
            )
            if entry.entry_id not in resolved_agents:
                resolved_agents.append(entry.entry_id)

        chosen_modules = (
            tuple(target_modules)
            if target_modules is not None
            else self._default_target_modules
        )
        adapter = make_adapter(
            name=name,
            role=role,
            rank=rank if rank is not None else self._default_rank,
            alpha=alpha if alpha is not None else self._default_alpha,
            d_model=d_model if d_model is not None else self._default_d_model,
            target_modules=chosen_modules,
            dtype=dtype if dtype is not None else self._default_dtype,
            created_at=moment,
            agent_ids=resolved_agents,
            nsi_version=nsi_version,
            adapter_id=adapter_id,
        )
        embedding = self.embed_adapter_text(adapter.name, adapter.role)
        self._adapters_dir.mkdir(parents=True, exist_ok=True)
        path = self._adapters_dir / f"{adapter.adapter_id}.adpt"
        self._writer.write(adapter, path)
        try:
            self._repository.create_adapter(
                adapter,
                file_path=path,
                agent_ids=resolved_agents,
                embedding=embedding,
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        _log.info(
            "adapter_created",
            adapter_id=str(adapter.adapter_id),
            name=adapter.name,
            role=adapter.role,
            agents=resolved_agents,
            nsi_version=nsi_version,
            path=path.name,
        )
        return adapter

    def load(self, adapter_id: UUID) -> Adapter:
        """Load an adapter through the cache (``pread`` + decompression on a miss)."""
        row = self._repository.get_adapter(adapter_id)
        if row is None:
            raise AdapterNotFoundError(f"adapter not found: {adapter_id}")
        cached = self._cache.get(adapter_id)
        if cached is not None:
            return cached
        if row.file_path is None or not row.file_path.exists():
            raise AdapterNotFoundError(
                f"adapter artifact file not found: {row.file_path or adapter_id}"
            )
        adapter = self._reader.read_all(row.file_path)
        if adapter.adapter_id != adapter_id:
            raise CorruptDataError(
                f"adapter artifact {row.file_path.name} contains {adapter.adapter_id}, "
                f"expected {adapter_id}"
            )
        if adapter.content_hash != row.content_hash:
            raise CorruptDataError(
                f"adapter {adapter_id}: artifact content_hash does not match the index row"
            )
        self._cache.put(adapter_id, adapter)
        _log.info(
            "adapter_loaded",
            adapter_id=str(adapter_id),
            name=adapter.name,
            cache_entries=len(self._cache),
        )
        return adapter

    def delete(self, adapter_id: UUID) -> bool:
        """Delete an adapter: DB row + AGENT_USES edges, cache entry, artifact file."""
        row = self._repository.get_adapter(adapter_id)
        if row is None:
            self._cache.invalidate(adapter_id)
            return False
        removed = self._repository.delete_adapter(adapter_id)
        self._cache.invalidate(adapter_id)
        if row.file_path is not None:
            try:
                row.file_path.unlink(missing_ok=True)
            except OSError as exc:  # pragma: no cover - filesystem-specific failure
                _log.warning(
                    "adapter_file_unlink_failed",
                    adapter_id=str(adapter_id),
                    path=str(row.file_path),
                    error=str(exc),
                )
        if removed:
            _log.info("adapter_deleted", adapter_id=str(adapter_id), name=row.name)
        return removed
