"""KvCheckpointBank: creates, loads and deletes KV checkpoint artifacts (``.kvpt``).

Phase 4 layout (decision Q1-A): one ``.kvpt`` file per ``(capsule_id, chunk_id)`` pair at
``<kv_dir>/<capsule_id>.<chunk_id>.kvpt``; the index column ``chunks.kv_checkpoint_path``
is the source of truth for the link (a file without an index link is never used).

* ``create``: generate a deterministic fake checkpoint (``core.kv_checkpoint``), write the
  KVPT artifact atomically, then link the chunk in the index (``set_kv_checkpoint``). If the
  chunk does not exist in the index the file is removed and :class:`KvCheckpointNotFoundError`
  is raised. The capsule itself is never rewritten (capsule format stays v1).
* ``load`` / ``load_layer``: read the linked artifact via ``pread`` (whole checkpoint with
  ``content_hash`` verification, or exactly one layer). If the index has a link but the file
  is missing (lost/deleted), it logs a warning, resets the link to NULL and raises
  :class:`KvCheckpointNotFoundError` so the caller can fall back to fake prefill + create.
* ``delete``: clear index link(s) and unlink file(s) — one chunk (``chunk_id`` given) or all
  chunks of the capsule (``chunk_id=None``); orphan ``<capsule_id>.*.kvpt`` files are removed
  too.

``KvCheckpointLoader`` is the small protocol the executor depends on (``exists`` + ``load``),
so the executor does not need the concrete bank (dependency inversion, like AdapterLoader).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import UUID

from capsule_memory.config import Settings
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpoint,
    KvCheckpointDtype,
    KvCheckpointState,
    LayerMatrix,
    compute_kv_state_sha256,
    compute_prefix_sha256,
    make_kv_checkpoint,
    make_kv_state_checkpoint,
)
from capsule_memory.format.header import CorruptDataError
from capsule_memory.format.kv_checkpoint import (
    KV_VERSION_V2,
    KvCheckpointReader,
    KvCheckpointWriter,
)
from capsule_memory.index.repository import IndexRepository
from capsule_memory.logging import get_logger

_log = get_logger(__name__)

KV_CHECKPOINT_SUFFIX = ".kvpt"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class KvCheckpointBankError(Exception):
    """Base class for KV checkpoint bank errors."""


class KvCheckpointNotFoundError(KvCheckpointBankError):
    """No checkpoint for the chunk (no index link, missing file, or unknown chunk)."""


class KVCheckpointIncompatibleError(KvCheckpointBankError):
    """Real-state checkpoint cannot be reused (v1 fake, model/context/prefix mismatch)."""


@runtime_checkable
class RealKvStateProvider(Protocol):
    """Backend capability needed to create/validate KVPT v2 real-state checkpoints."""

    @property
    def n_ctx(self) -> int: ...

    def model_fingerprint(self) -> str: ...

    def rope_theta(self) -> float | None: ...

    def tokenizer_id(self) -> str: ...

    def save_state(self) -> bytes: ...

    def load_state(self, state: bytes) -> None: ...


@runtime_checkable
class RealKvPrefixProvider(RealKvStateProvider, Protocol):
    """Real-state provider that can tokenize/capture a token prefix (llama_cpp backend)."""

    def tokenize_text(self, text: str) -> tuple[int, ...]: ...

    def capture_prefix_state(self, text: str) -> tuple[bytes, tuple[int, ...]]: ...


@runtime_checkable
class RealKvCheckpointLoader(Protocol):
    """Real-state branch of the checkpoint bank (KVPT v2, same-prefix only)."""

    def exists(self, capsule_id: UUID, chunk_id: int) -> bool: ...

    def load_real_state(
        self,
        capsule_id: UUID,
        chunk_id: int,
        *,
        provider: RealKvStateProvider,
        prefix_tokens: Sequence[int] | None = None,
    ) -> KvCheckpointState: ...

    def create_real_state(
        self,
        capsule_id: UUID,
        chunk_id: int,
        token_range: TokenRange,
        *,
        provider: RealKvStateProvider,
        state: bytes,
        prefix_tokens: Sequence[int],
        dtype: KvCheckpointDtype | None = None,
        now: datetime | None = None,
    ) -> KvCheckpointState: ...


@runtime_checkable
class KvCheckpointLoader(Protocol):
    """What the executor needs from the KV checkpoint bank."""

    def exists(self, capsule_id: UUID, chunk_id: int) -> bool: ...

    def load(self, capsule_id: UUID, chunk_id: int) -> KvCheckpoint: ...

    def create(
        self,
        capsule_id: UUID,
        chunk_id: int,
        token_range: TokenRange,
        *,
        now: datetime | None = None,
    ) -> KvCheckpoint: ...


def _validated_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _validated_dtype(value: KvCheckpointDtype) -> KvCheckpointDtype:
    if isinstance(value, KvCheckpointDtype):
        return value
    if isinstance(value, str):  # pydantic gives us a StrEnum instance; be tolerant
        try:
            return KvCheckpointDtype(value)
        except ValueError:
            pass
    raise ValueError(f"unsupported kv checkpoint dtype: {value!r}")


class KvCheckpointBank:
    """KV checkpoint lifecycle service used by the executor, CLI and demo."""

    def __init__(
        self,
        repository: IndexRepository,
        *,
        kv_dir: Path,
        writer: KvCheckpointWriter,
        reader: KvCheckpointReader,
        clock: Callable[[], datetime] = _utc_now,
        default_n_layers: int = 2,
        default_n_heads: int = 4,
        default_d_kv: int = 64,
        default_dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
    ) -> None:
        self._repository = repository
        self._kv_dir = kv_dir
        self._writer = writer
        self._reader = reader
        self._clock = clock
        self._default_n_layers = _validated_positive_int(default_n_layers, "default_n_layers")
        self._default_n_heads = _validated_positive_int(default_n_heads, "default_n_heads")
        self._default_d_kv = _validated_positive_int(default_d_kv, "default_d_kv")
        self._default_dtype = _validated_dtype(default_dtype)

    @classmethod
    def from_settings(
        cls,
        repository: IndexRepository,
        settings: Settings,
        *,
        clock: Callable[[], datetime] = _utc_now,
    ) -> KvCheckpointBank:
        """Build a bank from settings (writer/reader use ``zstd_dict_path``)."""
        return cls(
            repository,
            kv_dir=settings.kv_dir,
            writer=KvCheckpointWriter.from_dict_path(
                settings.zstd_dict_path, level=settings.zstd_level
            ),
            reader=KvCheckpointReader.from_dict_path(settings.zstd_dict_path),
            clock=clock,
            default_n_layers=settings.kv_n_layers,
            default_n_heads=settings.kv_n_heads,
            default_d_kv=settings.kv_d_kv,
            default_dtype=settings.kv_dtype,
        )

    @property
    def repository(self) -> IndexRepository:
        """Repository the bank persists links into."""
        return self._repository

    @property
    def kv_dir(self) -> Path:
        """Directory with ``<capsule_id>.<chunk_id>.kvpt`` artifacts."""
        return self._kv_dir

    def path_for(self, capsule_id: UUID, chunk_id: int) -> Path:
        """Canonical artifact path of a chunk's KV checkpoint."""
        return self._kv_dir / f"{capsule_id}.{chunk_id}{KV_CHECKPOINT_SUFFIX}"

    # --- lifecycle -----------------------------------------------------------------------

    def exists(self, capsule_id: UUID, chunk_id: int) -> bool:
        """True when the index has a KV checkpoint link for this chunk."""
        return self._repository.kv_checkpoint_path(capsule_id, chunk_id) is not None

    def create(
        self,
        capsule_id: UUID,
        chunk_id: int,
        token_range: TokenRange,
        *,
        n_layers: int | None = None,
        n_heads: int | None = None,
        d_kv: int | None = None,
        dtype: KvCheckpointDtype | None = None,
        now: datetime | None = None,
    ) -> KvCheckpoint:
        """Generate a fake checkpoint, write the KVPT file and link the chunk in the index.

        Overwrites an existing checkpoint of the same chunk atomically (the CLI rejects
        duplicates explicitly). Raises :class:`KvCheckpointNotFoundError` if the chunk is
        not present in the index (no orphan file is left behind).
        """
        moment = now if now is not None else self._clock()
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        checkpoint = make_kv_checkpoint(
            capsule_id=capsule_id,
            chunk_id=chunk_id,
            token_range=token_range,
            created_at=moment,
            n_layers=n_layers if n_layers is not None else self._default_n_layers,
            n_heads=n_heads if n_heads is not None else self._default_n_heads,
            d_kv=d_kv if d_kv is not None else self._default_d_kv,
            dtype=dtype if dtype is not None else self._default_dtype,
        )
        path = self.path_for(capsule_id, chunk_id)
        self._writer.write(checkpoint, path)
        if not self._repository.set_kv_checkpoint(capsule_id, chunk_id, path, now=moment):
            path.unlink(missing_ok=True)
            raise KvCheckpointNotFoundError(
                f"chunk {chunk_id} of capsule {capsule_id} not found in the index"
            )
        _log.info(
            "kv_checkpoint_created",
            capsule_id=str(capsule_id),
            chunk_id=chunk_id,
            checkpoint_id=str(checkpoint.meta.checkpoint_id),
            n_layers=checkpoint.meta.n_layers,
            n_heads=checkpoint.meta.n_heads,
            d_kv=checkpoint.meta.d_kv,
            tokens=token_range.length,
            path=path.name,
        )
        return checkpoint

    def create_real_state(
        self,
        capsule_id: UUID,
        chunk_id: int,
        token_range: TokenRange,
        *,
        provider: RealKvStateProvider,
        state: bytes,
        prefix_tokens: Sequence[int],
        dtype: KvCheckpointDtype | None = None,
        now: datetime | None = None,
    ) -> KvCheckpointState:
        """Write a KVPT v2 real-state checkpoint and link the chunk in the index.

        ``state`` is the opaque bytes captured from ``provider`` (llama.cpp
        ``save_state``) for the exact ``prefix_tokens``; the checkpoint is only reusable
        later when the provider fingerprint, ``n_ctx``, tokenizer, RoPE base, state hash
        and prefix hash all match (same-prefix rule). Atomic overwrite of the same chunk;
        if the chunk is absent from the index the file is removed and
        :class:`KvCheckpointNotFoundError` is raised.
        """
        moment = now if now is not None else self._clock()
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        checkpoint = make_kv_state_checkpoint(
            capsule_id=capsule_id,
            chunk_id=chunk_id,
            token_range=token_range,
            created_at=moment,
            state=state,
            model_fingerprint=provider.model_fingerprint(),
            n_ctx=provider.n_ctx,
            rope_theta=provider.rope_theta(),
            tokenizer_id=provider.tokenizer_id(),
            prefix_tokens=prefix_tokens,
            dtype=dtype if dtype is not None else self._default_dtype,
        )
        path = self.path_for(capsule_id, chunk_id)
        self._writer.write_state(checkpoint, path)
        if not self._repository.set_kv_checkpoint(capsule_id, chunk_id, path, now=moment):
            path.unlink(missing_ok=True)
            raise KvCheckpointNotFoundError(
                f"chunk {chunk_id} of capsule {capsule_id} not found in the index"
            )
        _log.info(
            "kv_real_state_checkpoint_created",
            capsule_id=str(capsule_id),
            chunk_id=chunk_id,
            checkpoint_id=str(checkpoint.meta.checkpoint_id),
            n_ctx=checkpoint.meta.n_ctx,
            prefix_token_count=checkpoint.meta.prefix_token_count,
            tokens=token_range.length,
            path=path.name,
        )
        return checkpoint

    def load_real_state(
        self,
        capsule_id: UUID,
        chunk_id: int,
        *,
        provider: RealKvStateProvider,
        prefix_tokens: Sequence[int] | None = None,
    ) -> KvCheckpointState:
        """Load a KVPT v2 real-state checkpoint compatible with the current provider.

        Raises:
            KvCheckpointNotFoundError: no index link or the artifact file is missing
                (the index link is reset, so the caller can fall back to prefill).
            KVCheckpointIncompatibleError: the linked artifact is KVPT v1 (fake) or its
                model fingerprint / ``n_ctx`` / tokenizer / RoPE base / token prefix do
                not match the current provider or requested prefix.
            CorruptDataError / other FormatError: tampered/corrupt artifact (CRC,
                ``state_sha256`` or ``content_hash`` mismatch).
        """
        path = self._linked_path(capsule_id, chunk_id)
        header = self._reader.read_header(path)
        if header.version != KV_VERSION_V2:
            raise KVCheckpointIncompatibleError(
                f"kv checkpoint for capsule {capsule_id} chunk {chunk_id} is KVPT "
                f"v{header.version}; real KV requires v{KV_VERSION_V2}"
            )
        checkpoint = self._reader.read_state(path)
        self._check_identity(checkpoint, capsule_id, chunk_id, path)
        meta = checkpoint.meta
        expected_fingerprint = provider.model_fingerprint()
        if meta.model_fingerprint != expected_fingerprint:
            raise KVCheckpointIncompatibleError(
                f"kv state model_fingerprint mismatch for capsule {capsule_id} chunk "
                f"{chunk_id}: checkpoint {meta.model_fingerprint[:12]}... != current "
                f"{expected_fingerprint[:12]}..."
            )
        if meta.n_ctx != provider.n_ctx:
            raise KVCheckpointIncompatibleError(
                f"kv state n_ctx mismatch for capsule {capsule_id} chunk {chunk_id}: "
                f"checkpoint {meta.n_ctx} != current {provider.n_ctx}"
            )
        current_tokenizer = provider.tokenizer_id()
        if meta.tokenizer_id != current_tokenizer:
            raise KVCheckpointIncompatibleError(
                f"kv state tokenizer_id mismatch for capsule {capsule_id} chunk {chunk_id}"
            )
        current_rope = provider.rope_theta()
        if (
            meta.rope_theta is not None
            and current_rope is not None
            and meta.rope_theta != current_rope
        ):
            raise KVCheckpointIncompatibleError(
                f"kv state rope_theta mismatch for capsule {capsule_id} chunk {chunk_id}: "
                f"checkpoint {meta.rope_theta} != current {current_rope}"
            )
        if prefix_tokens is not None:
            tokens = tuple(prefix_tokens)
            if (
                len(tokens) != meta.prefix_token_count
                or compute_prefix_sha256(tokens) != meta.prefix_sha256
            ):
                raise KVCheckpointIncompatibleError(
                    f"kv state token prefix mismatch for capsule {capsule_id} chunk "
                    f"{chunk_id} (same-prefix reuse only)"
                )
        if compute_kv_state_sha256(checkpoint.state) != meta.state_sha256:
            raise CorruptDataError("state_sha256 mismatch between META and kv state bytes")
        _log.info(
            "kv_real_state_checkpoint_loaded",
            capsule_id=str(capsule_id),
            chunk_id=chunk_id,
            checkpoint_id=str(meta.checkpoint_id),
            n_ctx=meta.n_ctx,
            prefix_token_count=meta.prefix_token_count,
            path=path.name,
        )
        return checkpoint

    def _linked_path(self, capsule_id: UUID, chunk_id: int) -> Path:
        """Resolve the index link; a lost file resets the link and raises NotFoundError."""
        path = self._repository.kv_checkpoint_path(capsule_id, chunk_id)
        if path is None:
            raise KvCheckpointNotFoundError(
                f"no kv checkpoint for capsule {capsule_id} chunk {chunk_id}"
            )
        if not path.exists():
            _log.warning(
                "kv_checkpoint_file_missing",
                capsule_id=str(capsule_id),
                chunk_id=chunk_id,
                path=str(path),
            )
            self._repository.clear_kv_checkpoint(capsule_id, chunk_id)
            raise KvCheckpointNotFoundError(
                f"kv checkpoint file is missing: {path} "
                f"(capsule {capsule_id}, chunk {chunk_id}); index link reset"
            )
        return path

    def _check_identity(
        self,
        checkpoint: KvCheckpoint | KvCheckpointState,
        capsule_id: UUID,
        chunk_id: int,
        path: Path,
    ) -> None:
        if checkpoint.capsule_id != capsule_id or checkpoint.chunk_id != chunk_id:
            raise CorruptDataError(
                f"kv checkpoint artifact {path.name} contains capsule "
                f"{checkpoint.capsule_id} chunk {checkpoint.chunk_id}, expected "
                f"capsule {capsule_id} chunk {chunk_id}"
            )

    def load(self, capsule_id: UUID, chunk_id: int) -> KvCheckpoint:
        """Load the whole checkpoint (all layers, ``content_hash`` verified) via ``pread``."""
        path = self._linked_path(capsule_id, chunk_id)
        checkpoint = self._reader.read_all(path)
        self._check_identity(checkpoint, capsule_id, chunk_id, path)
        _log.info(
            "kv_checkpoint_loaded",
            capsule_id=str(capsule_id),
            chunk_id=chunk_id,
            checkpoint_id=str(checkpoint.meta.checkpoint_id),
            n_layers=checkpoint.meta.n_layers,
            path=path.name,
        )
        return checkpoint

    def load_layer(self, capsule_id: UUID, chunk_id: int, layer_idx: int) -> LayerMatrix:
        """Load only one layer matrix of the chunk's checkpoint (single-layer ``pread``)."""
        path = self._linked_path(capsule_id, chunk_id)
        return self._reader.read_layer(path, layer_idx)

    def _unlink(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - filesystem-specific failure
            _log.warning(
                "kv_checkpoint_unlink_failed", path=str(path), error=str(exc)
            )

    def delete(self, capsule_id: UUID, chunk_id: int | None = None) -> int:
        """Delete checkpoint link(s) and file(s) for a capsule (or one chunk).

        Returns the number of index links that were cleared. Orphan ``.kvpt`` files of the
        capsule (no index link) are unlinked too but not counted.
        """
        removed = 0
        for linked_chunk, path, _created in self._repository.list_kv_checkpoints(capsule_id):
            if chunk_id is not None and linked_chunk != chunk_id:
                continue
            self._repository.clear_kv_checkpoint(capsule_id, linked_chunk)
            self._unlink(path)
            removed += 1
        if chunk_id is None:
            for orphan in sorted(self._kv_dir.glob(f"{capsule_id}.*{KV_CHECKPOINT_SUFFIX}")):
                self._unlink(orphan)
        else:
            stray = self.path_for(capsule_id, chunk_id)
            if stray.exists():
                self._unlink(stray)
        if removed:
            _log.info(
                "kv_checkpoint_deleted",
                capsule_id=str(capsule_id),
                chunk_id=chunk_id,
                removed=removed,
            )
        return removed
