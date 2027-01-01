"""Binary KVPT format for KV checkpoints (Phase 4: real structure, fake layer values).

Layout (little-endian)::

    HEADER        40 B, ``"<4sBBBBIII20x"``:
                  magic "KVPT" · version u8 · comp_id u8 · enc_id u8 (0x00) · flags u8 (0x00)
                  · meta_comp_len u32 · meta_uncomp_len u32 · checksum u32 (CRC32 meta frame)
                  · 20 reserved zero bytes
    META_FRAME    zstd(msgpack(KvCheckpointMeta)), meta_comp_len bytes
    CHUNK_TABLE   count:u32 + count × 24 B entry ``"<IQIII"``:
                  chunk_id u32 (= layer_idx, 0..n_layers-1) · data_offset u64 (absolute) ·
                  comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 of the layer frame)
    LAYER_DATA    one zstd frame per layer, in layer order (float32/float16/bfloat16 LE row-major)

The element width comes from ``KvCheckpointMeta.dtype`` (stored in META, version stays 1):
``uncompressed_len`` is ``elements * 4`` for float32 and ``elements * 2`` for float16/bfloat16.
One ``.kvpt`` file holds the checkpoint of exactly one chunk of one capsule
(``kv/<capsule_id>.<chunk_id>.kvpt``, Phase 4 decision Q1-A). The table precedes the data, so
``read_layer(path, layer_idx)`` needs the header, META (for shape/dtype), the table and
exactly one layer frame — the other layers are never read or decompressed. Integrity is per
section (CRC32 of each compressed frame), like capsules and adapters; ``read_all`` also
verifies ``content_hash`` against the raw decompressed layer bytes before unpacking.
``comp_id`` has the same meaning and dictionary as capsules/adapters. Errors reuse the
capsule :class:`FormatError` family.

``kv_checkpoint_ref`` in the capsule CHUNK_TABLE stays null: the capsule format is unchanged
(version 1); the link lives in the index (``chunks.kv_checkpoint_path``).
TODO(Post-prototype): embed checkpoint ref in capsule file when format v2 is introduced.

KVPT v2 (``post-prototype``, issue #13) keeps the same 40-byte header with ``version=2``
and adds an opaque real-state checkpoint for the optional ``llama_cpp`` backend: META is
``KvCheckpointStateMeta`` and the payload is one zstd frame with the raw llama.cpp state
bytes (CHUNK_TABLE has a single entry with chunk_id 0). V1 fake-matrix artifacts stay
readable with the unchanged v1 API; v2 is written/read with ``write_state`` /
``read_state`` / ``read_state_meta``. A v2 state is same-prefix only and is never merged
into another context.
"""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import msgpack
from msgpack import exceptions as msgpack_exceptions

from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpoint,
    KvCheckpointDtype,
    KvCheckpointMeta,
    KvCheckpointState,
    KvCheckpointStateMeta,
    LayerMatrix,
    compute_kv_content_hash_from_raw,
    compute_kv_state_content_hash_from_raw,
    pack_layer,
    unpack_layer,
)
from capsule_memory.format.codec import compress, decompress, make_zdict
from capsule_memory.format.fileio import open_fd, pread_exact
from capsule_memory.format.header import (
    COMP_ZSTD_DICT,
    COMP_ZSTD_PLAIN,
    ENC_ID_NONE,
    FLAGS_NONE,
    SUPPORTED_COMP_IDS,
    BadMagicError,
    ChecksumMismatchError,
    ChunkNotFoundError,
    CorruptDataError,
    DictionaryError,
    FormatError,
    TruncatedFileError,
    UnsupportedCodecError,
    UnsupportedFeatureError,
    UnsupportedVersionError,
    crc32,
)
from capsule_memory.format.writer import atomic_write_bytes

KV_MAGIC = b"KVPT"
KV_VERSION_V1 = 1
KV_VERSION_V2 = 2
KV_VERSION = KV_VERSION_V1
SUPPORTED_KV_VERSIONS = frozenset({KV_VERSION_V1, KV_VERSION_V2})

KV_HEADER_STRUCT = struct.Struct("<4sBBBBIII20x")
KV_HEADER_SIZE = KV_HEADER_STRUCT.size  # 40
KV_CHUNK_COUNT_STRUCT = struct.Struct("<I")
# chunk_id (= layer_idx), data_offset, comp_len, uncomp_len, checksum
KV_CHUNK_ENTRY_STRUCT = struct.Struct("<IQIII")
KV_CHUNK_ENTRY_SIZE = KV_CHUNK_ENTRY_STRUCT.size  # 24

MAX_KV_LAYERS = 1024

_U32_MAX = 2**32 - 1


def _u32(value: int, name: str) -> int:
    if not 0 <= value <= _U32_MAX:
        raise FormatError(f"{name} does not fit into u32: {value}")
    return value


# --- header ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KvCheckpointHeader:
    """Parsed KVPT header. Lengths/checksum refer to the META frame only."""

    version: int
    comp_id: int
    enc_id: int
    flags: int
    meta_comp_len: int
    meta_uncomp_len: int
    checksum: int

    def validate(self) -> None:
        """Validate field values; raises a specific :class:`FormatError` subclass."""
        if self.version not in SUPPORTED_KV_VERSIONS:
            raise UnsupportedVersionError(
                f"unsupported kv checkpoint version {self.version} "
                f"(expected {KV_VERSION_V1} or {KV_VERSION_V2})"
            )
        if self.comp_id not in SUPPORTED_COMP_IDS:
            raise UnsupportedCodecError(f"unsupported comp_id 0x{self.comp_id:02x}")
        if self.enc_id != ENC_ID_NONE:
            raise UnsupportedFeatureError(
                f"encryption is not supported (enc_id=0x{self.enc_id:02x})"
            )
        if self.flags != FLAGS_NONE:
            raise UnsupportedFeatureError(
                f"reserved header flags must be 0 (got 0x{self.flags:02x})"
            )
        if self.meta_comp_len == 0 or self.meta_uncomp_len == 0:
            raise CorruptDataError("META frame lengths must be positive")

    def pack(self) -> bytes:
        """Serialize to exactly 40 bytes."""
        self.validate()
        return KV_HEADER_STRUCT.pack(
            KV_MAGIC,
            self.version,
            self.comp_id,
            self.enc_id,
            self.flags,
            self.meta_comp_len,
            self.meta_uncomp_len,
            self.checksum,
        )

    @classmethod
    def unpack(cls, data: bytes) -> KvCheckpointHeader:
        """Parse and validate a 40-byte KVPT header."""
        if len(data) < KV_HEADER_SIZE:
            raise TruncatedFileError(
                f"kv checkpoint header truncated: {len(data)} of {KV_HEADER_SIZE} bytes"
            )
        if len(data) > KV_HEADER_SIZE:
            raise FormatError(
                f"kv checkpoint header must be exactly {KV_HEADER_SIZE} bytes, got {len(data)}"
            )
        (
            magic,
            version,
            comp_id,
            enc_id,
            flags,
            meta_comp_len,
            meta_uncomp_len,
            checksum,
        ) = KV_HEADER_STRUCT.unpack(data)
        if magic != KV_MAGIC:
            raise BadMagicError(
                f"bad kv checkpoint magic {magic!r} (expected {KV_MAGIC!r})"
            )
        header = cls(
            version=version,
            comp_id=comp_id,
            enc_id=enc_id,
            flags=flags,
            meta_comp_len=meta_comp_len,
            meta_uncomp_len=meta_uncomp_len,
            checksum=checksum,
        )
        header.validate()
        return header


@dataclass(frozen=True, slots=True)
class KvCheckpointChunkEntry:
    """One fixed-size record of the KVPT CHUNK_TABLE (one per layer)."""

    chunk_id: int  # layer index 0..n_layers-1
    data_offset: int
    compressed_len: int
    uncompressed_len: int
    checksum: int


# --- META codec (msgpack) ----------------------------------------------------------------


def _meta_to_document(meta: KvCheckpointMeta) -> dict[str, Any]:
    return {
        "checkpoint_id": str(meta.checkpoint_id),
        "capsule_id": str(meta.capsule_id),
        "chunk_id": meta.chunk_id,
        "token_range": [meta.token_range.start, meta.token_range.end],
        "n_layers": meta.n_layers,
        "n_heads": meta.n_heads,
        "d_kv": meta.d_kv,
        "dtype": meta.dtype.value,
        "content_hash": meta.content_hash,
        "created_at": meta.created_at.astimezone(UTC).isoformat(),
    }


def _req_str(doc: Mapping[str, Any], key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str):
        raise CorruptDataError(f"kv meta field {key!r} must be a string")
    return value


def _req_int(doc: Mapping[str, Any], key: str) -> int:
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorruptDataError(f"kv meta field {key!r} must be an integer")
    return value


def _meta_from_document(doc: Mapping[str, Any]) -> KvCheckpointMeta:
    try:
        checkpoint_id = UUID(_req_str(doc, "checkpoint_id"))
        capsule_id = UUID(_req_str(doc, "capsule_id"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv meta uuid: {exc}") from exc
    try:
        created_at = datetime.fromisoformat(_req_str(doc, "created_at"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid created_at: {exc}") from exc
    try:
        dtype = KvCheckpointDtype(_req_str(doc, "dtype"))
    except ValueError as exc:
        raise CorruptDataError(f"unsupported kv checkpoint dtype in meta: {exc}") from exc
    rng = doc.get("token_range")
    if (
        not isinstance(rng, list | tuple)
        or len(rng) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in rng)
    ):
        raise CorruptDataError("kv meta field 'token_range' must be [start, end]")
    try:
        token_range = TokenRange(start=rng[0], end=rng[1])
    except ValueError as exc:
        raise CorruptDataError(f"invalid token_range: {exc}") from exc
    try:
        return KvCheckpointMeta(
            checkpoint_id=checkpoint_id,
            capsule_id=capsule_id,
            chunk_id=_req_int(doc, "chunk_id"),
            token_range=token_range,
            n_layers=_req_int(doc, "n_layers"),
            n_heads=_req_int(doc, "n_heads"),
            d_kv=_req_int(doc, "d_kv"),
            dtype=dtype,
            content_hash=_req_str(doc, "content_hash"),
            created_at=created_at,
        )
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv meta: {exc}") from exc


def encode_kv_meta(meta: KvCheckpointMeta) -> bytes:
    """Serialize KV checkpoint metadata to msgpack bytes."""
    try:
        return bytes(msgpack.packb(_meta_to_document(meta), use_bin_type=True))
    except (TypeError, ValueError, msgpack_exceptions.PackException) as exc:
        raise FormatError(f"cannot encode kv meta: {exc}") from exc


def decode_kv_meta(raw: bytes) -> KvCheckpointMeta:
    """Parse msgpack KV checkpoint metadata; malformed input raises :class:`CorruptDataError`."""
    try:
        doc = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except (msgpack_exceptions.UnpackException, ValueError, TypeError) as exc:
        raise CorruptDataError(f"cannot decode kv meta msgpack: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise CorruptDataError("kv meta msgpack must be a map")
    return _meta_from_document(cast(Mapping[str, Any], doc))


# --- KVPT v2 META codec (opaque real state) ----------------------------------------------


def _req_float_or_none(doc: Mapping[str, Any], key: str) -> float | None:
    value = doc.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CorruptDataError(f"kv state meta field {key!r} must be a number or null")
    return float(value)


def _state_meta_to_document(meta: KvCheckpointStateMeta) -> dict[str, Any]:
    return {
        "checkpoint_id": str(meta.checkpoint_id),
        "capsule_id": str(meta.capsule_id),
        "chunk_id": meta.chunk_id,
        "token_range": [meta.token_range.start, meta.token_range.end],
        "model_fingerprint": meta.model_fingerprint,
        "n_ctx": meta.n_ctx,
        "rope_theta": meta.rope_theta,
        "tokenizer_id": meta.tokenizer_id,
        "state_sha256": meta.state_sha256,
        "prefix_sha256": meta.prefix_sha256,
        "prefix_token_count": meta.prefix_token_count,
        "dtype": meta.dtype.value,
        "content_hash": meta.content_hash,
        "created_at": meta.created_at.astimezone(UTC).isoformat(),
    }


def _state_meta_from_document(doc: Mapping[str, Any]) -> KvCheckpointStateMeta:
    try:
        checkpoint_id = UUID(_req_str(doc, "checkpoint_id"))
        capsule_id = UUID(_req_str(doc, "capsule_id"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv state meta uuid: {exc}") from exc
    try:
        created_at = datetime.fromisoformat(_req_str(doc, "created_at"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv state meta created_at: {exc}") from exc
    try:
        dtype = KvCheckpointDtype(_req_str(doc, "dtype"))
    except ValueError as exc:
        raise CorruptDataError(
            f"unsupported kv state checkpoint dtype in meta: {exc}"
        ) from exc
    rng = doc.get("token_range")
    if (
        not isinstance(rng, list | tuple)
        or len(rng) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in rng)
    ):
        raise CorruptDataError("kv state meta field 'token_range' must be [start, end]")
    try:
        token_range = TokenRange(start=rng[0], end=rng[1])
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv state meta token_range: {exc}") from exc
    try:
        return KvCheckpointStateMeta(
            checkpoint_id=checkpoint_id,
            capsule_id=capsule_id,
            chunk_id=_req_int(doc, "chunk_id"),
            token_range=token_range,
            model_fingerprint=_req_str(doc, "model_fingerprint"),
            n_ctx=_req_int(doc, "n_ctx"),
            rope_theta=_req_float_or_none(doc, "rope_theta"),
            tokenizer_id=_req_str(doc, "tokenizer_id"),
            state_sha256=_req_str(doc, "state_sha256"),
            prefix_sha256=_req_str(doc, "prefix_sha256"),
            prefix_token_count=_req_int(doc, "prefix_token_count"),
            dtype=dtype,
            content_hash=_req_str(doc, "content_hash"),
            created_at=created_at,
        )
    except ValueError as exc:
        raise CorruptDataError(f"invalid kv state meta: {exc}") from exc


def encode_kv_state_meta(meta: KvCheckpointStateMeta) -> bytes:
    """Serialize KVPT v2 state metadata to msgpack bytes."""
    try:
        return bytes(msgpack.packb(_state_meta_to_document(meta), use_bin_type=True))
    except (TypeError, ValueError, msgpack_exceptions.PackException) as exc:
        raise FormatError(f"cannot encode kv state meta: {exc}") from exc


def decode_kv_state_meta(raw: bytes) -> KvCheckpointStateMeta:
    """Parse msgpack KVPT v2 state metadata; malformed input raises :class:`CorruptDataError`."""
    try:
        doc = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except (msgpack_exceptions.UnpackException, ValueError, TypeError) as exc:
        raise CorruptDataError(f"cannot decode kv state meta msgpack: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise CorruptDataError("kv state meta msgpack must be a map")
    return _state_meta_from_document(cast(Mapping[str, Any], doc))


# --- writer ------------------------------------------------------------------------------


class KvCheckpointWriter:
    """Writes KVPT artifacts. ``dictionary=None`` selects comp_id 0x02 (plain zstd)."""

    def __init__(self, dictionary: bytes | None = None, *, level: int = 3) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary
        self._level = level

    @classmethod
    def from_dict_path(cls, path: Path | None, *, level: int = 3) -> KvCheckpointWriter:
        """Create a writer from a dictionary file path (same rules as CapsuleWriter)."""
        if path is None:
            return cls(None, level=level)
        try:
            dictionary = path.read_bytes()
        except FileNotFoundError as exc:
            raise DictionaryError(f"zstd dictionary not found: {path}") from exc
        except OSError as exc:
            raise DictionaryError(f"cannot read zstd dictionary {path}: {exc}") from exc
        return cls(dictionary, level=level)

    @property
    def comp_id(self) -> int:
        """Compression id written into the header."""
        return COMP_ZSTD_DICT if self._dictionary is not None else COMP_ZSTD_PLAIN

    def write(self, checkpoint: KvCheckpoint, path: Path) -> None:
        """Serialize ``checkpoint`` and atomically write the KVPT artifact to ``path``."""
        meta = checkpoint.meta
        meta_raw = encode_kv_meta(meta)
        meta_frame = compress(meta_raw, dictionary=self._dictionary, level=self._level)

        raw_layers = [pack_layer(layer, meta.dtype) for layer in checkpoint.layers]
        frames = [
            compress(raw, dictionary=self._dictionary, level=self._level) for raw in raw_layers
        ]

        table_size = KV_CHUNK_COUNT_STRUCT.size + len(frames) * KV_CHUNK_ENTRY_SIZE
        offset = KV_HEADER_SIZE + len(meta_frame) + table_size
        entries = bytearray()
        for layer_idx, (frame, raw) in enumerate(zip(frames, raw_layers, strict=True)):
            entries += KV_CHUNK_ENTRY_STRUCT.pack(
                layer_idx,
                offset,
                _u32(len(frame), "layer compressed_len"),
                _u32(len(raw), "layer uncompressed_len"),
                crc32(frame),
            )
            offset += len(frame)

        header = KvCheckpointHeader(
            version=KV_VERSION,
            comp_id=self.comp_id,
            enc_id=ENC_ID_NONE,
            flags=FLAGS_NONE,
            meta_comp_len=_u32(len(meta_frame), "meta_comp_len"),
            meta_uncomp_len=_u32(len(meta_raw), "meta_uncomp_len"),
            checksum=crc32(meta_frame),
        )
        blob = b"".join(
            [
                header.pack(),
                meta_frame,
                KV_CHUNK_COUNT_STRUCT.pack(len(frames)),
                bytes(entries),
                *frames,
            ]
        )
        atomic_write_bytes(path, blob)

    def write_state(self, state: KvCheckpointState, path: Path) -> None:
        """Serialize a KVPT v2 real-state checkpoint and atomically write it to ``path``.

        The payload is one zstd frame with the opaque raw llama.cpp state bytes; the
        CHUNK_TABLE has one entry with ``chunk_id=0``. ``uncompressed_len`` is u32, so a
        state larger than 4 GiB is rejected with :class:`FormatError`.
        """
        meta = state.meta
        meta_raw = encode_kv_state_meta(meta)
        meta_frame = compress(meta_raw, dictionary=self._dictionary, level=self._level)
        raw_state = bytes(state.state)
        state_frame = compress(raw_state, dictionary=self._dictionary, level=self._level)

        table_size = KV_CHUNK_COUNT_STRUCT.size + KV_CHUNK_ENTRY_SIZE
        offset = KV_HEADER_SIZE + len(meta_frame) + table_size
        entry = KV_CHUNK_ENTRY_STRUCT.pack(
            0,
            offset,
            _u32(len(state_frame), "state compressed_len"),
            _u32(len(raw_state), "state uncompressed_len"),
            crc32(state_frame),
        )
        header = KvCheckpointHeader(
            version=KV_VERSION_V2,
            comp_id=self.comp_id,
            enc_id=ENC_ID_NONE,
            flags=FLAGS_NONE,
            meta_comp_len=_u32(len(meta_frame), "meta_comp_len"),
            meta_uncomp_len=_u32(len(meta_raw), "meta_uncomp_len"),
            checksum=crc32(meta_frame),
        )
        blob = b"".join(
            [header.pack(), meta_frame, KV_CHUNK_COUNT_STRUCT.pack(1), entry, state_frame]
        )
        atomic_write_bytes(path, blob)


# --- reader ------------------------------------------------------------------------------


class KvCheckpointReader:
    """Reads KVPT artifacts; ``dictionary`` is required for comp_id=0x01 files."""

    def __init__(self, dictionary: bytes | None = None) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary

    @classmethod
    def from_dict_path(cls, path: Path | None) -> KvCheckpointReader:
        """Create a reader from a dictionary file path (same rules as CapsuleReader)."""
        if path is None:
            return cls(None)
        try:
            dictionary = path.read_bytes()
        except FileNotFoundError as exc:
            raise DictionaryError(f"zstd dictionary not found: {path}") from exc
        except OSError as exc:
            raise DictionaryError(f"cannot read zstd dictionary {path}: {exc}") from exc
        return cls(dictionary)

    # --- low-level helpers (operate on an open fd) --------------------------------------

    def _frame_dictionary(self, header: KvCheckpointHeader) -> bytes | None:
        if header.comp_id == COMP_ZSTD_DICT:
            if self._dictionary is None:
                raise DictionaryError(
                    "kv checkpoint uses comp_id=0x01 (zstd + trained dictionary), "
                    "but no dictionary is configured"
                )
            return self._dictionary
        return None

    def _read_header_fd(self, fd: int) -> KvCheckpointHeader:
        return KvCheckpointHeader.unpack(pread_exact(fd, 0, KV_HEADER_SIZE))

    @staticmethod
    def _require_version(
        header: KvCheckpointHeader, version: int, operation: str
    ) -> None:
        if header.version != version:
            raise UnsupportedVersionError(
                f"{operation} requires KVPT v{version}, file is v{header.version}"
            )

    def _read_meta_raw_fd(self, fd: int, header: KvCheckpointHeader) -> bytes:
        file_size = os.fstat(fd).st_size
        if KV_HEADER_SIZE + header.meta_comp_len > file_size:
            raise TruncatedFileError(
                f"kv checkpoint META frame is truncated: needs {header.meta_comp_len} bytes "
                f"at offset {KV_HEADER_SIZE}, file size is {file_size}"
            )
        frame = pread_exact(fd, KV_HEADER_SIZE, header.meta_comp_len)
        if crc32(frame) != header.checksum:
            raise ChecksumMismatchError("META frame checksum mismatch")
        return decompress(
            frame,
            dictionary=self._frame_dictionary(header),
            expected_len=header.meta_uncomp_len,
        )

    def _read_meta_fd(self, fd: int, header: KvCheckpointHeader) -> KvCheckpointMeta:
        self._require_version(header, KV_VERSION_V1, "read_meta")
        return decode_kv_meta(self._read_meta_raw_fd(fd, header))

    def _read_state_meta_fd(
        self, fd: int, header: KvCheckpointHeader
    ) -> KvCheckpointStateMeta:
        self._require_version(header, KV_VERSION_V2, "read_state_meta")
        return decode_kv_state_meta(self._read_meta_raw_fd(fd, header))

    def _read_table_fd(
        self, fd: int, header: KvCheckpointHeader
    ) -> tuple[KvCheckpointChunkEntry, ...]:
        file_size = os.fstat(fd).st_size
        table_offset = KV_HEADER_SIZE + header.meta_comp_len
        if table_offset + KV_CHUNK_COUNT_STRUCT.size > file_size:
            raise TruncatedFileError("kv checkpoint CHUNK_TABLE count is out of file bounds")
        (count,) = KV_CHUNK_COUNT_STRUCT.unpack(
            pread_exact(fd, table_offset, KV_CHUNK_COUNT_STRUCT.size)
        )
        if count == 0:
            raise CorruptDataError("kv checkpoint has no layers")
        if count > MAX_KV_LAYERS:
            raise CorruptDataError(
                f"kv checkpoint layer count {count} exceeds limit {MAX_KV_LAYERS}"
            )
        entries_offset = table_offset + KV_CHUNK_COUNT_STRUCT.size
        table_bytes = count * KV_CHUNK_ENTRY_SIZE
        if entries_offset + table_bytes > file_size:
            raise TruncatedFileError("kv checkpoint CHUNK_TABLE is truncated")
        data_min_offset = entries_offset + table_bytes
        raw = pread_exact(fd, entries_offset, table_bytes)
        entries: list[KvCheckpointChunkEntry] = []
        seen_ids: set[int] = set()
        for index in range(count):
            chunk_id, data_offset, comp_len, uncomp_len, checksum = (
                KV_CHUNK_ENTRY_STRUCT.unpack_from(raw, index * KV_CHUNK_ENTRY_SIZE)
            )
            if chunk_id in seen_ids:
                raise CorruptDataError(f"duplicate chunk_id in kv checkpoint table: {chunk_id}")
            seen_ids.add(chunk_id)
            if comp_len == 0 or uncomp_len == 0:
                raise CorruptDataError(f"kv checkpoint layer {chunk_id} has empty frame lengths")
            if data_offset < data_min_offset or data_offset + comp_len > file_size:
                raise TruncatedFileError(
                    f"kv checkpoint layer {chunk_id} data is out of file bounds"
                )
            entries.append(
                KvCheckpointChunkEntry(
                    chunk_id=chunk_id,
                    data_offset=data_offset,
                    compressed_len=comp_len,
                    uncompressed_len=uncomp_len,
                    checksum=checksum,
                )
            )
        return tuple(entries)

    def _read_layer_raw_fd(
        self, fd: int, header: KvCheckpointHeader, entry: KvCheckpointChunkEntry
    ) -> bytes:
        frame = pread_exact(fd, entry.data_offset, entry.compressed_len)
        if crc32(frame) != entry.checksum:
            raise ChecksumMismatchError(f"chunk {entry.chunk_id} checksum mismatch")
        return decompress(
            frame,
            dictionary=self._frame_dictionary(header),
            expected_len=entry.uncompressed_len,
        )

    # --- public API ----------------------------------------------------------------------

    def read_header(self, path: Path) -> KvCheckpointHeader:
        """Read and validate the 40-byte header with a single pread."""
        with open_fd(path) as fd:
            return self._read_header_fd(fd)

    def read_meta(self, path: Path) -> KvCheckpointMeta:
        """Read and decode only the META section (header + META frame)."""
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_meta_fd(fd, header)

    def read_chunk_table(self, path: Path) -> tuple[KvCheckpointChunkEntry, ...]:
        """Read the layer table without touching any layer data."""
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_table_fd(fd, header)

    def read_layer(self, path: Path, layer_idx: int) -> LayerMatrix:
        """Read one layer: returns its uncompressed ``(n_tokens × d_kv)`` matrix.

        The dtype comes from META (float32/float16/bfloat16 LE). Only the header, META, the table
        and the requested layer frame are read; the other layers are never read or
        decompressed.
        """
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ChunkNotFoundError(f"invalid layer index: {layer_idx!r}")
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            meta = self._read_meta_fd(fd, header)
            entries = self._read_table_fd(fd, header)
            for entry in entries:
                if entry.chunk_id == layer_idx:
                    raw = self._read_layer_raw_fd(fd, header, entry)
                    try:
                        return unpack_layer(
                            raw, meta.token_range.length, meta.d_kv, meta.dtype
                        )
                    except ValueError as exc:
                        raise CorruptDataError(
                            f"invalid layer {layer_idx} content: {exc}"
                        ) from exc
        raise ChunkNotFoundError(f"layer {layer_idx} not found in {path.name}")

    def read_all(self, path: Path) -> KvCheckpoint:
        """Read the whole checkpoint and verify ``content_hash`` against the raw layers.

        The hash is checked on the raw decompressed bytes (exact bytes on disk, in
        ``meta.dtype``) before unpacking them into layer matrices.
        """
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            meta = self._read_meta_fd(fd, header)
            entries = self._read_table_fd(fd, header)
            if len(entries) != meta.n_layers:
                raise CorruptDataError(
                    f"kv checkpoint table has {len(entries)} layers, meta says {meta.n_layers}"
                )
            by_id = {entry.chunk_id: entry for entry in entries}
            missing = [layer for layer in range(meta.n_layers) if layer not in by_id]
            if missing:
                raise ChunkNotFoundError(f"kv checkpoint is missing layer(s) {missing}")
            raw_layers = [
                self._read_layer_raw_fd(fd, header, by_id[layer])
                for layer in range(meta.n_layers)
            ]
        expected_hash = compute_kv_content_hash_from_raw(
            capsule_id=meta.capsule_id,
            chunk_id=meta.chunk_id,
            token_range=meta.token_range,
            n_layers=meta.n_layers,
            n_heads=meta.n_heads,
            d_kv=meta.d_kv,
            dtype=meta.dtype,
            raw_layers=tuple(raw_layers),
        )
        if expected_hash != meta.content_hash:
            raise CorruptDataError("content_hash mismatch between META and checkpoint layers")
        try:
            layers = tuple(
                unpack_layer(raw, meta.token_range.length, meta.d_kv, meta.dtype)
                for raw in raw_layers
            )
            return KvCheckpoint(meta=meta, layers=layers)
        except ValueError as exc:
            raise CorruptDataError(f"invalid kv checkpoint content: {exc}") from exc

    def read_state_meta(self, path: Path) -> KvCheckpointStateMeta:
        """Read and decode only the META section of a KVPT v2 real-state checkpoint."""
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            self._require_version(header, KV_VERSION_V2, "read_state_meta")
            return self._read_state_meta_fd(fd, header)

    def read_state(self, path: Path) -> KvCheckpointState:
        """Read a KVPT v2 real-state checkpoint and verify ``state_sha256`` + ``content_hash``.

        The whole opaque state blob is stored in a single frame; both hashes are checked
        against the raw decompressed bytes before the model is allowed to load them.
        """
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            self._require_version(header, KV_VERSION_V2, "read_state")
            meta = self._read_state_meta_fd(fd, header)
            entries = self._read_table_fd(fd, header)
            if len(entries) != 1 or entries[0].chunk_id != 0:
                raise CorruptDataError(
                    "kv state checkpoint must have exactly one state frame with chunk_id 0"
                )
            raw_state = self._read_layer_raw_fd(fd, header, entries[0])
        if hashlib.sha256(raw_state).hexdigest() != meta.state_sha256:
            raise CorruptDataError(
                "state_sha256 mismatch between META and kv state bytes"
            )
        expected_hash = compute_kv_state_content_hash_from_raw(
            capsule_id=meta.capsule_id,
            chunk_id=meta.chunk_id,
            token_range=meta.token_range,
            model_fingerprint=meta.model_fingerprint,
            n_ctx=meta.n_ctx,
            rope_theta=meta.rope_theta,
            tokenizer_id=meta.tokenizer_id,
            state_sha256=meta.state_sha256,
            prefix_sha256=meta.prefix_sha256,
            prefix_token_count=meta.prefix_token_count,
            dtype=meta.dtype,
            raw_state=raw_state,
        )
        if expected_hash != meta.content_hash:
            raise CorruptDataError("content_hash mismatch between META and kv state bytes")
        try:
            return KvCheckpointState(meta=meta, state=raw_state)
        except ValueError as exc:
            raise CorruptDataError(f"invalid kv state checkpoint content: {exc}") from exc
