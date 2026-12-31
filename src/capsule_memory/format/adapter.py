"""Binary ADPT format for LoRA adapters (real LoRA structure, fake hash-generated values).

Layout (little-endian)::

    HEADER        40 B, ``"<4sBBBBIII20x"``:
                  magic "ADPT" · version u8 · comp_id u8 · enc_id u8 (0x00) · flags u8 (0x00)
                  · meta_comp_len u32 · meta_uncomp_len u32 · checksum u32 (CRC32 meta frame)
                  · 20 reserved zero bytes
    META_FRAME    zstd(msgpack(AdapterMeta)), meta_comp_len bytes
    CHUNK_TABLE   count:u32 + count × 24 B entry ``"<IQIII"``:
                  chunk_id u32 (0 = A, 1 = B) · data_offset u64 (absolute) ·
                  comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 of the chunk frame)
    A_FRAME       zstd(A: d_model × rank, float32/float16/bfloat16 LE row-major), separate frame
    B_FRAME       zstd(B: rank × d_model, float32/float16/bfloat16 LE row-major), separate frame

The element width comes from ``AdapterMeta.dtype`` (stored in META, version stays 1):
``uncompressed_len`` is ``elements * 4`` for float32 and ``elements * 2`` for float16/bfloat16.
Integrity is per section (CRC32 of each compressed frame); ``read_all`` additionally
verifies ``content_hash`` against the raw decompressed frame bytes before unpacking.

The chunk table precedes the data (as in the capsule format), so ``read_chunk(path,
chunk_id)`` needs the header, the table and exactly one chunk frame — the other frame and
META are never read or decompressed. Integrity is per section (CRC32 of each compressed
frame), like capsules. ``comp_id`` has the same meaning as for capsules: 0x01 = zstd with
the configured trained dictionary, 0x02 = plain zstd. Errors reuse the capsule
:class:`FormatError` family.
"""

from __future__ import annotations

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

from capsule_memory.core.adapter import (
    Adapter,
    AdapterDtype,
    AdapterMeta,
    compute_adapter_content_hash_from_raw,
    pack_matrix,
    unpack_matrix,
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

ADAPTER_MAGIC = b"ADPT"
ADAPTER_VERSION = 1

ADAPTER_HEADER_STRUCT = struct.Struct("<4sBBBBIII20x")
ADAPTER_HEADER_SIZE = ADAPTER_HEADER_STRUCT.size  # 40
ADAPTER_CHUNK_COUNT_STRUCT = struct.Struct("<I")
# chunk_id, data_offset, comp_len, uncomp_len, checksum
ADAPTER_CHUNK_ENTRY_STRUCT = struct.Struct("<IQIII")
ADAPTER_CHUNK_ENTRY_SIZE = ADAPTER_CHUNK_ENTRY_STRUCT.size  # 24

ADAPTER_CHUNK_A = 0
ADAPTER_CHUNK_B = 1
ADAPTER_CHUNK_COUNT = 2
MAX_ADAPTER_CHUNKS = 64

_U32_MAX = 2**32 - 1


def _u32(value: int, name: str) -> int:
    if not 0 <= value <= _U32_MAX:
        raise FormatError(f"{name} does not fit into u32: {value}")
    return value


# --- header ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterHeader:
    """Parsed ADPT header. Lengths/checksum refer to the META frame only."""

    version: int
    comp_id: int
    enc_id: int
    flags: int
    meta_comp_len: int
    meta_uncomp_len: int
    checksum: int

    def validate(self) -> None:
        """Validate field values; raises a specific :class:`FormatError` subclass."""
        if self.version != ADAPTER_VERSION:
            raise UnsupportedVersionError(
                f"unsupported adapter version {self.version} (expected {ADAPTER_VERSION})"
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
        return ADAPTER_HEADER_STRUCT.pack(
            ADAPTER_MAGIC,
            self.version,
            self.comp_id,
            self.enc_id,
            self.flags,
            self.meta_comp_len,
            self.meta_uncomp_len,
            self.checksum,
        )

    @classmethod
    def unpack(cls, data: bytes) -> AdapterHeader:
        """Parse and validate a 40-byte adapter header."""
        if len(data) < ADAPTER_HEADER_SIZE:
            raise TruncatedFileError(
                f"adapter header truncated: {len(data)} of {ADAPTER_HEADER_SIZE} bytes"
            )
        if len(data) > ADAPTER_HEADER_SIZE:
            raise FormatError(
                f"adapter header must be exactly {ADAPTER_HEADER_SIZE} bytes, got {len(data)}"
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
        ) = ADAPTER_HEADER_STRUCT.unpack(data)
        if magic != ADAPTER_MAGIC:
            raise BadMagicError(f"bad adapter magic {magic!r} (expected {ADAPTER_MAGIC!r})")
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
class AdapterChunkEntry:
    """One fixed-size record of the adapter CHUNK_TABLE."""

    chunk_id: int
    data_offset: int
    compressed_len: int
    uncompressed_len: int
    checksum: int


# --- META codec (msgpack) ----------------------------------------------------------------


def _meta_to_document(meta: AdapterMeta) -> dict[str, Any]:
    return {
        "adapter_id": str(meta.adapter_id),
        "name": meta.name,
        "role": meta.role,
        "rank": meta.rank,
        "alpha": meta.alpha,
        "d_model": meta.d_model,
        "target_modules": list(meta.target_modules),
        "dtype": meta.dtype.value,
        "created_at": meta.created_at.astimezone(UTC).isoformat(),
        "agent_ids": list(meta.agent_ids),
        "content_hash": meta.content_hash,
        "nsi_version": meta.nsi_version,
    }


def _req_str(doc: Mapping[str, Any], key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str):
        raise CorruptDataError(f"adapter meta field {key!r} must be a string")
    return value


def _req_int(doc: Mapping[str, Any], key: str) -> int:
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorruptDataError(f"adapter meta field {key!r} must be an integer")
    return value


def _req_number(doc: Mapping[str, Any], key: str) -> float:
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CorruptDataError(f"adapter meta field {key!r} must be a number")
    return float(value)


def _req_str_list(doc: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = doc.get(key)
    if not isinstance(value, list | tuple) or not all(isinstance(item, str) for item in value):
        raise CorruptDataError(f"adapter meta field {key!r} must be a list of strings")
    return tuple(value)


def _meta_from_document(doc: Mapping[str, Any]) -> AdapterMeta:
    try:
        adapter_id = UUID(_req_str(doc, "adapter_id"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid adapter_id: {exc}") from exc
    try:
        created_at = datetime.fromisoformat(_req_str(doc, "created_at"))
    except ValueError as exc:
        raise CorruptDataError(f"invalid created_at: {exc}") from exc
    try:
        dtype = AdapterDtype(_req_str(doc, "dtype"))
    except ValueError as exc:
        raise CorruptDataError(f"unsupported adapter dtype in meta: {exc}") from exc
    agent_ids_raw = doc.get("agent_ids", [])
    if not isinstance(agent_ids_raw, list | tuple) or not all(
        isinstance(item, str) for item in agent_ids_raw
    ):
        raise CorruptDataError("adapter meta field 'agent_ids' must be a list of strings")
    try:
        return AdapterMeta(
            adapter_id=adapter_id,
            name=_req_str(doc, "name"),
            role=_req_str(doc, "role"),
            rank=_req_int(doc, "rank"),
            alpha=_req_number(doc, "alpha"),
            d_model=_req_int(doc, "d_model"),
            target_modules=_req_str_list(doc, "target_modules"),
            dtype=dtype,
            created_at=created_at,
            agent_ids=tuple(agent_ids_raw),
            content_hash=_req_str(doc, "content_hash"),
            nsi_version=_req_int(doc, "nsi_version"),
        )
    except ValueError as exc:
        raise CorruptDataError(f"invalid adapter meta: {exc}") from exc


def encode_adapter_meta(meta: AdapterMeta) -> bytes:
    """Serialize adapter metadata to msgpack bytes."""
    try:
        return bytes(msgpack.packb(_meta_to_document(meta), use_bin_type=True))
    except (TypeError, ValueError, msgpack_exceptions.PackException) as exc:
        raise FormatError(f"cannot encode adapter meta: {exc}") from exc


def decode_adapter_meta(raw: bytes) -> AdapterMeta:
    """Parse msgpack adapter metadata; malformed input raises :class:`CorruptDataError`."""
    try:
        doc = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except (msgpack_exceptions.UnpackException, ValueError, TypeError) as exc:
        raise CorruptDataError(f"cannot decode adapter meta msgpack: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise CorruptDataError("adapter meta msgpack must be a map")
    return _meta_from_document(cast(Mapping[str, Any], doc))


# --- writer ------------------------------------------------------------------------------


class AdapterWriter:
    """Writes ADPT artifacts. ``dictionary=None`` selects comp_id 0x02 (plain zstd)."""

    def __init__(self, dictionary: bytes | None = None, *, level: int = 3) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary
        self._level = level

    @classmethod
    def from_dict_path(cls, path: Path | None, *, level: int = 3) -> AdapterWriter:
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

    def write(self, adapter: Adapter, path: Path) -> None:
        """Serialize ``adapter`` and atomically write the ADPT artifact to ``path``."""
        meta_raw = encode_adapter_meta(adapter.to_meta())
        meta_frame = compress(meta_raw, dictionary=self._dictionary, level=self._level)

        raw_chunks = [
            pack_matrix(adapter.matrix_a, adapter.dtype),
            pack_matrix(adapter.matrix_b, adapter.dtype),
        ]
        frames = [
            compress(raw, dictionary=self._dictionary, level=self._level) for raw in raw_chunks
        ]

        table_size = ADAPTER_CHUNK_COUNT_STRUCT.size + len(frames) * ADAPTER_CHUNK_ENTRY_SIZE
        offset = ADAPTER_HEADER_SIZE + len(meta_frame) + table_size
        entries = bytearray()
        for chunk_id, (frame, raw) in enumerate(zip(frames, raw_chunks, strict=True)):
            entries += ADAPTER_CHUNK_ENTRY_STRUCT.pack(
                chunk_id,
                offset,
                _u32(len(frame), "chunk compressed_len"),
                _u32(len(raw), "chunk uncompressed_len"),
                crc32(frame),
            )
            offset += len(frame)

        header = AdapterHeader(
            version=ADAPTER_VERSION,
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
                ADAPTER_CHUNK_COUNT_STRUCT.pack(len(frames)),
                bytes(entries),
                *frames,
            ]
        )
        atomic_write_bytes(path, blob)


# --- reader ------------------------------------------------------------------------------


class AdapterReader:
    """Reads ADPT artifacts; ``dictionary`` is required for comp_id=0x01 files."""

    def __init__(self, dictionary: bytes | None = None) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary

    @classmethod
    def from_dict_path(cls, path: Path | None) -> AdapterReader:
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

    def _frame_dictionary(self, header: AdapterHeader) -> bytes | None:
        if header.comp_id == COMP_ZSTD_DICT:
            if self._dictionary is None:
                raise DictionaryError(
                    "adapter uses comp_id=0x01 (zstd + trained dictionary), "
                    "but no dictionary is configured"
                )
            return self._dictionary
        return None

    def _read_header_fd(self, fd: int) -> AdapterHeader:
        return AdapterHeader.unpack(pread_exact(fd, 0, ADAPTER_HEADER_SIZE))

    def _read_meta_fd(self, fd: int, header: AdapterHeader) -> AdapterMeta:
        file_size = os.fstat(fd).st_size
        if ADAPTER_HEADER_SIZE + header.meta_comp_len > file_size:
            raise TruncatedFileError(
                f"adapter META frame is truncated: needs {header.meta_comp_len} bytes at "
                f"offset {ADAPTER_HEADER_SIZE}, file size is {file_size}"
            )
        frame = pread_exact(fd, ADAPTER_HEADER_SIZE, header.meta_comp_len)
        if crc32(frame) != header.checksum:
            raise ChecksumMismatchError("META frame checksum mismatch")
        raw = decompress(
            frame,
            dictionary=self._frame_dictionary(header),
            expected_len=header.meta_uncomp_len,
        )
        return decode_adapter_meta(raw)

    def _read_table_fd(self, fd: int, header: AdapterHeader) -> tuple[AdapterChunkEntry, ...]:
        file_size = os.fstat(fd).st_size
        table_offset = ADAPTER_HEADER_SIZE + header.meta_comp_len
        if table_offset + ADAPTER_CHUNK_COUNT_STRUCT.size > file_size:
            raise TruncatedFileError("adapter CHUNK_TABLE count is out of file bounds")
        (count,) = ADAPTER_CHUNK_COUNT_STRUCT.unpack(
            pread_exact(fd, table_offset, ADAPTER_CHUNK_COUNT_STRUCT.size)
        )
        if count > MAX_ADAPTER_CHUNKS:
            raise CorruptDataError(
                f"adapter chunk count {count} exceeds limit {MAX_ADAPTER_CHUNKS}"
            )
        entries_offset = table_offset + ADAPTER_CHUNK_COUNT_STRUCT.size
        table_bytes = count * ADAPTER_CHUNK_ENTRY_SIZE
        if entries_offset + table_bytes > file_size:
            raise TruncatedFileError("adapter CHUNK_TABLE is truncated")
        data_min_offset = entries_offset + table_bytes
        raw = pread_exact(fd, entries_offset, table_bytes)
        entries: list[AdapterChunkEntry] = []
        seen_ids: set[int] = set()
        for index in range(count):
            chunk_id, data_offset, comp_len, uncomp_len, checksum = (
                ADAPTER_CHUNK_ENTRY_STRUCT.unpack_from(raw, index * ADAPTER_CHUNK_ENTRY_SIZE)
            )
            if chunk_id in seen_ids:
                raise CorruptDataError(f"duplicate chunk_id in adapter table: {chunk_id}")
            seen_ids.add(chunk_id)
            if comp_len == 0 or uncomp_len == 0:
                raise CorruptDataError(f"adapter chunk {chunk_id} has empty frame lengths")
            if data_offset < data_min_offset or data_offset + comp_len > file_size:
                raise TruncatedFileError(f"adapter chunk {chunk_id} data is out of file bounds")
            entries.append(
                AdapterChunkEntry(
                    chunk_id=chunk_id,
                    data_offset=data_offset,
                    compressed_len=comp_len,
                    uncompressed_len=uncomp_len,
                    checksum=checksum,
                )
            )
        return tuple(entries)

    def _read_chunk_fd(
        self, fd: int, header: AdapterHeader, entry: AdapterChunkEntry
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

    def read_header(self, path: Path) -> AdapterHeader:
        """Read and validate the 40-byte header with a single pread."""
        with open_fd(path) as fd:
            return self._read_header_fd(fd)

    def read_meta(self, path: Path) -> AdapterMeta:
        """Read and decode only the META section (header + META frame)."""
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_meta_fd(fd, header)

    def read_chunk_table(self, path: Path) -> tuple[AdapterChunkEntry, ...]:
        """Read the chunk table without touching the A/B frames."""
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_table_fd(fd, header)

    def read_chunk(self, path: Path, chunk_id: int) -> bytes:
        """Read one chunk: returns its *uncompressed* raw matrix bytes in META's dtype.

        Float32, float16 or bfloat16 LE row-major, depending on ``AdapterMeta.dtype`` (the chunk
        table's ``uncompressed_len`` reflects the width). Only the header, the chunk table
        and the requested chunk frame are read; META and the other chunk frame are never
        read or decompressed.
        """
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            entries = self._read_table_fd(fd, header)
            for entry in entries:
                if entry.chunk_id == chunk_id:
                    return self._read_chunk_fd(fd, header, entry)
        raise ChunkNotFoundError(f"chunk {chunk_id} not found in {path.name}")

    def read_all(self, path: Path) -> Adapter:
        """Read the whole adapter and verify ``content_hash`` against the raw frames.

        The hash is checked on the raw decompressed bytes (exact bytes on disk, in
        ``meta.dtype``) before unpacking them into matrices.
        """
        with open_fd(path) as fd:
            header = self._read_header_fd(fd)
            meta = self._read_meta_fd(fd, header)
            entries = {entry.chunk_id: entry for entry in self._read_table_fd(fd, header)}
            missing = [cid for cid in (ADAPTER_CHUNK_A, ADAPTER_CHUNK_B) if cid not in entries]
            if missing:
                raise ChunkNotFoundError(
                    f"adapter {meta.adapter_id} is missing chunk(s) {missing}"
                )
            raw_a = self._read_chunk_fd(fd, header, entries[ADAPTER_CHUNK_A])
            raw_b = self._read_chunk_fd(fd, header, entries[ADAPTER_CHUNK_B])
        expected_hash = compute_adapter_content_hash_from_raw(
            name=meta.name,
            role=meta.role,
            rank=meta.rank,
            alpha=meta.alpha,
            d_model=meta.d_model,
            target_modules=meta.target_modules,
            dtype=meta.dtype,
            raw_a=raw_a,
            raw_b=raw_b,
        )
        if expected_hash != meta.content_hash:
            raise CorruptDataError("content_hash mismatch between META and adapter matrices")
        try:
            matrix_a = unpack_matrix(raw_a, meta.d_model, meta.rank, meta.dtype)
            matrix_b = unpack_matrix(raw_b, meta.rank, meta.d_model, meta.dtype)
            return Adapter(
                adapter_id=meta.adapter_id,
                name=meta.name,
                role=meta.role,
                rank=meta.rank,
                alpha=meta.alpha,
                d_model=meta.d_model,
                target_modules=meta.target_modules,
                dtype=meta.dtype,
                created_at=meta.created_at,
                matrix_a=matrix_a,
                matrix_b=matrix_b,
                agent_ids=meta.agent_ids,
                nsi_version=meta.nsi_version,
            )
        except ValueError as exc:
            raise CorruptDataError(f"invalid adapter content: {exc}") from exc

