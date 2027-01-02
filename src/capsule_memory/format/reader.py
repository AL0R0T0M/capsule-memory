"""CapsuleReader: header/meta/chunk/payload reads with partial (pread) chunk access."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from capsule_memory.core.capsule import Capsule, CapsuleMeta, CapsulePayload
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import CacheStatus
from capsule_memory.format.codec import (
    decode_meta,
    decode_payload,
    decode_tokens,
    decompress,
    make_zdict,
)
from capsule_memory.format.fileio import open_fd as _open_fd
from capsule_memory.format.fileio import pread_exact as _pread_exact
from capsule_memory.format.header import (
    CHUNK_COUNT_STRUCT,
    CHUNK_ENTRY_SIZE,
    CHUNK_ENTRY_STRUCT,
    COMP_ZSTD_DICT,
    HEADER_SIZE,
    MAX_CHUNKS,
    PAYLOAD_FRAME_SIZE,
    PAYLOAD_FRAME_STRUCT,
    ChecksumMismatchError,
    ChunkNotFoundError,
    CorruptDataError,
    DictionaryError,
    Header,
    TruncatedFileError,
    UnsupportedFeatureError,
    crc32,
)


@dataclass(frozen=True, slots=True)
class ChunkEntry:
    """One fixed-size record of CHUNK_TABLE."""

    chunk_id: int
    token_start: int
    token_end: int
    data_offset: int
    compressed_len: int
    uncompressed_len: int
    checksum: int
    kv_ref_len: int

    @property
    def token_range(self) -> TokenRange:
        """Token range covered by the chunk."""
        return TokenRange(self.token_start, self.token_end)


class CapsuleReader:
    """Reads capsule files. ``dictionary`` must be provided for comp_id=0x01 capsules."""

    def __init__(self, dictionary: bytes | None = None) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary

    @classmethod
    def from_dict_path(cls, path: Path | None) -> CapsuleReader:
        """Create a reader from a dictionary file path (``None`` = no dictionary)."""
        if path is None:
            return cls(None)
        try:
            dictionary = path.read_bytes()
        except FileNotFoundError as exc:
            raise DictionaryError(f"zstd dictionary not found: {path}") from exc
        except OSError as exc:
            raise DictionaryError(f"cannot read zstd dictionary {path}: {exc}") from exc
        return cls(dictionary)

    # --- low-level helpers (operate on an already open fd) ------------------------------

    def _read_header_fd(self, fd: int) -> Header:
        return Header.unpack(_pread_exact(fd, 0, HEADER_SIZE))

    def _frame_dictionary(self, header: Header) -> bytes | None:
        if header.comp_id == COMP_ZSTD_DICT:
            if self._dictionary is None:
                raise DictionaryError(
                    "capsule uses comp_id=0x01 (zstd + trained dictionary), "
                    "but no dictionary is configured"
                )
            return self._dictionary
        return None

    def _read_meta_fd(self, fd: int, header: Header) -> CapsuleMeta:
        file_size = os.fstat(fd).st_size
        if HEADER_SIZE + header.compressed_len > file_size:
            raise TruncatedFileError(
                f"META frame is truncated: needs {header.compressed_len} bytes at offset "
                f"{HEADER_SIZE}, file size is {file_size}"
            )
        frame = _pread_exact(fd, HEADER_SIZE, header.compressed_len)
        if crc32(frame) != header.checksum:
            raise ChecksumMismatchError("META frame checksum mismatch")
        raw = decompress(
            frame,
            dictionary=self._frame_dictionary(header),
            expected_len=header.uncompressed_len,
        )
        return decode_meta(raw)

    def _read_chunk_table_fd(self, fd: int, header: Header) -> tuple[ChunkEntry, ...]:
        file_size = os.fstat(fd).st_size
        table_offset = HEADER_SIZE + header.compressed_len
        if table_offset + CHUNK_COUNT_STRUCT.size > file_size:
            raise TruncatedFileError("CHUNK_TABLE count is out of file bounds")
        (count,) = CHUNK_COUNT_STRUCT.unpack(
            _pread_exact(fd, table_offset, CHUNK_COUNT_STRUCT.size)
        )
        if count > MAX_CHUNKS:
            raise CorruptDataError(f"chunk count {count} exceeds limit {MAX_CHUNKS}")
        entries_offset = table_offset + CHUNK_COUNT_STRUCT.size
        table_bytes = count * CHUNK_ENTRY_SIZE
        if entries_offset + table_bytes > file_size:
            raise TruncatedFileError("CHUNK_TABLE is truncated")
        raw = _pread_exact(fd, entries_offset, table_bytes)
        entries: list[ChunkEntry] = []
        seen_ids: set[int] = set()
        prev_end = 0
        for index in range(count):
            (
                chunk_id,
                token_start,
                token_end,
                data_offset,
                compressed_len,
                uncompressed_len,
                checksum,
                kv_ref_len,
            ) = CHUNK_ENTRY_STRUCT.unpack_from(raw, index * CHUNK_ENTRY_SIZE)
            if kv_ref_len != 0:
                raise UnsupportedFeatureError(
                    "kv_checkpoint_ref is reserved for Phase 4 and must be null"
                )
            if chunk_id in seen_ids:
                raise CorruptDataError(f"duplicate chunk_id in table: {chunk_id}")
            seen_ids.add(chunk_id)
            if token_start != prev_end or token_end < token_start:
                raise CorruptDataError(
                    f"CHUNK_TABLE entry {index} breaks contiguous token order"
                )
            if compressed_len == 0:
                raise CorruptDataError(f"chunk {chunk_id} has an empty compressed frame")
            if data_offset < HEADER_SIZE or data_offset + compressed_len > file_size:
                raise TruncatedFileError(f"chunk {chunk_id} data is out of file bounds")
            entries.append(
                ChunkEntry(
                    chunk_id=chunk_id,
                    token_start=token_start,
                    token_end=token_end,
                    data_offset=data_offset,
                    compressed_len=compressed_len,
                    uncompressed_len=uncompressed_len,
                    checksum=checksum,
                    kv_ref_len=kv_ref_len,
                )
            )
            prev_end = token_end
        return tuple(entries)

    def _read_chunk_frame_fd(
        self, fd: int, header: Header, entry: ChunkEntry
    ) -> bytes:
        frame = _pread_exact(fd, entry.data_offset, entry.compressed_len)
        if crc32(frame) != entry.checksum:
            raise ChecksumMismatchError(
                f"chunk {entry.chunk_id} checksum mismatch"
            )
        return decompress(
            frame,
            dictionary=self._frame_dictionary(header),
            expected_len=entry.uncompressed_len,
        )

    def _decode_chunk_tokens(self, entry: ChunkEntry, raw: bytes) -> tuple[int, ...]:
        tokens = decode_tokens(raw)
        if len(tokens) != entry.token_end - entry.token_start:
            raise CorruptDataError(
                f"chunk {entry.chunk_id} decoded {len(tokens)} tokens, "
                f"table declares {entry.token_end - entry.token_start}"
            )
        return tokens

    def _read_payload_fd(
        self, fd: int, header: Header, table: tuple[ChunkEntry, ...]
    ) -> CapsulePayload:
        file_size = os.fstat(fd).st_size
        table_offset = HEADER_SIZE + header.compressed_len
        payload_offset = (
            table_offset + CHUNK_COUNT_STRUCT.size + len(table) * CHUNK_ENTRY_SIZE
        )
        if payload_offset + PAYLOAD_FRAME_SIZE > file_size:
            raise TruncatedFileError("PAYLOAD_FRAME header is out of file bounds")
        comp_len, uncomp_len, checksum = PAYLOAD_FRAME_STRUCT.unpack(
            _pread_exact(fd, payload_offset, PAYLOAD_FRAME_SIZE)
        )
        if comp_len == 0 or uncomp_len == 0:
            raise CorruptDataError("PAYLOAD_FRAME lengths must be positive")
        body_offset = payload_offset + PAYLOAD_FRAME_SIZE
        if body_offset + comp_len > file_size:
            raise TruncatedFileError("PAYLOAD_FRAME body is truncated")
        frame = _pread_exact(fd, body_offset, comp_len)
        if crc32(frame) != checksum:
            raise ChecksumMismatchError("PAYLOAD_FRAME checksum mismatch")
        raw = decompress(
            frame, dictionary=self._frame_dictionary(header), expected_len=uncomp_len
        )
        return decode_payload(raw)

    # --- public API ----------------------------------------------------------------------

    def read_header(self, path: Path) -> Header:
        """Read and validate the 40-byte header with a single pread."""
        with _open_fd(path) as fd:
            return self._read_header_fd(fd)

    def read_meta(self, path: Path) -> CapsuleMeta:
        """Read and decode only the META section (header + META frame)."""
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_meta_fd(fd, header)

    def read_chunk_table(self, path: Path) -> tuple[ChunkEntry, ...]:
        """Read the chunk offset table without touching any chunk payload."""
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            return self._read_chunk_table_fd(fd, header)

    def read_chunk(self, path: Path, chunk_id: int) -> bytes:
        """Read one chunk: returns its *uncompressed* payload bytes (varint token ids).

        Reads only the header, the chunk table and the requested chunk frame; the META
        section, the payload and all other chunks are never read or decompressed.
        """
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            entries = self._read_chunk_table_fd(fd, header)
            for entry in entries:
                if entry.chunk_id == chunk_id:
                    return self._read_chunk_frame_fd(fd, header, entry)
        raise ChunkNotFoundError(f"chunk {chunk_id} not found in {path.name}")

    def read_chunk_tokens(self, path: Path, chunk_id: int) -> tuple[int, ...]:
        """Read one chunk and decode its varint token ids."""
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            entries = self._read_chunk_table_fd(fd, header)
            for entry in entries:
                if entry.chunk_id == chunk_id:
                    raw = self._read_chunk_frame_fd(fd, header, entry)
                    return self._decode_chunk_tokens(entry, raw)
        raise ChunkNotFoundError(f"chunk {chunk_id} not found in {path.name}")

    def read_payload(self, path: Path) -> CapsulePayload:
        """Read and decode only the PAYLOAD section."""
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            table = self._read_chunk_table_fd(fd, header)
            return self._read_payload_fd(fd, header, table)

    def read_all(self, path: Path) -> Capsule:
        """Read the whole capsule and verify the semantic content hash."""
        with _open_fd(path) as fd:
            header = self._read_header_fd(fd)
            meta = self._read_meta_fd(fd, header)
            table = self._read_chunk_table_fd(fd, header)
            chunks: list[Chunk] = []
            for entry in table:
                raw = self._read_chunk_frame_fd(fd, header, entry)
                tokens = self._decode_chunk_tokens(entry, raw)
                try:
                    chunks.append(
                        Chunk(
                            chunk_id=entry.chunk_id,
                            token_range=entry.token_range,
                            tokens=tokens,
                        )
                    )
                except ValueError as exc:
                    raise CorruptDataError(f"invalid chunk {entry.chunk_id}: {exc}") from exc
            payload = self._read_payload_fd(fd, header, table)
        try:
            capsule = Capsule(
                capsule_id=meta.capsule_id,
                timestamp=meta.timestamp,
                session_id=meta.session_id,
                seq=meta.seq,
                tokenizer_id=meta.tokenizer_id,
                model_id=meta.model_id,
                nsi_version=meta.nsi_version,
                payload=payload,
                chunks=tuple(chunks),
                outcome=meta.outcome,
                content_status=meta.content_status,
                summary=meta.summary,
                provenance_edges=meta.provenance_edges,
                adapter_ids=meta.adapter_ids,
                agent_id=meta.agent_id,
                cache_status=CacheStatus.EVICTED,
                llm_model=meta.llm_model,
                tokenizer_backend=meta.tokenizer_backend,
            )
        except ValueError as exc:
            raise CorruptDataError(f"invalid capsule content: {exc}") from exc
        if capsule.content_hash != meta.content_hash:
            raise CorruptDataError("content_hash mismatch between META and capsule content")
        return capsule
