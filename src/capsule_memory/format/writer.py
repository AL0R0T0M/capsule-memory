"""CapsuleWriter: serialize -> zstd (optional trained dictionary) -> atomic file write."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from capsule_memory.core.capsule import Capsule
from capsule_memory.format.codec import (
    compress,
    encode_meta,
    encode_payload,
    encode_tokens,
    make_zdict,
)
from capsule_memory.format.header import (
    CHUNK_COUNT_STRUCT,
    CHUNK_ENTRY_SIZE,
    CHUNK_ENTRY_STRUCT,
    COMP_ZSTD_DICT,
    COMP_ZSTD_PLAIN,
    ENC_ID_NONE,
    FLAGS_NONE,
    HEADER_SIZE,
    MAX_CHUNKS,
    PAYLOAD_FRAME_STRUCT,
    VERSION,
    DictionaryError,
    FormatError,
    Header,
    UnsupportedFeatureError,
    crc32,
)

_U32_MAX = 2**32 - 1


def _u32(value: int, name: str) -> int:
    if not 0 <= value <= _U32_MAX:
        raise FormatError(f"{name} does not fit into u32: {value}")
    return value


def atomic_write_bytes(path: Path, blob: bytes) -> None:
    """Write ``blob`` atomically: temp file in the target directory, fsync, os.replace.

    Shared by :class:`CapsuleWriter` and :class:`capsule_memory.format.adapter.AdapterWriter`,
    so a reader never observes a half-written artifact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class CapsuleWriter:
    """Writes capsules to disk. ``dictionary=None`` selects comp_id 0x02 (plain zstd)."""

    def __init__(self, dictionary: bytes | None = None, *, level: int = 3) -> None:
        if dictionary is not None:
            make_zdict(dictionary)  # fail early on an invalid dictionary
        self._dictionary = dictionary
        self._level = level

    @classmethod
    def from_dict_path(cls, path: Path | None, *, level: int = 3) -> CapsuleWriter:
        """Create a writer from a dictionary file path.

        ``None`` means "no dictionary" (comp_id 0x02). A configured but missing dictionary
        is an error: no silent degradation.
        """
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

    def write(self, capsule: Capsule, path: Path) -> None:
        """Serialize ``capsule`` and atomically write it to ``path``."""
        for chunk in capsule.chunks:
            if chunk.kv_checkpoint_ref is not None:
                raise UnsupportedFeatureError(
                    "kv_checkpoint_ref is reserved for Phase 4 and must be None"
                )
        count = len(capsule.chunks)
        if count > MAX_CHUNKS:
            raise FormatError(f"too many chunks: {count} > {MAX_CHUNKS}")

        meta_raw = encode_meta(capsule.to_meta())
        meta_frame = compress(meta_raw, dictionary=self._dictionary, level=self._level)

        payload_raw = encode_payload(capsule.payload)
        payload_body = compress(payload_raw, dictionary=self._dictionary, level=self._level)
        payload_frame = (
            PAYLOAD_FRAME_STRUCT.pack(
                _u32(len(payload_body), "payload compressed_len"),
                _u32(len(payload_raw), "payload uncompressed_len"),
                crc32(payload_body),
            )
            + payload_body
        )

        ordered = sorted(
            capsule.chunks, key=lambda item: (item.token_range.start, item.token_range.end)
        )
        table_size = CHUNK_COUNT_STRUCT.size + count * CHUNK_ENTRY_SIZE
        offset = HEADER_SIZE + len(meta_frame) + table_size + len(payload_frame)

        entries = bytearray()
        chunk_frames: list[bytes] = []
        for chunk in ordered:
            raw = encode_tokens(chunk.tokens)
            frame = compress(raw, dictionary=self._dictionary, level=self._level)
            entry = CHUNK_ENTRY_STRUCT.pack(
                _u32(chunk.chunk_id, "chunk_id"),
                _u32(chunk.token_range.start, "token_start"),
                _u32(chunk.token_range.end, "token_end"),
                offset,
                _u32(len(frame), "chunk compressed_len"),
                _u32(len(raw), "chunk uncompressed_len"),
                crc32(frame),
                0,  # kv_ref_len: kv_checkpoint_ref is always null in Phases 1-2
            )
            entries += entry
            chunk_frames.append(frame)
            offset += len(frame)

        header = Header(
            version=VERSION,
            comp_id=self.comp_id,
            enc_id=ENC_ID_NONE,
            flags=FLAGS_NONE,
            uncompressed_len=_u32(len(meta_raw), "meta uncompressed_len"),
            compressed_len=_u32(len(meta_frame), "meta compressed_len"),
            checksum=crc32(meta_frame),
        )
        blob = b"".join(
            [
                header.pack(),
                meta_frame,
                CHUNK_COUNT_STRUCT.pack(count),
                bytes(entries),
                payload_frame,
                *chunk_frames,
            ]
        )
        atomic_write_bytes(path, blob)
