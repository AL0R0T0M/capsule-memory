"""Binary layout of a capsule file and the fixed 40-byte header.

File layout (little-endian)::

    HEADER (40 bytes, "<4sBBBBIII20x")
    META_FRAME        zstd(msgpack(CapsuleMeta))             -- compressed_len bytes
    CHUNK_TABLE       u32 count + count * CHUNK_ENTRY (36 B), ordered by token_start
    PAYLOAD_FRAME     u32 comp_len, u32 uncompressed_len, u32 crc32, zstd(msgpack(payload))
    CHUNK_DATA        one zstd frame per chunk, addressed by absolute data_offset

Integrity is checked per section: the header carries CRC32 of the compressed META frame,
each chunk entry carries CRC32 of the compressed chunk frame, and PAYLOAD_FRAME carries its
own CRC32. The whole file is intentionally not checksummed, so that reading a single chunk
does not require touching the rest of the file.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

MAGIC = b"CPSL"
VERSION = 1

COMP_ZSTD_DICT = 0x01
COMP_ZSTD_PLAIN = 0x02
SUPPORTED_COMP_IDS = frozenset({COMP_ZSTD_DICT, COMP_ZSTD_PLAIN})

ENC_ID_NONE = 0x00
FLAGS_NONE = 0x00

HEADER_STRUCT = struct.Struct("<4sBBBBIII20x")
HEADER_SIZE = HEADER_STRUCT.size

CHUNK_COUNT_STRUCT = struct.Struct("<I")
# chunk_id, token_start, token_end, data_offset, comp_len, uncompressed_len, checksum,
# kv_ref_len (always 0 in Phases 1-2)
CHUNK_ENTRY_STRUCT = struct.Struct("<IIIQIIII")
CHUNK_ENTRY_SIZE = CHUNK_ENTRY_STRUCT.size

# compressed_len, uncompressed_len, checksum
PAYLOAD_FRAME_STRUCT = struct.Struct("<III")
PAYLOAD_FRAME_SIZE = PAYLOAD_FRAME_STRUCT.size

MAX_CHUNKS = 1_000_000


class FormatError(Exception):
    """Base class for all capsule format errors."""


class BadMagicError(FormatError):
    """The file does not start with the capsule magic."""


class UnsupportedVersionError(FormatError):
    """The capsule format version is not supported."""


class UnsupportedCodecError(FormatError):
    """The compression id is not supported."""


class UnsupportedFeatureError(FormatError):
    """A reserved feature (encryption, flags, KV checkpoints) is non-default."""


class ChecksumMismatchError(FormatError):
    """CRC32 of a compressed section does not match the stored value."""


class TruncatedFileError(FormatError):
    """The file is shorter than the structures declare."""


class CorruptDataError(FormatError):
    """A section is malformed (bad msgpack, bad varint, bad lengths, ...)."""


class ChunkNotFoundError(FormatError):
    """No chunk with the requested chunk_id exists in the capsule."""


class DictionaryError(FormatError):
    """A zstd dictionary is required but missing, or the provided dictionary is invalid."""


def crc32(data: bytes) -> int:
    """Unsigned CRC32 (stdlib ``zlib.crc32``)."""
    return zlib.crc32(data) & 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class Header:
    """Parsed capsule header. All lengths refer to the META frame only."""

    version: int
    comp_id: int
    enc_id: int
    flags: int
    uncompressed_len: int
    compressed_len: int
    checksum: int

    def validate(self) -> None:
        """Validate field values; raises a specific :class:`FormatError` subclass."""
        if self.version != VERSION:
            raise UnsupportedVersionError(
                f"unsupported capsule version {self.version} (expected {VERSION})"
            )
        if self.comp_id not in SUPPORTED_COMP_IDS:
            raise UnsupportedCodecError(f"unsupported comp_id 0x{self.comp_id:02x}")
        if self.enc_id != ENC_ID_NONE:
            raise UnsupportedFeatureError(
                f"encryption is not supported in Phase 1 (enc_id=0x{self.enc_id:02x})"
            )
        if self.flags != FLAGS_NONE:
            raise UnsupportedFeatureError(
                f"reserved header flags must be 0 (got 0x{self.flags:02x})"
            )
        if self.uncompressed_len == 0 or self.compressed_len == 0:
            raise CorruptDataError("META frame lengths must be positive")

    def pack(self) -> bytes:
        """Serialize to exactly 40 bytes."""
        self.validate()
        return HEADER_STRUCT.pack(
            MAGIC,
            self.version,
            self.comp_id,
            self.enc_id,
            self.flags,
            self.uncompressed_len,
            self.compressed_len,
            self.checksum,
        )

    @classmethod
    def unpack(cls, data: bytes) -> Header:
        """Parse and validate a 40-byte header."""
        if len(data) < HEADER_SIZE:
            raise TruncatedFileError(f"header truncated: {len(data)} of {HEADER_SIZE} bytes")
        if len(data) > HEADER_SIZE:
            raise FormatError(f"header must be exactly {HEADER_SIZE} bytes, got {len(data)}")
        (
            magic,
            version,
            comp_id,
            enc_id,
            flags,
            uncompressed_len,
            compressed_len,
            checksum,
        ) = HEADER_STRUCT.unpack(data)
        if magic != MAGIC:
            raise BadMagicError(f"bad magic {magic!r} (expected {MAGIC!r})")
        header = cls(
            version=version,
            comp_id=comp_id,
            enc_id=enc_id,
            flags=flags,
            uncompressed_len=uncompressed_len,
            compressed_len=compressed_len,
            checksum=checksum,
        )
        header.validate()
        return header
