"""Unit + property tests for the binary capsule format."""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import msgpack
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from capsule_memory.core.capsule import (
    Capsule,
    CapsuleMeta,
    CapsulePayload,
    ProvenanceEdge,
    TraceEvent,
    uuid7,
)
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format import codec
from capsule_memory.format.header import (
    CHUNK_ENTRY_SIZE,
    CHUNK_ENTRY_STRUCT,
    COMP_ZSTD_DICT,
    COMP_ZSTD_PLAIN,
    HEADER_SIZE,
    HEADER_STRUCT,
    PAYLOAD_FRAME_SIZE,
    PAYLOAD_FRAME_STRUCT,
    BadMagicError,
    ChecksumMismatchError,
    ChunkNotFoundError,
    CorruptDataError,
    DictionaryError,
    FormatError,
    Header,
    TruncatedFileError,
    UnsupportedCodecError,
    UnsupportedFeatureError,
    UnsupportedVersionError,
    crc32,
)
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter

DICT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "zstd.dict"
HYPOTHESIS_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@pytest.fixture(scope="module")
def dict_bytes() -> bytes:
    assert DICT_PATH.exists(), "run `uv run python scripts/train_zstd_dict.py` first"
    return DICT_PATH.read_bytes()


@pytest.fixture(params=[False, True], ids=["plain", "dict"])
def writer_reader(
    request: pytest.FixtureRequest, dict_bytes: bytes
) -> tuple[CapsuleWriter, CapsuleReader]:
    dictionary = dict_bytes if request.param else None
    return CapsuleWriter(dictionary), CapsuleReader(dictionary)


# --- hypothesis strategies --------------------------------------------------------------

_NONEMPTY_ID = st.from_regex(r"[a-z0-9-]{1,20}", fullmatch=True)
_UUID7 = st.builds(uuid7, timestamp_ms=st.integers(min_value=0, max_value=2**48 - 1))
_TIMESTAMPS = st.datetimes(
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2035, 1, 1),
    timezones=st.sampled_from(
        [UTC, timezone(timedelta(hours=3)), timezone(timedelta(hours=-5))]
    ),
)


@st.composite
def token_ranges(draw: st.DrawFn) -> TokenRange:
    start = draw(st.integers(min_value=0, max_value=500))
    length = draw(st.integers(min_value=0, max_value=40))
    return TokenRange(start, start + length)


@st.composite
def chunk_lists(draw: st.DrawFn) -> tuple[Chunk, ...]:
    count = draw(st.integers(min_value=0, max_value=5))
    chunk_ids = draw(
        st.lists(
            st.integers(min_value=0, max_value=2**31),
            min_size=count,
            max_size=count,
            unique=True,
        )
    )
    chunks: list[Chunk] = []
    offset = 0
    for index in range(count):
        tokens = draw(st.lists(st.integers(min_value=0, max_value=2**32 - 1), max_size=20))
        chunks.append(
            Chunk(
                chunk_id=chunk_ids[index],
                token_range=TokenRange(offset, offset + len(tokens)),
                tokens=tuple(tokens),
            )
        )
        offset += len(tokens)
    return tuple(chunks)


_TRACE_EVENTS = st.builds(
    TraceEvent,
    kind=st.sampled_from(["user", "tool_call", "assistant", "note"]),
    content=st.text(max_size=40),
    tool_name=st.none() | st.from_regex(r"[a-z_]{1,20}", fullmatch=True),
)
_PAYLOADS = st.builds(
    CapsulePayload,
    query=st.text(max_size=40),
    answer=st.text(max_size=40),
    trace=st.lists(_TRACE_EVENTS, max_size=4).map(tuple),
)
_PROVENANCE = st.builds(
    ProvenanceEdge,
    source_capsule_id=_UUID7,
    slice_range=token_ranges(),
    reason=st.sampled_from(["slice_extracted", "rotation_carry", "test"]),
)


@st.composite
def capsules(draw: st.DrawFn) -> Capsule:
    return Capsule(
        capsule_id=draw(_UUID7),
        timestamp=draw(_TIMESTAMPS),
        session_id=draw(_NONEMPTY_ID),
        seq=draw(st.integers(min_value=0, max_value=10**6)),
        tokenizer_id=draw(_NONEMPTY_ID),
        model_id=draw(_NONEMPTY_ID),
        nsi_version=draw(
            st.one_of(
                st.from_regex(r"[A-Za-z0-9.-]{1,12}", fullmatch=True),
                st.integers(min_value=0, max_value=10**6),
            )
        ),
        payload=draw(_PAYLOADS),
        chunks=draw(chunk_lists()),
        outcome=draw(st.sampled_from(list(Outcome))),
        content_status=draw(st.sampled_from(list(ContentStatus))),
        summary=draw(st.text(max_size=40)),
        provenance_edges=tuple(draw(st.lists(_PROVENANCE, max_size=3))),
        adapter_ids=draw(
            st.lists(_NONEMPTY_ID, max_size=3, unique=True).map(tuple)
        ),
        agent_id=draw(st.none() | _NONEMPTY_ID),
        llm_model=draw(st.none() | _NONEMPTY_ID),
    )


# --- header -----------------------------------------------------------------------------


def test_header_struct_size_is_exactly_40() -> None:
    assert HEADER_STRUCT.size == HEADER_SIZE == 40
    assert struct.calcsize("<4sBBBBIII20x") == 40
    assert CHUNK_ENTRY_STRUCT.size == CHUNK_ENTRY_SIZE == 36
    assert PAYLOAD_FRAME_STRUCT.size == PAYLOAD_FRAME_SIZE == 12


@HYPOTHESIS_SETTINGS
@given(
    comp_id=st.sampled_from([COMP_ZSTD_DICT, COMP_ZSTD_PLAIN]),
    uncompressed_len=st.integers(min_value=1, max_value=2**32 - 1),
    compressed_len=st.integers(min_value=1, max_value=2**32 - 1),
    checksum=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_header_pack_unpack_roundtrip(
    comp_id: int, uncompressed_len: int, compressed_len: int, checksum: int
) -> None:
    header = Header(
        version=1,
        comp_id=comp_id,
        enc_id=0,
        flags=0,
        uncompressed_len=uncompressed_len,
        compressed_len=compressed_len,
        checksum=checksum,
    )
    packed = header.pack()
    assert len(packed) == 40
    assert packed[20:] == b"\x00" * 20
    assert Header.unpack(packed) == header


def _valid_header_bytes() -> bytearray:
    return bytearray(
        Header(
            version=1,
            comp_id=COMP_ZSTD_PLAIN,
            enc_id=0,
            flags=0,
            uncompressed_len=10,
            compressed_len=12,
            checksum=123,
        ).pack()
    )


def test_header_unpack_length_errors() -> None:
    with pytest.raises(TruncatedFileError, match="truncated"):
        Header.unpack(bytes(39))
    with pytest.raises(FormatError, match="exactly 40"):
        Header.unpack(bytes(41))


def test_header_rejects_bad_magic() -> None:
    raw = _valid_header_bytes()
    raw[0:4] = b"XXXX"
    with pytest.raises(BadMagicError):
        Header.unpack(bytes(raw))


def test_header_rejects_unknown_version_comp_enc_flags() -> None:
    raw = _valid_header_bytes()
    raw[4] = 2
    with pytest.raises(UnsupportedVersionError, match="version 2"):
        Header.unpack(bytes(raw))

    raw = _valid_header_bytes()
    raw[5] = 0x7F
    with pytest.raises(UnsupportedCodecError, match="0x7f"):
        Header.unpack(bytes(raw))

    raw = _valid_header_bytes()
    raw[6] = 0x01
    with pytest.raises(UnsupportedFeatureError, match="enc_id"):
        Header.unpack(bytes(raw))

    raw = _valid_header_bytes()
    raw[7] = 0x01
    with pytest.raises(UnsupportedFeatureError, match="flags"):
        Header.unpack(bytes(raw))


@pytest.mark.parametrize("field_offset", [8, 12])
def test_header_rejects_zero_meta_lengths(field_offset: int) -> None:
    raw = _valid_header_bytes()
    raw[field_offset : field_offset + 4] = b"\x00\x00\x00\x00"
    with pytest.raises(CorruptDataError, match="positive"):
        Header.unpack(bytes(raw))


def test_header_pack_validates() -> None:
    bad = Header(
        version=99,
        comp_id=COMP_ZSTD_PLAIN,
        enc_id=0,
        flags=0,
        uncompressed_len=1,
        compressed_len=1,
        checksum=0,
    )
    with pytest.raises(UnsupportedVersionError):
        bad.pack()


# --- writer / reader roundtrip (hypothesis) ---------------------------------------------


@pytest.mark.parametrize("use_dict", [False, True], ids=["plain", "dict"])
@HYPOTHESIS_SETTINGS
@given(capsule=capsules())
def test_roundtrip_writer_reader(
    capsule: Capsule, use_dict: bool, dict_bytes: bytes, tmp_path: Path
) -> None:
    dictionary = dict_bytes if use_dict else None
    writer = CapsuleWriter(dictionary)
    reader = CapsuleReader(dictionary)
    path = tmp_path / "capsule.bin"
    writer.write(capsule, path)

    header = reader.read_header(path)
    assert header.version == 1
    assert header.comp_id == (COMP_ZSTD_DICT if use_dict else COMP_ZSTD_PLAIN)
    assert header.enc_id == 0
    assert header.flags == 0
    assert header.uncompressed_len > 0
    assert header.compressed_len > 0
    raw = path.read_bytes()
    meta_frame = raw[HEADER_SIZE : HEADER_SIZE + header.compressed_len]
    assert crc32(meta_frame) == header.checksum

    assert reader.read_meta(path) == capsule.to_meta()
    assert reader.read_payload(path) == capsule.payload
    assert reader.read_all(path) == capsule

    table = reader.read_chunk_table(path)
    assert [entry.chunk_id for entry in table] == [chunk.chunk_id for chunk in capsule.chunks]
    for entry, chunk in zip(table, capsule.chunks, strict=True):
        assert entry.token_range == chunk.token_range
        assert reader.read_chunk(path, entry.chunk_id) == codec.encode_tokens(chunk.tokens)
        assert reader.read_chunk_tokens(path, entry.chunk_id) == chunk.tokens


def test_file_layout_order_and_offsets(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    capsule = capsule_factory()
    path = tmp_path / "layout.capsule"
    writer.write(capsule, path)
    raw = path.read_bytes()
    header = reader.read_header(path)

    table_offset = HEADER_SIZE + header.compressed_len
    (count,) = struct.unpack_from("<I", raw, table_offset)
    assert count == 2
    entries_offset = table_offset + 4
    payload_offset = entries_offset + count * CHUNK_ENTRY_SIZE
    comp_len, uncomp_len, checksum = PAYLOAD_FRAME_STRUCT.unpack_from(raw, payload_offset)
    body = raw[payload_offset + PAYLOAD_FRAME_SIZE : payload_offset + PAYLOAD_FRAME_SIZE + comp_len]
    assert crc32(body) == checksum
    assert uncomp_len > 0

    expected_offset = payload_offset + PAYLOAD_FRAME_SIZE + comp_len
    for index in range(count):
        entry = CHUNK_ENTRY_STRUCT.unpack_from(raw, entries_offset + index * CHUNK_ENTRY_SIZE)
        assert entry[3] == expected_offset  # data_offset is absolute and contiguous
        expected_offset += entry[4]
    assert expected_offset == len(raw)


# --- partial read guarantees ------------------------------------------------------------


def test_read_chunk_ignores_corrupted_other_sections(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    capsule = capsule_factory(
        chunks=(
            Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(10, 20)),
            Chunk(chunk_id=1, token_range=TokenRange(2, 5), tokens=(30, 40_000, 5)),
            Chunk(chunk_id=2, token_range=TokenRange(5, 6), tokens=(7,)),
        )
    )
    path = tmp_path / "partial.capsule"
    writer.write(capsule, path)
    header = reader.read_header(path)
    table = reader.read_chunk_table(path)
    raw = bytearray(path.read_bytes())

    table_offset = HEADER_SIZE + header.compressed_len
    payload_offset = table_offset + 4 + len(table) * CHUNK_ENTRY_SIZE
    raw[HEADER_SIZE + 1] ^= 0xFF  # corrupt META frame
    raw[payload_offset + PAYLOAD_FRAME_SIZE + 1] ^= 0xFF  # corrupt PAYLOAD frame body
    raw[table[0].data_offset + 1] ^= 0xFF  # corrupt chunk 0
    raw[table[2].data_offset + 1] ^= 0xFF  # corrupt chunk 2
    path.write_bytes(bytes(raw))

    # Header and an untouched chunk are still readable: no other section was touched.
    assert reader.read_header(path) == header
    assert reader.read_chunk(path, 1) == codec.encode_tokens((30, 40_000, 5))
    assert reader.read_chunk_tokens(path, 1) == (30, 40_000, 5)
    assert reader.read_chunk_table(path) == table

    with pytest.raises(ChecksumMismatchError, match="META"):
        reader.read_meta(path)
    with pytest.raises(ChecksumMismatchError, match="PAYLOAD"):
        reader.read_payload(path)
    for bad_id in (0, 2):
        with pytest.raises(ChecksumMismatchError, match=f"chunk {bad_id}"):
            reader.read_chunk(path, bad_id)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)


@pytest.mark.parametrize("target", ["meta", "payload", "chunk", "header_checksum"])
def test_corrupted_checksum_is_detected(
    target: str,
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    capsule = capsule_factory()
    path = tmp_path / f"crc-{target}.capsule"
    writer.write(capsule, path)
    header = reader.read_header(path)
    table = reader.read_chunk_table(path)
    raw = bytearray(path.read_bytes())
    table_offset = HEADER_SIZE + header.compressed_len
    payload_offset = table_offset + 4 + len(table) * CHUNK_ENTRY_SIZE

    if target == "meta":
        raw[HEADER_SIZE + 2] ^= 0xFF
    elif target == "payload":
        raw[payload_offset + PAYLOAD_FRAME_SIZE + 2] ^= 0xFF
    elif target == "chunk":
        raw[table[1].data_offset + 2] ^= 0xFF
    else:
        raw[16] ^= 0xFF  # header.checksum field
    path.write_bytes(bytes(raw))

    if target in ("meta", "header_checksum"):
        with pytest.raises(ChecksumMismatchError, match="META"):
            reader.read_meta(path)
    elif target == "payload":
        with pytest.raises(ChecksumMismatchError, match="PAYLOAD"):
            reader.read_payload(path)
    else:
        with pytest.raises(ChecksumMismatchError, match="chunk 1"):
            reader.read_chunk_tokens(path, 1)
    with pytest.raises(FormatError):
        reader.read_all(path)


@pytest.mark.parametrize(
    ("offset", "value", "error"),
    [
        (0, b"CAPS", BadMagicError),
        (4, 0x02, UnsupportedVersionError),
        (5, 0x7F, UnsupportedCodecError),
        (6, 0x01, UnsupportedFeatureError),
        (7, 0x01, UnsupportedFeatureError),
    ],
)
def test_every_read_rejects_bad_header_fields(
    offset: int,
    value: int | bytes,
    error: type[FormatError],
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    path = tmp_path / "bad-header.capsule"
    writer.write(capsule_factory(), path)
    raw = bytearray(path.read_bytes())
    if isinstance(value, bytes):
        raw[offset : offset + len(value)] = value
    else:
        raw[offset] = value
    path.write_bytes(bytes(raw))

    with pytest.raises(error):
        reader.read_header(path)
    with pytest.raises(error):
        reader.read_meta(path)
    with pytest.raises(error):
        reader.read_chunk_table(path)
    with pytest.raises(error):
        reader.read_payload(path)
    with pytest.raises(error):
        reader.read_chunk(path, 0)
    with pytest.raises(error):
        reader.read_all(path)


def test_truncated_file_at_any_section_boundary(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    capsule = capsule_factory(
        chunks=(
            Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),
            Chunk(chunk_id=1, token_range=TokenRange(2, 4), tokens=(3, 4)),
        )
    )
    good = tmp_path / "good.capsule"
    writer.write(capsule, good)
    full = good.read_bytes()
    header = reader.read_header(good)
    table = reader.read_chunk_table(good)
    table_offset = HEADER_SIZE + header.compressed_len
    payload_offset = table_offset + 4 + len(table) * CHUNK_ENTRY_SIZE
    cut_points = sorted(
        {
            0,
            10,
            HEADER_SIZE - 1,
            HEADER_SIZE,
            HEADER_SIZE + 1,
            table_offset - 1,
            table_offset,
            table_offset + 2,
            payload_offset - 1,
            payload_offset,
            payload_offset + PAYLOAD_FRAME_SIZE - 1,
            payload_offset + PAYLOAD_FRAME_SIZE,
            table[-1].data_offset,
            table[-1].data_offset + 1,
            len(full) - 1,
        }
    )
    for cut in cut_points:
        assert len(full) > cut >= 0
        truncated = tmp_path / f"cut-{cut}.capsule"
        truncated.write_bytes(full[:cut])
        with pytest.raises(FormatError):
            reader.read_all(truncated)


# --- dictionary handling ----------------------------------------------------------------


def test_dict_capsule_requires_dictionary_in_reader(
    dict_bytes: bytes, capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    path = tmp_path / "with-dict.capsule"
    CapsuleWriter(dict_bytes).write(capsule_factory(), path)
    plain_reader = CapsuleReader(None)

    # Header/table do not need the dictionary; any decompression does.
    assert plain_reader.read_header(path).comp_id == COMP_ZSTD_DICT
    assert len(plain_reader.read_chunk_table(path)) == 2
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_meta(path)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_chunk(path, 0)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_payload(path)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_all(path)
    assert dict_bytes


def test_plain_capsule_is_readable_with_dictionary_configured(
    dict_bytes: bytes, capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    path = tmp_path / "plain.capsule"
    capsule = capsule_factory()
    CapsuleWriter(None).write(capsule, path)
    reader = CapsuleReader(dict_bytes)
    assert reader.read_header(path).comp_id == COMP_ZSTD_PLAIN
    assert reader.read_all(path) == capsule


def test_from_dict_path_and_bad_dictionaries(
    dict_bytes: bytes, capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    writer = CapsuleWriter.from_dict_path(DICT_PATH)
    reader = CapsuleReader.from_dict_path(DICT_PATH)
    path = tmp_path / "from-dict.capsule"
    writer.write(capsule_factory(), path)
    assert reader.read_header(path).comp_id == COMP_ZSTD_DICT

    plain_path = tmp_path / "plain.capsule"
    CapsuleWriter.from_dict_path(None).write(capsule_factory(), plain_path)
    assert CapsuleReader.from_dict_path(None).read_header(plain_path).comp_id == COMP_ZSTD_PLAIN

    missing = tmp_path / "nope.dict"
    with pytest.raises(DictionaryError, match="not found"):
        CapsuleWriter.from_dict_path(missing)
    with pytest.raises(DictionaryError, match="not found"):
        CapsuleReader.from_dict_path(missing)

    with pytest.raises(DictionaryError):
        CapsuleWriter(b"")
    with pytest.raises(DictionaryError):
        CapsuleWriter(b"definitely not a zstd dictionary")
    with pytest.raises(DictionaryError):
        CapsuleReader(b"definitely not a zstd dictionary")
    assert dict_bytes


# --- misc writer / reader behaviour -----------------------------------------------------


def test_empty_capsule_and_empty_chunks_roundtrip(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader

    empty = capsule_factory(chunks=(), payload=CapsulePayload(query="", answer=""))
    path = tmp_path / "empty.capsule"
    writer.write(empty, path)
    assert reader.read_chunk_table(path) == ()
    assert reader.read_all(path) == empty
    with pytest.raises(ChunkNotFoundError):
        reader.read_chunk(path, 0)
    with pytest.raises(ChunkNotFoundError):
        reader.read_chunk_tokens(path, 0)

    with_empty_chunks = capsule_factory(
        chunks=(
            Chunk(chunk_id=5, token_range=TokenRange(0, 0), tokens=()),
            Chunk(chunk_id=9, token_range=TokenRange(0, 2), tokens=(0, 2**32 - 1)),
            Chunk(chunk_id=11, token_range=TokenRange(2, 2), tokens=()),
        )
    )
    path2 = tmp_path / "empty-chunks.capsule"
    writer.write(with_empty_chunks, path2)
    assert reader.read_all(path2) == with_empty_chunks
    assert reader.read_chunk(path2, 5) == b""
    assert reader.read_chunk_tokens(path2, 5) == ()
    assert reader.read_chunk_tokens(path2, 9) == (0, 2**32 - 1)
    assert reader.read_chunk_tokens(path2, 11) == ()
    with pytest.raises(ChunkNotFoundError):
        reader.read_chunk(path2, 6)


def test_kv_checkpoint_ref_is_rejected_in_phase1(
    capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    capsule = capsule_factory(
        chunks=(
            Chunk(
                chunk_id=0,
                token_range=TokenRange(0, 1),
                tokens=(1,),
                kv_checkpoint_ref=b"\x01\x02",
            ),
        )
    )
    path = tmp_path / "kv.capsule"
    with pytest.raises(UnsupportedFeatureError, match="kv_checkpoint_ref"):
        CapsuleWriter(None).write(capsule, path)
    assert not path.exists()


def test_atomic_overwrite_leaves_no_temp_files(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> None:
    writer, reader = writer_reader
    path = tmp_path / "nested" / "dir" / "capsule.bin"
    first = capsule_factory()
    second = capsule_factory(seq=5)
    writer.write(first, path)
    assert reader.read_all(path) == first
    writer.write(second, path)
    assert reader.read_all(path) == second
    assert [p.name for p in path.parent.iterdir()] == ["capsule.bin"]


def test_read_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CapsuleReader(None).read_header(tmp_path / "missing.capsule")


def test_read_all_detects_content_hash_mismatch(
    writer_reader: tuple[CapsuleWriter, CapsuleReader],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer, reader = writer_reader
    capsule = capsule_factory()
    forged_meta = replace(capsule.to_meta(), content_hash="0" * 64)
    path = tmp_path / "forged.capsule"
    with monkeypatch.context() as patch:
        patch.setattr(Capsule, "to_meta", lambda self: forged_meta)
        writer.write(capsule, path)
    assert reader.read_meta(path) == forged_meta
    with pytest.raises(CorruptDataError, match="content_hash mismatch"):
        reader.read_all(path)


# --- varint codec -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tokens", "encoded"),
    [
        ((), b""),
        ((0,), b"\x00"),
        ((127,), b"\x7f"),
        ((128,), b"\x80\x01"),
        ((300,), b"\xac\x02"),
        ((2**32 - 1,), b"\xff\xff\xff\xff\x0f"),
        ((0, 1, 127, 128), b"\x00\x01\x7f\x80\x01"),
    ],
)
def test_varint_known_encodings(tokens: tuple[int, ...], encoded: bytes) -> None:
    assert codec.encode_tokens(tokens) == encoded
    assert codec.decode_tokens(encoded) == tokens


@HYPOTHESIS_SETTINGS
@given(
    first=st.lists(st.integers(min_value=0, max_value=2**64 - 1), max_size=30),
    second=st.lists(st.integers(min_value=0, max_value=2**64 - 1), max_size=30),
)
def test_varint_roundtrip_and_concatenation(first: list[int], second: list[int]) -> None:
    encoded_first = codec.encode_tokens(first)
    encoded_second = codec.encode_tokens(second)
    assert codec.decode_tokens(encoded_first) == tuple(first)
    assert codec.decode_tokens(encoded_first + encoded_second) == tuple(first) + tuple(second)


@pytest.mark.parametrize(
    "data",
    [
        b"\x80",  # 1-byte truncated
        b"\xac",  # truncated multi-byte
        b"\x80" * 10 + b"\x00",  # too long: shift exceeds 63
        b"\xff" * 9 + b"\x7f",  # overflows u64
    ],
)
def test_varint_decode_rejects_malformed(data: bytes) -> None:
    with pytest.raises(CorruptDataError):
        codec.decode_tokens(data)


@pytest.mark.parametrize("token", [-1, 2**64, True, 1.5, "1"])
def test_varint_encode_rejects_bad_tokens(token: Any) -> None:
    with pytest.raises(ValueError):
        codec.encode_tokens((token,))


# --- msgpack meta / payload codecs ------------------------------------------------------


def test_meta_codec_roundtrip(capsule_factory: Callable[..., Capsule]) -> None:
    meta = capsule_factory(
        nsi_version=7,
        provenance_edges=(ProvenanceEdge(source_capsule_id=uuid7(), slice_range=TokenRange(1, 4)),),
    ).to_meta()
    assert codec.decode_meta(codec.encode_meta(meta)) == meta


def test_meta_codec_rejects_malformed_documents(capsule_factory: Callable[..., Capsule]) -> None:
    base_doc: dict[str, Any] = msgpack.unpackb(
        codec.encode_meta(capsule_factory().to_meta()), raw=False
    )

    with pytest.raises(CorruptDataError):
        codec.decode_meta(b"\xc1")  # reserved msgpack byte
    with pytest.raises(CorruptDataError, match="map"):
        codec.decode_meta(msgpack.packb([1, 2, 3]))
    with pytest.raises(CorruptDataError):
        codec.decode_meta(b"\x82\xa1a")  # truncated map

    def mutate(key: str, value: Any = None, drop: bool = False) -> bytes:
        doc = dict(base_doc)
        if drop:
            doc.pop(key)
        else:
            doc[key] = value
        return bytes(msgpack.packb(doc, use_bin_type=True))

    bad_docs = [
        mutate("capsule_id", drop=True),
        mutate("capsule_id", "not-a-uuid"),
        mutate("content_hash", "short"),
        mutate("content_hash", "A" * 64),
        mutate("timestamp", "not-a-timestamp"),
        mutate("timestamp", "2026-01-01T00:00:00"),  # naive
        mutate("session_id", ""),
        mutate("session_id", 5),
        mutate("seq", -1),
        mutate("seq", True),
        mutate("seq", "1"),
        mutate("tokenizer_id", ""),
        mutate("model_id", ""),
        mutate("nsi_version", True),
        mutate("nsi_version", 1.5),
        mutate("outcome", "maybe"),
        mutate("content_status", "gone"),
        mutate("summary", 5),
        mutate("summary", None),
        mutate("provenance_edges", "nope"),
        mutate("provenance_edges", ["nope"]),
        mutate(
            "provenance_edges",
            [{"source_capsule_id": "x", "slice_range": [0, 1], "reason": "r"}],
        ),
        mutate(
            "provenance_edges",
            [{"source_capsule_id": str(uuid7()), "slice_range": [0], "reason": "r"}],
        ),
        mutate(
            "provenance_edges",
            [{"source_capsule_id": str(uuid7()), "slice_range": [0, True], "reason": "r"}],
        ),
        mutate(
            "provenance_edges",
            [{"source_capsule_id": str(uuid7()), "slice_range": [5, 1], "reason": "r"}],
        ),
        mutate(
            "provenance_edges",
            [{"source_capsule_id": str(uuid7()), "slice_range": [0, 1], "reason": " "}],
        ),
        # Phase 3 fields: adapter_ids / agent_id
        mutate("adapter_ids", "not-a-list"),
        mutate("adapter_ids", [1, 2]),
        mutate("adapter_ids", ["a", "a"]),
        mutate("adapter_ids", [""]),
        mutate("agent_id", ""),
        mutate("agent_id", 5),
        mutate("agent_id", ["a"]),
        # 0.11.0 optional LLM model audit field
        mutate("llm_model", ""),
        mutate("llm_model", 5),
        mutate("llm_model", ["qwen2.5:1.5b-instruct"]),
    ]
    for bad in bad_docs:
        with pytest.raises(CorruptDataError):
            codec.decode_meta(bad)

    # unknown fields are ignored for forward compatibility, defaults are applied
    tolerant = dict(base_doc)
    tolerant["future_field"] = 123
    tolerant.pop("summary")
    tolerant.pop("provenance_edges")
    tolerant.pop("adapter_ids")  # Phase 2 capsules have no adapter fields
    tolerant.pop("agent_id")
    decoded_tolerant = codec.decode_meta(bytes(msgpack.packb(tolerant, use_bin_type=True)))
    assert decoded_tolerant.summary == ""
    assert decoded_tolerant.adapter_ids == ()
    assert decoded_tolerant.agent_id is None


def test_payload_codec_roundtrip_and_malformed() -> None:
    payload = CapsulePayload(
        query="вопрос",
        trace=(
            TraceEvent(kind="user", content="вопрос"),
            TraceEvent(kind="tool_call", tool_name="memory.load", content="{}"),
            TraceEvent(kind="assistant", content="ответ"),
        ),
        answer="ответ",
    )
    assert codec.decode_payload(codec.encode_payload(payload)) == payload

    with pytest.raises(CorruptDataError):
        codec.decode_payload(b"\xc1")
    with pytest.raises(CorruptDataError, match="map"):
        codec.decode_payload(msgpack.packb([1]))
    bad_docs: list[dict[str, Any]] = [
        {"answer": "a"},
        {"query": "q"},
        {"query": 1, "answer": "a"},
        {"query": "q", "answer": None},
        {"query": "q", "answer": "a", "trace": "nope"},
        {"query": "q", "answer": "a", "trace": ["nope"]},
        {"query": "q", "answer": "a", "trace": [{"content": "x"}]},
        {"query": "q", "answer": "a", "trace": [{"kind": "user", "content": 1}]},
        {"query": "q", "answer": "a", "trace": [{"kind": "user", "tool_name": 1}]},
        {"query": "q", "answer": "a", "trace": [{"kind": " ", "content": "x"}]},
    ]
    for doc in bad_docs:
        with pytest.raises(CorruptDataError):
            codec.decode_payload(bytes(msgpack.packb(doc, use_bin_type=True)))

    tolerant = codec.decode_payload(
        bytes(msgpack.packb({"query": "q", "answer": "a", "extra": 1}, use_bin_type=True))
    )
    assert tolerant.trace == ()


def test_compress_decompress_roundtrip_with_and_without_dictionary(dict_bytes: bytes) -> None:
    data = "капсула память срез буфер " * 20
    raw = data.encode("utf-8")
    for dictionary in (None, dict_bytes):
        frame = codec.compress(raw, dictionary=dictionary)
        assert codec.decompress(frame, dictionary=dictionary, expected_len=len(raw)) == raw
        with pytest.raises(CorruptDataError, match="does not match"):
            codec.decompress(frame, dictionary=dictionary, expected_len=len(raw) + 1)
    with pytest.raises(CorruptDataError):
        codec.decompress(b"not a zstd frame", dictionary=None, expected_len=10)
    dict_frame = codec.compress(raw, dictionary=dict_bytes)
    with pytest.raises(CorruptDataError):
        codec.decompress(dict_frame, dictionary=None, expected_len=len(raw))
    with pytest.raises(CorruptDataError, match="negative"):
        codec.decompress(b"", dictionary=None, expected_len=-1)
    assert codec.decompress(codec.compress(b""), dictionary=None, expected_len=0) == b""


def test_encode_helpers_wrap_packer_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> bytes:
        raise TypeError("cannot pack")

    monkeypatch.setattr(codec.msgpack, "packb", boom)
    with pytest.raises(FormatError, match="cannot encode payload"):
        codec.encode_payload(CapsulePayload(query="q"))
    meta = CapsuleMeta(
        capsule_id=uuid7(),
        content_hash="0" * 64,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        session_id="s",
        seq=0,
        tokenizer_id="t",
        model_id="m",
        nsi_version=1,
    )
    with pytest.raises(FormatError, match="cannot encode meta"):
        codec.encode_meta(meta)
