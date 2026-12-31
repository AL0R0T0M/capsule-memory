"""Unit + property tests for the ADPT binary adapter format (format/adapter.py)."""

from __future__ import annotations

import struct
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import msgpack
import pytest
import zstandard as zstd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from capsule_memory.core.adapter import (
    Adapter,
    AdapterDtype,
    make_adapter,
    pack_matrix,
    uuid7,
)
from capsule_memory.format import adapter as adapter_format
from capsule_memory.format.adapter import (
    ADAPTER_CHUNK_A,
    ADAPTER_CHUNK_B,
    ADAPTER_CHUNK_COUNT_STRUCT,
    ADAPTER_CHUNK_ENTRY_SIZE,
    ADAPTER_CHUNK_ENTRY_STRUCT,
    ADAPTER_HEADER_SIZE,
    ADAPTER_HEADER_STRUCT,
    ADAPTER_MAGIC,
    ADAPTER_VERSION,
    MAX_ADAPTER_CHUNKS,
    AdapterChunkEntry,
    AdapterHeader,
    AdapterReader,
    AdapterWriter,
    decode_adapter_meta,
    encode_adapter_meta,
)
from capsule_memory.format.header import (
    COMP_ZSTD_DICT,
    COMP_ZSTD_PLAIN,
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

DICT_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "zstd.dict"
HYPOTHESIS_SETTINGS = settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def dict_bytes() -> bytes:
    assert DICT_PATH.exists(), "run `uv run python scripts/train_zstd_dict.py` first"
    return DICT_PATH.read_bytes()


# --- hypothesis strategies ---------------------------------------------------------------

_NAME = st.from_regex(r"[a-z][a-z0-9-]{0,15}", fullmatch=True)
_MODULES = st.lists(
    st.sampled_from(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]),
    min_size=1,
    max_size=3,
    unique=True,
)
_AGENTS = st.lists(
    st.from_regex(r"[a-z][a-z0-9-]{0,10}", fullmatch=True), max_size=2, unique=True
)
_CREATED = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2035, 1, 1),
    timezones=st.sampled_from([UTC, timezone(timedelta(hours=3))]),
)
_UUID7 = st.builds(uuid7, timestamp_ms=st.integers(min_value=0, max_value=2**48 - 1))


@st.composite
def adapters(draw: st.DrawFn) -> Adapter:
    return make_adapter(
        name=draw(_NAME),
        role=draw(_NAME),
        rank=draw(st.integers(min_value=1, max_value=4)),
        alpha=draw(st.sampled_from([0.5, 1.0, 4.0, 8.0, 16.0])),
        d_model=draw(st.integers(min_value=1, max_value=6)),
        target_modules=tuple(draw(_MODULES)),
        dtype=draw(st.sampled_from(list(AdapterDtype))),
        created_at=draw(_CREATED),
        agent_ids=draw(_AGENTS),
        nsi_version=draw(st.integers(min_value=1, max_value=50)),
        adapter_id=draw(_UUID7),
    )


def _sample_adapter(**overrides: Any) -> Adapter:
    params: dict[str, Any] = {
        "name": "code-helper",
        "role": "code-assistant",
        "rank": 2,
        "alpha": 4.0,
        "d_model": 3,
        "target_modules": ("q_proj", "v_proj"),
        "created_at": T0,
        "agent_ids": ["code-agent"],
        "nsi_version": 3,
    }
    params.update(overrides)
    return make_adapter(**params)


def _layout(raw: bytes, header: AdapterHeader) -> dict[str, Any]:
    """Parse on-disk offsets for low-level mutation in tests."""
    table_offset = ADAPTER_HEADER_SIZE + header.meta_comp_len
    (count,) = ADAPTER_CHUNK_COUNT_STRUCT.unpack_from(raw, table_offset)
    entries_offset = table_offset + ADAPTER_CHUNK_COUNT_STRUCT.size
    entries = [
        ADAPTER_CHUNK_ENTRY_STRUCT.unpack_from(raw, entries_offset + i * ADAPTER_CHUNK_ENTRY_SIZE)
        for i in range(count)
    ]
    return {
        "table_offset": table_offset,
        "entries_offset": entries_offset,
        "count": count,
        "entries": entries,
    }


def _entry_offset(info: dict[str, Any], index: int) -> int:
    return int(info["entries_offset"]) + index * ADAPTER_CHUNK_ENTRY_SIZE


# --- header / struct invariants ----------------------------------------------------------


def test_header_and_table_sizes_are_fixed() -> None:
    assert ADAPTER_HEADER_STRUCT.size == ADAPTER_HEADER_SIZE == 40
    assert struct.calcsize("<4sBBBBIII20x") == 40
    assert ADAPTER_CHUNK_ENTRY_STRUCT.size == ADAPTER_CHUNK_ENTRY_SIZE == 24
    assert ADAPTER_CHUNK_COUNT_STRUCT.size == 4
    assert (ADAPTER_CHUNK_A, ADAPTER_CHUNK_B) == (0, 1)
    assert ADAPTER_MAGIC == b"ADPT" and ADAPTER_VERSION == 1


@HYPOTHESIS_SETTINGS
@given(
    comp_id=st.sampled_from([COMP_ZSTD_DICT, COMP_ZSTD_PLAIN]),
    meta_comp_len=st.integers(min_value=1, max_value=2**32 - 1),
    meta_uncomp_len=st.integers(min_value=1, max_value=2**32 - 1),
    checksum=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_header_pack_unpack_roundtrip(
    comp_id: int, meta_comp_len: int, meta_uncomp_len: int, checksum: int
) -> None:
    header = AdapterHeader(
        version=1,
        comp_id=comp_id,
        enc_id=0,
        flags=0,
        meta_comp_len=meta_comp_len,
        meta_uncomp_len=meta_uncomp_len,
        checksum=checksum,
    )
    packed = header.pack()
    assert len(packed) == 40
    assert packed[:4] == b"ADPT"
    assert packed[20:] == b"\x00" * 20
    assert AdapterHeader.unpack(packed) == header


def _valid_header_bytes() -> bytearray:
    return bytearray(
        AdapterHeader(
            version=1,
            comp_id=COMP_ZSTD_PLAIN,
            enc_id=0,
            flags=0,
            meta_comp_len=10,
            meta_uncomp_len=20,
            checksum=123,
        ).pack()
    )


def test_header_unpack_length_and_magic_errors() -> None:
    with pytest.raises(TruncatedFileError, match="truncated"):
        AdapterHeader.unpack(bytes(39))
    with pytest.raises(FormatError, match="exactly 40"):
        AdapterHeader.unpack(bytes(41))
    raw = _valid_header_bytes()
    raw[0:4] = b"CPSL"  # a capsule magic is not an adapter magic
    with pytest.raises(BadMagicError):
        AdapterHeader.unpack(bytes(raw))


@pytest.mark.parametrize(
    ("offset", "value", "error", "match"),
    [
        (4, 2, UnsupportedVersionError, "version 2"),
        (5, 0x7F, UnsupportedCodecError, "0x7f"),
        (6, 0x01, UnsupportedFeatureError, "enc_id"),
        (7, 0x01, UnsupportedFeatureError, "flags"),
    ],
)
def test_header_rejects_invalid_fields(
    offset: int, value: int, error: type[FormatError], match: str
) -> None:
    raw = _valid_header_bytes()
    raw[offset] = value
    with pytest.raises(error, match=match):
        AdapterHeader.unpack(bytes(raw))


@pytest.mark.parametrize("field_offset", [8, 12])
def test_header_rejects_zero_meta_lengths(field_offset: int) -> None:
    raw = _valid_header_bytes()
    raw[field_offset : field_offset + 4] = b"\x00\x00\x00\x00"
    with pytest.raises(CorruptDataError, match="positive"):
        AdapterHeader.unpack(bytes(raw))


def test_header_pack_validates() -> None:
    bad = AdapterHeader(
        version=99,
        comp_id=COMP_ZSTD_PLAIN,
        enc_id=0,
        flags=0,
        meta_comp_len=1,
        meta_uncomp_len=1,
        checksum=0,
    )
    with pytest.raises(UnsupportedVersionError):
        bad.pack()


# --- roundtrip (hypothesis) --------------------------------------------------------------


@pytest.mark.parametrize("use_dict", [False, True], ids=["plain", "dict"])
@HYPOTHESIS_SETTINGS
@given(adapter=adapters())
def test_roundtrip_writer_reader(
    adapter: Adapter, use_dict: bool, dict_bytes: bytes, tmp_path: Path
) -> None:
    dictionary = dict_bytes if use_dict else None
    path = tmp_path / f"{adapter.adapter_id}.adpt"
    AdapterWriter(dictionary).write(adapter, path)
    reader = AdapterReader(dictionary)

    header = reader.read_header(path)
    assert header.version == 1
    assert header.comp_id == (COMP_ZSTD_DICT if use_dict else COMP_ZSTD_PLAIN)
    assert header.enc_id == 0 and header.flags == 0
    raw = path.read_bytes()
    meta_frame = raw[ADAPTER_HEADER_SIZE : ADAPTER_HEADER_SIZE + header.meta_comp_len]
    assert crc32(meta_frame) == header.checksum

    assert reader.read_meta(path) == adapter.to_meta()
    table = reader.read_chunk_table(path)
    assert [entry.chunk_id for entry in table] == [ADAPTER_CHUNK_A, ADAPTER_CHUNK_B]
    assert reader.read_chunk(path, ADAPTER_CHUNK_A) == pack_matrix(adapter.matrix_a, adapter.dtype)
    assert reader.read_chunk(path, ADAPTER_CHUNK_B) == pack_matrix(adapter.matrix_b, adapter.dtype)
    assert reader.read_all(path) == adapter


def test_file_layout_order_and_offsets(tmp_path: Path) -> None:
    adapter = _sample_adapter()
    path = tmp_path / "layout.adpt"
    AdapterWriter(None).write(adapter, path)
    raw = path.read_bytes()
    reader = AdapterReader(None)
    header = reader.read_header(path)
    info = _layout(raw, header)
    assert info["count"] == 2
    assert raw[ADAPTER_HEADER_SIZE : ADAPTER_HEADER_SIZE + 4] == b"\x28\xb5\x2f\xfd"  # zstd magic

    expected_offset = (
        int(info["entries_offset"]) + 2 * ADAPTER_CHUNK_ENTRY_SIZE
    )
    for index, entry in enumerate(info["entries"]):
        chunk_id, data_offset, comp_len, _uncomp_len, checksum = entry
        assert chunk_id == index
        assert data_offset == expected_offset
        assert raw[data_offset : data_offset + 4] == b"\x28\xb5\x2f\xfd"
        assert crc32(raw[data_offset : data_offset + comp_len]) == checksum
        expected_offset += comp_len
    assert expected_offset == len(raw)
    # raw lengths correspond to d_model x rank and rank x d_model float32 matrices
    assert info["entries"][0][3] == adapter.d_model * adapter.rank * 4
    assert info["entries"][1][3] == adapter.rank * adapter.d_model * 4
    assert [entry.chunk_id for entry in reader.read_chunk_table(path)] == [0, 1]
    first = reader.read_chunk_table(path)[0]
    assert isinstance(first, AdapterChunkEntry)
    assert first.uncompressed_len == adapter.d_model * adapter.rank * 4


# --- partial reads -----------------------------------------------------------------------


def test_read_chunk_ignores_corrupted_other_sections(tmp_path: Path) -> None:
    adapter = _sample_adapter()
    path = tmp_path / "partial.adpt"
    AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    header = reader.read_header(path)
    info = _layout(path.read_bytes(), header)
    a_entry = info["entries"][0]
    b_entry = info["entries"][1]

    # corrupt META and the B frame; the table and the A frame stay intact
    good = path.read_bytes()
    raw = bytearray(good)
    raw[ADAPTER_HEADER_SIZE + 1] ^= 0xFF
    raw[b_entry[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))

    # header, table and chunk A are still fully readable: META/B were never touched
    assert reader.read_header(path) == header
    assert [entry.chunk_id for entry in reader.read_chunk_table(path)] == [0, 1]
    assert reader.read_chunk(path, ADAPTER_CHUNK_A) == pack_matrix(adapter.matrix_a)
    with pytest.raises(ChecksumMismatchError, match="META"):
        reader.read_meta(path)
    with pytest.raises(ChecksumMismatchError, match="chunk 1"):
        reader.read_chunk(path, ADAPTER_CHUNK_B)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)

    # and the other way round: start from the healthy file, corrupt only A; B stays readable
    raw = bytearray(good)
    raw[a_entry[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_chunk(path, ADAPTER_CHUNK_B) == pack_matrix(adapter.matrix_b)
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_chunk(path, ADAPTER_CHUNK_A)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)


@pytest.mark.parametrize("target", ["meta", "header_checksum", "chunk_a", "chunk_b"])
def test_corrupted_checksum_is_detected(target: str, tmp_path: Path) -> None:
    adapter = _sample_adapter()
    path = tmp_path / f"crc-{target}.adpt"
    AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    header = reader.read_header(path)
    info = _layout(path.read_bytes(), header)
    raw = bytearray(path.read_bytes())
    if target == "meta":
        raw[ADAPTER_HEADER_SIZE + 2] ^= 0xFF
    elif target == "header_checksum":
        raw[16] ^= 0xFF  # header.checksum field
    elif target == "chunk_a":
        raw[info["entries"][0][1] + 2] ^= 0xFF
    else:
        raw[info["entries"][1][1] + 2] ^= 0xFF
    path.write_bytes(bytes(raw))

    if target in ("meta", "header_checksum"):
        with pytest.raises(ChecksumMismatchError, match="META"):
            reader.read_meta(path)
    elif target == "chunk_a":
        with pytest.raises(ChecksumMismatchError, match="chunk 0"):
            reader.read_chunk(path, ADAPTER_CHUNK_A)
    else:
        with pytest.raises(ChecksumMismatchError, match="chunk 1"):
            reader.read_chunk(path, ADAPTER_CHUNK_B)
    with pytest.raises(FormatError):
        reader.read_all(path)


@pytest.mark.parametrize(
    ("offset", "value", "error"),
    [
        (0, b"ADPX", BadMagicError),
        (4, 0x02, UnsupportedVersionError),
        (5, 0x7F, UnsupportedCodecError),
        (6, 0x01, UnsupportedFeatureError),
        (7, 0x01, UnsupportedFeatureError),
    ],
)
def test_every_read_rejects_bad_header_fields(
    offset: int, value: int | bytes, error: type[FormatError], tmp_path: Path
) -> None:
    path = tmp_path / "bad-header.adpt"
    AdapterWriter(None).write(_sample_adapter(), path)
    raw = bytearray(path.read_bytes())
    if isinstance(value, bytes):
        raw[offset : offset + len(value)] = value
    else:
        raw[offset] = value
    path.write_bytes(bytes(raw))
    reader = AdapterReader(None)
    for call in (
        lambda: reader.read_header(path),
        lambda: reader.read_meta(path),
        lambda: reader.read_chunk_table(path),
        lambda: reader.read_chunk(path, ADAPTER_CHUNK_A),
        lambda: reader.read_all(path),
    ):
        with pytest.raises(error):
            call()


def test_truncated_file_at_section_boundaries(tmp_path: Path) -> None:
    adapter = _sample_adapter()
    good = tmp_path / "good.adpt"
    AdapterWriter(None).write(adapter, good)
    full = good.read_bytes()
    reader = AdapterReader(None)
    header = reader.read_header(good)
    info = _layout(full, header)
    b_offset = int(info["entries"][1][1])
    cuts = sorted(
        {
            0,
            10,
            39,
            40,
            41,
            ADAPTER_HEADER_SIZE + header.meta_comp_len - 1,
            ADAPTER_HEADER_SIZE + header.meta_comp_len,
            int(info["table_offset"]) + 2,
            int(info["entries_offset"]) - 1,
            int(info["entries_offset"]),
            int(info["entries_offset"]) + 10,
            b_offset - 1,
            b_offset,
            b_offset + 1,
            len(full) - 1,
        }
    )
    for cut in cuts:
        truncated = tmp_path / f"cut-{cut}.adpt"
        truncated.write_bytes(full[:cut])
        with pytest.raises(FormatError):
            reader.read_all(truncated)


# --- missing / malformed chunks ----------------------------------------------------------


def test_missing_chunks_are_reported(tmp_path: Path) -> None:
    adapter = _sample_adapter()
    path = tmp_path / "one-chunk.adpt"
    AdapterWriter(None).write(adapter, path)
    raw = bytearray(path.read_bytes())
    header = AdapterReader(None).read_header(path)
    info = _layout(bytes(raw), header)
    # pretend the table contains only chunk A
    struct.pack_into("<I", raw, int(info["table_offset"]), 1)
    path.write_bytes(bytes(raw))
    reader = AdapterReader(None)
    assert [entry.chunk_id for entry in reader.read_chunk_table(path)] == [0]
    with pytest.raises(ChunkNotFoundError, match=r"missing chunk\(s\) \[1\]"):
        reader.read_all(path)
    with pytest.raises(ChunkNotFoundError):
        reader.read_chunk(path, ADAPTER_CHUNK_B)
    with pytest.raises(ChunkNotFoundError, match="chunk 7"):
        reader.read_chunk(path, 7)


def test_table_validation_errors(tmp_path: Path) -> None:
    adapter = _sample_adapter()
    base = tmp_path / "base.adpt"
    AdapterWriter(None).write(adapter, base)
    good = base.read_bytes()
    reader = AdapterReader(None)
    header = reader.read_header(base)
    info = _layout(good, header)
    table_offset = int(info["table_offset"])
    entry0 = _entry_offset(info, 0)
    entry1 = _entry_offset(info, 1)

    # duplicate chunk_id
    raw = bytearray(good)
    struct.pack_into("<I", raw, entry1, 0)
    path = tmp_path / "dup.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="duplicate chunk_id"):
        reader.read_chunk_table(path)

    # chunk count above the limit
    raw = bytearray(good)
    struct.pack_into("<I", raw, table_offset, MAX_ADAPTER_CHUNKS + 1)
    path = tmp_path / "too-many.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="exceeds limit"):
        reader.read_chunk_table(path)

    # empty frame lengths in an entry
    raw = bytearray(good)
    struct.pack_into("<I", raw, entry0 + 12, 0)  # comp_len = 0
    path = tmp_path / "empty-comp.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="empty frame lengths"):
        reader.read_chunk_table(path)

    # data offset pointing beyond the file
    raw = bytearray(good)
    struct.pack_into("<Q", raw, entry0 + 4, len(good) + 10)
    path = tmp_path / "offset.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="out of file bounds"):
        reader.read_chunk_table(path)

    # data offset overlapping the chunk table
    raw = bytearray(good)
    struct.pack_into("<Q", raw, entry0 + 4, table_offset)
    path = tmp_path / "overlap.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="out of file bounds"):
        reader.read_chunk_table(path)

    # table count itself is out of bounds when meta length is forged to consume the file
    raw = bytearray(good)
    struct.pack_into("<I", raw, 8, len(good))  # meta_comp_len -> beyond EOF
    path = tmp_path / "meta-too-long.adpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="META frame is truncated"):
        reader.read_meta(path)


# --- dictionary handling ----------------------------------------------------------------


def test_dict_adapter_requires_dictionary_in_reader(
    dict_bytes: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "with-dict.adpt"
    AdapterWriter(dict_bytes).write(_sample_adapter(), path)
    plain_reader = AdapterReader(None)

    # header/table do not need the dictionary; any decompression does
    assert plain_reader.read_header(path).comp_id == COMP_ZSTD_DICT
    assert len(plain_reader.read_chunk_table(path)) == 2
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_meta(path)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_chunk(path, ADAPTER_CHUNK_A)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_all(path)
    assert dict_bytes


def test_plain_adapter_is_readable_with_dictionary_configured(
    dict_bytes: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "plain.adpt"
    adapter = _sample_adapter()
    AdapterWriter(None).write(adapter, path)
    assert AdapterReader(dict_bytes).read_header(path).comp_id == COMP_ZSTD_PLAIN
    assert AdapterReader(dict_bytes).read_all(path) == adapter


def test_from_dict_path_and_bad_dictionaries(dict_bytes: bytes, tmp_path: Path) -> None:
    adapter = _sample_adapter()
    path = tmp_path / "from-dict.adpt"
    AdapterWriter.from_dict_path(DICT_PATH).write(adapter, path)
    assert AdapterReader.from_dict_path(DICT_PATH).read_header(path).comp_id == COMP_ZSTD_DICT
    plain_path = tmp_path / "plain.adpt"
    AdapterWriter.from_dict_path(None).write(adapter, plain_path)
    assert AdapterReader.from_dict_path(None).read_header(plain_path).comp_id == COMP_ZSTD_PLAIN

    missing = tmp_path / "nope.dict"
    with pytest.raises(DictionaryError, match="not found"):
        AdapterWriter.from_dict_path(missing)
    with pytest.raises(DictionaryError, match="not found"):
        AdapterReader.from_dict_path(missing)
    with pytest.raises(DictionaryError):
        AdapterWriter(b"")
    with pytest.raises(DictionaryError):
        AdapterWriter(b"definitely not a zstd dictionary")
    with pytest.raises(DictionaryError):
        AdapterReader(b"definitely not a zstd dictionary")
    assert dict_bytes


# --- content hash / atomic write / misc --------------------------------------------------


def test_read_all_detects_content_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = _sample_adapter()
    forged_meta = replace(adapter.to_meta(), content_hash="0" * 64)
    path = tmp_path / "forged.adpt"
    with monkeypatch.context() as patch:
        patch.setattr(Adapter, "to_meta", lambda self: forged_meta)
        AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    assert reader.read_meta(path) == forged_meta
    with pytest.raises(CorruptDataError, match="content_hash mismatch"):
        reader.read_all(path)


def test_atomic_overwrite_leaves_no_temp_files(tmp_path: Path) -> None:
    first = _sample_adapter()
    second = _sample_adapter(name="other-helper")
    path = tmp_path / "nested" / "dir" / f"{first.adapter_id}.adpt"
    writer = AdapterWriter(None)
    writer.write(first, path)
    assert AdapterReader(None).read_all(path) == first
    writer.write(second, path)
    assert AdapterReader(None).read_all(path) == second
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_read_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        AdapterReader(None).read_header(tmp_path / "missing.adpt")


# --- meta codec --------------------------------------------------------------------------


def test_meta_codec_roundtrip() -> None:
    adapter = _sample_adapter(agent_ids=["code-agent", "math-agent"], nsi_version=7)
    meta = adapter.to_meta()
    assert decode_adapter_meta(encode_adapter_meta(meta)) == meta


def test_meta_codec_rejects_malformed_documents() -> None:
    adapter = _sample_adapter()
    base_doc: dict[str, Any] = msgpack.unpackb(
        encode_adapter_meta(adapter.to_meta()), raw=False
    )

    def mutate(key: str, value: Any = None, drop: bool = False) -> bytes:
        doc = dict(base_doc)
        if drop:
            doc.pop(key)
        else:
            doc[key] = value
        return bytes(msgpack.packb(doc, use_bin_type=True))

    with pytest.raises(CorruptDataError):
        decode_adapter_meta(b"\xc1")  # reserved msgpack byte
    with pytest.raises(CorruptDataError, match="map"):
        decode_adapter_meta(msgpack.packb([1, 2, 3]))
    with pytest.raises(CorruptDataError):
        decode_adapter_meta(b"\x82\xa1a")  # truncated map

    bad_docs = [
        mutate("adapter_id", drop=True),
        mutate("adapter_id", "not-a-uuid"),
        mutate("adapter_id", str(uuid7().int)),  # not a canonical UUIDv7 string
        mutate("name", ""),
        mutate("name", 5),
        mutate("role", drop=True),
        mutate("rank", 0),
        mutate("rank", True),
        mutate("rank", "8"),
        mutate("alpha", "8"),
        mutate("alpha", -1.0),
        mutate("d_model", 0),
        mutate("target_modules", "q_proj"),
        mutate("target_modules", []),
        mutate("target_modules", [1]),
        mutate("dtype", "uint8"),
        mutate("dtype", "int8"),
        mutate("dtype", 1),
        mutate("created_at", "not-a-timestamp"),
        mutate("created_at", "2026-01-01T00:00:00"),  # naive
        mutate("agent_ids", "code-agent"),
        mutate("agent_ids", [5]),
        mutate("content_hash", "short"),
        mutate("content_hash", "A" * 64),
        mutate("nsi_version", 0),
        mutate("nsi_version", True),
    ]
    for bad in bad_docs:
        with pytest.raises(CorruptDataError):
            decode_adapter_meta(bad)

    # unknown fields are ignored; agent_ids defaults to () for forward compatibility
    tolerant = dict(base_doc)
    tolerant["future_field"] = 123
    tolerant.pop("agent_ids")
    decoded = decode_adapter_meta(bytes(msgpack.packb(tolerant, use_bin_type=True)))
    assert decoded.agent_ids == ()
    assert decoded.name == adapter.name


def test_meta_uses_utc_timestamp_and_float32_roundtrip(tmp_path: Path) -> None:
    tz_plus3 = timezone(timedelta(hours=3))
    adapter = _sample_adapter(created_at=datetime(2026, 5, 6, 15, 0, 0, tzinfo=tz_plus3))
    path = tmp_path / "tz.adpt"
    AdapterWriter(None).write(adapter, path)
    raw = path.read_bytes()
    meta_len = AdapterReader(None).read_header(path).meta_comp_len
    meta_frame = raw[ADAPTER_HEADER_SIZE : ADAPTER_HEADER_SIZE + meta_len]
    meta_raw = zstd.ZstdDecompressor().decompress(meta_frame, max_output_size=1 << 20)
    doc = msgpack.unpackb(meta_raw, raw=False)
    assert doc["created_at"].endswith("+00:00")
    loaded = AdapterReader(None).read_all(path)
    assert loaded.created_at == adapter.created_at  # same instant, compared across timezones
    assert AdapterDtype(loaded.dtype.value) is AdapterDtype.FLOAT32


# --- compact float dtypes --------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_roundtrip_widths_and_partial_read(dtype_name: str, tmp_path: Path) -> None:
    adapter = _sample_adapter(dtype=AdapterDtype(dtype_name))
    path = tmp_path / "f16.adpt"
    AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    header = reader.read_header(path)
    assert header.version == 1
    meta = reader.read_meta(path)
    assert meta.dtype is AdapterDtype(dtype_name)
    table = reader.read_chunk_table(path)
    d_model, rank = adapter.d_model, adapter.rank
    assert [entry.uncompressed_len for entry in table] == [
        d_model * rank * 2,
        rank * d_model * 2,
    ]
    raw_a = reader.read_chunk(path, ADAPTER_CHUNK_A)
    raw_b = reader.read_chunk(path, ADAPTER_CHUNK_B)
    assert len(raw_a) == d_model * rank * 2 and len(raw_b) == rank * d_model * 2
    assert raw_a == pack_matrix(adapter.matrix_a, AdapterDtype(dtype_name))
    assert raw_b == pack_matrix(adapter.matrix_b, AdapterDtype(dtype_name))
    loaded = reader.read_all(path)
    assert loaded == adapter
    # 16-bit values are exact on disk: re-packing the unpacked matrices is stable
    assert pack_matrix(loaded.matrix_a, loaded.dtype) == raw_a
    assert pack_matrix(loaded.matrix_b, loaded.dtype) == raw_b


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_partial_read_ignores_corrupted_other_chunk(
    dtype_name: str, tmp_path: Path
) -> None:
    adapter = _sample_adapter(dtype=AdapterDtype(dtype_name))
    path = tmp_path / "f16-partial.adpt"
    AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    good = path.read_bytes()
    info = _layout(good, reader.read_header(path))
    a_entry = info["entries"][0]
    b_entry = info["entries"][1]

    # corrupt only B: A remains readable, read_all fails on the B frame
    raw = bytearray(good)
    raw[b_entry[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_chunk(path, ADAPTER_CHUNK_A) == pack_matrix(
        adapter.matrix_a, AdapterDtype(dtype_name)
    )
    with pytest.raises(ChecksumMismatchError, match="chunk 1"):
        reader.read_chunk(path, ADAPTER_CHUNK_B)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)

    # corrupt only A: B remains readable
    raw = bytearray(good)
    raw[a_entry[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_chunk(path, ADAPTER_CHUNK_B) == pack_matrix(
        adapter.matrix_b, AdapterDtype(dtype_name)
    )
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_chunk(path, ADAPTER_CHUNK_A)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_raw_bytes_mismatch_detected_before_unpack(
    dtype_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _sample_adapter(dtype=AdapterDtype(dtype_name))
    changed_value = 0.5 if original.matrix_a[0][0] != 0.5 else 0.75
    modified_a = ((changed_value, *original.matrix_a[0][1:]), *original.matrix_a[1:])
    assert modified_a != original.matrix_a
    modified = replace(original, matrix_a=modified_a)
    original_meta = original.to_meta()
    path = tmp_path / "raw-mismatch.adpt"
    with monkeypatch.context() as patch:
        patch.setattr(Adapter, "to_meta", lambda self: original_meta)
        AdapterWriter(None).write(modified, path)
    reader = AdapterReader(None)
    assert reader.read_meta(path) == original.to_meta()
    # partial reads still work: B is intact, A unpacked raw bytes are valid 16-bit floats
    assert reader.read_chunk(path, ADAPTER_CHUNK_A) == pack_matrix(
        modified.matrix_a, AdapterDtype(dtype_name)
    )
    assert reader.read_chunk(path, ADAPTER_CHUNK_B) == pack_matrix(
        original.matrix_b, AdapterDtype(dtype_name)
    )

    def _must_not_unpack(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read_all unpacked matrices before verifying content_hash")

    with monkeypatch.context() as patch:
        patch.setattr(adapter_format, "unpack_matrix", _must_not_unpack)
        with pytest.raises(CorruptDataError, match="content_hash mismatch"):
            reader.read_all(path)


def test_float32_legacy_content_hash_roundtrip(tmp_path: Path) -> None:
    # Hardcoded pre-float16 content hash + reading a float32 artifact written by the
    # unchanged v1 format code path.
    adapter = _sample_adapter()
    assert adapter.dtype is AdapterDtype.FLOAT32
    assert adapter.content_hash == (
        "25afd12d7657111a8e8b1e9b3977e474ed22a9eecafcc192d55405fee77d4d40"
    )
    path = tmp_path / "legacy32.adpt"
    AdapterWriter(None).write(adapter, path)
    reader = AdapterReader(None)
    assert [e.uncompressed_len for e in reader.read_chunk_table(path)] == [
        adapter.d_model * adapter.rank * 4,
        adapter.rank * adapter.d_model * 4,
    ]
    loaded = reader.read_all(path)
    assert loaded == adapter
    assert reader.read_meta(path).content_hash == (
        "25afd12d7657111a8e8b1e9b3977e474ed22a9eecafcc192d55405fee77d4d40"
    )
