"""Unit + property tests for the KVPT binary KV checkpoint format (format/kv_checkpoint.py)."""

from __future__ import annotations

import struct
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import msgpack
import pytest
import zstandard as zstd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpoint,
    KvCheckpointDtype,
    KvCheckpointMeta,
    generate_fake_kv_layer,
    make_kv_checkpoint,
    pack_layer,
)
from capsule_memory.format import kv_checkpoint as kv_format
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
from capsule_memory.format.kv_checkpoint import (
    KV_CHUNK_COUNT_STRUCT,
    KV_CHUNK_ENTRY_SIZE,
    KV_CHUNK_ENTRY_STRUCT,
    KV_HEADER_SIZE,
    KV_HEADER_STRUCT,
    KV_MAGIC,
    KV_VERSION,
    KV_VERSION_V2,
    MAX_KV_LAYERS,
    KvCheckpointChunkEntry,
    KvCheckpointHeader,
    KvCheckpointReader,
    KvCheckpointWriter,
    decode_kv_meta,
    encode_kv_meta,
)

DICT_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "zstd.dict"
HYPOTHESIS_SETTINGS = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
CAPSULE_ID = uuid7()


@pytest.fixture(scope="module")
def dict_bytes() -> bytes:
    assert DICT_PATH.exists(), "run `uv run python scripts/train_zstd_dict.py` first"
    return DICT_PATH.read_bytes()


# --- hypothesis strategies ---------------------------------------------------------------

_UUID7 = st.builds(uuid7, timestamp_ms=st.integers(min_value=0, max_value=2**48 - 1))
_TOKEN_RANGES = st.integers(min_value=0, max_value=50).flatmap(
    lambda start: st.integers(min_value=1, max_value=6).map(
        lambda length: TokenRange(start, start + length)
    )
)
_CREATED = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2035, 1, 1),
    timezones=st.sampled_from([UTC, timezone(timedelta(hours=3))]),
)


@st.composite
def checkpoints(draw: st.DrawFn) -> KvCheckpoint:
    return make_kv_checkpoint(
        capsule_id=draw(_UUID7),
        chunk_id=draw(st.integers(min_value=0, max_value=10_000)),
        token_range=draw(_TOKEN_RANGES),
        created_at=draw(_CREATED),
        n_layers=draw(st.integers(min_value=1, max_value=3)),
        n_heads=draw(st.integers(min_value=1, max_value=8)),
        d_kv=draw(st.integers(min_value=1, max_value=6)),
        dtype=draw(st.sampled_from(list(KvCheckpointDtype))),
        checkpoint_id=draw(_UUID7),
    )


def _sample_checkpoint(**overrides: Any) -> KvCheckpoint:
    params: dict[str, Any] = {
        "capsule_id": CAPSULE_ID,
        "chunk_id": 1,
        "token_range": TokenRange(4, 9),  # 5 tokens
        "created_at": T0,
        "n_layers": 2,
        "n_heads": 4,
        "d_kv": 3,
    }
    params.update(overrides)
    return make_kv_checkpoint(**params)


def _layout(raw: bytes, header: KvCheckpointHeader) -> dict[str, Any]:
    """Parse on-disk offsets for low-level mutation in tests."""
    table_offset = KV_HEADER_SIZE + header.meta_comp_len
    (count,) = KV_CHUNK_COUNT_STRUCT.unpack_from(raw, table_offset)
    entries_offset = table_offset + KV_CHUNK_COUNT_STRUCT.size
    entries = [
        KV_CHUNK_ENTRY_STRUCT.unpack_from(raw, entries_offset + i * KV_CHUNK_ENTRY_SIZE)
        for i in range(count)
    ]
    return {
        "table_offset": table_offset,
        "entries_offset": entries_offset,
        "count": count,
        "entries": entries,
    }


def _entry_offset(info: dict[str, Any], index: int) -> int:
    return int(info["entries_offset"]) + index * KV_CHUNK_ENTRY_SIZE


# --- header / struct invariants ----------------------------------------------------------


def test_header_and_table_sizes_are_fixed() -> None:
    assert KV_HEADER_STRUCT.size == KV_HEADER_SIZE == 40
    assert struct.calcsize("<4sBBBBIII20x") == 40
    assert KV_CHUNK_ENTRY_STRUCT.size == KV_CHUNK_ENTRY_SIZE == 24
    assert KV_CHUNK_COUNT_STRUCT.size == 4
    assert KV_MAGIC == b"KVPT" and KV_VERSION == 1 and KV_VERSION_V2 == 2
    assert KV_MAGIC != b"CPSL" and KV_MAGIC != b"ADPT"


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
    header = KvCheckpointHeader(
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
    assert packed[:4] == b"KVPT"
    assert packed[20:] == b"\x00" * 20
    assert KvCheckpointHeader.unpack(packed) == header


def _valid_header_bytes() -> bytearray:
    return bytearray(
        KvCheckpointHeader(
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
        KvCheckpointHeader.unpack(bytes(39))
    with pytest.raises(FormatError, match="exactly 40"):
        KvCheckpointHeader.unpack(bytes(41))
    for magic in (b"CPSL", b"ADPT", b"KVPV"):
        raw = _valid_header_bytes()
        raw[0:4] = magic
        with pytest.raises(BadMagicError):
            KvCheckpointHeader.unpack(bytes(raw))


@pytest.mark.parametrize(
    ("offset", "value", "error", "match"),
    [
        (4, 99, UnsupportedVersionError, "version 99"),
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
        KvCheckpointHeader.unpack(bytes(raw))


@pytest.mark.parametrize("field_offset", [8, 12])
def test_header_rejects_zero_meta_lengths(field_offset: int) -> None:
    raw = _valid_header_bytes()
    raw[field_offset : field_offset + 4] = b"\x00\x00\x00\x00"
    with pytest.raises(CorruptDataError, match="positive"):
        KvCheckpointHeader.unpack(bytes(raw))


def test_header_pack_validates() -> None:
    bad = KvCheckpointHeader(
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
@given(checkpoint=checkpoints())
def test_roundtrip_writer_reader(
    checkpoint: KvCheckpoint, use_dict: bool, dict_bytes: bytes, tmp_path: Path
) -> None:
    dictionary = dict_bytes if use_dict else None
    path = tmp_path / f"{checkpoint.capsule_id}.{checkpoint.chunk_id}.kvpt"
    KvCheckpointWriter(dictionary).write(checkpoint, path)
    reader = KvCheckpointReader(dictionary)

    header = reader.read_header(path)
    assert header.version == 1
    assert header.comp_id == (COMP_ZSTD_DICT if use_dict else COMP_ZSTD_PLAIN)
    assert header.enc_id == 0 and header.flags == 0
    raw = path.read_bytes()
    meta_frame = raw[KV_HEADER_SIZE : KV_HEADER_SIZE + header.meta_comp_len]
    assert crc32(meta_frame) == header.checksum

    assert reader.read_meta(path) == checkpoint.meta
    table = reader.read_chunk_table(path)
    assert [entry.chunk_id for entry in table] == list(range(checkpoint.meta.n_layers))
    for layer_idx, layer in enumerate(checkpoint.layers):
        assert reader.read_layer(path, layer_idx) == layer
    assert reader.read_all(path) == checkpoint


def test_file_layout_order_and_offsets(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=3, d_kv=3)
    path = tmp_path / "layout.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    raw = path.read_bytes()
    reader = KvCheckpointReader(None)
    header = reader.read_header(path)
    info = _layout(raw, header)
    assert info["count"] == 3
    assert raw[0:4] == b"KVPT"
    assert raw[KV_HEADER_SIZE : KV_HEADER_SIZE + 4] == b"\x28\xb5\x2f\xfd"  # zstd magic

    expected_offset = int(info["entries_offset"]) + 3 * KV_CHUNK_ENTRY_SIZE
    n_tokens = checkpoint.token_range.length
    for index, entry in enumerate(info["entries"]):
        chunk_id, data_offset, comp_len, uncomp_len, checksum = entry
        assert chunk_id == index  # chunk_id in KVPT CHUNK_TABLE = layer index
        assert data_offset == expected_offset
        assert raw[data_offset : data_offset + 4] == b"\x28\xb5\x2f\xfd"
        assert crc32(raw[data_offset : data_offset + comp_len]) == checksum
        assert uncomp_len == n_tokens * checkpoint.meta.d_kv * 4  # float32 LE row-major
        expected_offset += comp_len
    assert expected_offset == len(raw)
    first = reader.read_chunk_table(path)[0]
    assert isinstance(first, KvCheckpointChunkEntry)
    assert first.uncompressed_len == n_tokens * checkpoint.meta.d_kv * 4


# --- partial reads -----------------------------------------------------------------------


def test_read_layer_ignores_corrupted_other_layers(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    path = tmp_path / "partial.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    good = path.read_bytes()
    header = reader.read_header(path)
    info = _layout(good, header)
    layer0 = info["entries"][0]
    layer1 = info["entries"][1]

    # corrupted META breaks read_meta/read_layer/read_all (CRC of META), but header and
    # table are still readable without decompressing META
    raw = bytearray(good)
    raw[KV_HEADER_SIZE + 1] ^= 0xFF
    raw[layer1[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_header(path) == header
    assert [entry.chunk_id for entry in reader.read_chunk_table(path)] == [0, 1]
    with pytest.raises(ChecksumMismatchError, match="META"):
        reader.read_meta(path)
    with pytest.raises(ChecksumMismatchError, match="META"):
        reader.read_layer(path, 0)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)

    # corrupt only layer 1: layer 0 is fully readable (META + table + layer 0 frame)
    raw = bytearray(good)
    raw[layer1[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_meta(path) == checkpoint.meta
    assert reader.read_layer(path, 0) == checkpoint.layers[0]
    with pytest.raises(ChecksumMismatchError, match="chunk 1"):
        reader.read_layer(path, 1)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)

    # and the other way round: corrupt layer 0 only -> layer 1 stays readable
    raw = bytearray(good)
    raw[layer0[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_layer(path, 1) == checkpoint.layers[1]
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_layer(path, 0)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)


@pytest.mark.parametrize("target", ["meta", "header_checksum", "layer0", "layer1"])
def test_corrupted_checksum_is_detected(target: str, tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    path = tmp_path / f"crc-{target}.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    header = reader.read_header(path)
    info = _layout(path.read_bytes(), header)
    raw = bytearray(path.read_bytes())
    if target == "meta":
        raw[KV_HEADER_SIZE + 2] ^= 0xFF
    elif target == "header_checksum":
        raw[16] ^= 0xFF  # header.checksum field
    elif target == "layer0":
        raw[info["entries"][0][1] + 2] ^= 0xFF
    else:
        raw[info["entries"][1][1] + 2] ^= 0xFF
    path.write_bytes(bytes(raw))

    if target in ("meta", "header_checksum"):
        with pytest.raises(ChecksumMismatchError, match="META"):
            reader.read_meta(path)
    elif target == "layer0":
        with pytest.raises(ChecksumMismatchError, match="chunk 0"):
            reader.read_layer(path, 0)
    else:
        with pytest.raises(ChecksumMismatchError, match="chunk 1"):
            reader.read_layer(path, 1)
    with pytest.raises(FormatError):
        reader.read_all(path)


@pytest.mark.parametrize(
    ("offset", "value", "error"),
    [
        (0, b"CPSL", BadMagicError),
        (4, 0x03, UnsupportedVersionError),
        (5, 0x7F, UnsupportedCodecError),
        (6, 0x01, UnsupportedFeatureError),
        (7, 0x01, UnsupportedFeatureError),
    ],
)
def test_every_read_rejects_bad_header_fields(
    offset: int, value: int | bytes, error: type[FormatError], tmp_path: Path
) -> None:
    path = tmp_path / "bad-header.kvpt"
    KvCheckpointWriter(None).write(_sample_checkpoint(), path)
    raw = bytearray(path.read_bytes())
    if isinstance(value, bytes):
        raw[offset : offset + len(value)] = value
    else:
        raw[offset] = value
    path.write_bytes(bytes(raw))
    reader = KvCheckpointReader(None)
    for call in (
        lambda: reader.read_header(path),
        lambda: reader.read_meta(path),
        lambda: reader.read_chunk_table(path),
        lambda: reader.read_layer(path, 0),
        lambda: reader.read_all(path),
    ):
        with pytest.raises(error):
            call()


def test_truncated_file_at_section_boundaries(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    good = tmp_path / "good.kvpt"
    KvCheckpointWriter(None).write(checkpoint, good)
    full = good.read_bytes()
    reader = KvCheckpointReader(None)
    header = reader.read_header(good)
    info = _layout(full, header)
    layer1_offset = int(info["entries"][1][1])
    cuts = sorted(
        {
            0,
            10,
            39,
            40,
            41,
            KV_HEADER_SIZE + header.meta_comp_len - 1,
            KV_HEADER_SIZE + header.meta_comp_len,
            int(info["table_offset"]) + 2,
            int(info["entries_offset"]) - 1,
            int(info["entries_offset"]),
            int(info["entries_offset"]) + 10,
            layer1_offset - 1,
            layer1_offset,
            layer1_offset + 1,
            len(full) - 1,
        }
    )
    for cut in cuts:
        truncated = tmp_path / f"cut-{cut}.kvpt"
        truncated.write_bytes(full[:cut])
        with pytest.raises(FormatError):
            reader.read_all(truncated)


# --- missing / malformed layers ----------------------------------------------------------


def test_missing_and_unknown_layers_are_reported(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    path = tmp_path / "two-layers.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    good = path.read_bytes()
    header = KvCheckpointReader(None).read_header(path)
    info = _layout(good, header)
    reader = KvCheckpointReader(None)

    # table with one entry only (count patched to 1)
    raw = bytearray(good)
    struct.pack_into("<I", raw, int(info["table_offset"]), 1)
    path.write_bytes(bytes(raw))
    assert [entry.chunk_id for entry in reader.read_chunk_table(path)] == [0]
    with pytest.raises(CorruptDataError, match="table has 1 layers, meta says 2"):
        reader.read_all(path)
    with pytest.raises(ChunkNotFoundError, match="layer 1 not found"):
        reader.read_layer(path, 1)
    with pytest.raises(ChunkNotFoundError, match="layer 7"):
        reader.read_layer(path, 7)

    # count matches n_layers but layer ids are {0, 2}: layer 1 is missing
    raw = bytearray(good)
    struct.pack_into("<I", raw, _entry_offset(info, 1), 2)
    path.write_bytes(bytes(raw))
    with pytest.raises(ChunkNotFoundError, match=r"missing layer\(s\) \[1\]"):
        reader.read_all(path)

    # invalid layer indices
    path.write_bytes(good)
    for bad in (-1, True, "0"):
        with pytest.raises(ChunkNotFoundError, match="invalid layer index"):
            reader.read_layer(path, bad)  # type: ignore[arg-type]


def test_table_validation_errors(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    base = tmp_path / "base.kvpt"
    KvCheckpointWriter(None).write(checkpoint, base)
    good = base.read_bytes()
    reader = KvCheckpointReader(None)
    header = reader.read_header(base)
    info = _layout(good, header)
    table_offset = int(info["table_offset"])
    entry0 = _entry_offset(info, 0)
    entry1 = _entry_offset(info, 1)

    # duplicate chunk_id
    raw = bytearray(good)
    struct.pack_into("<I", raw, entry1, 0)
    path = tmp_path / "dup.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="duplicate chunk_id"):
        reader.read_chunk_table(path)

    # layer count above the limit
    raw = bytearray(good)
    struct.pack_into("<I", raw, table_offset, MAX_KV_LAYERS + 1)
    path = tmp_path / "too-many.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="exceeds limit"):
        reader.read_chunk_table(path)

    # zero layers
    raw = bytearray(good)
    struct.pack_into("<I", raw, table_offset, 0)
    path = tmp_path / "zero.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="no layers"):
        reader.read_chunk_table(path)

    # empty frame lengths in an entry
    raw = bytearray(good)
    struct.pack_into("<I", raw, entry0 + 12, 0)  # comp_len = 0
    path = tmp_path / "empty-comp.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="empty frame lengths"):
        reader.read_chunk_table(path)
    raw = bytearray(good)
    struct.pack_into("<I", raw, entry0 + 16, 0)  # uncomp_len = 0
    path = tmp_path / "empty-uncomp.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="empty frame lengths"):
        reader.read_chunk_table(path)

    # data offset pointing beyond the file
    raw = bytearray(good)
    struct.pack_into("<Q", raw, entry0 + 4, len(good) + 10)
    path = tmp_path / "offset.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="out of file bounds"):
        reader.read_chunk_table(path)

    # data offset overlapping the chunk table
    raw = bytearray(good)
    struct.pack_into("<Q", raw, entry0 + 4, table_offset)
    path = tmp_path / "overlap.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="out of file bounds"):
        reader.read_chunk_table(path)

    # meta length forged beyond EOF
    raw = bytearray(good)
    struct.pack_into("<I", raw, 8, len(good))  # meta_comp_len -> beyond EOF
    path = tmp_path / "meta-too-long.kvpt"
    path.write_bytes(bytes(raw))
    with pytest.raises(TruncatedFileError, match="META frame is truncated"):
        reader.read_meta(path)


def test_unpack_errors_are_wrapped_as_corrupt_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = _sample_checkpoint(n_layers=2)
    path = tmp_path / "unpack.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("bad shape")

    with monkeypatch.context() as patch:
        patch.setattr(kv_format, "unpack_layer", _boom)
        with pytest.raises(CorruptDataError, match="invalid layer 0 content: bad shape"):
            reader.read_layer(path, 0)
        with pytest.raises(CorruptDataError, match="invalid kv checkpoint content: bad shape"):
            reader.read_all(path)


def test_read_layer_recovers_one_layer_when_meta_is_intact(tmp_path: Path) -> None:
    # a single-layer checkpoint: read_layer(0) reads header+META+table+one frame
    checkpoint = _sample_checkpoint(n_layers=1, d_kv=2)
    path = tmp_path / "single.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    raw = path.read_bytes()
    header = reader.read_header(path)
    info = _layout(raw, header)
    assert info["count"] == 1
    assert reader.read_layer(path, 0) == checkpoint.layers[0]
    # corrupt layer 0 -> read_layer fails but read_meta is unaffected
    corrupted = bytearray(raw)
    corrupted[info["entries"][0][1] + 1] ^= 0xFF
    path.write_bytes(bytes(corrupted))
    assert reader.read_meta(path) == checkpoint.meta
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_layer(path, 0)


# --- dictionary handling ----------------------------------------------------------------


def test_dict_checkpoint_requires_dictionary_in_reader(
    dict_bytes: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "with-dict.kvpt"
    checkpoint = _sample_checkpoint()
    KvCheckpointWriter(dict_bytes).write(checkpoint, path)
    plain_reader = KvCheckpointReader(None)

    # header/table do not need the dictionary; any decompression does
    assert plain_reader.read_header(path).comp_id == COMP_ZSTD_DICT
    assert len(plain_reader.read_chunk_table(path)) == 2
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_meta(path)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_layer(path, 0)
    with pytest.raises(DictionaryError, match="no dictionary"):
        plain_reader.read_all(path)


def test_plain_checkpoint_is_readable_with_dictionary_configured(
    dict_bytes: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "plain.kvpt"
    checkpoint = _sample_checkpoint()
    KvCheckpointWriter(None).write(checkpoint, path)
    assert KvCheckpointReader(dict_bytes).read_header(path).comp_id == COMP_ZSTD_PLAIN
    assert KvCheckpointReader(dict_bytes).read_all(path) == checkpoint


def test_from_dict_path_and_bad_dictionaries(dict_bytes: bytes, tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint()
    path = tmp_path / "from-dict.kvpt"
    KvCheckpointWriter.from_dict_path(DICT_PATH).write(checkpoint, path)
    reader = KvCheckpointReader.from_dict_path(DICT_PATH)
    assert reader.read_header(path).comp_id == COMP_ZSTD_DICT
    plain_path = tmp_path / "plain.kvpt"
    KvCheckpointWriter.from_dict_path(None).write(checkpoint, plain_path)
    assert (
        KvCheckpointReader.from_dict_path(None).read_header(plain_path).comp_id
        == COMP_ZSTD_PLAIN
    )

    missing = tmp_path / "nope.dict"
    with pytest.raises(DictionaryError, match="not found"):
        KvCheckpointWriter.from_dict_path(missing)
    with pytest.raises(DictionaryError, match="not found"):
        KvCheckpointReader.from_dict_path(missing)
    with pytest.raises(DictionaryError):
        KvCheckpointWriter(b"")
    with pytest.raises(DictionaryError):
        KvCheckpointWriter(b"definitely not a zstd dictionary")
    with pytest.raises(DictionaryError):
        KvCheckpointReader(b"definitely not a zstd dictionary")
    assert dict_bytes


# --- content hash / atomic write / misc --------------------------------------------------


def test_read_all_detects_content_hash_mismatch(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint()
    forged_meta = replace(checkpoint.meta, content_hash="0" * 64)
    forged = KvCheckpoint(meta=forged_meta, layers=checkpoint.layers)
    path = tmp_path / "forged.kvpt"
    KvCheckpointWriter(None).write(forged, path)
    reader = KvCheckpointReader(None)
    assert reader.read_meta(path) == forged_meta
    assert reader.read_layer(path, 0) == checkpoint.layers[0]
    with pytest.raises(CorruptDataError, match="content_hash mismatch"):
        reader.read_all(path)


def test_atomic_overwrite_leaves_no_temp_files(tmp_path: Path) -> None:
    first = _sample_checkpoint()
    second = _sample_checkpoint(chunk_id=7)
    path = tmp_path / "nested" / "dir" / f"{first.capsule_id}.{first.chunk_id}.kvpt"
    writer = KvCheckpointWriter(None)
    writer.write(first, path)
    assert KvCheckpointReader(None).read_all(path) == first
    writer.write(second, path)
    assert KvCheckpointReader(None).read_all(path) == second
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_read_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        KvCheckpointReader(None).read_header(tmp_path / "missing.kvpt")
    with pytest.raises(FileNotFoundError):
        KvCheckpointReader(None).read_all(tmp_path / "missing.kvpt")


# --- meta codec --------------------------------------------------------------------------


def test_meta_codec_roundtrip() -> None:
    checkpoint = _sample_checkpoint(n_layers=3, n_heads=8, d_kv=16)
    meta = checkpoint.meta
    assert decode_kv_meta(encode_kv_meta(meta)) == meta


def test_meta_codec_rejects_malformed_documents() -> None:
    meta = _sample_checkpoint().meta
    base_doc: dict[str, Any] = msgpack.unpackb(encode_kv_meta(meta), raw=False)

    def mutate(key: str, value: Any = None, drop: bool = False) -> bytes:
        doc = dict(base_doc)
        if drop:
            doc.pop(key)
        else:
            doc[key] = value
        return bytes(msgpack.packb(doc, use_bin_type=True))

    with pytest.raises(CorruptDataError, match="msgpack"):
        decode_kv_meta(b"\xc1")  # reserved msgpack byte
    with pytest.raises(CorruptDataError, match="map"):
        decode_kv_meta(msgpack.packb([1, 2, 3]))
    with pytest.raises(CorruptDataError):
        decode_kv_meta(b"\x82\xa1a")  # truncated map

    bad_docs = [
        mutate("checkpoint_id", drop=True),
        mutate("checkpoint_id", "not-a-uuid"),
        mutate("checkpoint_id", str(uuid7().int)),
        mutate("checkpoint_id", str(uuid4())),  # not UUIDv7
        mutate("capsule_id", drop=True),
        mutate("capsule_id", "not-a-uuid"),
        mutate("capsule_id", 5),
        mutate("chunk_id", drop=True),
        mutate("chunk_id", -1),
        mutate("chunk_id", True),
        mutate("chunk_id", "1"),
        mutate("token_range", drop=True),
        mutate("token_range", "0-5"),
        mutate("token_range", [0]),
        mutate("token_range", [0, 1, 2]),
        mutate("token_range", [0, "5"]),
        mutate("token_range", [0, True]),
        mutate("token_range", [5, 5]),  # empty
        mutate("token_range", [6, 5]),  # start > end
        mutate("token_range", [-1, 5]),
        mutate("n_layers", 0),
        mutate("n_layers", True),
        mutate("n_layers", "2"),
        mutate("n_heads", 0),
        mutate("n_heads", False),
        mutate("d_kv", 0),
        mutate("d_kv", "8"),
        mutate("dtype", "uint8"),
        mutate("dtype", "int8"),
        mutate("dtype", 1),
        mutate("content_hash", "short"),
        mutate("content_hash", "A" * 64),
        mutate("created_at", "not-a-timestamp"),
        mutate("created_at", "2026-01-01T00:00:00"),  # naive
        mutate("created_at", 5),
    ]
    for bad in bad_docs:
        with pytest.raises(CorruptDataError):
            decode_kv_meta(bad)

    # unknown fields are ignored for forward compatibility
    tolerant = dict(base_doc)
    tolerant["future_field"] = 123
    decoded = decode_kv_meta(bytes(msgpack.packb(tolerant, use_bin_type=True)))
    assert decoded == meta


def test_meta_uses_utc_timestamp_and_timezone_roundtrip(tmp_path: Path) -> None:
    tz_plus3 = timezone(timedelta(hours=3))
    checkpoint = _sample_checkpoint(
        created_at=datetime(2026, 5, 6, 15, 0, 0, tzinfo=tz_plus3)
    )
    path = tmp_path / "tz.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    raw = path.read_bytes()
    meta_len = KvCheckpointReader(None).read_header(path).meta_comp_len
    meta_frame = raw[KV_HEADER_SIZE : KV_HEADER_SIZE + meta_len]
    meta_raw = zstd.ZstdDecompressor().decompress(meta_frame, max_output_size=1 << 20)
    doc = msgpack.unpackb(meta_raw, raw=False)
    assert doc["created_at"].endswith("+00:00")
    assert doc["token_range"] == [checkpoint.token_range.start, checkpoint.token_range.end]
    loaded = KvCheckpointReader(None).read_all(path)
    assert loaded.meta.created_at == checkpoint.meta.created_at  # same instant
    assert loaded.meta.dtype is KvCheckpointDtype.FLOAT32
    assert loaded.layers == checkpoint.layers


def test_reader_and_generator_agree_on_layers(tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(n_layers=2, d_kv=4)
    path = tmp_path / "gen.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    for layer_idx in range(2):
        expected = generate_fake_kv_layer(
            checkpoint.capsule_id, checkpoint.chunk_id, layer_idx, checkpoint.token_range, 4
        )
        assert reader.read_layer(path, layer_idx) == expected
        assert checkpoint.layers[layer_idx] == expected
    assert isinstance(KvCheckpointMeta.__dataclass_fields__, dict)


# --- compact float dtypes --------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_roundtrip_widths_and_partial_read(dtype_name: str, tmp_path: Path) -> None:
    checkpoint = _sample_checkpoint(dtype=KvCheckpointDtype(dtype_name), n_layers=2, d_kv=3)
    path = tmp_path / "f16.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    header = reader.read_header(path)
    assert header.version == 1
    meta = reader.read_meta(path)
    assert meta.dtype is KvCheckpointDtype(dtype_name)
    table = reader.read_chunk_table(path)
    elements = checkpoint.token_range.length * checkpoint.meta.d_kv
    assert [entry.uncompressed_len for entry in table] == [elements * 2, elements * 2]
    for layer_idx, layer in enumerate(checkpoint.layers):
        assert reader.read_layer(path, layer_idx) == layer
    loaded = reader.read_all(path)
    assert loaded == checkpoint
    # 16-bit values are exact on disk: re-packing the unpacked layers is stable
    for layer_idx, layer in enumerate(loaded.layers):
        assert pack_layer(layer, loaded.meta.dtype) == pack_layer(
            checkpoint.layers[layer_idx], checkpoint.meta.dtype
        )


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_partial_read_ignores_corrupted_other_layer(
    dtype_name: str, tmp_path: Path
) -> None:
    checkpoint = _sample_checkpoint(dtype=KvCheckpointDtype(dtype_name), n_layers=2, d_kv=3)
    path = tmp_path / "f16-partial.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    good = path.read_bytes()
    info = _layout(good, reader.read_header(path))
    layer0 = info["entries"][0]
    layer1 = info["entries"][1]

    # corrupt only layer 1: layer 0 remains readable, read_all fails on layer 1
    raw = bytearray(good)
    raw[layer1[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_layer(path, 0) == checkpoint.layers[0]
    with pytest.raises(ChecksumMismatchError, match="chunk 1"):
        reader.read_layer(path, 1)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)

    # corrupt only layer 0: layer 1 remains readable
    raw = bytearray(good)
    raw[layer0[1] + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert reader.read_layer(path, 1) == checkpoint.layers[1]
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_layer(path, 0)
    with pytest.raises(ChecksumMismatchError):
        reader.read_all(path)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_compact_dtype_raw_bytes_mismatch_detected_before_unpack(
    dtype_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _sample_checkpoint(dtype=KvCheckpointDtype(dtype_name), n_layers=2, d_kv=3)
    changed_value = 0.5 if original.layers[0][0][0] != 0.5 else 0.75
    modified0 = tuple(
        (changed_value, *row[1:]) for row in original.layers[0]
    )
    assert modified0 != original.layers[0]
    modified = KvCheckpoint(
        meta=original.meta, layers=(modified0, original.layers[1])
    )
    path = tmp_path / "raw-mismatch.kvpt"
    KvCheckpointWriter(None).write(modified, path)
    reader = KvCheckpointReader(None)
    assert reader.read_meta(path) == original.meta
    # partial reads still work: layer 1 is intact, layer 0 raw bytes are valid 16-bit floats
    assert reader.read_layer(path, 1) == original.layers[1]
    assert reader.read_layer(path, 0) == modified0

    def _must_not_unpack(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read_all unpacked layers before verifying content_hash")

    with monkeypatch.context() as patch:
        patch.setattr(kv_format, "unpack_layer", _must_not_unpack)
        with pytest.raises(CorruptDataError, match="content_hash mismatch"):
            reader.read_all(path)


def test_float32_legacy_content_hash_roundtrip(tmp_path: Path) -> None:
    # Hardcoded pre-float16 content hash + reading a float32 artifact written by the
    # unchanged v1 format code path.
    fixed_capsule_id = UUID("0195b7a0-0000-7000-8000-000000000001")
    checkpoint = make_kv_checkpoint(
        capsule_id=fixed_capsule_id,
        chunk_id=1,
        token_range=TokenRange(4, 9),
        created_at=T0,
        n_layers=2,
        n_heads=4,
        d_kv=3,
    )
    assert checkpoint.meta.dtype is KvCheckpointDtype.FLOAT32
    assert checkpoint.content_hash == (
        "8ae19540d544225b0d8cb2c3e1d09c53d0229f1d201c40a968bda315c07f2b9c"
    )
    path = tmp_path / "legacy32.kvpt"
    KvCheckpointWriter(None).write(checkpoint, path)
    reader = KvCheckpointReader(None)
    assert [e.uncompressed_len for e in reader.read_chunk_table(path)] == [
        5 * 3 * 4,
        5 * 3 * 4,
    ]
    loaded = reader.read_all(path)
    assert loaded == checkpoint
    assert reader.read_meta(path).content_hash == (
        "8ae19540d544225b0d8cb2c3e1d09c53d0229f1d201c40a968bda315c07f2b9c"
    )
