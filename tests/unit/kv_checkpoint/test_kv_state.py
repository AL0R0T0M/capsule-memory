"""KVPT v2 tests: real-state domain models, raw-byte hashes, same-prefix metadata, format."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import msgpack
import pytest

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpointDtype,
    KvCheckpointState,
    KvCheckpointStateMeta,
    compute_kv_state_content_hash_from_raw,
    compute_kv_state_sha256,
    compute_prefix_sha256,
    make_kv_checkpoint,
    make_kv_state_checkpoint,
)
from capsule_memory.format.header import (
    ChecksumMismatchError,
    CorruptDataError,
    FormatError,
    UnsupportedVersionError,
)
from capsule_memory.format.kv_checkpoint import (
    KV_HEADER_SIZE,
    KV_VERSION_V2,
    KvCheckpointReader,
    KvCheckpointWriter,
    decode_kv_state_meta,
    encode_kv_state_meta,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
FP = "a" * 64


@pytest.fixture
def dict_bytes() -> bytes:
    return (Path(__file__).resolve().parents[2] / "fixtures" / "zstd.dict").read_bytes()


def _state(**overrides: Any) -> KvCheckpointState:
    params: dict[str, Any] = {
        "capsule_id": uuid7(),
        "chunk_id": 0,
        "token_range": TokenRange(0, 3),
        "created_at": T0,
        "state": b"raw-llama-cpp-state-bytes",
        "model_fingerprint": FP,
        "n_ctx": 4096,
        "rope_theta": 10000.0,
        "tokenizer_id": "llama_cpp:gguf:test",
        "prefix_tokens": (1, 2, 3),
        "dtype": KvCheckpointDtype.FLOAT32,
    }
    params.update(overrides)
    return make_kv_state_checkpoint(**params)


def _forged(state: KvCheckpointState, meta: KvCheckpointStateMeta) -> KvCheckpointState:
    """Bypass dataclass validation to write tampered artifacts for reader tests."""
    forged = object.__new__(KvCheckpointState)
    object.__setattr__(forged, "meta", meta)
    object.__setattr__(forged, "state", state.state)
    return forged


# --- core models and hashes ---------------------------------------------------------------


def test_state_checkpoint_fields_hashes_and_properties() -> None:
    capsule_id = uuid7()
    state = _state(capsule_id=capsule_id, state=b"abc", prefix_tokens=(7, 8, 9, 10))
    meta = state.meta
    assert isinstance(meta, KvCheckpointStateMeta)
    assert state.checkpoint_id == meta.checkpoint_id
    assert state.capsule_id == capsule_id
    assert state.chunk_id == 0
    assert state.token_range == TokenRange(0, 3)
    assert state.content_hash == meta.content_hash
    assert meta.model_fingerprint == FP
    assert meta.n_ctx == 4096
    assert meta.rope_theta == 10000.0
    assert meta.tokenizer_id == "llama_cpp:gguf:test"
    assert meta.dtype is KvCheckpointDtype.FLOAT32
    assert meta.prefix_token_count == 4
    assert meta.prefix_sha256 == compute_prefix_sha256((7, 8, 9, 10))
    assert meta.state_sha256 == hashlib.sha256(b"abc").hexdigest()
    assert meta.state_sha256 == compute_kv_state_sha256(b"abc")
    assert state.state == b"abc"
    # deterministic content hash for the same inputs (checkpoint_id/created_at excluded)
    again = make_kv_state_checkpoint(
        capsule_id=capsule_id,
        chunk_id=0,
        token_range=TokenRange(0, 3),
        created_at=T0 + timedelta(hours=1),
        state=b"abc",
        model_fingerprint=FP,
        n_ctx=4096,
        rope_theta=10000.0,
        tokenizer_id="llama_cpp:gguf:test",
        prefix_tokens=(7, 8, 9, 10),
        dtype=KvCheckpointDtype.FLOAT32,
    )
    assert again.meta.content_hash == meta.content_hash
    assert again.meta.checkpoint_id != meta.checkpoint_id
    # any content field changes the hash
    other = _state(capsule_id=capsule_id, state=b"abd", prefix_tokens=(7, 8, 9, 10))
    assert other.meta.content_hash != meta.content_hash


def test_prefix_hash_is_order_and_token_sensitive() -> None:
    assert compute_prefix_sha256((1, 2, 3)) == compute_prefix_sha256([1, 2, 3])
    assert compute_prefix_sha256((1, 2, 3)) != compute_prefix_sha256((1, 3, 2))
    assert compute_prefix_sha256((1, 2)) != compute_prefix_sha256((1, 2, 0))
    for bad in ((), [True], [-1], ["1"], [2**32], "abc", b"abc", 5):
        with pytest.raises(ValueError):
            compute_prefix_sha256(bad)  # type: ignore[arg-type]


def test_rope_theta_optional_and_normalized() -> None:
    state = _state(rope_theta=None)
    assert state.meta.rope_theta is None
    state_int = _state(rope_theta=500000)
    assert state_int.meta.rope_theta == 500000.0
    for bad in (0, -1.0, float("nan"), float("inf"), True, "10000"):
        with pytest.raises(ValueError, match="rope_theta"):
            _state(rope_theta=bad)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"state": b""}, "non-empty"),
        ({"state": "not-bytes"}, "bytes"),
        ({"prefix_tokens": ()}, "prefix_tokens"),
        ({"model_fingerprint": "abc"}, "model_fingerprint"),
        ({"model_fingerprint": "A" * 64}, "model_fingerprint"),
        ({"n_ctx": 0}, "n_ctx"),
        ({"tokenizer_id": "  "}, "tokenizer_id"),
        ({"tokenizer_id": 5}, "tokenizer_id"),
        ({"dtype": "int8"}, "dtype"),
        ({"created_at": datetime(2026, 1, 1, 12, 0, 0)}, "timezone-aware"),
        ({"token_range": TokenRange(3, 3)}, "token_range"),
        ({"chunk_id": -1}, "chunk_id"),
    ],
)
def test_make_state_checkpoint_rejects_invalid(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _state(**overrides)


def test_state_model_rejects_tampered_bytes_and_bad_meta() -> None:
    good = _state()
    with pytest.raises(ValueError, match="state_sha256"):
        KvCheckpointState(meta=good.meta, state=b"different-bytes")
    with pytest.raises(ValueError, match="meta must be"):
        KvCheckpointState(meta="not-meta", state=b"x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        KvCheckpointState(meta=good.meta, state=b"")
    with pytest.raises(ValueError, match="bytes"):
        KvCheckpointState(meta=good.meta, state="not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefix_token_count"):
        replace(good.meta, prefix_token_count=0)
    bad_meta = replace(good.meta, state_sha256="0" * 64)
    with pytest.raises(ValueError, match="state_sha256"):
        KvCheckpointState(meta=bad_meta, state=good.state)


def test_state_content_hash_raw_validation() -> None:
    state = _state()
    meta = state.meta
    kwargs: dict[str, Any] = {
        "capsule_id": meta.capsule_id,
        "chunk_id": meta.chunk_id,
        "token_range": meta.token_range,
        "model_fingerprint": meta.model_fingerprint,
        "n_ctx": meta.n_ctx,
        "rope_theta": meta.rope_theta,
        "tokenizer_id": meta.tokenizer_id,
        "state_sha256": meta.state_sha256,
        "prefix_sha256": meta.prefix_sha256,
        "prefix_token_count": meta.prefix_token_count,
        "dtype": meta.dtype,
        "raw_state": state.state,
    }
    assert compute_kv_state_content_hash_from_raw(**kwargs) == meta.content_hash
    for bad in ({"raw_state": "text"}, {"prefix_token_count": 0}, {"model_fingerprint": "x"}):
        with pytest.raises(ValueError):
            compute_kv_state_content_hash_from_raw(**{**kwargs, **bad})
    with pytest.raises(ValueError):
        compute_kv_state_sha256("text")  # type: ignore[arg-type]


# --- META codec ---------------------------------------------------------------------------


def test_encode_errors_are_wrapped() -> None:
    from capsule_memory.format.kv_checkpoint import encode_kv_meta

    bad_state = _state().meta
    object.__setattr__(bad_state, "model_fingerprint", object())
    with pytest.raises(FormatError, match="cannot encode kv state meta"):
        encode_kv_state_meta(bad_state)
    v1_meta = make_kv_checkpoint(
        capsule_id=uuid7(),
        chunk_id=0,
        token_range=TokenRange(0, 3),
        created_at=T0,
        n_layers=1,
        n_heads=1,
        d_kv=2,
    ).meta
    object.__setattr__(v1_meta, "chunk_id", object())
    with pytest.raises(FormatError, match="cannot encode kv meta"):
        encode_kv_meta(v1_meta)


def test_state_meta_codec_roundtrip_and_malformed() -> None:
    meta = _state().meta
    raw = encode_kv_state_meta(meta)
    assert decode_kv_state_meta(raw) == meta
    with pytest.raises(CorruptDataError, match="msgpack"):
        decode_kv_state_meta(b"not-msgpack")
    with pytest.raises(CorruptDataError, match="must be a map"):
        decode_kv_state_meta(msgpack.packb([1, 2, 3]))
    base = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    assert isinstance(base, dict)
    mutations: list[dict[str, Any]] = [
        {"checkpoint_id": "not-a-uuid"},
        {"capsule_id": "not-a-uuid"},
        {"created_at": "not-a-date"},
        {"dtype": "int8"},
        {"token_range": "oops"},
        {"token_range": [0]},
        {"token_range": [0, "3"]},
        {"token_range": [3, 1]},
        {"rope_theta": "x"},
        {"rope_theta": True},
        {"n_ctx": "4096"},
        {"prefix_token_count": "3"},
        {"model_fingerprint": "short"},
        {"tokenizer_id": " "},
        {"content_hash": ""},
    ]
    for patch in mutations:
        with pytest.raises(CorruptDataError):
            decode_kv_state_meta(msgpack.packb({**base, **patch}))
    missing = {k: v for k, v in base.items() if k != "state_sha256"}
    with pytest.raises(CorruptDataError, match="state_sha256"):
        decode_kv_state_meta(msgpack.packb(missing))


# --- KVPT v2 format -----------------------------------------------------------------------


@pytest.mark.parametrize("use_dict", [False, True], ids=["plain", "dict"])
def test_state_format_roundtrip(use_dict: bool, dict_bytes: bytes, tmp_path: Path) -> None:
    state = _state()
    dictionary = dict_bytes if use_dict else None
    path = tmp_path / f"{state.capsule_id}.0.kvpt"
    writer = KvCheckpointWriter(dictionary)
    reader = KvCheckpointReader(dictionary)
    writer.write_state(state, path)
    header = reader.read_header(path)
    assert header.version == KV_VERSION_V2
    assert header.comp_id == (0x01 if use_dict else 0x02)
    assert reader.read_state_meta(path) == state.meta
    assert reader.read_state(path) == state
    table = reader.read_chunk_table(path)
    assert len(table) == 1
    assert table[0].chunk_id == 0
    assert table[0].uncompressed_len == len(state.state)
    assert path.read_bytes()[:4] == b"KVPT"


def test_v1_and_v2_apis_are_version_guarded(tmp_path: Path) -> None:
    v1_checkpoint = make_kv_checkpoint(
        capsule_id=uuid7(),
        chunk_id=0,
        token_range=TokenRange(0, 3),
        created_at=T0,
        n_layers=1,
        n_heads=1,
        d_kv=2,
    )
    v1_path = tmp_path / "v1.kvpt"
    KvCheckpointWriter(None).write(v1_checkpoint, v1_path)
    v2_path = tmp_path / "v2.kvpt"
    state = _state()
    KvCheckpointWriter(None).write_state(state, v2_path)
    reader = KvCheckpointReader(None)
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v2"):
        reader.read_state_meta(v1_path)
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v2"):
        reader.read_state(v1_path)
    assert reader.read_state_meta(v2_path) == state.meta
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v1"):
        reader.read_meta(v2_path)
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v1"):
        reader.read_all(v2_path)
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v1"):
        reader.read_layer(v2_path, 0)


def _offsets(path: Path, reader: KvCheckpointReader) -> tuple[int, int, int]:
    raw = path.read_bytes()
    header = reader.read_header(path)
    table_offset = KV_HEADER_SIZE + header.meta_comp_len
    entries_offset = table_offset + 4
    (data_offset,) = struct.unpack_from("<Q", raw, entries_offset + 4)
    return 40, data_offset, len(raw)


def test_state_format_crc_truncation_and_tamper(tmp_path: Path) -> None:
    state = _state()
    path = tmp_path / "state.kvpt"
    KvCheckpointWriter(None).write_state(state, path)
    reader = KvCheckpointReader(None)
    meta_off, data_off, size = _offsets(path, reader)
    original = path.read_bytes()

    # META CRC tamper
    raw = bytearray(original)
    raw[meta_off + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ChecksumMismatchError, match="META"):
        reader.read_state(path)
    # state frame CRC tamper
    raw = bytearray(original)
    raw[data_off + 1] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        reader.read_state(path)
    # header checksum tamper
    raw = bytearray(original)
    raw[16] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(FormatError):
        reader.read_state(path)
    # truncations at every structural boundary
    for cut in (0, 10, 39, 40, meta_off + 1, data_off - 1, data_off, data_off + 1, size - 1):
        path.write_bytes(original[:cut])
        with pytest.raises(FormatError):
            reader.read_state(path)
    # unknown version is rejected, 2 is accepted
    raw = bytearray(original)
    raw[4] = 3
    path.write_bytes(bytes(raw))
    with pytest.raises(UnsupportedVersionError):
        reader.read_header(path)


def test_state_format_rejects_forged_hashes_and_table(tmp_path: Path) -> None:
    good = _state()
    reader = KvCheckpointReader(None)
    writer = KvCheckpointWriter(None)

    # forged state_sha256 (raw bytes no longer match META)
    bad_sha = _forged(good, replace(good.meta, state_sha256="0" * 64))
    path_sha = tmp_path / "bad-sha.kvpt"
    writer.write_state(bad_sha, path_sha)
    with pytest.raises(CorruptDataError, match="state_sha256 mismatch"):
        reader.read_state(path_sha)

    # forged content_hash (raw bytes and state_sha256 match, content hash does not)
    bad_content = _forged(good, replace(good.meta, content_hash="0" * 64))
    path_content = tmp_path / "bad-content.kvpt"
    writer.write_state(bad_content, path_content)
    with pytest.raises(CorruptDataError, match="content_hash mismatch"):
        reader.read_state(path_content)

    # table entry with chunk_id != 0 is rejected for v2
    path_table = tmp_path / "bad-table.kvpt"
    writer.write_state(good, path_table)
    raw = bytearray(path_table.read_bytes())
    header = reader.read_header(path_table)
    entry_offset = KV_HEADER_SIZE + header.meta_comp_len + 4
    struct.pack_into("<I", raw, entry_offset, 1)
    path_table.write_bytes(bytes(raw))
    with pytest.raises(CorruptDataError, match="chunk_id 0"):
        reader.read_state(path_table)

    # a table claiming two frames is rejected before any state is returned (the fake
    # second entry points before the table end / data is out of bounds)
    raw = bytearray(path_table.read_bytes())
    struct.pack_into("<I", raw, entry_offset, 0)
    count_offset = KV_HEADER_SIZE + header.meta_comp_len
    struct.pack_into("<I", raw, count_offset, 2)
    path_table.write_bytes(bytes(raw))
    with pytest.raises(FormatError):
        reader.read_state(path_table)


def test_state_format_missing_file_and_empty_meta(tmp_path: Path) -> None:
    reader = KvCheckpointReader(None)
    with pytest.raises(FileNotFoundError):
        reader.read_state(tmp_path / "missing.kvpt")
    state = _state()
    path = tmp_path / "truncated-meta.kvpt"
    KvCheckpointWriter(None).write_state(state, path)
    header = reader.read_header(path)
    raw = bytearray(path.read_bytes())
    # corrupt the META zstd frame while fixing its CRC -> decompression/decoding error
    raw[KV_HEADER_SIZE] ^= 0xFF
    # recompute META frame CRC into the header so the error comes from decompress/decode
    meta_frame = bytes(raw[KV_HEADER_SIZE : KV_HEADER_SIZE + header.meta_comp_len])
    struct.pack_into("<I", raw, 16, zlib.crc32(meta_frame) & 0xFFFFFFFF)
    path.write_bytes(bytes(raw))
    with pytest.raises(FormatError):
        reader.read_state(path)
