"""Numeric/storage regressions for BF16, with no optional model dependency."""

from __future__ import annotations

import math
import struct
from uuid import UUID

import pytest

from capsule_memory.core.adapter import (
    AdapterDtype,
    _coerce_matrix,
    compute_adapter_content_hash,
    compute_adapter_content_hash_from_raw,
    pack_matrix,
    unpack_matrix,
)
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpointDtype,
    _coerce_layer,
    compute_kv_content_hash,
    compute_kv_content_hash_from_raw,
    pack_layer,
    unpack_layer,
)


def _double(bits: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def _bf16_value(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        (0x0000000000000000, 0x0000),
        (0x8000000000000000, 0x8000),
        (0x3FF0100000000000, 0x3F80),  # even lower significand: tie rounds down
        (0x3FF0100000000001, 0x3F81),  # just above midpoint: no float32 double rounding
        (0x3FF02FFFFFFFFFFF, 0x3F81),  # just below odd/even midpoint
        (0x3FF0300000000000, 0x3F82),
        (0xBFF0100000000001, 0xBF81),
        (0x3790000000000000, 0x0000),  # half the smallest subnormal
        (0x3790000000000001, 0x0001),
        (0xB790000000000001, 0x8001),
        (0x380FDFFFFFFFFFFF, 0x007F),  # subnormal/normal midpoint
        (0x380FE00000000000, 0x0080),
        (0x47EFEFFFFFFFFFFF, 0x7F7F),  # just below finite overflow midpoint
    ],
)
def test_bfloat16_rounding(bits: int, expected: int) -> None:
    number = _double(bits)
    raw = struct.pack("<H", expected)
    adtype = AdapterDtype("bfloat16")
    kdtype = KvCheckpointDtype("bfloat16")
    for pack, unpack, coerce, dtype in (
        (pack_matrix, unpack_matrix, _coerce_matrix, adtype),
        (pack_layer, unpack_layer, _coerce_layer, kdtype),
    ):
        assert pack(((number,),), dtype) == raw
        unpacked = unpack(raw, 1, 1, dtype)
        assert unpacked[0][0] == _bf16_value(expected)
        assert pack(unpacked, dtype) == raw  # includes signed zero
        coerced = coerce(((number,),), 1, 1, "values", dtype=dtype)
        assert pack(coerced, dtype) == raw


@pytest.mark.parametrize("value", [_double(0x47EFF00000000000), -1e100, 1e100])
def test_bfloat16_overflow(value: float) -> None:
    for pack, coerce, dtype in (
        (pack_matrix, _coerce_matrix, AdapterDtype("bfloat16")),
        (pack_layer, _coerce_layer, KvCheckpointDtype("bfloat16")),
    ):
        with pytest.raises(ValueError, match="representable"):
            pack(((value,),), dtype)
        with pytest.raises(ValueError, match="representable"):
            coerce(((value,),), 1, 1, "values", dtype=dtype)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_bfloat16_domain_rejects_nonfinite(value: float) -> None:
    for pack, coerce, dtype in (
        (pack_matrix, _coerce_matrix, AdapterDtype("bfloat16")),
        (pack_layer, _coerce_layer, KvCheckpointDtype("bfloat16")),
    ):
        with pytest.raises(ValueError, match="finite"):
            pack(((value,),), dtype)
        with pytest.raises(ValueError, match="finite"):
            coerce(((value,),), 1, 1, "values", dtype=dtype)


def test_bfloat16_all_finite_encodings_roundtrip() -> None:
    # Every finite BF16 value is representable exactly by Python float.
    # The matrix spans more than one bounded packing block.
    encodings = tuple(bits for bits in range(65536) if bits & 0x7F80 != 0x7F80)
    raw = struct.pack(f"<{len(encodings)}H", *encodings)
    for pack, unpack, dtype in (
        (pack_matrix, unpack_matrix, AdapterDtype("bfloat16")),
        (pack_layer, unpack_layer, KvCheckpointDtype("bfloat16")),
    ):
        matrix = unpack(raw, 1, len(encodings), dtype)
        assert matrix[0] == tuple(map(_bf16_value, encodings))
        assert pack(matrix, dtype) == raw
        with pytest.raises(ValueError, match="bytes"):
            unpack(raw[:-1], 1, len(encodings), dtype)


def test_bfloat16_raw_hash_regression() -> None:
    # Fixed bit patterns, independent of fake generation and the new packer.
    a = bytes.fromhex("803f00c0")
    b = bytes.fromhex("003f0080")
    params = {
        "name": "bf16", "role": "test", "rank": 1, "alpha": 2.0, "d_model": 2,
        "target_modules": ("q_proj",), "dtype": AdapterDtype("bfloat16"),
    }
    assert compute_adapter_content_hash_from_raw(**params, raw_a=a, raw_b=b) == (
        "bbce906f3dce4f1857d45dab799adec9935536197847a657e85e500c92a5e031"
    )
    assert compute_adapter_content_hash(
        **params, matrix_a=((1.0,), (-2.0,)), matrix_b=((0.5, -0.0),)
    ) == "bbce906f3dce4f1857d45dab799adec9935536197847a657e85e500c92a5e031"
    kparams = {
        "capsule_id": UUID("0195b7a0-0000-7000-8000-000000000001"),
        "chunk_id": 0, "token_range": TokenRange(0, 2), "n_layers": 2,
        "n_heads": 1, "d_kv": 1, "dtype": KvCheckpointDtype("bfloat16"),
    }
    assert compute_kv_content_hash_from_raw(**kparams, raw_layers=(a, b)) == (
        "f5d90ed3b5ec24161d3596bfc5394e2e6bddc934f9ee903cd8428b0b90057cf7"
    )
    assert compute_kv_content_hash(
        **kparams, layers=(((1.0,), (-2.0,)), ((0.5,), (-0.0,)))
    ) == "f5d90ed3b5ec24161d3596bfc5394e2e6bddc934f9ee903cd8428b0b90057cf7"


def test_bfloat16_boundary_hash_vectors() -> None:
    a = bytes.fromhex("813f0080")
    b = bytes.fromhex("01007f7f")
    max_finite = (2 - 2**-7) * 2**127
    params = {
        "name": "bf-test", "role": "test", "rank": 1, "alpha": 1.0, "d_model": 2,
        "target_modules": ("proj",), "dtype": AdapterDtype("bfloat16"),
    }
    assert compute_adapter_content_hash_from_raw(**params, raw_a=a, raw_b=b) == (
        "5b48c3e7ee4368992c8eb991fba2bf5e7d7a5c9643e9e9491cd9f328f79a8f66"
    )
    assert compute_adapter_content_hash(
        **params, matrix_a=((1.0078125,), (-0.0,)), matrix_b=((2**-133, max_finite),)
    ) == "5b48c3e7ee4368992c8eb991fba2bf5e7d7a5c9643e9e9491cd9f328f79a8f66"
    kparams = {
        "capsule_id": UUID("018f0000-0000-7000-8000-000000000001"), "chunk_id": 0,
        "token_range": TokenRange(0, 1), "n_layers": 2, "n_heads": 1, "d_kv": 2,
        "dtype": KvCheckpointDtype("bfloat16"),
    }
    assert compute_kv_content_hash_from_raw(**kparams, raw_layers=(a, b)) == (
        "76b5a846bc1c9112071118f15f560a48c1dbcbe75cb0c26b5f0192b0bb0cff3d"
    )
    assert compute_kv_content_hash(
        **kparams, layers=(((1.0078125, -0.0),), ((2**-133, max_finite),))
    ) == "76b5a846bc1c9112071118f15f560a48c1dbcbe75cb0c26b5f0192b0bb0cff3d"
