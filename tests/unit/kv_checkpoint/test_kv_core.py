"""Tests for core/kv_checkpoint.py: KV checkpoint models, fake layers, content hash."""

from __future__ import annotations

import math
import struct
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpoint,
    KvCheckpointDtype,
    KvCheckpointMeta,
    _coerce_layer,
    compute_kv_content_hash,
    generate_fake_kv_layer,
    make_kv_checkpoint,
    pack_layer,
    unpack_layer,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
CAPSULE_ID = UUID("0195b7a0-0000-7000-8000-00000000000a")
RANGE = TokenRange(10, 14)  # 4 tokens
D_KV = 8


def _make(**overrides: Any) -> KvCheckpoint:
    params: dict[str, Any] = {
        "capsule_id": CAPSULE_ID,
        "chunk_id": 0,
        "token_range": RANGE,
        "created_at": T0,
        "n_layers": 2,
        "n_heads": 4,
        "d_kv": D_KV,
    }
    params.update(overrides)
    return make_kv_checkpoint(**params)


# --- generation --------------------------------------------------------------------------


def test_checkpoint_is_deterministic_for_same_spec() -> None:
    first = _make()
    second = _make()
    assert first.layers == second.layers
    assert first.meta.content_hash == second.meta.content_hash
    assert first.content_hash == first.meta.content_hash
    assert first.checkpoint_id != second.checkpoint_id  # fresh UUIDv7 per checkpoint
    # checkpoint_id and created_at are not part of the content hash
    third = _make(created_at=T0.replace(year=2027), checkpoint_id=uuid7())
    assert third.meta.content_hash == first.meta.content_hash
    assert third.layers == first.layers


def test_layer_shape_range_and_float32_exactness() -> None:
    checkpoint = _make()
    assert len(checkpoint.layers) == 2
    scale = 1.0 / math.sqrt(D_KV)
    for layer in checkpoint.layers:
        assert len(layer) == RANGE.length  # one row per token of the chunk
        assert all(len(row) == D_KV for row in layer)
        for row in layer:
            for value in row:
                assert -scale - 1e-7 <= value <= scale + 1e-7
                # exact float32 round trip
                assert struct.unpack("<f", struct.pack("<f", value))[0] == value
        flat = [value for row in layer for value in row]
        assert len(set(flat)) > len(flat) // 2  # hash stream, not a constant
    assert checkpoint.layers[0] != checkpoint.layers[1]  # layer_idx is part of the seed
    # pack/unpack roundtrip via the model's own dtype
    for layer in checkpoint.layers:
        raw = pack_layer(layer)
        assert len(raw) == RANGE.length * D_KV * 4
        assert unpack_layer(raw, RANGE.length, D_KV) == layer


def test_generation_depends_on_every_seed_field() -> None:
    base = generate_fake_kv_layer(CAPSULE_ID, 0, 0, RANGE, D_KV)
    variants = [
        generate_fake_kv_layer(uuid7(), 0, 0, RANGE, D_KV),
        generate_fake_kv_layer(CAPSULE_ID, 1, 0, RANGE, D_KV),
        generate_fake_kv_layer(CAPSULE_ID, 0, 1, RANGE, D_KV),
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, TokenRange(10, 15), D_KV),
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, TokenRange(11, 15), D_KV),
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, RANGE, D_KV + 1),
    ]
    for variant in variants:
        assert variant != base


def test_short_token_range_length_sets_row_count() -> None:
    layer = generate_fake_kv_layer(CAPSULE_ID, 3, 0, TokenRange(0, 1), 4)
    assert len(layer) == 1 and len(layer[0]) == 4
    scaled = generate_fake_kv_layer(CAPSULE_ID, 3, 0, TokenRange(0, 20), 4)
    assert len(scaled) == 20


def test_generate_fake_kv_layer_validation() -> None:
    with pytest.raises(ValueError, match="capsule_id"):
        generate_fake_kv_layer(uuid4(), 0, 0, RANGE, D_KV)
    with pytest.raises(ValueError, match="capsule_id"):
        generate_fake_kv_layer(str(CAPSULE_ID), 0, 0, RANGE, D_KV)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_id"):
        generate_fake_kv_layer(CAPSULE_ID, -1, 0, RANGE, D_KV)
    with pytest.raises(ValueError, match="chunk_id"):
        generate_fake_kv_layer(CAPSULE_ID, True, 0, RANGE, D_KV)
    with pytest.raises(ValueError, match="layer_idx"):
        generate_fake_kv_layer(CAPSULE_ID, 0, -1, RANGE, D_KV)
    with pytest.raises(ValueError, match="token_range"):
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, TokenRange(5, 5), D_KV)
    with pytest.raises(ValueError, match="token_range"):
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, (0, 4), D_KV)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="d_kv"):
        generate_fake_kv_layer(CAPSULE_ID, 0, 0, RANGE, 0)
    for bad_dtype in ("bfloat16", "int8", "float64", ""):
        with pytest.raises(ValueError, match="dtype"):
            generate_fake_kv_layer(
                CAPSULE_ID, 0, 0, RANGE, D_KV, dtype=bad_dtype  # type: ignore[arg-type]
            )


# --- models ------------------------------------------------------------------------------


def test_make_kv_checkpoint_defaults_and_properties() -> None:
    checkpoint_id = uuid7()
    checkpoint = make_kv_checkpoint(
        capsule_id=CAPSULE_ID,
        chunk_id=2,
        token_range=TokenRange(0, 3),
        created_at=T0,
        checkpoint_id=checkpoint_id,
    )
    assert checkpoint.checkpoint_id == checkpoint_id
    assert checkpoint_id.version == 7
    assert checkpoint.capsule_id == CAPSULE_ID
    assert checkpoint.chunk_id == 2
    assert checkpoint.token_range == TokenRange(0, 3)
    meta = checkpoint.meta
    assert (meta.n_layers, meta.n_heads, meta.d_kv) == (2, 4, 64)
    assert meta.dtype is KvCheckpointDtype.FLOAT32
    assert meta.created_at == T0
    assert len(checkpoint.layers) == 2
    assert all(len(layer) == 3 and len(layer[0]) == 64 for layer in checkpoint.layers)
    assert len(meta.content_hash) == 64
    assert meta.content_hash == checkpoint.content_hash
    assert checkpoint.meta == KvCheckpointMeta(
        checkpoint_id=checkpoint_id,
        capsule_id=CAPSULE_ID,
        chunk_id=2,
        token_range=TokenRange(0, 3),
        n_layers=2,
        n_heads=4,
        d_kv=64,
        dtype=KvCheckpointDtype.FLOAT32,
        content_hash=meta.content_hash,
        created_at=T0,
    )


def test_content_hash_changes_with_hyperparameters_and_layers() -> None:
    base = _make()
    params: dict[str, Any] = {
        "capsule_id": base.capsule_id,
        "chunk_id": base.chunk_id,
        "token_range": base.token_range,
        "n_layers": base.meta.n_layers,
        "n_heads": base.meta.n_heads,
        "d_kv": base.meta.d_kv,
        "dtype": base.meta.dtype,
    }
    assert compute_kv_content_hash(**params, layers=base.layers) == base.content_hash
    # n_heads and capsule_id are not used by the fake generator, but they are content
    assert compute_kv_content_hash(**{**params, "n_heads": 8}, layers=base.layers) != (
        base.content_hash
    )
    assert compute_kv_content_hash(
        **{**params, "capsule_id": uuid7()}, layers=base.layers
    ) != base.content_hash
    # a single mutated layer value changes the hash
    mutated = (tuple((0.5, *row[1:]) for row in base.layers[0]), base.layers[1])
    assert compute_kv_content_hash(**params, layers=mutated) != base.content_hash
    # dtype is part of the canonical document
    assert compute_kv_content_hash(
        **{**params, "dtype": "float32"}, layers=base.layers
    ) == base.content_hash
    other = _make(chunk_id=9)
    assert other.content_hash != base.content_hash


def test_checkpoint_coerces_inputs_and_quantizes_to_float32() -> None:
    meta = _make().meta
    raw_layers = [
        [[0.1 + 0.2] * D_KV for _ in range(RANGE.length)],
        [[1] * D_KV for _ in range(RANGE.length)],
    ]
    checkpoint = KvCheckpoint(meta=meta, layers=raw_layers)  # type: ignore[arg-type]
    expected = struct.unpack("<f", struct.pack("<f", 0.1 + 0.2))[0]
    assert checkpoint.layers[0][0][0] == expected
    assert isinstance(checkpoint.layers, tuple)
    assert isinstance(checkpoint.layers[0], tuple) and isinstance(checkpoint.layers[0][0], tuple)
    assert all(value == 1.0 for row in checkpoint.layers[1] for value in row)
    # the layers were modified relative to the meta's stored hash
    assert checkpoint.content_hash != meta.content_hash


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"checkpoint_id": uuid4()}, "checkpoint_id"),
        ({"checkpoint_id": str(uuid7())}, "UUID"),
        ({"capsule_id": uuid4()}, "capsule_id"),
        ({"capsule_id": "nope"}, "capsule_id"),
        ({"chunk_id": -1}, "chunk_id"),
        ({"chunk_id": True}, "chunk_id"),
        ({"chunk_id": "0"}, "chunk_id"),
        ({"token_range": TokenRange(5, 5)}, "non-empty"),
        ({"token_range": (0, 4)}, "TokenRange"),
        ({"n_layers": 0}, "n_layers"),
        ({"n_heads": 0}, "n_heads"),
        ({"d_kv": 0}, "d_kv"),
        ({"dtype": "bfloat16"}, "dtype"),
        ({"dtype": "int8"}, "dtype"),
        ({"dtype": "float64"}, "dtype"),
        ({"dtype": ""}, "dtype"),
        ({"created_at": datetime(2026, 1, 1)}, "timezone-aware"),
    ],
)
def test_kv_checkpoint_meta_validation(overrides: dict[str, Any], message: str) -> None:
    good = _make().meta
    fields = {name: getattr(good, name) for name in good.__dataclass_fields__}
    fields.update(overrides)
    with pytest.raises(ValueError, match=message):
        KvCheckpointMeta(**fields)


def test_kv_checkpoint_meta_content_hash_validation() -> None:
    good = _make().meta
    fields = {name: getattr(good, name) for name in good.__dataclass_fields__}
    for bad in ("ABC", "A" * 64, "", 5):
        with pytest.raises(ValueError, match="content_hash"):
            KvCheckpointMeta(**{**fields, "content_hash": bad})


def test_make_kv_checkpoint_validation() -> None:
    base: dict[str, Any] = {
        "capsule_id": CAPSULE_ID,
        "chunk_id": 0,
        "token_range": RANGE,
        "created_at": T0,
    }
    for overrides, message in [
        ({"n_layers": 0}, "n_layers"),
        ({"n_layers": True}, "n_layers"),
        ({"n_heads": 0}, "n_heads"),
        ({"d_kv": 0}, "d_kv"),
        ({"dtype": "bfloat16"}, "dtype"),
        ({"dtype": "int8"}, "dtype"),
        ({"dtype": "float64"}, "dtype"),
        ({"dtype": ""}, "dtype"),
        ({"created_at": datetime(2026, 1, 1)}, "timezone-aware"),
        ({"capsule_id": uuid4()}, "capsule_id"),
        ({"token_range": TokenRange(3, 3)}, "non-empty"),
    ]:
        with pytest.raises(ValueError, match=message):
            make_kv_checkpoint(**{**base, **overrides})


def test_kv_checkpoint_layers_validation() -> None:
    base = _make()
    with pytest.raises(ValueError, match="KvCheckpointMeta"):
        KvCheckpoint(meta="nope", layers=base.layers)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="list or tuple"):
        KvCheckpoint(meta=base.meta, layers=iter(base.layers))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="checkpoint has 1 layers, meta says 2"):
        KvCheckpoint(meta=base.meta, layers=base.layers[:1])
    with pytest.raises(ValueError, match="exactly 4 rows"):
        KvCheckpoint(meta=base.meta, layers=(base.layers[0][:-1], base.layers[1]))
    with pytest.raises(ValueError, match=r"layers\[1\]\[0\] must have exactly 8 columns"):
        KvCheckpoint(
            meta=base.meta,
            layers=(base.layers[0], ((1.0,),) * RANGE.length),
        )
    bad_nan = [[float("nan")] * D_KV for _ in range(RANGE.length)]
    with pytest.raises(ValueError, match="finite"):
        KvCheckpoint(meta=base.meta, layers=(bad_nan, base.layers[1]))  # type: ignore[arg-type]
    bad_types = [["x"] * D_KV for _ in range(RANGE.length)]
    with pytest.raises(ValueError, match="numbers"):
        KvCheckpoint(meta=base.meta, layers=(bad_types, base.layers[1]))  # type: ignore[arg-type]
    bad_bool = [[True] * D_KV for _ in range(RANGE.length)]
    with pytest.raises(ValueError, match="numbers"):
        KvCheckpoint(meta=base.meta, layers=(bad_bool, base.layers[1]))  # type: ignore[arg-type]


def test_meta_replace_keeps_dataclass_frozen() -> None:
    meta = _make().meta
    with pytest.raises(AttributeError):
        meta.chunk_id = 5  # type: ignore[misc]
    changed = replace(meta, chunk_id=5)
    assert changed.chunk_id == 5 and meta.chunk_id == 0


# --- pack / unpack -----------------------------------------------------------------------


def test_dtype_and_pack_helpers() -> None:
    assert KvCheckpointDtype("float32") is KvCheckpointDtype.FLOAT32
    assert KvCheckpointDtype("float16") is KvCheckpointDtype.FLOAT16
    assert KvCheckpointDtype.FLOAT32.value == "float32"
    assert KvCheckpointDtype.FLOAT16.value == "float16"
    for bad in ("bfloat16", "int8", "float64", ""):
        with pytest.raises(ValueError):
            KvCheckpointDtype(bad)
    matrix = ((1.0, -2.5, 0.25), (0.0, 3.25, -0.5))
    raw = pack_layer(matrix)
    assert raw == struct.pack("<6f", 1.0, -2.5, 0.25, 0.0, 3.25, -0.5)
    assert unpack_layer(raw, 2, 3) == matrix
    # float16: half the width, binary16-exact values round-trip byte-for-byte
    matrix16 = ((1.0, -2.5, 0.25), (0.0, 3.25, -0.5))
    raw16 = pack_layer(matrix16, KvCheckpointDtype.FLOAT16)
    assert len(raw16) == 6 * 2
    assert raw16 == struct.pack("<6e", 1.0, -2.5, 0.25, 0.0, 3.25, -0.5)
    assert unpack_layer(raw16, 2, 3, KvCheckpointDtype.FLOAT16) == matrix16
    assert pack_layer(
        unpack_layer(raw16, 2, 3, KvCheckpointDtype.FLOAT16), KvCheckpointDtype.FLOAT16
    ) == raw16
    with pytest.raises(ValueError, match="bytes"):
        unpack_layer(raw, 2, 4)
    with pytest.raises(ValueError, match="bytes"):
        unpack_layer(raw, 2, 3, KvCheckpointDtype.FLOAT16)  # 24 B, float16 expects 12 B
    with pytest.raises(ValueError, match="bytes"):
        unpack_layer(raw16, 2, 3)  # 12 B, float32 expects 24 B
    with pytest.raises(ValueError, match="n_tokens"):
        unpack_layer(raw, 0, 3)
    with pytest.raises(ValueError, match="d_kv"):
        unpack_layer(raw, 2, 0)
    for bad in ("bfloat16", "int8", "float64", ""):
        with pytest.raises(ValueError, match="dtype"):
            pack_layer(matrix, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dtype"):
            unpack_layer(raw, 2, 3, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="representable"):
        pack_layer(((70000.0,),), KvCheckpointDtype.FLOAT16)
    assert pack_layer(()) == b""
    assert UUID(str(CAPSULE_ID)).version == 7


def test_float16_generation_is_deterministic_quantized_and_finite() -> None:
    first = generate_fake_kv_layer(
        CAPSULE_ID, 0, 0, RANGE, D_KV, dtype=KvCheckpointDtype.FLOAT16
    )
    second = generate_fake_kv_layer(
        CAPSULE_ID, 0, 0, RANGE, D_KV, dtype=KvCheckpointDtype.FLOAT16
    )
    assert first == second
    scale = 1.0 / math.sqrt(D_KV)
    for row in first:
        assert len(row) == D_KV
        for value in row:
            assert math.isfinite(value)
            assert -scale - 1e-3 <= value <= scale + 1e-3
            assert struct.unpack("<e", struct.pack("<e", value))[0] == value
    assert unpack_layer(
        pack_layer(first, KvCheckpointDtype.FLOAT16),
        RANGE.length,
        D_KV,
        KvCheckpointDtype.FLOAT16,
    ) == first
    # float32 generation is unchanged: default and explicit FLOAT32 are identical
    default_layer = generate_fake_kv_layer(CAPSULE_ID, 0, 0, RANGE, D_KV)
    explicit32 = generate_fake_kv_layer(
        CAPSULE_ID, 0, 0, RANGE, D_KV, dtype=KvCheckpointDtype.FLOAT32
    )
    assert default_layer == explicit32
    assert default_layer != first  # dtype changes the quantization (and the hash)


def test_float16_large_layer_does_not_overflow() -> None:
    layer = generate_fake_kv_layer(
        CAPSULE_ID, 0, 0, TokenRange(0, 32), 64, dtype=KvCheckpointDtype.FLOAT16
    )
    assert len(layer) == 32 and all(len(row) == 64 for row in layer)
    assert all(math.isfinite(value) for row in layer for value in row)
    raw = pack_layer(layer, KvCheckpointDtype.FLOAT16)
    assert len(raw) == 32 * 64 * 2
    assert unpack_layer(raw, 32, 64, KvCheckpointDtype.FLOAT16) == layer


def test_float16_layer_coercion_quantizes_and_rejects_overflow() -> None:
    base = _make()
    raw_layers = [
        [[0.1 + 0.2] * D_KV for _ in range(RANGE.length)],
        [[1] * D_KV for _ in range(RANGE.length)],
    ]
    checkpoint = KvCheckpoint(meta=base.meta, layers=raw_layers)  # type: ignore[arg-type]
    expected32 = struct.unpack("<f", struct.pack("<f", 0.1 + 0.2))[0]
    assert checkpoint.layers[0][0][0] == expected32  # coerced to float32 by meta.dtype
    assert all(value == 1.0 for row in checkpoint.layers[1] for value in row)
    meta16 = make_kv_checkpoint(
        capsule_id=CAPSULE_ID,
        chunk_id=0,
        token_range=RANGE,
        created_at=T0,
        n_layers=2,
        n_heads=4,
        d_kv=D_KV,
        dtype=KvCheckpointDtype.FLOAT16,
    ).meta
    checkpoint16 = KvCheckpoint(meta=meta16, layers=raw_layers)  # type: ignore[arg-type]
    expected = struct.unpack("<e", struct.pack("<e", 0.1 + 0.2))[0]
    assert checkpoint16.layers[0][0][0] == expected
    with pytest.raises(ValueError, match="representable in float16"):
        _coerce_layer([[70000.0]], 1, 1, "layer", dtype=KvCheckpointDtype.FLOAT16)
    with pytest.raises(ValueError, match="representable in float16"):
        _coerce_layer([[-70000.0]], 1, 1, "layer", dtype=KvCheckpointDtype.FLOAT16)


def test_content_hash_differs_between_float32_and_float16() -> None:
    base = _make(capsule_id=CAPSULE_ID, chunk_id=1, token_range=TokenRange(4, 9), d_kv=3)
    params: dict[str, Any] = {
        "capsule_id": base.capsule_id,
        "chunk_id": base.chunk_id,
        "token_range": base.token_range,
        "n_layers": base.meta.n_layers,
        "n_heads": base.meta.n_heads,
        "d_kv": base.meta.d_kv,
    }
    assert compute_kv_content_hash(
        **params, dtype="float16", layers=base.layers  # type: ignore[arg-type]
    ) != base.content_hash
    c16 = _make(
        capsule_id=CAPSULE_ID,
        chunk_id=1,
        token_range=TokenRange(4, 9),
        d_kv=3,
        dtype=KvCheckpointDtype.FLOAT16,
    )
    assert c16.meta.dtype is KvCheckpointDtype.FLOAT16
    assert c16.content_hash != base.content_hash
    assert c16.content_hash == compute_kv_content_hash(
        **params, dtype=KvCheckpointDtype.FLOAT16, layers=c16.layers
    )


def test_float32_content_hash_regression_unchanged() -> None:
    # Hardcoded hashes computed with the pre-float16 implementation / format version 1:
    # float32 must stay byte-for-byte compatible.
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
    checkpoint16 = make_kv_checkpoint(
        capsule_id=fixed_capsule_id,
        chunk_id=1,
        token_range=TokenRange(4, 9),
        created_at=T0,
        n_layers=2,
        n_heads=4,
        d_kv=3,
        dtype=KvCheckpointDtype.FLOAT16,
    )
    assert checkpoint16.content_hash == (
        "992c798d33e1d4b6b41dc5e780ed81a49fafa28b54e1eeee1f4d9d742eaf5c62"
    )
