"""Tests for core/adapter.py: Adapter/AdapterMeta validation, deterministic fake matrices,
content hash semantics."""

from __future__ import annotations

import hashlib
import math
import struct
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.core.adapter import (
    Adapter,
    AdapterDtype,
    AdapterMeta,
    compute_adapter_content_hash,
    generate_lora_matrices,
    make_adapter,
    pack_matrix,
    unpack_matrix,
)
from capsule_memory.core.capsule import uuid7

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
D_MODEL = 6
RANK = 2


def _spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "name": "code-helper",
        "role": "code-assistant",
        "rank": RANK,
        "alpha": 4.0,
        "d_model": D_MODEL,
        "target_modules": ("q_proj", "v_proj"),
        "dtype": AdapterDtype.FLOAT32,
    }
    spec.update(overrides)
    return spec


def _adapter(**overrides: Any) -> Adapter:
    spec = _spec()
    spec.update(overrides)
    created = spec.pop("created_at", T0)
    agent_ids = spec.pop("agent_ids", ())
    nsi_version = spec.pop("nsi_version", 1)
    adapter_id = spec.pop("adapter_id", uuid7())
    matrix_a, matrix_b = generate_lora_matrices(**spec)
    return Adapter(
        adapter_id=adapter_id,
        created_at=created,
        matrix_a=matrix_a,
        matrix_b=matrix_b,
        agent_ids=agent_ids,
        nsi_version=nsi_version,
        **spec,
    )


def _meta(**overrides: Any) -> AdapterMeta:
    adapter = _adapter()
    meta = adapter.to_meta()
    params: dict[str, Any] = {f: getattr(meta, f) for f in meta.__dataclass_fields__}
    params.update(overrides)
    return AdapterMeta(**params)


# --- generation --------------------------------------------------------------------------


def test_matrices_are_deterministic_for_same_spec() -> None:
    first = make_adapter(**_spec(), created_at=T0)
    second = make_adapter(**_spec(), created_at=T0)
    assert first.matrix_a == second.matrix_a
    assert first.matrix_b == second.matrix_b
    assert first.content_hash == second.content_hash
    assert first.adapter_id != second.adapter_id  # fresh UUIDv7 per adapter
    # adapter_id and created_at are not part of the content hash
    third = make_adapter(
        **_spec(), created_at=T0.replace(year=2027), adapter_id=uuid7()
    )
    assert third.content_hash == first.content_hash
    assert third.matrix_a == first.matrix_a


def test_matrix_shapes_ranges_and_float32_exactness() -> None:
    adapter = _adapter()
    assert len(adapter.matrix_a) == D_MODEL
    assert all(len(row) == RANK for row in adapter.matrix_a)
    assert len(adapter.matrix_b) == RANK
    assert all(len(row) == D_MODEL for row in adapter.matrix_b)
    scale_a = 1.0 / math.sqrt(D_MODEL)
    scale_b = 1.0 / math.sqrt(RANK)
    for row in adapter.matrix_a:
        for value in row:
            assert -scale_a - 1e-7 <= value <= scale_a + 1e-7
            assert struct.unpack("<f", struct.pack("<f", value))[0] == value
    for row in adapter.matrix_b:
        for value in row:
            assert -scale_b - 1e-7 <= value <= scale_b + 1e-7
    # matrices are float32 round-trip exact: packing/unpacking does not change them
    assert unpack_matrix(pack_matrix(adapter.matrix_a), D_MODEL, RANK) == adapter.matrix_a
    assert unpack_matrix(pack_matrix(adapter.matrix_b), RANK, D_MODEL) == adapter.matrix_b
    # not all values identical (hash stream, not a constant)
    flat_a = [v for row in adapter.matrix_a for v in row]
    assert len(set(flat_a)) > len(flat_a) // 2


def test_generation_depends_on_every_content_field() -> None:
    base = make_adapter(**_spec(), created_at=T0)
    variants = [
        _spec(name="code-reviewer"),
        _spec(role="code-review"),
        _spec(rank=4),
        _spec(alpha=8.0),
        _spec(d_model=8),
        _spec(target_modules=("q_proj",)),
        _spec(target_modules=("v_proj", "q_proj")),
    ]
    # typing only: dtype is part of the spec dict passed to the generator and Adapter
    variants = [dict(spec) for spec in variants]
    hashes = {base.content_hash}
    for spec in variants:
        generated_a, generated_b = generate_lora_matrices(**spec)
        alternative = Adapter(
            adapter_id=uuid7(),
            created_at=T0,
            matrix_a=generated_a,
            matrix_b=generated_b,
            **spec,
        )
        assert alternative.content_hash not in hashes
        hashes.add(alternative.content_hash)
        assert (generated_a, generated_b) != (base.matrix_a, base.matrix_b)


def test_agent_ids_are_sorted_deduplicated_and_not_hashed() -> None:
    adapter = make_adapter(**_spec(), created_at=T0, agent_ids=["z-agent", "a-agent", "z-agent"])
    assert adapter.agent_ids == ("a-agent", "z-agent")
    reference = make_adapter(**_spec(), created_at=T0)
    assert adapter.content_hash == reference.content_hash
    with_ids = make_adapter(**_spec(), created_at=T0, agent_ids=["a-agent"], nsi_version=7)
    assert with_ids.content_hash == reference.content_hash


def test_nsi_version_is_stored_but_not_hashed() -> None:
    first = make_adapter(**_spec(), created_at=T0, nsi_version=1)
    second = make_adapter(**_spec(), created_at=T0, nsi_version=5)
    assert first.content_hash == second.content_hash
    assert second.nsi_version == 5
    assert second.to_meta().nsi_version == 5


def test_generate_lora_matrices_validation() -> None:
    with pytest.raises(ValueError, match="name"):
        generate_lora_matrices(**_spec(name=" "))
    with pytest.raises(ValueError, match="role"):
        generate_lora_matrices(**_spec(role=""))
    with pytest.raises(ValueError, match="rank"):
        generate_lora_matrices(**_spec(rank=0))
    with pytest.raises(ValueError, match="alpha"):
        generate_lora_matrices(**_spec(alpha=-1.0))
    with pytest.raises(ValueError, match="d_model"):
        generate_lora_matrices(**_spec(d_model=0))
    with pytest.raises(ValueError, match="dtype"):
        generate_lora_matrices(**_spec(dtype="float16"))
    with pytest.raises(ValueError, match="target_modules"):
        generate_lora_matrices(**_spec(target_modules=()))


# --- models ------------------------------------------------------------------------------


def test_adapter_properties_and_to_meta() -> None:
    adapter_id = uuid7()
    adapter = _adapter(adapter_id=adapter_id, alpha=4.0, rank=2, agent_ids=("code-agent",))
    assert adapter.scaling == 2.0
    meta = adapter.to_meta()
    assert meta.adapter_id == adapter_id
    assert meta.name == "code-helper" and meta.role == "code-assistant"
    assert meta.rank == 2 and meta.alpha == 4.0 and meta.d_model == D_MODEL
    assert meta.target_modules == ("q_proj", "v_proj")
    assert meta.dtype is AdapterDtype.FLOAT32
    assert meta.created_at == T0
    assert meta.agent_ids == ("code-agent",)
    assert meta.nsi_version == 1
    assert meta.content_hash == adapter.content_hash
    assert len(meta.content_hash) == 64


def test_content_hash_changes_when_name_changes() -> None:
    base = _adapter()
    renamed = Adapter(
        adapter_id=base.adapter_id,
        name="renamed-helper",
        role=base.role,
        rank=base.rank,
        alpha=base.alpha,
        d_model=base.d_model,
        target_modules=base.target_modules,
        dtype=base.dtype,
        created_at=base.created_at,
        matrix_a=base.matrix_a,
        matrix_b=base.matrix_b,
    )
    assert renamed.content_hash != base.content_hash


def test_content_hash_changes_with_any_matrix_or_hyperparameter() -> None:
    adapter = _adapter()
    mutated_a = tuple(
        tuple(
            value + (0.5 if (row_index == 0 and col_index == 0) else 0.0)
            for col_index, value in enumerate(row)
        )
        for row_index, row in enumerate(adapter.matrix_a)
    )
    params = {
        "name": adapter.name,
        "role": adapter.role,
        "rank": adapter.rank,
        "alpha": adapter.alpha,
        "d_model": adapter.d_model,
        "target_modules": adapter.target_modules,
        "dtype": adapter.dtype,
    }
    base_hash = compute_adapter_content_hash(
        **params, matrix_a=adapter.matrix_a, matrix_b=adapter.matrix_b
    )
    assert base_hash == adapter.content_hash
    changed = compute_adapter_content_hash(
        **params, matrix_a=mutated_a, matrix_b=adapter.matrix_b
    )
    assert changed != base_hash
    assert compute_adapter_content_hash(
        **{**params, "alpha": 8.0}, matrix_a=adapter.matrix_a, matrix_b=adapter.matrix_b
    ) != base_hash
    assert compute_adapter_content_hash(
        **{**params, "target_modules": ("q_proj",)},
        matrix_a=adapter.matrix_a,
        matrix_b=adapter.matrix_b,
    ) != base_hash


def test_adapter_normalizes_inputs() -> None:
    adapter = _adapter(
        alpha=4, rank=2, d_model=D_MODEL, target_modules=["q_proj", "v_proj"]
    )
    assert isinstance(adapter.alpha, float)
    assert adapter.target_modules == ("q_proj", "v_proj")
    # plain nested lists are coerced; non-float32 values are rounded to float32
    matrix_a = [[0.1 + 0.2] * RANK for _ in range(D_MODEL)]
    matrix_b = [[1.0] * D_MODEL for _ in range(RANK)]
    raw = Adapter(
        adapter_id=uuid7(),
        name="raw",
        role="test",
        rank=RANK,
        alpha=1,
        d_model=D_MODEL,
        target_modules=("q_proj",),
        dtype=AdapterDtype.FLOAT32,
        created_at=T0,
        matrix_a=matrix_a,  # type: ignore[arg-type]
        matrix_b=matrix_b,  # type: ignore[arg-type]
    )
    expected = struct.unpack("<f", struct.pack("<f", 0.1 + 0.2))[0]
    assert raw.matrix_a[0][0] == expected
    assert isinstance(raw.matrix_a, tuple) and isinstance(raw.matrix_a[0], tuple)
    assert raw.scaling == 0.5  # alpha=1, rank=2


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"adapter_id": uuid4()}, "UUIDv7"),
        ({"adapter_id": str(uuid7())}, "UUID"),
        ({"name": ""}, "name"),
        ({"name": "  "}, "name"),
        ({"role": ""}, "role"),
        ({"rank": 0}, "rank"),
        ({"rank": True}, "rank"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": -1.0}, "alpha"),
        ({"alpha": float("nan")}, "alpha"),
        ({"alpha": float("inf")}, "alpha"),
        ({"alpha": True}, "alpha"),
        ({"d_model": 0}, "d_model"),
        ({"target_modules": ()}, "target_modules"),
        ({"target_modules": ("q_proj", "q_proj")}, "duplicates"),
        ({"target_modules": (" ",)}, "target_modules"),
        ({"target_modules": "q_proj"}, "list or tuple"),
        ({"dtype": "float16"}, "dtype"),
        ({"created_at": datetime(2026, 1, 1)}, "timezone-aware"),
        ({"agent_ids": ("a", "a")}, "duplicates"),
        ({"agent_ids": ("",)}, "agent_ids"),
        ({"nsi_version": 0}, "nsi_version"),
        ({"nsi_version": True}, "nsi_version"),
    ],
)
def test_adapter_validation(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _adapter(**overrides)


def test_adapter_matrix_shape_and_value_validation() -> None:
    base = _adapter()
    with pytest.raises(ValueError, match="matrix_a must have exactly"):
        Adapter(
            adapter_id=base.adapter_id,
            name=base.name,
            role=base.role,
            rank=RANK,
            alpha=base.alpha,
            d_model=D_MODEL,
            target_modules=base.target_modules,
            dtype=base.dtype,
            created_at=T0,
            matrix_a=base.matrix_a[:-1],
            matrix_b=base.matrix_b,
        )
    with pytest.raises(ValueError, match=r"matrix_a\[0\] must have exactly"):
        Adapter(
            adapter_id=base.adapter_id,
            name=base.name,
            role=base.role,
            rank=RANK,
            alpha=base.alpha,
            d_model=D_MODEL,
            target_modules=base.target_modules,
            dtype=base.dtype,
            created_at=T0,
            matrix_a=((1.0,),) * D_MODEL,
            matrix_b=base.matrix_b,
        )
    with pytest.raises(ValueError, match="matrix_b must have exactly"):
        Adapter(
            adapter_id=base.adapter_id,
            name=base.name,
            role=base.role,
            rank=RANK,
            alpha=base.alpha,
            d_model=D_MODEL,
            target_modules=base.target_modules,
            dtype=base.dtype,
            created_at=T0,
            matrix_a=base.matrix_a,
            matrix_b=base.matrix_b[:-1],
        )
    bad_values = [[float("nan")] * RANK] * D_MODEL
    with pytest.raises(ValueError, match="finite"):
        Adapter(
            adapter_id=base.adapter_id,
            name=base.name,
            role=base.role,
            rank=RANK,
            alpha=base.alpha,
            d_model=D_MODEL,
            target_modules=base.target_modules,
            dtype=base.dtype,
            created_at=T0,
            matrix_a=bad_values,  # type: ignore[arg-type]
            matrix_b=base.matrix_b,
        )
    with pytest.raises(ValueError, match="numbers"):
        Adapter(
            adapter_id=base.adapter_id,
            name=base.name,
            role=base.role,
            rank=RANK,
            alpha=base.alpha,
            d_model=D_MODEL,
            target_modules=base.target_modules,
            dtype=base.dtype,
            created_at=T0,
            matrix_a=[["x"] * RANK] * D_MODEL,  # type: ignore[list-item]
            matrix_b=base.matrix_b,
        )


def test_adapter_meta_validation() -> None:
    good = _adapter().to_meta()
    assert good.content_hash == good.content_hash.lower()
    with pytest.raises(ValueError, match="content_hash"):
        AdapterMeta(
            adapter_id=good.adapter_id,
            name=good.name,
            role=good.role,
            rank=good.rank,
            alpha=good.alpha,
            d_model=good.d_model,
            target_modules=good.target_modules,
            dtype=good.dtype,
            created_at=good.created_at,
            content_hash="ABC",
        )
    with pytest.raises(ValueError, match="content_hash"):
        AdapterMeta(
            adapter_id=good.adapter_id,
            name=good.name,
            role=good.role,
            rank=good.rank,
            alpha=good.alpha,
            d_model=good.d_model,
            target_modules=good.target_modules,
            dtype=good.dtype,
            created_at=good.created_at,
            content_hash="A" * 64,
        )
    with pytest.raises(ValueError, match="role"):
        _meta(role="")


def test_dtype_enum_values_and_pack_helpers() -> None:
    assert AdapterDtype("float32") is AdapterDtype.FLOAT32
    assert AdapterDtype.FLOAT32.value == "float32"
    with pytest.raises(ValueError):
        AdapterDtype("float16")
    matrix = ((1.0, -2.5), (0.0, 3.25))
    raw = pack_matrix(matrix)
    assert len(raw) == 4 * 4
    assert raw == struct.pack("<4f", 1.0, -2.5, 0.0, 3.25)
    assert unpack_matrix(raw, 2, 2) == matrix
    with pytest.raises(ValueError, match="bytes"):
        unpack_matrix(raw, 2, 3)
    with pytest.raises(ValueError, match="dtype"):
        pack_matrix(matrix, "float16")  # type: ignore[arg-type]
    assert UUID(str(uuid7())).version == 7
    assert hashlib.sha256(b"").hexdigest() != ""
