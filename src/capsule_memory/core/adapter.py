"""LoRA adapter domain models with deterministic mock values (no I/O).

Phase 3 keeps the *real* LoRA structure — matrices ``A`` (d_model x rank) and ``B``
(rank x d_model), ``rank``, ``alpha``, ``target_modules``, ``dtype`` — so the binary format
survives into a phase with a real model. Only the *values* are fake: they are generated
deterministically from a hash of the adapter specification (same spec -> same matrices and
content hash; ``adapter_id`` and ``created_at`` are not part of the seed).

``dtype`` is ``float32`` (LE, default), ``float16`` (IEEE 754 binary16, LE via ``struct``
``'e'``), or ``bfloat16`` (LE, directly rounded to nearest-even from Python floats).
Values are quantized to the target dtype at generation/coercion time so in-memory
matrices match the on-disk bytes exactly. Float32 artifacts remain byte-for-byte compatible
with earlier versions (format version stays 1; the dtype is stored in the META).

TODO(Post-prototype): real training / real LoRA weights and real matrix composition.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import RFC_4122, UUID

from capsule_memory.core._bfloat16 import pack_bfloat16, round_bfloat16, unpack_bfloat16
from capsule_memory.core.capsule import uuid7

Matrix = tuple[tuple[float, ...], ...]

_HASH_LEN = 64
_HEX_LOWER = frozenset("0123456789abcdef")
_F32 = struct.Struct("<f")
_F16 = struct.Struct("<e")
# Pack/unpack binary16 in bounded blocks so huge matrices never build a giant format string.
_F16_BLOCK_ELEMENTS = 2048


class AdapterDtype(StrEnum):
    """Element type of adapter matrices stored in the ADPT file."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


_DTYPE_ITEM_SIZE: dict[AdapterDtype, int] = {
    AdapterDtype.FLOAT32: 4,
    AdapterDtype.FLOAT16: 2,
    AdapterDtype.BFLOAT16: 2,
}
_DTYPE_STRUCT: dict[AdapterDtype, struct.Struct] = {
    AdapterDtype.FLOAT32: _F32,
    AdapterDtype.FLOAT16: _F16,
}


# --- validation helpers ------------------------------------------------------------------


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be an integer >= 1, got {value!r}")
    return value


def _require_aware(value: object, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value


def _require_alpha(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"alpha must be a number, got {value!r}")
    alpha = float(value)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be a finite number > 0, got {value!r}")
    return alpha


def _require_dtype(value: object) -> AdapterDtype:
    if isinstance(value, AdapterDtype):
        return value
    if isinstance(value, str):
        try:
            return AdapterDtype(value)
        except ValueError:
            pass
    raise ValueError(f"unsupported adapter dtype: {value!r}")


def _text_tuple(value: object, field: str, *, non_empty: bool) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{field} must be a list or tuple of strings")
    items = tuple(value)
    for item in items:
        _require_text(item, f"{field} item")
    if non_empty and not items:
        raise ValueError(f"{field} must not be empty")
    if len(set(items)) != len(items):
        raise ValueError(f"{field} must not contain duplicates")
    return items


def _require_hash(value: object, field: str = "content_hash") -> str:
    if (
        not isinstance(value, str)
        or len(value) != _HASH_LEN
        or any(char not in _HEX_LOWER for char in value)
    ):
        raise ValueError(f"{field} must be a 64-char lowercase hex SHA-256 string")
    return value


def _require_uuid7(value: object, field: str) -> UUID:
    if not isinstance(value, UUID):
        raise ValueError(f"{field} must be a UUID")
    if value.version != 7 or value.variant != RFC_4122:
        raise ValueError(f"{field} must be a UUIDv7, got {value}")
    return value


def _to_dtype(value: float, dtype: AdapterDtype) -> float:
    """Round a Python float to the nearest value of ``dtype`` (exact binary round-trip)."""
    if dtype is AdapterDtype.BFLOAT16:
        return round_bfloat16(value)
    packer = _DTYPE_STRUCT[dtype]
    try:
        return float(packer.unpack(packer.pack(value))[0])
    except (OverflowError, struct.error) as exc:
        raise ValueError(
            f"value {value!r} is not representable in {dtype.value}"
        ) from exc


def _pack_values(values: list[float], dtype: AdapterDtype) -> bytes:
    """Pack flat values as little-endian ``dtype`` bytes (16-bit types in bounded blocks)."""
    count = len(values)
    if dtype is AdapterDtype.FLOAT32:
        return struct.pack(f"<{count}f", *values)
    if dtype is AdapterDtype.BFLOAT16:
        return pack_bfloat16(values)
    parts: list[bytes] = []
    for start in range(0, count, _F16_BLOCK_ELEMENTS):
        block = values[start : start + _F16_BLOCK_ELEMENTS]
        try:
            parts.append(struct.pack(f"<{len(block)}e", *block))
        except (OverflowError, struct.error) as exc:
            raise ValueError(
                "matrix values are not representable in float16"
            ) from exc
    return b"".join(parts)


def _unpack_values(raw: bytes, count: int, dtype: AdapterDtype) -> list[float]:
    """Unpack little-endian ``dtype`` bytes into flat floats (16-bit types in bounded blocks)."""
    if dtype is AdapterDtype.FLOAT32:
        return list(struct.unpack(f"<{count}f", raw))
    if dtype is AdapterDtype.BFLOAT16:
        return unpack_bfloat16(raw)
    values: list[float] = []
    block_bytes = _F16_BLOCK_ELEMENTS * _DTYPE_ITEM_SIZE[AdapterDtype.FLOAT16]
    for start in range(0, len(raw), block_bytes):
        block = raw[start : start + block_bytes]
        values.extend(struct.unpack(f"<{len(block) // 2}e", block))
    return values


def _coerce_matrix(
    value: object,
    rows: int,
    cols: int,
    field: str,
    dtype: AdapterDtype = AdapterDtype.FLOAT32,
) -> Matrix:
    dtype = _require_dtype(dtype)
    if not isinstance(value, list | tuple) or len(value) != rows:
        raise ValueError(f"{field} must have exactly {rows} rows")
    coerced: list[tuple[float, ...]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, list | tuple) or len(row) != cols:
            raise ValueError(f"{field}[{row_index}] must have exactly {cols} columns")
        cells: list[float] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise ValueError(f"{field} cells must be numbers")
            number = float(cell)
            if not math.isfinite(number):
                raise ValueError(f"{field} cells must be finite")
            try:
                cells.append(_to_dtype(number, dtype))
            except ValueError as exc:
                raise ValueError(
                    f"{field} cells must be representable in {dtype.value}"
                ) from exc
        coerced.append(tuple(cells))
    return tuple(coerced)


# --- adapter metadata / content hash -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdapterMeta:
    """Metadata stored in the ADPT META section (``content_hash`` is stored, not derived)."""

    adapter_id: UUID
    name: str
    role: str
    rank: int
    alpha: float
    d_model: int
    target_modules: tuple[str, ...]
    dtype: AdapterDtype
    created_at: datetime
    agent_ids: tuple[str, ...] = ()
    content_hash: str = ""
    nsi_version: int = 1

    def __post_init__(self) -> None:
        _require_uuid7(self.adapter_id, "adapter_id")
        _require_text(self.name, "name")
        _require_text(self.role, "role")
        _require_positive_int(self.rank, "rank")
        object.__setattr__(self, "alpha", _require_alpha(self.alpha))
        _require_positive_int(self.d_model, "d_model")
        object.__setattr__(
            self,
            "target_modules",
            _text_tuple(self.target_modules, "target_modules", non_empty=True),
        )
        object.__setattr__(self, "dtype", _require_dtype(self.dtype))
        _require_aware(self.created_at, "created_at")
        object.__setattr__(
            self, "agent_ids", _text_tuple(self.agent_ids, "agent_ids", non_empty=False)
        )
        _require_hash(self.content_hash)
        _require_positive_int(self.nsi_version, "nsi_version")


def _spec_document(
    *,
    name: str,
    role: str,
    rank: int,
    alpha: float,
    d_model: int,
    target_modules: tuple[str, ...],
    dtype: AdapterDtype,
) -> bytes:
    """Canonical JSON of the content-defining hyperparameters (no id/created_at/agents)."""
    document: dict[str, Any] = {
        "alpha": float(alpha),
        "d_model": d_model,
        "dtype": dtype.value,
        "name": name,
        "rank": rank,
        "role": role,
        "target_modules": list(target_modules),
    }
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pack_matrix(matrix: Matrix, dtype: AdapterDtype = AdapterDtype.FLOAT32) -> bytes:
    """Pack a matrix row-major as little-endian float32/float16/bfloat16 bytes."""
    dtype = _require_dtype(dtype)
    flat = [value for row in matrix for value in row]
    return _pack_values(flat, dtype)


def unpack_matrix(
    raw: bytes, rows: int, cols: int, dtype: AdapterDtype = AdapterDtype.FLOAT32
) -> Matrix:
    """Unpack ``rows x cols`` little-endian float32/float16/bfloat16 values into a matrix."""
    dtype = _require_dtype(dtype)
    expected = rows * cols * _DTYPE_ITEM_SIZE[dtype]
    if len(raw) != expected:
        raise ValueError(f"matrix blob has {len(raw)} bytes, expected {expected}")
    values = _unpack_values(raw, rows * cols, dtype)
    return tuple(
        tuple(values[row * cols : (row + 1) * cols]) for row in range(rows)
    )


def compute_adapter_content_hash_from_raw(
    *,
    name: str,
    role: str,
    rank: int,
    alpha: float,
    d_model: int,
    target_modules: tuple[str, ...],
    dtype: AdapterDtype,
    raw_a: bytes,
    raw_b: bytes,
) -> str:
    """SHA-256 over the hyperparameters + already packed raw matrix bytes.

    Used by the reader to verify ``content_hash`` against raw decompressed frames **before**
    unpacking them into matrices.
    """
    dtype = _require_dtype(dtype)
    digest = hashlib.sha256()
    digest.update(b"capsule-memory/adapter/v1\0")
    digest.update(
        _spec_document(
            name=name,
            role=role,
            rank=rank,
            alpha=alpha,
            d_model=d_model,
            target_modules=target_modules,
            dtype=dtype,
        )
    )
    digest.update(b"\0")
    digest.update(raw_a)
    digest.update(raw_b)
    return digest.hexdigest()


def compute_adapter_content_hash(
    *,
    name: str,
    role: str,
    rank: int,
    alpha: float,
    d_model: int,
    target_modules: tuple[str, ...],
    dtype: AdapterDtype,
    matrix_a: Matrix,
    matrix_b: Matrix,
) -> str:
    """SHA-256 over the hyperparameters + matrices packed in ``dtype``.

    ``name`` is part of the hash: renaming an adapter changes its content hash (name is part
    of the artifact identity). ``adapter_id``, ``created_at``, ``agent_ids`` and
    ``nsi_version`` are not content and are excluded.
    """
    dtype = _require_dtype(dtype)
    return compute_adapter_content_hash_from_raw(
        name=name,
        role=role,
        rank=rank,
        alpha=alpha,
        d_model=d_model,
        target_modules=target_modules,
        dtype=dtype,
        raw_a=pack_matrix(matrix_a, dtype),
        raw_b=pack_matrix(matrix_b, dtype),
    )


# --- fake LoRA values --------------------------------------------------------------------


def _hash_floats(
    seed: bytes, count: int, scale: float, dtype: AdapterDtype
) -> list[float]:
    raw = hashlib.shake_256(seed).digest(count * 4)
    return [
        _to_dtype(((value / 0xFFFFFFFF) * 2.0 - 1.0) * scale, dtype)
        for (value,) in struct.iter_unpack("<I", raw)
    ]


def generate_lora_matrices(
    *,
    name: str,
    role: str,
    rank: int,
    alpha: float,
    d_model: int,
    dtype: AdapterDtype = AdapterDtype.FLOAT32,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
) -> tuple[Matrix, Matrix]:
    """Deterministic fake LoRA matrices: A (d_model x rank), B (rank x d_model).

    Values are SHAKE-256 derived uniform floats in ``[-scale, +scale]`` quantized to
    ``dtype`` (``scale = 1/sqrt(d_model)`` for A and ``1/sqrt(rank)`` for B). Same
    specification -> same matrices; the spec JSON includes ``dtype``, so artifacts with
    different dtypes also differ in the generated stream. TODO(Post-prototype): real weights
    instead of hash values.
    """
    _require_text(name, "name")
    _require_text(role, "role")
    _require_positive_int(rank, "rank")
    alpha = _require_alpha(alpha)
    _require_positive_int(d_model, "d_model")
    dtype = _require_dtype(dtype)
    modules = _text_tuple(target_modules, "target_modules", non_empty=True)
    spec = _spec_document(
        name=name,
        role=role,
        rank=rank,
        alpha=alpha,
        d_model=d_model,
        target_modules=modules,
        dtype=dtype,
    )
    a_values = _hash_floats(
        b"capsule-memory/adapter/v1\0matrices:A\0" + spec,
        d_model * rank,
        1.0 / math.sqrt(d_model),
        dtype,
    )
    b_values = _hash_floats(
        b"capsule-memory/adapter/v1\0matrices:B\0" + spec,
        rank * d_model,
        1.0 / math.sqrt(rank),
        dtype,
    )
    matrix_a = tuple(
        tuple(a_values[row * rank : (row + 1) * rank]) for row in range(d_model)
    )
    matrix_b = tuple(
        tuple(b_values[row * d_model : (row + 1) * d_model]) for row in range(rank)
    )
    return matrix_a, matrix_b


@dataclass(frozen=True, slots=True)
class Adapter:
    """LoRA adapter: hyperparameters + matrices A (d_model x rank) and B (rank x d_model)."""

    adapter_id: UUID
    name: str
    role: str
    rank: int
    alpha: float
    d_model: int
    target_modules: tuple[str, ...]
    dtype: AdapterDtype
    created_at: datetime
    matrix_a: Matrix
    matrix_b: Matrix
    agent_ids: tuple[str, ...] = ()
    nsi_version: int = 1

    def __post_init__(self) -> None:
        _require_uuid7(self.adapter_id, "adapter_id")
        _require_text(self.name, "name")
        _require_text(self.role, "role")
        _require_positive_int(self.rank, "rank")
        object.__setattr__(self, "alpha", _require_alpha(self.alpha))
        _require_positive_int(self.d_model, "d_model")
        object.__setattr__(
            self,
            "target_modules",
            _text_tuple(self.target_modules, "target_modules", non_empty=True),
        )
        object.__setattr__(self, "dtype", _require_dtype(self.dtype))
        _require_aware(self.created_at, "created_at")
        object.__setattr__(
            self, "agent_ids", _text_tuple(self.agent_ids, "agent_ids", non_empty=False)
        )
        _require_positive_int(self.nsi_version, "nsi_version")
        objects = object.__setattr__
        objects(
            self,
            "matrix_a",
            _coerce_matrix(self.matrix_a, self.d_model, self.rank, "matrix_a", self.dtype),
        )
        objects(
            self,
            "matrix_b",
            _coerce_matrix(self.matrix_b, self.rank, self.d_model, "matrix_b", self.dtype),
        )

    @property
    def content_hash(self) -> str:
        """SHA-256 of hyperparameters (including ``name``) and packed matrices."""
        return compute_adapter_content_hash(
            name=self.name,
            role=self.role,
            rank=self.rank,
            alpha=self.alpha,
            d_model=self.d_model,
            target_modules=self.target_modules,
            dtype=self.dtype,
            matrix_a=self.matrix_a,
            matrix_b=self.matrix_b,
        )

    @property
    def scaling(self) -> float:
        """LoRA scaling factor ``alpha / rank`` (used by real composition in Phase 4+)."""
        return self.alpha / self.rank

    def to_meta(self) -> AdapterMeta:
        """Build the persisted META view (with the derived content hash)."""
        return AdapterMeta(
            adapter_id=self.adapter_id,
            name=self.name,
            role=self.role,
            rank=self.rank,
            alpha=self.alpha,
            d_model=self.d_model,
            target_modules=self.target_modules,
            dtype=self.dtype,
            created_at=self.created_at,
            agent_ids=self.agent_ids,
            content_hash=self.content_hash,
            nsi_version=self.nsi_version,
        )


def make_adapter(
    *,
    name: str,
    role: str,
    rank: int,
    alpha: float,
    d_model: int,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    dtype: AdapterDtype = AdapterDtype.FLOAT32,
    created_at: datetime,
    agent_ids: tuple[str, ...] | list[str] = (),
    nsi_version: int = 1,
    adapter_id: UUID | None = None,
) -> Adapter:
    """Create an adapter with deterministic hash-generated matrices."""
    matrix_a, matrix_b = generate_lora_matrices(
        name=name,
        role=role,
        rank=rank,
        alpha=alpha,
        d_model=d_model,
        dtype=dtype,
        target_modules=target_modules,
    )
    return Adapter(
        adapter_id=adapter_id if adapter_id is not None else uuid7(),
        name=name,
        role=role,
        rank=rank,
        alpha=alpha,
        d_model=d_model,
        target_modules=target_modules,
        dtype=dtype,
        created_at=created_at,
        matrix_a=matrix_a,
        matrix_b=matrix_b,
        agent_ids=tuple(sorted(set(agent_ids))),
        nsi_version=nsi_version,
    )
