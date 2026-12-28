"""KV checkpoint domain models with deterministic fake layer matrices (no I/O).

A KV checkpoint covers exactly one chunk of one capsule: for every layer ``0..n_layers-1``
it stores a fake ``(n_tokens × d_kv)`` float32 matrix (one row per token of the chunk).
The *structure* (layers, heads, d_kv, token range tied to the chunk) is real so the binary
format and the index linkage survive into a phase with a real model; the *values* are
fake: SHAKE-256 from ``(capsule_id, chunk_id, layer_idx, token_range, d_kv)``, uniform in
``[-1/√d_kv, +1/√d_kv]`` quantized to float32. Same inputs -> same matrices and hash.

``content_hash`` = SHA-256 over the canonical JSON
``(capsule_id, chunk_id, token_range, n_layers, n_heads, d_kv, dtype)`` plus the packed
layers; ``checkpoint_id`` and ``created_at`` are not content and are excluded.

TODO(Post-prototype): real KV prefill / real attention weights instead of hash-generated values.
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

from capsule_memory.core.capsule import uuid7
from capsule_memory.core.chunk import TokenRange

LayerMatrix = tuple[tuple[float, ...], ...]

_HASH_LEN = 64
_HEX_LOWER = frozenset("0123456789abcdef")
_F32 = struct.Struct("<f")
_U32_MAX = 0xFFFFFFFF


class KvCheckpointDtype(StrEnum):
    """Element type of KV checkpoint layer matrices (Phase 4: only float32)."""

    FLOAT32 = "float32"


_DTYPE_ITEM_SIZE: dict[KvCheckpointDtype, int] = {KvCheckpointDtype.FLOAT32: 4}


# --- validation helpers ------------------------------------------------------------------


def _require_int(value: object, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_aware(value: object, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value


def _require_dtype(value: object) -> KvCheckpointDtype:
    if isinstance(value, KvCheckpointDtype):
        return value
    if isinstance(value, str):
        try:
            return KvCheckpointDtype(value)
        except ValueError:
            pass
    raise ValueError(f"unsupported kv checkpoint dtype: {value!r}")


def _require_token_range(value: object) -> TokenRange:
    if not isinstance(value, TokenRange):
        raise ValueError("token_range must be a TokenRange")
    if value.length < 1:
        raise ValueError(
            f"token_range must be non-empty, got [{value.start}, {value.end})"
        )
    return value


def _require_uuid7(value: object, field: str) -> UUID:
    if not isinstance(value, UUID):
        raise ValueError(f"{field} must be a UUID")
    if value.version != 7 or value.variant != RFC_4122:
        raise ValueError(f"{field} must be a UUIDv7, got {value}")
    return value


def _require_hash(value: object, field: str = "content_hash") -> str:
    if (
        not isinstance(value, str)
        or len(value) != _HASH_LEN
        or any(char not in _HEX_LOWER for char in value)
    ):
        raise ValueError(f"{field} must be a 64-char lowercase hex SHA-256 string")
    return value


def _to_f32(value: float) -> float:
    """Round a Python float to the nearest float32 value (exact binary round-trip)."""
    return float(_F32.unpack(_F32.pack(value))[0])


def _coerce_layer(value: object, n_tokens: int, d_kv: int, field: str) -> LayerMatrix:
    if not isinstance(value, list | tuple) or len(value) != n_tokens:
        raise ValueError(f"{field} must have exactly {n_tokens} rows")
    coerced: list[tuple[float, ...]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, list | tuple) or len(row) != d_kv:
            raise ValueError(f"{field}[{row_index}] must have exactly {d_kv} columns")
        cells: list[float] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise ValueError(f"{field} cells must be numbers")
            number = float(cell)
            if not math.isfinite(number):
                raise ValueError(f"{field} cells must be finite")
            cells.append(_to_f32(number))
        coerced.append(tuple(cells))
    return tuple(coerced)


# --- hash / content document -------------------------------------------------------------


def _content_document(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    n_layers: int,
    n_heads: int,
    d_kv: int,
    dtype: KvCheckpointDtype,
) -> bytes:
    """Canonical JSON of the content-defining checkpoint parameters."""
    document: dict[str, Any] = {
        "capsule_id": str(capsule_id),
        "chunk_id": chunk_id,
        "d_kv": d_kv,
        "dtype": dtype.value,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "token_range": [token_range.start, token_range.end],
    }
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pack_layer(matrix: LayerMatrix, dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32) -> bytes:
    """Pack a layer matrix row-major as little-endian float32 bytes."""
    dtype = _require_dtype(dtype)
    if dtype is not KvCheckpointDtype.FLOAT32:  # pragma: no cover - only float32 exists
        raise ValueError(f"unsupported kv checkpoint dtype: {dtype}")
    flat = [value for row in matrix for value in row]
    return struct.pack(f"<{len(flat)}f", *flat)


def unpack_layer(
    raw: bytes,
    n_tokens: int,
    d_kv: int,
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
) -> LayerMatrix:
    """Unpack ``n_tokens × d_kv`` little-endian float32 values into a layer matrix."""
    dtype = _require_dtype(dtype)
    n_tokens = _require_int(n_tokens, "n_tokens", minimum=1)
    d_kv = _require_int(d_kv, "d_kv", minimum=1)
    expected = n_tokens * d_kv * _DTYPE_ITEM_SIZE[dtype]
    if len(raw) != expected:
        raise ValueError(f"layer blob has {len(raw)} bytes, expected {expected}")
    values = struct.unpack(f"<{n_tokens * d_kv}f", raw)
    return tuple(
        tuple(float(value) for value in values[row * d_kv : (row + 1) * d_kv])
        for row in range(n_tokens)
    )


def compute_kv_content_hash(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    n_layers: int,
    n_heads: int,
    d_kv: int,
    dtype: KvCheckpointDtype,
    layers: tuple[LayerMatrix, ...],
) -> str:
    """SHA-256 over the checkpoint hyperparameters + packed layer matrices.

    Excludes ``checkpoint_id`` and ``created_at`` (not content).
    """
    digest = hashlib.sha256()
    digest.update(b"capsule-memory/kv/v1\0")
    digest.update(
        _content_document(
            capsule_id=capsule_id,
            chunk_id=chunk_id,
            token_range=token_range,
            n_layers=n_layers,
            n_heads=n_heads,
            d_kv=d_kv,
            dtype=_require_dtype(dtype),
        )
    )
    digest.update(b"\0")
    for layer in layers:
        digest.update(pack_layer(layer, dtype))
    return digest.hexdigest()


# --- fake layer values -------------------------------------------------------------------


def _hash_floats(seed: bytes, count: int, scale: float) -> list[float]:
    raw = hashlib.shake_256(seed).digest(count * 4)
    return [
        _to_f32(((value / _U32_MAX) * 2.0 - 1.0) * scale)
        for (value,) in struct.iter_unpack("<I", raw)
    ]


def generate_fake_kv_layer(
    capsule_id: UUID,
    chunk_id: int,
    layer_idx: int,
    token_range: TokenRange,
    d_kv: int,
) -> LayerMatrix:
    """Deterministic fake KV layer: ``(n_tokens × d_kv)`` float32 matrix.

    Values are SHAKE-256 derived uniform floats in ``[-1/√d_kv, +1/√d_kv]`` (float32
    quantized), seeded by ``(capsule_id, chunk_id, layer_idx, token_range, d_kv)``.
    TODO(Post-prototype): real KV prefill values instead of hash-generated matrices.
    """
    _require_uuid7(capsule_id, "capsule_id")
    chunk_id = _require_int(chunk_id, "chunk_id", minimum=0)
    layer_idx = _require_int(layer_idx, "layer_idx", minimum=0)
    token_range = _require_token_range(token_range)
    d_kv = _require_int(d_kv, "d_kv", minimum=1)
    document: dict[str, Any] = {
        "capsule_id": str(capsule_id),
        "chunk_id": chunk_id,
        "d_kv": d_kv,
        "layer_idx": layer_idx,
        "token_range": [token_range.start, token_range.end],
    }
    spec = json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    n_tokens = token_range.length
    values = _hash_floats(
        b"capsule-memory/kv/v1\0layer\0" + spec, n_tokens * d_kv, 1.0 / math.sqrt(d_kv)
    )
    return tuple(
        tuple(values[row * d_kv : (row + 1) * d_kv]) for row in range(n_tokens)
    )


# --- models ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KvCheckpointMeta:
    """Metadata stored in the KVPT META section (``content_hash`` is stored, not derived)."""

    checkpoint_id: UUID
    capsule_id: UUID
    chunk_id: int
    token_range: TokenRange
    n_layers: int
    n_heads: int
    d_kv: int
    dtype: KvCheckpointDtype
    content_hash: str
    created_at: datetime

    def __post_init__(self) -> None:
        _require_uuid7(self.checkpoint_id, "checkpoint_id")
        _require_uuid7(self.capsule_id, "capsule_id")
        _require_int(self.chunk_id, "chunk_id", minimum=0)
        _require_token_range(self.token_range)
        _require_int(self.n_layers, "n_layers", minimum=1)
        _require_int(self.n_heads, "n_heads", minimum=1)
        _require_int(self.d_kv, "d_kv", minimum=1)
        object.__setattr__(self, "dtype", _require_dtype(self.dtype))
        _require_hash(self.content_hash)
        _require_aware(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class KvCheckpoint:
    """KV checkpoint: metadata + one ``(n_tokens × d_kv)`` layer matrix per layer."""

    meta: KvCheckpointMeta
    layers: tuple[LayerMatrix, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.meta, KvCheckpointMeta):
            raise ValueError("meta must be a KvCheckpointMeta")
        if not isinstance(self.layers, list | tuple):
            raise ValueError("layers must be a list or tuple of matrices")
        if len(self.layers) != self.meta.n_layers:
            raise ValueError(
                f"checkpoint has {len(self.layers)} layers, meta says {self.meta.n_layers}"
            )
        n_tokens = self.meta.token_range.length
        coerced = tuple(
            _coerce_layer(layer, n_tokens, self.meta.d_kv, f"layers[{index}]")
            for index, layer in enumerate(self.layers)
        )
        object.__setattr__(self, "layers", coerced)

    @property
    def checkpoint_id(self) -> UUID:
        """UUIDv7 of this checkpoint."""
        return self.meta.checkpoint_id

    @property
    def capsule_id(self) -> UUID:
        """Capsule the checkpoint belongs to."""
        return self.meta.capsule_id

    @property
    def chunk_id(self) -> int:
        """Chunk of the capsule covered by this checkpoint."""
        return self.meta.chunk_id

    @property
    def token_range(self) -> TokenRange:
        """Token range of the covered chunk."""
        return self.meta.token_range

    @property
    def content_hash(self) -> str:
        """SHA-256 of hyperparameters and layer matrices (excludes id/created_at)."""
        return compute_kv_content_hash(
            capsule_id=self.meta.capsule_id,
            chunk_id=self.meta.chunk_id,
            token_range=self.meta.token_range,
            n_layers=self.meta.n_layers,
            n_heads=self.meta.n_heads,
            d_kv=self.meta.d_kv,
            dtype=self.meta.dtype,
            layers=self.layers,
        )


def make_kv_checkpoint(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    created_at: datetime,
    n_layers: int = 2,
    n_heads: int = 4,
    d_kv: int = 64,
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
    checkpoint_id: UUID | None = None,
) -> KvCheckpoint:
    """Create a KV checkpoint with deterministic fake layer matrices."""
    _require_uuid7(capsule_id, "capsule_id")
    chunk_id = _require_int(chunk_id, "chunk_id", minimum=0)
    token_range = _require_token_range(token_range)
    _require_aware(created_at, "created_at")
    n_layers = _require_int(n_layers, "n_layers", minimum=1)
    n_heads = _require_int(n_heads, "n_heads", minimum=1)
    d_kv = _require_int(d_kv, "d_kv", minimum=1)
    dtype = _require_dtype(dtype)
    layers = tuple(
        generate_fake_kv_layer(capsule_id, chunk_id, layer_idx, token_range, d_kv)
        for layer_idx in range(n_layers)
    )
    content_hash = compute_kv_content_hash(
        capsule_id=capsule_id,
        chunk_id=chunk_id,
        token_range=token_range,
        n_layers=n_layers,
        n_heads=n_heads,
        d_kv=d_kv,
        dtype=dtype,
        layers=layers,
    )
    meta = KvCheckpointMeta(
        checkpoint_id=checkpoint_id if checkpoint_id is not None else uuid7(),
        capsule_id=capsule_id,
        chunk_id=chunk_id,
        token_range=token_range,
        n_layers=n_layers,
        n_heads=n_heads,
        d_kv=d_kv,
        dtype=dtype,
        content_hash=content_hash,
        created_at=created_at,
    )
    return KvCheckpoint(meta=meta, layers=layers)
