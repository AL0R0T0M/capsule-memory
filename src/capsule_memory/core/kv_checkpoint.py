"""KV checkpoint domain models with deterministic fake layer matrices (no I/O).

A KV checkpoint covers exactly one chunk of one capsule: for every layer ``0..n_layers-1``
it stores a fake ``(n_tokens × d_kv)`` matrix (one row per token of the chunk) in ``dtype``
— ``float32`` (LE, default), ``float16`` (IEEE 754 binary16, LE via ``struct`` ``'e'``), or
``bfloat16`` (LE, directly rounded to nearest-even from Python floats).
The *structure* (layers, heads, d_kv, token range tied to the chunk) is real so the binary
format and the index linkage survive into a phase with a real model; the *values* are
fake: SHAKE-256 from ``(capsule_id, chunk_id, layer_idx, token_range, d_kv)``, uniform in
``[-1/√d_kv, +1/√d_kv]`` quantized to the target dtype. The SHAKE seed does not depend on
``dtype``, so float32 values stay byte-for-byte unchanged; float16 and bfloat16 are the
same stream rounded to their respective types. Same inputs -> same matrices and hash.

``content_hash`` = SHA-256 over the canonical JSON
``(capsule_id, chunk_id, token_range, n_layers, n_heads, d_kv, dtype)`` plus the packed
layers in the target dtype (raw bytes; verified before unpacking on read);
``checkpoint_id`` and ``created_at`` are not content and are excluded.

TODO(Post-prototype): real KV prefill / real attention weights instead of hash-generated values.

KVPT v2 (``post-prototype``, issue #13) adds an opaque real-state checkpoint for the
optional ``llama_cpp`` backend: ``KvCheckpointStateMeta`` + ``KvCheckpointState`` carry raw
llama.cpp state bytes instead of fake layer matrices. A v2 state is valid for the exact
token prefix only (same-prefix reuse): ``model_fingerprint``, ``n_ctx``, ``tokenizer_id``,
``state_sha256`` and ``prefix_sha256`` / ``prefix_token_count`` bind it to one model and
one prefix. The v1 fake models and hashes above are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import RFC_4122, UUID

from capsule_memory.core._bfloat16 import pack_bfloat16, round_bfloat16, unpack_bfloat16
from capsule_memory.core.capsule import uuid7
from capsule_memory.core.chunk import TokenRange

LayerMatrix = tuple[tuple[float, ...], ...]

_HASH_LEN = 64
_HEX_LOWER = frozenset("0123456789abcdef")
_F32 = struct.Struct("<f")
_F16 = struct.Struct("<e")
# Pack/unpack binary16 in bounded blocks so large layers never build a giant format string.
_F16_BLOCK_ELEMENTS = 2048
_U32_MAX = 0xFFFFFFFF


class KvCheckpointDtype(StrEnum):
    """Element type of KV checkpoint layer matrices."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


_DTYPE_ITEM_SIZE: dict[KvCheckpointDtype, int] = {
    KvCheckpointDtype.FLOAT32: 4,
    KvCheckpointDtype.FLOAT16: 2,
    KvCheckpointDtype.BFLOAT16: 2,
}
_DTYPE_STRUCT: dict[KvCheckpointDtype, struct.Struct] = {
    KvCheckpointDtype.FLOAT32: _F32,
    KvCheckpointDtype.FLOAT16: _F16,
}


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


def _to_dtype(value: float, dtype: KvCheckpointDtype) -> float:
    """Round a Python float to the nearest value of ``dtype`` (exact binary round-trip)."""
    if dtype is KvCheckpointDtype.BFLOAT16:
        return round_bfloat16(value)
    packer = _DTYPE_STRUCT[dtype]
    try:
        return float(packer.unpack(packer.pack(value))[0])
    except (OverflowError, struct.error) as exc:
        raise ValueError(
            f"value {value!r} is not representable in {dtype.value}"
        ) from exc


def _pack_values(values: list[float], dtype: KvCheckpointDtype) -> bytes:
    """Pack flat values as little-endian ``dtype`` bytes (16-bit types in bounded blocks)."""
    count = len(values)
    if dtype is KvCheckpointDtype.FLOAT32:
        return struct.pack(f"<{count}f", *values)
    if dtype is KvCheckpointDtype.BFLOAT16:
        return pack_bfloat16(values)
    parts: list[bytes] = []
    for start in range(0, count, _F16_BLOCK_ELEMENTS):
        block = values[start : start + _F16_BLOCK_ELEMENTS]
        try:
            parts.append(struct.pack(f"<{len(block)}e", *block))
        except (OverflowError, struct.error) as exc:
            raise ValueError("layer values are not representable in float16") from exc
    return b"".join(parts)


def _unpack_values(raw: bytes, count: int, dtype: KvCheckpointDtype) -> list[float]:
    """Unpack little-endian ``dtype`` bytes into flat floats (16-bit types in bounded blocks)."""
    if dtype is KvCheckpointDtype.FLOAT32:
        return list(struct.unpack(f"<{count}f", raw))
    if dtype is KvCheckpointDtype.BFLOAT16:
        return unpack_bfloat16(raw)
    values: list[float] = []
    block_bytes = _F16_BLOCK_ELEMENTS * _DTYPE_ITEM_SIZE[KvCheckpointDtype.FLOAT16]
    for start in range(0, len(raw), block_bytes):
        block = raw[start : start + block_bytes]
        values.extend(struct.unpack(f"<{len(block) // 2}e", block))
    return values


def _coerce_layer(
    value: object,
    n_tokens: int,
    d_kv: int,
    field: str,
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
) -> LayerMatrix:
    dtype = _require_dtype(dtype)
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
            try:
                cells.append(_to_dtype(number, dtype))
            except ValueError as exc:
                raise ValueError(
                    f"{field} cells must be representable in {dtype.value}"
                ) from exc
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
    """Pack a layer matrix row-major as little-endian float32/float16/bfloat16 bytes."""
    dtype = _require_dtype(dtype)
    flat = [value for row in matrix for value in row]
    return _pack_values(flat, dtype)


def unpack_layer(
    raw: bytes,
    n_tokens: int,
    d_kv: int,
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
) -> LayerMatrix:
    """Unpack ``n_tokens × d_kv`` little-endian float32/float16/bfloat16 values into a layer."""
    dtype = _require_dtype(dtype)
    n_tokens = _require_int(n_tokens, "n_tokens", minimum=1)
    d_kv = _require_int(d_kv, "d_kv", minimum=1)
    expected = n_tokens * d_kv * _DTYPE_ITEM_SIZE[dtype]
    if len(raw) != expected:
        raise ValueError(f"layer blob has {len(raw)} bytes, expected {expected}")
    values = _unpack_values(raw, n_tokens * d_kv, dtype)
    return tuple(
        tuple(values[row * d_kv : (row + 1) * d_kv]) for row in range(n_tokens)
    )


def compute_kv_content_hash_from_raw(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    n_layers: int,
    n_heads: int,
    d_kv: int,
    dtype: KvCheckpointDtype,
    raw_layers: tuple[bytes, ...],
) -> str:
    """SHA-256 over the checkpoint hyperparameters + already packed raw layer bytes.

    Used by the reader to verify ``content_hash`` against raw decompressed frames
    **before** unpacking them into matrices.
    """
    dtype = _require_dtype(dtype)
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
            dtype=dtype,
        )
    )
    digest.update(b"\0")
    for raw in raw_layers:
        digest.update(raw)
    return digest.hexdigest()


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
    """SHA-256 over the checkpoint hyperparameters + layers packed in ``dtype``.

    Excludes ``checkpoint_id`` and ``created_at`` (not content).
    """
    dtype = _require_dtype(dtype)
    return compute_kv_content_hash_from_raw(
        capsule_id=capsule_id,
        chunk_id=chunk_id,
        token_range=token_range,
        n_layers=n_layers,
        n_heads=n_heads,
        d_kv=d_kv,
        dtype=dtype,
        raw_layers=tuple(pack_layer(layer, dtype) for layer in layers),
    )


# --- fake layer values -------------------------------------------------------------------


def _hash_floats(
    seed: bytes, count: int, scale: float, dtype: KvCheckpointDtype
) -> list[float]:
    raw = hashlib.shake_256(seed).digest(count * 4)
    return [
        _to_dtype(((value / _U32_MAX) * 2.0 - 1.0) * scale, dtype)
        for (value,) in struct.iter_unpack("<I", raw)
    ]


def generate_fake_kv_layer(
    capsule_id: UUID,
    chunk_id: int,
    layer_idx: int,
    token_range: TokenRange,
    d_kv: int,
    *,
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
) -> LayerMatrix:
    """Deterministic fake KV layer: ``(n_tokens × d_kv)`` matrix in ``dtype``.

    Values are SHAKE-256 derived uniform floats in ``[-1/√d_kv, +1/√d_kv]`` (quantized to
    ``dtype``), seeded by ``(capsule_id, chunk_id, layer_idx, token_range, d_kv)`` — the
    seed does not include ``dtype``, so float32 values stay byte-for-byte unchanged and
    float16 and bfloat16 are the same stream rounded to their respective types.
    TODO(Post-prototype): real KV prefill values instead of hash-generated matrices.
    """
    _require_uuid7(capsule_id, "capsule_id")
    chunk_id = _require_int(chunk_id, "chunk_id", minimum=0)
    layer_idx = _require_int(layer_idx, "layer_idx", minimum=0)
    token_range = _require_token_range(token_range)
    d_kv = _require_int(d_kv, "d_kv", minimum=1)
    dtype = _require_dtype(dtype)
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
        b"capsule-memory/kv/v1\0layer\0" + spec,
        n_tokens * d_kv,
        1.0 / math.sqrt(d_kv),
        dtype,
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
            _coerce_layer(
                layer,
                n_tokens,
                self.meta.d_kv,
                f"layers[{index}]",
                self.meta.dtype,
            )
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
        generate_fake_kv_layer(
            capsule_id, chunk_id, layer_idx, token_range, d_kv, dtype=dtype
        )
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


# --- KVPT v2: opaque real state (llama_cpp, same-prefix only) -----------------------------

KV_STATE_HASH_DOMAIN = b"capsule-memory/kv/v2\0"
KV_STATE_PREFIX_HASH_DOMAIN = b"capsule-memory/kv/v2\0prefix\0"


def _require_non_empty_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field} must not be blank")
    return stripped


def _require_positive_float_or_none(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a positive number or None")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{field} must be a positive finite number or None")
    return number


def _require_prefix_tokens(tokens: object) -> tuple[int, ...]:
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise ValueError("prefix_tokens must be a sequence of token ids")
    result: list[int] = []
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int):
            raise ValueError("prefix_tokens must contain integer token ids")
        if not 0 <= token <= _U32_MAX:
            raise ValueError(f"prefix token id {token} does not fit into u32")
        result.append(token)
    if not result:
        raise ValueError("prefix_tokens must be non-empty")
    return tuple(result)


def compute_kv_state_sha256(raw_state: bytes) -> str:
    """SHA-256 of the raw llama.cpp state bytes (``state_sha256`` in KVPT v2 META)."""
    if not isinstance(raw_state, (bytes, bytearray)):
        raise ValueError("raw_state must be bytes")
    return hashlib.sha256(bytes(raw_state)).hexdigest()


def compute_prefix_sha256(prefix_tokens: Sequence[int]) -> str:
    """SHA-256 of the exact llama.cpp token-id prefix (same-prefix guard for KVPT v2)."""
    tokens = _require_prefix_tokens(prefix_tokens)
    digest = hashlib.sha256()
    digest.update(KV_STATE_PREFIX_HASH_DOMAIN)
    digest.update(json.dumps(list(tokens), separators=(",", ":")).encode("ascii"))
    return digest.hexdigest()


def _state_content_document(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    model_fingerprint: str,
    n_ctx: int,
    rope_theta: float | None,
    tokenizer_id: str,
    state_sha256: str,
    prefix_sha256: str,
    prefix_token_count: int,
    dtype: KvCheckpointDtype,
) -> bytes:
    """Canonical JSON of the content-defining KVPT v2 state parameters."""
    document: dict[str, Any] = {
        "capsule_id": str(capsule_id),
        "chunk_id": chunk_id,
        "dtype": dtype.value,
        "model_fingerprint": model_fingerprint,
        "n_ctx": n_ctx,
        "prefix_sha256": prefix_sha256,
        "prefix_token_count": prefix_token_count,
        "rope_theta": rope_theta,
        "state_sha256": state_sha256,
        "token_range": [token_range.start, token_range.end],
        "tokenizer_id": tokenizer_id,
    }
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def compute_kv_state_content_hash_from_raw(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    model_fingerprint: str,
    n_ctx: int,
    rope_theta: float | None,
    tokenizer_id: str,
    state_sha256: str,
    prefix_sha256: str,
    prefix_token_count: int,
    dtype: KvCheckpointDtype,
    raw_state: bytes,
) -> str:
    """SHA-256 over the v2 meta parameters + raw state bytes (domain ``kv/v2``).

    The reader verifies this hash against the raw decompressed state frame before
    returning the checkpoint; ``checkpoint_id`` and ``created_at`` are not content.
    """
    capsule_id = _require_uuid7(capsule_id, "capsule_id")
    chunk_id = _require_int(chunk_id, "chunk_id", minimum=0)
    token_range = _require_token_range(token_range)
    model_fingerprint = _require_hash(model_fingerprint, "model_fingerprint")
    n_ctx = _require_int(n_ctx, "n_ctx", minimum=1)
    rope_theta = _require_positive_float_or_none(rope_theta, "rope_theta")
    tokenizer_id = _require_non_empty_str(tokenizer_id, "tokenizer_id")
    state_sha256 = _require_hash(state_sha256, "state_sha256")
    prefix_sha256 = _require_hash(prefix_sha256, "prefix_sha256")
    prefix_token_count = _require_int(prefix_token_count, "prefix_token_count", minimum=1)
    dtype = _require_dtype(dtype)
    if not isinstance(raw_state, (bytes, bytearray)):
        raise ValueError("raw_state must be bytes")
    digest = hashlib.sha256()
    digest.update(KV_STATE_HASH_DOMAIN)
    digest.update(
        _state_content_document(
            capsule_id=capsule_id,
            chunk_id=chunk_id,
            token_range=token_range,
            model_fingerprint=model_fingerprint,
            n_ctx=n_ctx,
            rope_theta=rope_theta,
            tokenizer_id=tokenizer_id,
            state_sha256=state_sha256,
            prefix_sha256=prefix_sha256,
            prefix_token_count=prefix_token_count,
            dtype=dtype,
        )
    )
    digest.update(b"\0")
    digest.update(bytes(raw_state))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class KvCheckpointStateMeta:
    """KVPT v2 META: binds opaque llama.cpp state to model, context and token prefix."""

    checkpoint_id: UUID
    capsule_id: UUID
    chunk_id: int
    token_range: TokenRange
    model_fingerprint: str
    n_ctx: int
    rope_theta: float | None
    tokenizer_id: str
    state_sha256: str
    prefix_sha256: str
    prefix_token_count: int
    dtype: KvCheckpointDtype
    content_hash: str
    created_at: datetime

    def __post_init__(self) -> None:
        _require_uuid7(self.checkpoint_id, "checkpoint_id")
        _require_uuid7(self.capsule_id, "capsule_id")
        _require_int(self.chunk_id, "chunk_id", minimum=0)
        _require_token_range(self.token_range)
        _require_hash(self.model_fingerprint, "model_fingerprint")
        _require_int(self.n_ctx, "n_ctx", minimum=1)
        object.__setattr__(
            self, "rope_theta", _require_positive_float_or_none(self.rope_theta, "rope_theta")
        )
        object.__setattr__(
            self, "tokenizer_id", _require_non_empty_str(self.tokenizer_id, "tokenizer_id")
        )
        _require_hash(self.state_sha256, "state_sha256")
        _require_hash(self.prefix_sha256, "prefix_sha256")
        _require_int(self.prefix_token_count, "prefix_token_count", minimum=1)
        object.__setattr__(self, "dtype", _require_dtype(self.dtype))
        _require_hash(self.content_hash, "content_hash")
        _require_aware(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class KvCheckpointState:
    """KVPT v2 checkpoint: META + raw llama.cpp state bytes (opaque, same-prefix only)."""

    meta: KvCheckpointStateMeta
    state: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.meta, KvCheckpointStateMeta):
            raise ValueError("meta must be a KvCheckpointStateMeta")
        if not isinstance(self.state, (bytes, bytearray)):
            raise ValueError("state must be bytes")
        raw = bytes(self.state)
        if not raw:
            raise ValueError("state must be non-empty")
        object.__setattr__(self, "state", raw)
        if compute_kv_state_sha256(raw) != self.meta.state_sha256:
            raise ValueError("state bytes do not match meta.state_sha256")

    @property
    def checkpoint_id(self) -> UUID:
        """UUIDv7 of this state checkpoint."""
        return self.meta.checkpoint_id

    @property
    def capsule_id(self) -> UUID:
        """Capsule the checkpoint belongs to."""
        return self.meta.capsule_id

    @property
    def chunk_id(self) -> int:
        """Chunk of the capsule associated with this state checkpoint."""
        return self.meta.chunk_id

    @property
    def token_range(self) -> TokenRange:
        """Capsule chunk token range associated with this state checkpoint."""
        return self.meta.token_range

    @property
    def content_hash(self) -> str:
        """Stored v2 content hash (meta + raw state bytes)."""
        return self.meta.content_hash


def make_kv_state_checkpoint(
    *,
    capsule_id: UUID,
    chunk_id: int,
    token_range: TokenRange,
    created_at: datetime,
    state: bytes,
    model_fingerprint: str,
    n_ctx: int,
    rope_theta: float | None,
    tokenizer_id: str,
    prefix_tokens: Sequence[int],
    dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32,
    checkpoint_id: UUID | None = None,
) -> KvCheckpointState:
    """Assemble a KVPT v2 state checkpoint from raw llama.cpp state bytes.

    ``prefix_tokens`` are the exact llama.cpp token ids whose KV state is captured; they
    are reduced to ``prefix_sha256`` + ``prefix_token_count`` in META (the tokens
    themselves are not stored).
    """
    capsule_id = _require_uuid7(capsule_id, "capsule_id")
    chunk_id = _require_int(chunk_id, "chunk_id", minimum=0)
    token_range = _require_token_range(token_range)
    _require_aware(created_at, "created_at")
    if not isinstance(state, (bytes, bytearray)):
        raise ValueError("state must be bytes")
    raw_state = bytes(state)
    if not raw_state:
        raise ValueError("state must be non-empty")
    model_fingerprint = _require_hash(model_fingerprint, "model_fingerprint")
    n_ctx = _require_int(n_ctx, "n_ctx", minimum=1)
    rope_theta = _require_positive_float_or_none(rope_theta, "rope_theta")
    tokenizer_id = _require_non_empty_str(tokenizer_id, "tokenizer_id")
    dtype = _require_dtype(dtype)
    tokens = _require_prefix_tokens(prefix_tokens)
    prefix_sha = compute_prefix_sha256(tokens)
    state_sha = compute_kv_state_sha256(raw_state)
    content_hash = compute_kv_state_content_hash_from_raw(
        capsule_id=capsule_id,
        chunk_id=chunk_id,
        token_range=token_range,
        model_fingerprint=model_fingerprint,
        n_ctx=n_ctx,
        rope_theta=rope_theta,
        tokenizer_id=tokenizer_id,
        state_sha256=state_sha,
        prefix_sha256=prefix_sha,
        prefix_token_count=len(tokens),
        dtype=dtype,
        raw_state=raw_state,
    )
    meta = KvCheckpointStateMeta(
        checkpoint_id=checkpoint_id if checkpoint_id is not None else uuid7(),
        capsule_id=capsule_id,
        chunk_id=chunk_id,
        token_range=token_range,
        model_fingerprint=model_fingerprint,
        n_ctx=n_ctx,
        rope_theta=rope_theta,
        tokenizer_id=tokenizer_id,
        state_sha256=state_sha,
        prefix_sha256=prefix_sha,
        prefix_token_count=len(tokens),
        dtype=dtype,
        content_hash=content_hash,
        created_at=created_at,
    )
    return KvCheckpointState(meta=meta, state=raw_state)
