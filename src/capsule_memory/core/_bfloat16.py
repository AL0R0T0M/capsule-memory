"""Little-endian bfloat16 codec, rounded directly from Python binary64 floats."""

from __future__ import annotations

import math
import struct

_BLOCK_ELEMENTS = 2048
_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


def _encode(value: float) -> int:
    """Return BF16 bits, round-to-nearest-even (without a float32 intermediate)."""
    if not math.isfinite(value):
        raise ValueError(f"value {value!r} is not finite in bfloat16")
    sign = 0x8000 if math.copysign(1.0, value) < 0 else 0
    magnitude = abs(value)
    # BF16 subnormals are exact multiples of 2**-133. This also handles
    # signed zero and rounding from the largest subnormal to the smallest normal.
    mantissa, exponent = math.frexp(magnitude)
    if magnitude < math.ldexp(1.0, -126):
        return sign | round(math.ldexp(magnitude, 133))
    # frexp gives 0.5 <= mantissa < 1, hence eight significant bits.
    # Multiplication by a power of two is exact; Python round is ties-to-even.
    significand = round(math.ldexp(mantissa, 8))
    if significand == 256:
        significand = 128
        exponent += 1
    biased_exponent = exponent + 126
    if biased_exponent >= 255:
        raise ValueError(f"value {value!r} is not representable in bfloat16")
    return sign | (biased_exponent << 7) | (significand - 128)


def _decode(bits: int) -> float:
    # BF16 is an exact subset of binary32. Widening does not round.
    return float(_F32.unpack(_U32.pack(bits << 16))[0])


def round_bfloat16(value: float) -> float:
    """Quantize a finite Python float, preserving signed zero and rejecting overflow."""
    return _decode(_encode(value))


def pack_bfloat16(values: list[float]) -> bytes:
    """Pack finite values as two-byte little-endian words, in bounded blocks."""
    parts: list[bytes] = []
    for start in range(0, len(values), _BLOCK_ELEMENTS):
        block = values[start : start + _BLOCK_ELEMENTS]
        parts.append(struct.pack(f"<{len(block)}H", *map(_encode, block)))
    return b"".join(parts)


def unpack_bfloat16(raw: bytes) -> list[float]:
    """Widen little-endian BF16 words exactly, including nonfinite bit patterns."""
    return [_decode(bits) for (bits,) in struct.iter_unpack("<H", raw)]
