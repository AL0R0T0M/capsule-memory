"""Token range and chunk domain models."""

from __future__ import annotations

from dataclasses import dataclass

MAX_TOKEN_ID = 2**32 - 1


@dataclass(frozen=True, slots=True)
class TokenRange:
    """Half-open token range ``[start, end)`` in the capsule's token stream."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or isinstance(self.end, bool):
            raise ValueError("token range bounds must be integers")
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid token range [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        """Number of tokens covered by the range."""
        return self.end - self.start

    def overlaps(self, other: TokenRange) -> bool:
        """True if ranges share at least one token."""
        return self.start < other.end and other.start < self.end

    def intersection(self, other: TokenRange) -> TokenRange | None:
        """Return the overlapping range or ``None``."""
        start = max(self.start, other.start)
        end = min(self.end, other.end)
        if start >= end:
            return None
        return TokenRange(start, end)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous piece of a capsule token stream."""

    chunk_id: int
    token_range: TokenRange
    tokens: tuple[int, ...]
    # Reserved for Phase 4 (per-chunk KV checkpoints). Always ``None`` in Phases 1-2.
    kv_checkpoint_ref: bytes | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, int) or isinstance(self.chunk_id, bool):
            raise ValueError("chunk_id must be an integer")
        if not 0 <= self.chunk_id <= MAX_TOKEN_ID:
            raise ValueError(f"chunk_id out of u32 range: {self.chunk_id}")
        if not isinstance(self.token_range, TokenRange):
            raise ValueError("token_range must be a TokenRange")
        if not isinstance(self.tokens, tuple):
            object.__setattr__(self, "tokens", tuple(self.tokens))
        if len(self.tokens) != self.token_range.length:
            raise ValueError(
                f"chunk {self.chunk_id}: {len(self.tokens)} tokens do not match "
                f"range {self.token_range.start}..{self.token_range.end}"
            )
        for token in self.tokens:
            if isinstance(token, bool) or not isinstance(token, int):
                raise ValueError("token ids must be integers")
            if not 0 <= token <= MAX_TOKEN_ID:
                raise ValueError(f"token id out of u32 range: {token}")
        if self.kv_checkpoint_ref is not None and not isinstance(self.kv_checkpoint_ref, bytes):
            raise ValueError("kv_checkpoint_ref must be bytes or None")
