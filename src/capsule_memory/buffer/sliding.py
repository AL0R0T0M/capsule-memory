"""SlidingBuffer: context segments (originals + pasted slices) with provenance and rotation.

Rotation ("capsule boundary detector" prototype) happens when total tokens reach
``max_tokens``. Everything currently in the buffer becomes a draft capsule; afterwards the
buffer keeps exactly one last turn:

* ``LAST_TURN``       — the last user segment plus the slices/answer that follow it, if
  their total is still below the threshold;
* ``LAST_USER_ONLY``  — only the last user segment, if the kept turn alone still reaches
  the threshold;
* ``EMPTY``           — nothing to keep (empty buffer or no user segment at all).

Kept segments are re-tagged with provenance pointing at the just-created capsule
(reason ``rotation_carry``), so the next capsule records a PROVENANCE edge to it.

TODO(Post-prototype): smarter rotation semantics instead of a plain token threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from capsule_memory.core.chunk import TokenRange

ROTATION_CARRY_REASON = "rotation_carry"


class SegmentKind(StrEnum):
    """Original segments (user / answer) and slices pasted from capsules."""

    USER = "user"
    ANSWER = "answer"
    SLICE = "slice"


@dataclass(frozen=True, slots=True)
class SegmentProvenance:
    """Where a segment came from: a slice of a source capsule (or a rotation carry)."""

    source_capsule_id: UUID
    slice_range: TokenRange
    reason: str = "slice_extracted"

    def __post_init__(self) -> None:
        if not isinstance(self.source_capsule_id, UUID):
            raise ValueError("source_capsule_id must be a UUID")
        if not isinstance(self.slice_range, TokenRange):
            raise ValueError("slice_range must be a TokenRange")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class Segment:
    """One buffer segment: token ids plus optional text and provenance."""

    kind: SegmentKind
    tokens: tuple[int, ...]
    text: str = ""
    provenance: SegmentProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SegmentKind):
            raise ValueError(f"kind must be a SegmentKind, got {self.kind!r}")
        if not isinstance(self.tokens, tuple):
            object.__setattr__(self, "tokens", tuple(self.tokens))
        for token in self.tokens:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError(f"invalid token id in segment: {token!r}")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.provenance is not None and not isinstance(self.provenance, SegmentProvenance):
            raise ValueError("provenance must be a SegmentProvenance or None")

    @property
    def token_count(self) -> int:
        """Number of tokens in the segment."""
        return len(self.tokens)

    @property
    def is_slice(self) -> bool:
        """True for slices pasted from capsules, False for original segments."""
        return self.kind is SegmentKind.SLICE


class RetentionMode(StrEnum):
    """What stays in the buffer after rotation."""

    LAST_TURN = "last_turn"
    LAST_USER_ONLY = "last_user_only"
    EMPTY = "empty"


@dataclass(frozen=True, slots=True)
class RotationResult:
    """Outcome of :meth:`SlidingBuffer.rotate`."""

    capsule_id: UUID
    rotated: tuple[Segment, ...]
    retained: tuple[Segment, ...]
    retention: RetentionMode

    @property
    def rotated_tokens(self) -> int:
        """Tokens that went into the capsule."""
        return sum(segment.token_count for segment in self.rotated)

    @property
    def retained_tokens(self) -> int:
        """Tokens left in the buffer."""
        return sum(segment.token_count for segment in self.retained)

    @property
    def rotated_ranges(self) -> tuple[TokenRange, ...]:
        """Token range of each rotated segment inside the new capsule (chunk layout)."""
        ranges: list[TokenRange] = []
        offset = 0
        for segment in self.rotated:
            ranges.append(TokenRange(offset, offset + segment.token_count))
            offset += segment.token_count
        return tuple(ranges)


class SlidingBuffer:
    """Ordered segments of the current context window. Pure in-memory, no I/O."""

    def __init__(self, max_tokens: int) -> None:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self._max_tokens = max_tokens
        self._segments: list[Segment] = []

    @property
    def max_tokens(self) -> int:
        """Rotation threshold in tokens."""
        return self._max_tokens

    @property
    def segments(self) -> tuple[Segment, ...]:
        """Current segments in order."""
        return tuple(self._segments)

    @property
    def total_tokens(self) -> int:
        """Total number of tokens in the buffer."""
        return sum(segment.token_count for segment in self._segments)

    def __len__(self) -> int:
        return len(self._segments)

    def append(self, segment: Segment) -> bool:
        """Append a segment. Empty segments are ignored and return ``False``."""
        if segment.token_count == 0:
            return False
        self._segments.append(segment)
        return True

    def append_tokens(
        self,
        kind: SegmentKind,
        tokens: tuple[int, ...],
        *,
        text: str = "",
        provenance: SegmentProvenance | None = None,
    ) -> bool:
        """Convenience wrapper around :meth:`append`."""
        return self.append(Segment(kind=kind, tokens=tokens, text=text, provenance=provenance))

    def should_rotate(self) -> bool:
        """True when the buffer has reached the rotation threshold."""
        return self.total_tokens >= self._max_tokens and self.total_tokens > 0

    def snapshot(self) -> tuple[Segment, ...]:
        """Immutable copy of the current segments."""
        return tuple(self._segments)

    def clear(self) -> None:
        """Drop all segments (metrics/state of the caller are not touched)."""
        self._segments.clear()

    def rotate(self, capsule_id: UUID) -> RotationResult:
        """Rotate the buffer: snapshot becomes a capsule, last turn stays as a seed.

        Does not touch any external state; the caller builds the capsule from
        ``result.rotated`` and ``result.rotated_ranges``.
        """
        if not isinstance(capsule_id, UUID):
            raise ValueError("capsule_id must be a UUID")
        snapshot = tuple(self._segments)
        if not snapshot:
            return RotationResult(
                capsule_id=capsule_id,
                rotated=(),
                retained=(),
                retention=RetentionMode.EMPTY,
            )

        ranges: list[TokenRange] = []
        offset = 0
        for segment in snapshot:
            ranges.append(TokenRange(offset, offset + segment.token_count))
            offset += segment.token_count

        last_user_index: int | None = None
        for index, segment in enumerate(snapshot):
            if segment.kind is SegmentKind.USER:
                last_user_index = index

        retained_indices: list[int]
        retention: RetentionMode
        if last_user_index is None:
            retained_indices = []
            retention = RetentionMode.EMPTY
        else:
            retained_indices = list(range(last_user_index, len(snapshot)))
            retained_total = sum(snapshot[i].token_count for i in retained_indices)
            if retained_total >= self._max_tokens:
                # One huge turn still exceeds the threshold: keep only the user input.
                retained_indices = [last_user_index]
                retention = RetentionMode.LAST_USER_ONLY
            else:
                retention = RetentionMode.LAST_TURN

        retained: list[Segment] = []
        for index in retained_indices:
            segment = snapshot[index]
            retained.append(
                Segment(
                    kind=segment.kind,
                    tokens=segment.tokens,
                    text=segment.text,
                    provenance=SegmentProvenance(
                        source_capsule_id=capsule_id,
                        slice_range=ranges[index],
                        reason=ROTATION_CARRY_REASON,
                    ),
                )
            )
        self._segments = retained
        return RotationResult(
            capsule_id=capsule_id,
            rotated=snapshot,
            retained=tuple(retained),
            retention=retention,
        )
