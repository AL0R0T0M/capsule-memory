"""Tests for SlidingBuffer: segments, provenance, rotation."""

from __future__ import annotations

from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capsule_memory.buffer.sliding import (
    ROTATION_CARRY_REASON,
    RetentionMode,
    Segment,
    SegmentKind,
    SegmentProvenance,
    SlidingBuffer,
)
from capsule_memory.core.chunk import TokenRange

CAP_A = UUID("0195b7a0-0000-7000-8000-00000000000a")
CAP_B = UUID("0195b7a0-0000-7000-8000-00000000000b")


def seg(kind: SegmentKind, n: int, base: int = 0, text: str = "") -> Segment:
    return Segment(kind=kind, tokens=tuple(range(base, base + n)), text=text)


def user(n: int, base: int = 0) -> Segment:
    return seg(SegmentKind.USER, n, base, text="u")


def answer(n: int, base: int = 100) -> Segment:
    return seg(SegmentKind.ANSWER, n, base, text="a")


def slice_seg(n: int, base: int = 200) -> Segment:
    return Segment(
        kind=SegmentKind.SLICE,
        tokens=tuple(range(base, base + n)),
        text="s",
        provenance=SegmentProvenance(CAP_B, TokenRange(50, 50 + n), "slice_extracted"),
    )


# --- models -----------------------------------------------------------------------------


def test_segment_and_provenance_validation() -> None:
    segment = Segment(kind=SegmentKind.USER, tokens=[1, 2])  # type: ignore[arg-type]
    assert segment.tokens == (1, 2)
    assert segment.token_count == 2
    assert not segment.is_slice
    assert slice_seg(3).is_slice

    with pytest.raises(ValueError, match="kind"):
        Segment(kind="user", tokens=(1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="token"):
        Segment(kind=SegmentKind.USER, tokens=(-1,))
    with pytest.raises(ValueError, match="token"):
        Segment(kind=SegmentKind.USER, tokens=(True,))
    with pytest.raises(ValueError, match="text"):
        Segment(kind=SegmentKind.USER, tokens=(1,), text=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="provenance"):
        Segment(kind=SegmentKind.USER, tokens=(1,), provenance="x")  # type: ignore[arg-type]

    prov = SegmentProvenance(CAP_A, TokenRange(0, 1))
    assert prov.reason == "slice_extracted"
    with pytest.raises(ValueError, match="source_capsule_id"):
        SegmentProvenance("nope", TokenRange(0, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slice_range"):
        SegmentProvenance(CAP_A, (0, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        SegmentProvenance(CAP_A, TokenRange(0, 1), " ")


def test_buffer_constructor_and_append() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        SlidingBuffer(0)
    buffer = SlidingBuffer(max_tokens=10)
    assert buffer.total_tokens == 0
    assert buffer.segments == ()

    assert buffer.append(user(3, base=0))
    assert not buffer.append(Segment(kind=SegmentKind.USER, tokens=()))  # empty ignored
    assert buffer.append_tokens(SegmentKind.ANSWER, (10, 11), text="a")
    assert len(buffer) == 2
    assert buffer.total_tokens == 5
    assert [s.kind for s in buffer.snapshot()] == [SegmentKind.USER, SegmentKind.ANSWER]
    buffer.clear()
    assert buffer.total_tokens == 0 and len(buffer) == 0


def test_should_rotate_threshold() -> None:
    buffer = SlidingBuffer(max_tokens=5)
    assert not buffer.should_rotate()  # empty buffer never rotates
    buffer.append(user(4))
    assert not buffer.should_rotate()
    buffer.append(answer(1))
    assert buffer.total_tokens == 5
    assert buffer.should_rotate()  # threshold is inclusive
    buffer.append(answer(1))
    assert buffer.should_rotate()


# --- rotation ---------------------------------------------------------------------------


def test_rotate_empty_buffer() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    result = buffer.rotate(CAP_A)
    assert result.capsule_id == CAP_A
    assert result.rotated == () and result.retained == ()
    assert result.retention is RetentionMode.EMPTY
    assert result.rotated_tokens == 0 and result.retained_tokens == 0
    assert result.rotated_ranges == ()
    assert buffer.total_tokens == 0


def test_rotate_keeps_last_turn_with_provenance_to_new_capsule() -> None:
    buffer = SlidingBuffer(max_tokens=100)
    first_turn = [user(2, base=0), answer(3, base=10)]
    second_turn = [user(3, base=20), slice_seg(2, base=30), answer(4, base=40)]
    for segment in first_turn + second_turn:
        buffer.append(segment)

    result = buffer.rotate(CAP_A)
    assert result.retention is RetentionMode.LAST_TURN
    assert result.rotated == tuple(first_turn + second_turn)
    assert result.rotated_tokens == 14
    assert result.rotated_ranges == (
        TokenRange(0, 2),
        TokenRange(2, 5),
        TokenRange(5, 8),
        TokenRange(8, 10),
        TokenRange(10, 14),
    )

    # Only the last turn (user + its slice + answer) stays in the buffer.
    assert len(result.retained) == 3
    assert buffer.segments == result.retained
    assert [s.kind for s in buffer.segments] == [
        SegmentKind.USER,
        SegmentKind.SLICE,
        SegmentKind.ANSWER,
    ]
    assert [s.tokens for s in buffer.segments] == [
        tuple(range(20, 23)),
        tuple(range(30, 32)),
        tuple(range(40, 44)),
    ]
    # Retained segments point at their range inside the new capsule.
    assert [s.provenance for s in buffer.segments] == [
        SegmentProvenance(CAP_A, TokenRange(5, 8), ROTATION_CARRY_REASON),
        SegmentProvenance(CAP_A, TokenRange(8, 10), ROTATION_CARRY_REASON),
        SegmentProvenance(CAP_A, TokenRange(10, 14), ROTATION_CARRY_REASON),
    ]
    assert all(s.text for s in buffer.segments)  # texts are preserved for the payload
    assert buffer.total_tokens == 9
    assert result.retained_tokens == 9
    # The rotated snapshot keeps the original slice provenance intact.
    assert result.rotated[3].provenance == SegmentProvenance(CAP_B, TokenRange(50, 52))


def test_rotate_huge_last_turn_keeps_only_last_user_input() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    buffer.append(user(2, base=0))
    buffer.append(answer(2, base=10))
    buffer.append(user(5, base=20))
    buffer.append(answer(6, base=30))
    assert buffer.should_rotate()  # 15 >= 10

    result = buffer.rotate(CAP_A)
    assert result.retention is RetentionMode.LAST_USER_ONLY
    assert result.rotated_tokens == 15
    assert len(result.retained) == 1
    kept = result.retained[0]
    assert kept.kind is SegmentKind.USER
    assert kept.tokens == tuple(range(20, 25))
    assert kept.provenance == SegmentProvenance(CAP_A, TokenRange(4, 9), ROTATION_CARRY_REASON)
    assert buffer.segments == (kept,)
    assert buffer.total_tokens == 5
    assert not buffer.should_rotate()


def test_rotate_single_huge_user_input_stays_and_can_rotate_again() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    buffer.append(user(12, base=0))
    buffer.append(answer(3, base=100))
    result = buffer.rotate(CAP_A)
    assert result.retention is RetentionMode.LAST_USER_ONLY
    assert [s.kind for s in buffer.segments] == [SegmentKind.USER]
    assert buffer.total_tokens == 12
    assert buffer.should_rotate()  # still over threshold: documented prototype edge case
    second = buffer.rotate(CAP_B)
    assert second.retention is RetentionMode.LAST_USER_ONLY
    assert second.rotated_tokens == 12
    # The carried user segment keeps its provenance to CAP_A inside the new capsule.
    assert second.rotated[0].provenance == SegmentProvenance(
        CAP_A, TokenRange(0, 12), ROTATION_CARRY_REASON
    )


def test_rotate_without_user_segment_clears_buffer() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    buffer.append(slice_seg(2))
    buffer.append(answer(2))
    result = buffer.rotate(CAP_A)
    assert result.retention is RetentionMode.EMPTY
    assert result.rotated_tokens == 4
    assert result.retained == ()
    assert buffer.total_tokens == 0


def test_rotate_with_answer_before_user_keeps_only_user_and_following() -> None:
    buffer = SlidingBuffer(max_tokens=100)
    buffer.append(answer(2, base=0))
    buffer.append(user(2, base=10))
    buffer.append(answer(2, base=20))
    result = buffer.rotate(CAP_A)
    assert result.retention is RetentionMode.LAST_TURN
    assert [s.kind for s in result.retained] == [SegmentKind.USER, SegmentKind.ANSWER]
    assert result.retained[0].provenance == SegmentProvenance(
        CAP_A, TokenRange(2, 4), ROTATION_CARRY_REASON
    )
    assert result.retained[1].provenance == SegmentProvenance(
        CAP_A, TokenRange(4, 6), ROTATION_CARRY_REASON
    )


def test_buffer_accepts_new_segments_after_rotation() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    buffer.append(user(3, base=0))
    buffer.append(answer(3, base=10))
    buffer.rotate(CAP_A)
    assert buffer.total_tokens == 6
    buffer.append(user(4, base=20))
    assert buffer.total_tokens == 10
    assert buffer.should_rotate()
    result = buffer.rotate(CAP_B)
    assert result.rotated_tokens == 10
    # Only the new user segment follows the last user, and 4 < 10 -> plain last-turn mode.
    assert result.retention is RetentionMode.LAST_TURN
    assert len(result.retained) == 1
    assert result.retained[0].tokens == tuple(range(20, 24))


def test_rotate_rejects_non_uuid() -> None:
    buffer = SlidingBuffer(max_tokens=10)
    with pytest.raises(ValueError, match="capsule_id"):
        buffer.rotate("not-a-uuid")  # type: ignore[arg-type]


# --- properties -------------------------------------------------------------------------


@settings(max_examples=80, deadline=None)
@given(
    spec=st.lists(
        st.tuples(
            st.sampled_from([SegmentKind.USER, SegmentKind.ANSWER, SegmentKind.SLICE]),
            st.integers(min_value=0, max_value=8),
        ),
        max_size=12,
    ),
    max_tokens=st.integers(min_value=1, max_value=25),
)
def test_rotation_invariants(
    spec: list[tuple[SegmentKind, int]], max_tokens: int
) -> None:
    buffer = SlidingBuffer(max_tokens=max_tokens)
    expected: list[Segment] = []
    value = 0
    for index, (kind, n) in enumerate(spec):
        tokens = tuple(range(value, value + n))
        value += n
        segment = Segment(kind=kind, tokens=tokens, text=f"s{index}")
        if buffer.append(segment):
            expected.append(segment)

    result = buffer.rotate(CAP_A)
    assert result.rotated == tuple(expected)
    assert buffer.segments == result.retained
    assert result.rotated_tokens == sum(s.token_count for s in expected)

    # Ranges of rotated segments tile the capsule token stream.
    offset = 0
    for segment, rng in zip(result.rotated, result.rotated_ranges, strict=True):
        assert rng == TokenRange(offset, offset + segment.token_count)
        offset += segment.token_count
    assert offset == result.rotated_tokens

    # Every retained segment is a literal copy of a rotated segment at its stated range.
    for retained in result.retained:
        prov = retained.provenance
        assert prov is not None
        assert prov.source_capsule_id == CAP_A
        assert prov.reason == ROTATION_CARRY_REASON
        assert 0 <= prov.slice_range.start < prov.slice_range.end <= result.rotated_tokens

    user_indices = [
        index for index, segment in enumerate(result.rotated) if segment.kind is SegmentKind.USER
    ]
    if not user_indices:
        assert result.retention is RetentionMode.EMPTY
        assert result.retained == ()
        return
    last_turn_index = user_indices[-1]
    last_turn_tokens = sum(s.token_count for s in result.rotated[last_turn_index:])
    if result.retention is RetentionMode.LAST_USER_ONLY:
        assert len(result.retained) == 1
        assert result.retained[0].kind is SegmentKind.USER
        assert result.retained[0].tokens == result.rotated[last_turn_index].tokens
        assert last_turn_tokens >= max_tokens
    else:
        assert result.retention is RetentionMode.LAST_TURN
        assert result.retained[0].kind is SegmentKind.USER
        assert result.retained_tokens == last_turn_tokens
        assert result.retained_tokens < max_tokens
        # LAST_TURN keeps the final suffix of the rotated snapshot (content unchanged,
        # only provenance is re-tagged to the new capsule)
        suffix = result.rotated[last_turn_index:]
        assert [(s.kind, s.tokens, s.text) for s in suffix] == [
            (s.kind, s.tokens, s.text) for s in result.retained
        ]
