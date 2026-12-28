"""Tests for domain models (core)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from uuid import RFC_4122, UUID, uuid4

import pytest

from capsule_memory.core.capsule import (
    Capsule,
    CapsuleMeta,
    CapsulePayload,
    ProvenanceEdge,
    TraceEvent,
    compute_content_hash,
    uuid7,
    uuid7_timestamp_ms,
    validate_chunk_layout,
)
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import CacheStatus, ContentStatus, Outcome

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def make_payload(**overrides: Any) -> CapsulePayload:
    params: dict[str, Any] = {
        "query": "что такое капсульная память?",
        "trace": (
            TraceEvent(kind="user", content="что такое капсульная память?"),
            TraceEvent(kind="tool_call", tool_name="memory.load", content='{"ids": []}'),
            TraceEvent(kind="assistant", content="краткий ответ"),
        ),
        "answer": "краткий ответ",
    }
    params.update(overrides)
    return CapsulePayload(**params)


def make_chunks() -> tuple[Chunk, ...]:
    return (
        Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
        Chunk(chunk_id=1, token_range=TokenRange(3, 5), tokens=(4, 5)),
    )


def make_capsule(**overrides: Any) -> Capsule:
    params: dict[str, Any] = {
        "capsule_id": uuid7(),
        "timestamp": T0,
        "session_id": "session-1",
        "seq": 0,
        "tokenizer_id": "fake-tokenizer-v1",
        "model_id": "fake-llm-v1",
        "nsi_version": "nsi-0.1",
        "payload": make_payload(),
        "chunks": make_chunks(),
        "summary": "капсульная память",
        "provenance_edges": (),
    }
    params.update(overrides)
    return Capsule(**params)


# --- statuses ---------------------------------------------------------------------------


def test_status_enums_are_independent() -> None:
    assert {s.value for s in ContentStatus} == {"active", "stale", "archived"}
    assert {s.value for s in CacheStatus} == {"hot", "warm", "evicted"}
    assert {o.value for o in Outcome} == {"confirmed", "inferred", "unknown", "failed", "draft"}
    assert not ({s.value for s in ContentStatus} & {s.value for s in CacheStatus})
    capsule = make_capsule()
    assert capsule.content_status is ContentStatus.ACTIVE
    assert capsule.cache_status is CacheStatus.EVICTED


# --- TokenRange -------------------------------------------------------------------------


def test_token_range_basics() -> None:
    rng = TokenRange(2, 5)
    assert rng.length == 3
    assert rng.overlaps(TokenRange(4, 9))
    assert not rng.overlaps(TokenRange(5, 8))
    assert rng.intersection(TokenRange(4, 9)) == TokenRange(4, 5)
    assert rng.intersection(TokenRange(5, 8)) is None
    assert TokenRange(3, 3).length == 0


@pytest.mark.parametrize("start,end", [(-1, 2), (3, 2), (True, 2), (0, False)])
def test_token_range_rejects_invalid(start: Any, end: Any) -> None:
    with pytest.raises(ValueError):
        TokenRange(start, end)


# --- Chunk ------------------------------------------------------------------------------


def test_chunk_valid_and_coerces_tokens() -> None:
    chunk = Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=[1, 2, 3])  # type: ignore[arg-type]
    assert chunk.tokens == (1, 2, 3)
    empty = Chunk(chunk_id=1, token_range=TokenRange(3, 3), tokens=())
    assert empty.token_range.length == 0
    with_ref = Chunk(
        chunk_id=2, token_range=TokenRange(0, 1), tokens=(1,), kv_checkpoint_ref=b"x"
    )
    assert with_ref.kv_checkpoint_ref == b"x"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_id": -1, "token_range": TokenRange(0, 0), "tokens": ()},
        {"chunk_id": 2**32, "token_range": TokenRange(0, 0), "tokens": ()},
        {"chunk_id": True, "token_range": TokenRange(0, 0), "tokens": ()},
        {"chunk_id": 0, "token_range": TokenRange(0, 2), "tokens": (1,)},
        {"chunk_id": 0, "token_range": TokenRange(0, 1), "tokens": (-1,)},
        {"chunk_id": 0, "token_range": TokenRange(0, 1), "tokens": (2**32,)},
        {"chunk_id": 0, "token_range": TokenRange(0, 1), "tokens": (True,)},
        {"chunk_id": 0, "token_range": (0, 1), "tokens": (1,)},
        {"chunk_id": 0, "token_range": TokenRange(0, 1), "tokens": (1,), "kv_checkpoint_ref": "x"},
    ],
)
def test_chunk_rejects_invalid(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Chunk(**kwargs)


# --- UUIDv7 -----------------------------------------------------------------------------


def test_uuid7_layout_and_timestamp() -> None:
    ms = 1_700_000_000_123
    value = uuid7(timestamp_ms=ms)
    assert isinstance(value, UUID)
    assert value.version == 7
    assert value.variant == RFC_4122
    assert uuid7_timestamp_ms(value) == ms
    assert len({uuid7() for _ in range(100)}) == 100


def test_uuid7_rejects_bad_timestamp() -> None:
    with pytest.raises(ValueError):
        uuid7(timestamp_ms=-1)
    with pytest.raises(ValueError):
        uuid7(timestamp_ms=1 << 48)
    with pytest.raises(ValueError):
        uuid7_timestamp_ms(uuid4())


# --- payload / provenance / trace -------------------------------------------------------


def test_payload_coerces_trace_and_validates() -> None:
    payload = CapsulePayload(query="q", trace=[TraceEvent(kind="user")])  # type: ignore[arg-type]
    assert payload.trace == (TraceEvent(kind="user"),)
    with pytest.raises(ValueError):
        CapsulePayload(query=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CapsulePayload(query="q", answer=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CapsulePayload(query="q", trace=("not-an-event",))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": ""},
        {"kind": "user", "content": 1},
        {"kind": "tool_call", "tool_name": ""},
        {"kind": "tool_call", "tool_name": 5},
    ],
)
def test_trace_event_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TraceEvent(**kwargs)


def test_provenance_edge_validation() -> None:
    edge = ProvenanceEdge(source_capsule_id=uuid7(), slice_range=TokenRange(0, 2), reason="slice")
    assert edge.reason == "slice"
    default = ProvenanceEdge(source_capsule_id=uuid7(), slice_range=TokenRange(0, 0))
    assert default.reason == "slice_extracted"
    with pytest.raises(ValueError):
        ProvenanceEdge(source_capsule_id=uuid4(), slice_range=TokenRange(0, 1))
    with pytest.raises(ValueError):
        ProvenanceEdge(source_capsule_id=uuid7(), slice_range=(0, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProvenanceEdge(source_capsule_id=uuid7(), slice_range=TokenRange(0, 1), reason=" ")


# --- chunk layout / capsule -------------------------------------------------------------


def test_validate_chunk_layout_accepts_contiguous_and_empty() -> None:
    chunks = (
        Chunk(chunk_id=0, token_range=TokenRange(0, 0), tokens=()),
        Chunk(chunk_id=1, token_range=TokenRange(0, 2), tokens=(1, 2)),
        Chunk(chunk_id=2, token_range=TokenRange(2, 2), tokens=()),
    )
    validate_chunk_layout(chunks)


@pytest.mark.parametrize(
    "chunks",
    [
        (Chunk(chunk_id=0, token_range=TokenRange(1, 2), tokens=(1,)),),
        (
            Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),
            Chunk(chunk_id=1, token_range=TokenRange(3, 4), tokens=(3,)),
        ),
        (
            Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),
            Chunk(chunk_id=0, token_range=TokenRange(2, 3), tokens=(3,)),
        ),
        (
            Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
            Chunk(chunk_id=1, token_range=TokenRange(2, 4), tokens=(3, 4)),
        ),
        ("nope",),
    ],
)
def test_validate_chunk_layout_rejects(chunks: Any) -> None:
    with pytest.raises(ValueError):
        validate_chunk_layout(chunks)


def test_capsule_defaults_and_properties() -> None:
    capsule = make_capsule()
    assert capsule.token_count == 5
    assert capsule.outcome is Outcome.DRAFT
    assert capsule.content_status is ContentStatus.ACTIVE
    assert capsule.embedding_text == "капсульная память"
    assert make_capsule(summary="").embedding_text == "что такое капсульная память?"
    assert len(capsule.content_hash) == 64
    assert capsule.content_hash == capsule.content_hash


def test_capsule_accepts_int_nsi_and_empty_chunks() -> None:
    capsule = make_capsule(nsi_version=42, chunks=())
    assert capsule.nsi_version == 42
    assert capsule.token_count == 0
    meta = capsule.to_meta()
    assert isinstance(meta, CapsuleMeta)
    assert meta.content_hash == capsule.content_hash
    assert meta.capsule_id == capsule.capsule_id
    assert meta.nsi_version == 42
    assert meta.provenance_edges == ()


def test_capsule_content_hash_is_sensitive_to_content() -> None:
    base = make_capsule()
    assert compute_content_hash(base.payload, base.chunks) == base.content_hash

    other_answer = make_capsule(payload=make_payload(answer="другой ответ"))
    assert other_answer.content_hash != base.content_hash

    other_tokens = make_capsule(
        chunks=(Chunk(chunk_id=0, token_range=TokenRange(0, 5), tokens=(1, 2, 3, 4, 6)),)
    )
    assert other_tokens.content_hash != base.content_hash

    other_query = make_capsule(payload=make_payload(query="другой вопрос"))
    assert other_query.content_hash != base.content_hash

    renumbered = make_capsule(
        chunks=(Chunk(chunk_id=7, token_range=TokenRange(0, 5), tokens=(1, 2, 3, 4, 5)),)
    )
    assert renumbered.content_hash != base.content_hash

    same = make_capsule(capsule_id=base.capsule_id)
    assert same.content_hash == base.content_hash


def test_capsule_adapter_fields_defaults_validation_and_meta() -> None:
    capsule = make_capsule()
    assert capsule.adapter_ids == ()
    assert capsule.agent_id is None
    assert capsule.to_meta().adapter_ids == ()
    assert capsule.to_meta().agent_id is None

    with_adapters = make_capsule(adapter_ids=["a1", "a2"], agent_id="code-agent")
    assert with_adapters.adapter_ids == ("a1", "a2")
    assert with_adapters.agent_id == "code-agent"
    meta = with_adapters.to_meta()
    assert meta.adapter_ids == ("a1", "a2")
    assert meta.agent_id == "code-agent"
    # adapter_ids / agent_id are meta context: the logical content hash is unchanged
    assert with_adapters.content_hash == capsule.content_hash

    only_agent = make_capsule(agent_id="math-agent")
    assert only_agent.adapter_ids == ()
    assert only_agent.agent_id == "math-agent"

    meta_typed = CapsuleMeta(
        capsule_id=meta.capsule_id,
        content_hash=meta.content_hash,
        timestamp=meta.timestamp,
        session_id=meta.session_id,
        seq=meta.seq,
        tokenizer_id=meta.tokenizer_id,
        model_id=meta.model_id,
        nsi_version=meta.nsi_version,
        adapter_ids=["x1"],  # type: ignore[arg-type]
        agent_id="code-agent",
    )
    assert meta_typed.adapter_ids == ("x1",)
    for bad in ({"adapter_ids": ["x", "x"]}, {"adapter_ids": "x"}, {"agent_id": ""}):
        with pytest.raises(ValueError):
            CapsuleMeta(
                capsule_id=meta.capsule_id,
                content_hash=meta.content_hash,
                timestamp=meta.timestamp,
                session_id=meta.session_id,
                seq=meta.seq,
                tokenizer_id=meta.tokenizer_id,
                model_id=meta.model_id,
                nsi_version=meta.nsi_version,
                **bad,
            )


def test_capsule_to_meta_preserves_fields() -> None:
    source_id = uuid7()
    edge = ProvenanceEdge(source_capsule_id=source_id, slice_range=TokenRange(1, 3), reason="r")
    capsule = make_capsule(
        outcome=Outcome.CONFIRMED,
        content_status=ContentStatus.STALE,
        provenance_edges=(edge,),
        timestamp=datetime(2026, 2, 3, 4, 5, 6, tzinfo=timezone(timedelta(hours=3))),
    )
    meta = capsule.to_meta()
    assert meta.outcome is Outcome.CONFIRMED
    assert meta.content_status is ContentStatus.STALE
    assert meta.provenance_edges == (edge,)
    assert meta.timestamp == capsule.timestamp
    assert meta.summary == "капсульная память"
    # cache_status is runtime-only and not part of meta
    assert not hasattr(meta, "cache_status")


@pytest.mark.parametrize(
    "overrides",
    [
        {"capsule_id": uuid4()},
        {"capsule_id": "not-a-uuid"},
        {"timestamp": datetime(2026, 1, 1, 12, 0, 0)},
        {"session_id": ""},
        {"session_id": "   "},
        {"seq": -1},
        {"seq": True},
        {"seq": 1.5},
        {"tokenizer_id": ""},
        {"model_id": " "},
        {"nsi_version": True},
        {"nsi_version": 1.5},
        {"nsi_version": ""},
        {"payload": {"query": "q"}},
        {"chunks": (Chunk(chunk_id=0, token_range=TokenRange(1, 2), tokens=(1,)),)},
        {"outcome": "draft"},
        {"content_status": "active"},
        {"cache_status": "hot"},
        {"summary": None},
        {"provenance_edges": ("bad",)},
        {"adapter_ids": ("a", "a")},
        {"adapter_ids": ("",)},
        {"adapter_ids": "a"},
        {"adapter_ids": (1,)},
        {"agent_id": ""},
        {"agent_id": "  "},
        {"agent_id": 5},
    ],
)
def test_capsule_rejects_invalid(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_capsule(**overrides)


def test_capsule_meta_validation() -> None:
    meta = make_capsule().to_meta()
    with pytest.raises(ValueError):
        CapsuleMeta(
            capsule_id=meta.capsule_id,
            content_hash="XYZ",
            timestamp=meta.timestamp,
            session_id=meta.session_id,
            seq=meta.seq,
            tokenizer_id=meta.tokenizer_id,
            model_id=meta.model_id,
            nsi_version=meta.nsi_version,
        )
    with pytest.raises(ValueError):
        CapsuleMeta(
            capsule_id=meta.capsule_id,
            content_hash=meta.content_hash.upper(),
            timestamp=meta.timestamp,
            session_id=meta.session_id,
            seq=meta.seq,
            tokenizer_id=meta.tokenizer_id,
            model_id=meta.model_id,
            nsi_version=meta.nsi_version,
        )
    coerced = CapsuleMeta(
        capsule_id=meta.capsule_id,
        content_hash=meta.content_hash,
        timestamp=meta.timestamp,
        session_id=meta.session_id,
        seq=meta.seq,
        tokenizer_id=meta.tokenizer_id,
        model_id=meta.model_id,
        nsi_version=meta.nsi_version,
        provenance_edges=[],  # type: ignore[arg-type]
    )
    assert coerced.provenance_edges == ()
