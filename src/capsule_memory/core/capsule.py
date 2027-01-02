"""Capsule domain models, UUIDv7 generator and content hashing.

No I/O here: only data, validation and pure helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import RFC_4122, UUID

from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import CacheStatus, ContentStatus, Outcome

_HEX_LOWER = frozenset("0123456789abcdef")
_HASH_LEN = 64
_UUID7_VERSION = 7
_UUID7_VARIANT_BITS = 0b10
_UUID7_MAX_MS = (1 << 48) - 1


def uuid7(*, timestamp_ms: int | None = None) -> UUID:
    """Generate a UUIDv7 (RFC 9562): 48-bit unix ms timestamp + 74 random bits."""
    ms = timestamp_ms if timestamp_ms is not None else time.time_ns() // 1_000_000
    if not 0 <= ms <= _UUID7_MAX_MS:
        raise ValueError(f"timestamp_ms out of 48-bit range: {ms}")
    raw = bytearray(ms.to_bytes(6, "big") + os.urandom(10))
    raw[6] = (raw[6] & 0x0F) | (_UUID7_VERSION << 4)
    raw[8] = (raw[8] & 0x3F) | (_UUID7_VARIANT_BITS << 6)
    return UUID(bytes=bytes(raw))


def uuid7_timestamp_ms(value: UUID) -> int:
    """Extract the 48-bit millisecond timestamp from a UUIDv7."""
    if value.version != _UUID7_VERSION:
        raise ValueError(f"not a UUIDv7: {value}")
    return int.from_bytes(value.bytes[:6], "big")


def _validate_uuid7(value: object, field_name: str) -> None:
    if not isinstance(value, UUID):
        raise ValueError(f"{field_name} must be a UUID")
    if value.version != _UUID7_VERSION or value.variant != RFC_4122:
        raise ValueError(f"{field_name} must be a UUIDv7, got {value}")


def _validate_content_hash(value: object) -> None:
    if not isinstance(value, str) or len(value) != _HASH_LEN:
        raise ValueError("content_hash must be a 64-char lowercase hex SHA-256 string")
    if any(char not in _HEX_LOWER for char in value):
        raise ValueError("content_hash must be a 64-char lowercase hex SHA-256 string")


def _validate_meta_fields(
    *,
    capsule_id: object,
    timestamp: object,
    session_id: object,
    seq: object,
    tokenizer_id: object,
    model_id: object,
    nsi_version: object,
    summary: object,
) -> None:
    _validate_uuid7(capsule_id, "capsule_id")
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ValueError("timestamp must be a timezone-aware datetime")
    if timestamp.utcoffset() is None:  # e.g. tzinfo that returns None for utcoffset()
        raise ValueError("timestamp must be a timezone-aware datetime")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        raise ValueError("seq must be an integer >= 0")
    if not isinstance(tokenizer_id, str) or not tokenizer_id.strip():
        raise ValueError("tokenizer_id must be a non-empty string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    # nsi_version is opaque: an integer NSI version from Phase 2 on, or a legacy string
    # (Phase 1 capsules carry e.g. "nsi-0.1" and resolve through the misc fallback).
    if isinstance(nsi_version, bool) or not isinstance(nsi_version, str | int):
        raise ValueError("nsi_version must be a string or an integer")
    if isinstance(nsi_version, str) and not nsi_version.strip():
        raise ValueError("nsi_version string must be non-empty")
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")


@dataclass(frozen=True, slots=True)
class ProvenanceEdge:
    """Meta-level record of where a pasted slice came from."""

    source_capsule_id: UUID
    slice_range: TokenRange
    reason: str = "slice_extracted"

    def __post_init__(self) -> None:
        _validate_uuid7(self.source_capsule_id, "source_capsule_id")
        if not isinstance(self.slice_range, TokenRange):
            raise ValueError("slice_range must be a TokenRange")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One event of the capsule trace (user turn, tool call, assistant answer, ...)."""

    kind: str
    content: str = ""
    tool_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("trace event kind must be a non-empty string")
        if not isinstance(self.content, str):
            raise ValueError("trace event content must be a string")
        if self.tool_name is not None and (
            not isinstance(self.tool_name, str) or not self.tool_name
        ):
            raise ValueError("trace event tool_name must be None or a non-empty string")


@dataclass(frozen=True, slots=True)
class CapsulePayload:
    """PAYLOAD section: query, trace (including tool calls) and answer."""

    query: str
    trace: tuple[TraceEvent, ...] = ()
    answer: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise ValueError("query must be a string")
        if not isinstance(self.answer, str):
            raise ValueError("answer must be a string")
        if not isinstance(self.trace, tuple):
            object.__setattr__(self, "trace", tuple(self.trace))
        for event in self.trace:
            if not isinstance(event, TraceEvent):
                raise ValueError("trace must contain TraceEvent items")


def validate_chunk_layout(chunks: tuple[Chunk, ...]) -> None:
    """Chunks must be contiguous, sorted by ``token_start`` and start at token 0."""
    seen_ids: set[int] = set()
    prev_end = 0
    for chunk in chunks:
        if not isinstance(chunk, Chunk):
            raise ValueError("chunks must contain Chunk items")
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"duplicate chunk_id: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)
        if chunk.token_range.start != prev_end:
            raise ValueError(
                "chunks must be contiguous, non-overlapping and sorted by token_start "
                f"(expected start {prev_end}, got {chunk.token_range.start})"
            )
        prev_end = chunk.token_range.end


def compute_content_hash(payload: CapsulePayload, chunks: tuple[Chunk, ...]) -> str:
    """Deterministic SHA-256 over the capsule's logical content (tokens + payload)."""
    digest = hashlib.sha256()
    digest.update(b"capsule-memory/v1\0")
    for chunk in sorted(chunks, key=lambda item: (item.token_range.start, item.token_range.end)):
        header = f"chunk:{chunk.chunk_id}:{chunk.token_range.start}:{chunk.token_range.end}:"
        digest.update(header.encode("ascii"))
        digest.update(b"".join(token.to_bytes(4, "little") for token in chunk.tokens))
        digest.update(b"\n")
    payload_doc: dict[str, Any] = {
        "query": payload.query,
        "answer": payload.answer,
        "trace": [
            {"kind": event.kind, "content": event.content, "tool_name": event.tool_name}
            for event in payload.trace
        ],
    }
    encoded = json.dumps(payload_doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest.update(encoded.encode("utf-8"))
    return digest.hexdigest()


def _validate_llm_model(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("llm_model must be None or a non-empty string")
    return value


def _validate_tokenizer_backend(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("tokenizer_backend must be None or a non-empty string")
    return value


def _validate_adapter_fields(
    adapter_ids: object, agent_id: object
) -> tuple[tuple[str, ...], str | None]:
    """Validate ``adapter_ids`` (unique non-empty strings) and optional ``agent_id``."""
    if not isinstance(adapter_ids, list | tuple):
        raise ValueError("adapter_ids must be a tuple or list of strings")
    ids = tuple(adapter_ids)
    for entry in ids:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("adapter_ids items must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("adapter_ids must not contain duplicates")
    if agent_id is not None and (not isinstance(agent_id, str) or not agent_id.strip()):
        raise ValueError("agent_id must be None or a non-empty string")
    return ids, agent_id


@dataclass(frozen=True, slots=True)
class CapsuleMeta:
    """Everything from the META section. ``content_hash`` is stored, not recomputed."""

    capsule_id: UUID
    content_hash: str
    timestamp: datetime
    session_id: str
    seq: int
    tokenizer_id: str
    model_id: str
    nsi_version: str | int
    outcome: Outcome = Outcome.DRAFT
    content_status: ContentStatus = ContentStatus.ACTIVE
    summary: str = ""
    provenance_edges: tuple[ProvenanceEdge, ...] = ()
    # Phase 3: applied LoRA stack (in order) and the agent the answer was produced for.
    adapter_ids: tuple[str, ...] = ()
    agent_id: str | None = None
    # 0.11.0: real generation model (None for the default fake backend; omitted in msgpack).
    llm_model: str | None = None
    # Post-prototype (#16): non-hash tokenizer backend (None/omitted -> treated as "hash").
    tokenizer_backend: str | None = None

    def __post_init__(self) -> None:
        _validate_meta_fields(
            capsule_id=self.capsule_id,
            timestamp=self.timestamp,
            session_id=self.session_id,
            seq=self.seq,
            tokenizer_id=self.tokenizer_id,
            model_id=self.model_id,
            nsi_version=self.nsi_version,
            summary=self.summary,
        )
        _validate_content_hash(self.content_hash)
        if not isinstance(self.outcome, Outcome):
            raise ValueError("outcome must be an Outcome")
        if not isinstance(self.content_status, ContentStatus):
            raise ValueError("content_status must be a ContentStatus")
        if not isinstance(self.provenance_edges, tuple):
            object.__setattr__(self, "provenance_edges", tuple(self.provenance_edges))
        for edge in self.provenance_edges:
            if not isinstance(edge, ProvenanceEdge):
                raise ValueError("provenance_edges must contain ProvenanceEdge items")
        adapter_ids, agent_id = _validate_adapter_fields(self.adapter_ids, self.agent_id)
        object.__setattr__(self, "adapter_ids", adapter_ids)
        object.__setattr__(self, "agent_id", agent_id)
        object.__setattr__(self, "llm_model", _validate_llm_model(self.llm_model))
        object.__setattr__(
            self, "tokenizer_backend", _validate_tokenizer_backend(self.tokenizer_backend)
        )


@dataclass(frozen=True, slots=True)
class Capsule:
    """Domain capsule: metadata + chunks (token ids) + payload.

    ``cache_status`` is runtime-only and never persisted (the cache owns it).
    ``content_hash`` is always derived from content, so it cannot go out of sync.
    """

    capsule_id: UUID
    timestamp: datetime
    session_id: str
    seq: int
    tokenizer_id: str
    model_id: str
    nsi_version: str | int
    payload: CapsulePayload
    chunks: tuple[Chunk, ...] = ()
    outcome: Outcome = Outcome.DRAFT
    content_status: ContentStatus = ContentStatus.ACTIVE
    summary: str = ""
    provenance_edges: tuple[ProvenanceEdge, ...] = ()
    adapter_ids: tuple[str, ...] = ()
    agent_id: str | None = None
    cache_status: CacheStatus = CacheStatus.EVICTED
    # 0.11.0: real generation model (None for fake; optional META field, default None).
    llm_model: str | None = None
    # Post-prototype (#16): non-hash tokenizer backend (None for hash; optional META field).
    tokenizer_backend: str | None = None

    def __post_init__(self) -> None:
        _validate_meta_fields(
            capsule_id=self.capsule_id,
            timestamp=self.timestamp,
            session_id=self.session_id,
            seq=self.seq,
            tokenizer_id=self.tokenizer_id,
            model_id=self.model_id,
            nsi_version=self.nsi_version,
            summary=self.summary,
        )
        if not isinstance(self.payload, CapsulePayload):
            raise ValueError("payload must be a CapsulePayload")
        if not isinstance(self.chunks, tuple):
            object.__setattr__(self, "chunks", tuple(self.chunks))
        validate_chunk_layout(self.chunks)
        if not isinstance(self.outcome, Outcome):
            raise ValueError("outcome must be an Outcome")
        if not isinstance(self.content_status, ContentStatus):
            raise ValueError("content_status must be a ContentStatus")
        if not isinstance(self.cache_status, CacheStatus):
            raise ValueError("cache_status must be a CacheStatus")
        if not isinstance(self.provenance_edges, tuple):
            object.__setattr__(self, "provenance_edges", tuple(self.provenance_edges))
        for edge in self.provenance_edges:
            if not isinstance(edge, ProvenanceEdge):
                raise ValueError("provenance_edges must contain ProvenanceEdge items")
        adapter_ids, agent_id = _validate_adapter_fields(self.adapter_ids, self.agent_id)
        object.__setattr__(self, "adapter_ids", adapter_ids)
        object.__setattr__(self, "agent_id", agent_id)
        object.__setattr__(self, "llm_model", _validate_llm_model(self.llm_model))
        object.__setattr__(
            self, "tokenizer_backend", _validate_tokenizer_backend(self.tokenizer_backend)
        )

    @property
    def content_hash(self) -> str:
        """SHA-256 of the logical content (chunks + payload)."""
        return compute_content_hash(self.payload, self.chunks)

    @property
    def token_count(self) -> int:
        """Total number of tokens in all chunks."""
        return sum(chunk.token_range.length for chunk in self.chunks)

    @property
    def embedding_text(self) -> str:
        """Text used for the summary embedding: ``summary`` or, if empty, the query."""
        return self.summary or self.payload.query

    def to_meta(self) -> CapsuleMeta:
        """Build the persisted META view (includes the derived content hash)."""
        return CapsuleMeta(
            capsule_id=self.capsule_id,
            content_hash=self.content_hash,
            timestamp=self.timestamp,
            session_id=self.session_id,
            seq=self.seq,
            tokenizer_id=self.tokenizer_id,
            model_id=self.model_id,
            nsi_version=self.nsi_version,
            outcome=self.outcome,
            content_status=self.content_status,
            summary=self.summary,
            provenance_edges=self.provenance_edges,
            adapter_ids=self.adapter_ids,
            agent_id=self.agent_id,
            llm_model=self.llm_model,
            tokenizer_backend=self.tokenizer_backend,
        )
