"""Low-level codecs: zstd frames, msgpack meta/payload, unsigned LEB128 token ids."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

import msgpack
import zstandard as zstd
from msgpack import exceptions as msgpack_exceptions

from capsule_memory.core.capsule import (
    CapsuleMeta,
    CapsulePayload,
    ProvenanceEdge,
    TraceEvent,
)
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.header import (
    CorruptDataError,
    DictionaryError,
    FormatError,
)

_MAX_U64 = (1 << 64) - 1


# --- zstd -------------------------------------------------------------------------------


# Magic number of the zstd dictionary format (0xEC30A437, little-endian on disk).
_ZSTD_DICT_MAGIC = b"\x37\xa4\x30\xec"


def make_zdict(dictionary: bytes) -> zstd.ZstdCompressionDict:
    """Validate and wrap raw bytes of a *trained* zstd dictionary."""
    if not dictionary:
        raise DictionaryError("zstd dictionary is empty")
    # zstd would silently accept arbitrary bytes as a "raw content" dictionary; Phase 1
    # only supports properly trained dictionaries, so require the dictionary magic.
    if not dictionary.startswith(_ZSTD_DICT_MAGIC):
        raise DictionaryError("not a trained zstd dictionary (bad dictionary magic)")
    try:
        return zstd.ZstdCompressionDict(dictionary)
    except zstd.ZstdError as exc:
        raise DictionaryError(f"invalid zstd dictionary: {exc}") from exc


def compress(data: bytes, *, dictionary: bytes | None = None, level: int = 3) -> bytes:
    """Compress ``data`` into one zstd frame (optionally using a trained dictionary)."""
    try:
        if dictionary is not None:
            compressor = zstd.ZstdCompressor(level=level, dict_data=make_zdict(dictionary))
        else:
            compressor = zstd.ZstdCompressor(level=level)
        return compressor.compress(data)
    except zstd.ZstdError as exc:
        raise CorruptDataError(f"zstd compression failed: {exc}") from exc


def decompress(data: bytes, *, dictionary: bytes | None = None, expected_len: int) -> bytes:
    """Decompress one zstd frame and verify its exact uncompressed length."""
    if expected_len < 0:
        raise CorruptDataError(f"negative expected length: {expected_len}")
    try:
        if dictionary is not None:
            decompressor = zstd.ZstdDecompressor(dict_data=make_zdict(dictionary))
        else:
            decompressor = zstd.ZstdDecompressor()
        # max_output_size must be > 0 for frames without a content size; our frames always
        # carry one, and the explicit length check below catches any mismatch.
        raw = decompressor.decompress(data, max_output_size=max(expected_len, 1))
    except zstd.ZstdError as exc:
        raise CorruptDataError(f"zstd decompression failed: {exc}") from exc
    if len(raw) != expected_len:
        raise CorruptDataError(
            f"decompressed length {len(raw)} does not match expected {expected_len}"
        )
    return raw


# --- unsigned LEB128 varint token ids ---------------------------------------------------


def encode_tokens(tokens: Sequence[int]) -> bytes:
    """Encode token ids as concatenated unsigned LEB128 varints."""
    out = bytearray()
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int):
            raise ValueError(f"token id must be an integer, got {token!r}")
        if not 0 <= token <= _MAX_U64:
            raise ValueError(f"token id out of u64 range: {token}")
        value = token
        while True:
            byte = value & 0x7F
            value >>= 7
            if value:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                break
    return bytes(out)


def decode_tokens(data: bytes) -> tuple[int, ...]:
    """Decode concatenated unsigned LEB128 varints; rejects truncated/overlong input."""
    tokens: list[int] = []
    value = 0
    shift = 0
    for byte in data:
        value |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
            if shift > 63:
                raise CorruptDataError("varint is too long")
        else:
            if value > _MAX_U64:
                raise CorruptDataError("varint overflows u64")
            tokens.append(value)
            value = 0
            shift = 0
    if shift != 0:
        raise CorruptDataError("truncated varint at end of chunk payload")
    return tuple(tokens)


# --- msgpack: META ----------------------------------------------------------------------


def _meta_to_document(meta: CapsuleMeta) -> dict[str, Any]:
    document: dict[str, Any] = {
        "capsule_id": str(meta.capsule_id),
        "content_hash": meta.content_hash,
        "timestamp": meta.timestamp.astimezone(UTC).isoformat(),
        "session_id": meta.session_id,
        "seq": meta.seq,
        "tokenizer_id": meta.tokenizer_id,
        "model_id": meta.model_id,
        "nsi_version": meta.nsi_version,
        "outcome": meta.outcome.value,
        "content_status": meta.content_status.value,
        "summary": meta.summary,
        "provenance_edges": [
            {
                "source_capsule_id": str(edge.source_capsule_id),
                "slice_range": [edge.slice_range.start, edge.slice_range.end],
                "reason": edge.reason,
            }
            for edge in meta.provenance_edges
        ],
        # Phase 3 fields: all old capsules (without them) decode with the defaults () / None.
        "adapter_ids": list(meta.adapter_ids),
        "agent_id": meta.agent_id,
    }
    # 0.11.0: optional real-LLM audit field; omitted for fake (None) so old/fake META bytes
    # stay identical. Old capsules without the key decode with llm_model=None.
    if meta.llm_model is not None:
        document["llm_model"] = meta.llm_model
    # Post-prototype (#16): optional non-hash tokenizer backend; omitted for hash (None)
    # so old/fake META bytes stay identical. Old capsules without the key decode as None.
    if meta.tokenizer_backend is not None:
        document["tokenizer_backend"] = meta.tokenizer_backend
    return document


def _require_str(mapping: Mapping[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise CorruptDataError(f"field {key!r} must be a string")
    return value


def _require_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorruptDataError(f"field {key!r} must be an integer")
    return value


def _parse_provenance(raw: Any) -> tuple[ProvenanceEdge, ...]:
    if not isinstance(raw, list | tuple):
        raise CorruptDataError("provenance_edges must be a list")
    edges: list[ProvenanceEdge] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise CorruptDataError("provenance edge must be a map")
        source = _require_str(item, "source_capsule_id")
        rng = item.get("slice_range")
        if (
            not isinstance(rng, list | tuple)
            or len(rng) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in rng)
        ):
            raise CorruptDataError("provenance slice_range must be [start, end]")
        reason = _require_str(item, "reason")
        try:
            edges.append(
                ProvenanceEdge(
                    source_capsule_id=UUID(source),
                    slice_range=TokenRange(start=rng[0], end=rng[1]),
                    reason=reason,
                )
            )
        except ValueError as exc:
            raise CorruptDataError(f"invalid provenance edge: {exc}") from exc
    return tuple(edges)


def _meta_from_document(doc: Mapping[str, Any]) -> CapsuleMeta:
    capsule_id_raw = _require_str(doc, "capsule_id")
    nsi_version = doc.get("nsi_version")
    if isinstance(nsi_version, bool) or not isinstance(nsi_version, str | int):
        raise CorruptDataError("field 'nsi_version' must be a string or an integer")
    timestamp_raw = _require_str(doc, "timestamp")
    try:
        timestamp = datetime.fromisoformat(timestamp_raw)
    except ValueError as exc:
        raise CorruptDataError(f"invalid timestamp: {exc}") from exc
    try:
        outcome = Outcome(_require_str(doc, "outcome"))
        content_status = ContentStatus(_require_str(doc, "content_status"))
        capsule_id = UUID(capsule_id_raw)
    except ValueError as exc:
        raise CorruptDataError(f"invalid meta enum/uuid: {exc}") from exc
    summary = doc.get("summary", "")
    if not isinstance(summary, str):
        raise CorruptDataError("field 'summary' must be a string")
    edges = _parse_provenance(doc.get("provenance_edges", []))
    adapter_ids_raw = doc.get("adapter_ids", [])
    if not isinstance(adapter_ids_raw, list | tuple) or not all(
        isinstance(item, str) for item in adapter_ids_raw
    ):
        raise CorruptDataError("field 'adapter_ids' must be a list of strings")
    agent_id_raw = doc.get("agent_id")
    if agent_id_raw is not None and not isinstance(agent_id_raw, str):
        raise CorruptDataError("field 'agent_id' must be a string or null")
    llm_model_raw = doc.get("llm_model")
    if llm_model_raw is not None and not isinstance(llm_model_raw, str):
        raise CorruptDataError("field 'llm_model' must be a string or null")
    tokenizer_backend_raw = doc.get("tokenizer_backend")
    if tokenizer_backend_raw is not None and not isinstance(tokenizer_backend_raw, str):
        raise CorruptDataError("field 'tokenizer_backend' must be a string or null")
    try:
        return CapsuleMeta(
            adapter_ids=tuple(adapter_ids_raw),
            agent_id=agent_id_raw,
            llm_model=llm_model_raw,
            tokenizer_backend=tokenizer_backend_raw,
            capsule_id=capsule_id,
            content_hash=_require_str(doc, "content_hash"),
            timestamp=timestamp,
            session_id=_require_str(doc, "session_id"),
            seq=_require_int(doc, "seq"),
            tokenizer_id=_require_str(doc, "tokenizer_id"),
            model_id=_require_str(doc, "model_id"),
            nsi_version=nsi_version,
            outcome=outcome,
            content_status=content_status,
            provenance_edges=edges,
            summary=summary,
        )
    except ValueError as exc:
        raise CorruptDataError(f"invalid capsule meta: {exc}") from exc


def encode_meta(meta: CapsuleMeta) -> bytes:
    """Serialize capsule metadata to msgpack bytes."""
    try:
        return bytes(msgpack.packb(_meta_to_document(meta), use_bin_type=True))
    except (TypeError, ValueError, msgpack_exceptions.PackException) as exc:
        raise FormatError(f"cannot encode meta: {exc}") from exc


def decode_meta(raw: bytes) -> CapsuleMeta:
    """Parse msgpack metadata bytes; any malformed input raises :class:`CorruptDataError`."""
    try:
        doc = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except (msgpack_exceptions.UnpackException, ValueError, TypeError) as exc:
        raise CorruptDataError(f"cannot decode meta msgpack: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise CorruptDataError("meta msgpack must be a map")
    return _meta_from_document(cast(Mapping[str, Any], doc))


# --- msgpack: PAYLOAD -------------------------------------------------------------------


def _payload_to_document(payload: CapsulePayload) -> dict[str, Any]:
    return {
        "query": payload.query,
        "trace": [
            {"kind": event.kind, "content": event.content, "tool_name": event.tool_name}
            for event in payload.trace
        ],
        "answer": payload.answer,
    }


def encode_payload(payload: CapsulePayload) -> bytes:
    """Serialize the payload (query, trace with tool calls, answer) to msgpack bytes."""
    try:
        return bytes(msgpack.packb(_payload_to_document(payload), use_bin_type=True))
    except (TypeError, ValueError, msgpack_exceptions.PackException) as exc:
        raise FormatError(f"cannot encode payload: {exc}") from exc


def decode_payload(raw: bytes) -> CapsulePayload:
    """Parse msgpack payload bytes."""
    try:
        doc = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except (msgpack_exceptions.UnpackException, ValueError, TypeError) as exc:
        raise CorruptDataError(f"cannot decode payload msgpack: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise CorruptDataError("payload msgpack must be a map")
    query = _require_str(doc, "query")
    answer = _require_str(doc, "answer")
    trace_raw = doc.get("trace", [])
    if not isinstance(trace_raw, list | tuple):
        raise CorruptDataError("payload trace must be a list")
    events: list[TraceEvent] = []
    for item in trace_raw:
        if not isinstance(item, Mapping):
            raise CorruptDataError("payload trace event must be a map")
        kind = _require_str(item, "kind")
        content = item.get("content", "")
        tool_name = item.get("tool_name")
        if not isinstance(content, str):
            raise CorruptDataError("trace event content must be a string")
        if tool_name is not None and not isinstance(tool_name, str):
            raise CorruptDataError("trace event tool_name must be a string or null")
        try:
            events.append(TraceEvent(kind=kind, content=content, tool_name=tool_name))
        except ValueError as exc:
            raise CorruptDataError(f"invalid trace event: {exc}") from exc
    return CapsulePayload(query=query, trace=tuple(events), answer=answer)
