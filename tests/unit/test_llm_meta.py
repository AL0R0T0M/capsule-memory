"""0.11.0 tests: optional ``llm_model`` in capsule META (msgpack backward compatibility)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import msgpack
import pytest

from capsule_memory.core.capsule import Capsule, CapsuleMeta, CapsulePayload, TraceEvent
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.format import codec
from capsule_memory.format.header import CorruptDataError
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter


def test_capsule_meta_llm_model_is_optional_and_validated(
    capsule_factory: Callable[..., Capsule],
) -> None:
    capsule = capsule_factory()
    assert capsule.llm_model is None
    assert capsule.to_meta().llm_model is None
    meta = capsule.to_meta()

    with_model = replace(meta, llm_model="qwen2.5:1.5b-instruct")
    assert codec.decode_meta(codec.encode_meta(with_model)) == with_model
    assert with_model.llm_model == "qwen2.5:1.5b-instruct"

    for bad in ("", "   ", 5, ["qwen"]):
        with pytest.raises(ValueError, match="llm_model"):
            replace(meta, llm_model=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="llm_model"):
        Capsule(
            capsule_id=capsule.capsule_id,
            timestamp=capsule.timestamp,
            session_id=capsule.session_id,
            seq=0,
            tokenizer_id=capsule.tokenizer_id,
            model_id=capsule.model_id,
            nsi_version=capsule.nsi_version,
            payload=capsule.payload,
            chunks=capsule.chunks,
            llm_model=" ",  # type: ignore[arg-type]
        )


def test_fake_capsule_meta_omits_llm_model_key_and_old_meta_decodes_none(
    capsule_factory: Callable[..., Capsule],
) -> None:
    capsule = capsule_factory()
    meta = capsule.to_meta()
    doc: dict[str, Any] = msgpack.unpackb(codec.encode_meta(meta), raw=False)
    assert "llm_model" not in doc
    assert set(doc) == {
        "capsule_id",
        "content_hash",
        "timestamp",
        "session_id",
        "seq",
        "tokenizer_id",
        "model_id",
        "nsi_version",
        "outcome",
        "content_status",
        "summary",
        "provenance_edges",
        "adapter_ids",
        "agent_id",
    }
    # explicit None in an older/future document is accepted as "no real LLM model"
    with_null = dict(doc)
    with_null["llm_model"] = None
    assert codec.decode_meta(bytes(msgpack.packb(with_null, use_bin_type=True))).llm_model is None

    with_model = dict(doc)
    with_model["llm_model"] = "qwen2.5:1.5b-instruct"
    decoded = codec.decode_meta(bytes(msgpack.packb(with_model, use_bin_type=True)))
    assert decoded.llm_model == "qwen2.5:1.5b-instruct"

    for bad in (5, ["m"], True, ""):
        mutated = dict(doc)
        mutated["llm_model"] = bad
        with pytest.raises(CorruptDataError):
            codec.decode_meta(bytes(msgpack.packb(mutated, use_bin_type=True)))


def test_fake_capsule_file_bytes_are_identical_to_pre_0_11_0(tmp_path: Path) -> None:
    # Fixed capsule without llm_model: the written .capsule file must stay byte-for-byte
    # identical to the pre-0.11.0 writer (the optional META key is omitted for None).
    capsule = Capsule(
        capsule_id=UUID("0195b7a0-0000-7000-8000-000000000001"),
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
        session_id="s",
        seq=0,
        tokenizer_id="t",
        model_id="m",
        nsi_version=1,
        payload=CapsulePayload(
            query="q", trace=(TraceEvent(kind="user", content="q"),), answer="a"
        ),
        chunks=(Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),),
    )
    assert capsule.llm_model is None
    path = tmp_path / "fake.capsule"
    CapsuleWriter(None).write(capsule, path)
    raw = path.read_bytes()
    assert len(raw) == 430
    assert hashlib.sha256(raw).hexdigest() == (
        "00587b9f99f92afbc3260180bc599f8ea90b3a4f4b299c894078bd49a48cc0ef"
    )
    assert CapsuleReader(None).read_all(path) == capsule


def test_writer_reader_roundtrips_llm_model_and_fake_capsule_unchanged(
    capsule_factory: Callable[..., Capsule], tmp_path: Path
) -> None:
    fake = capsule_factory(session_id="s-fake", seq=0, summary="fake capsule")
    fake_path = tmp_path / "fake.capsule"
    writer = CapsuleWriter(None)
    writer.write(fake, fake_path)
    reader = CapsuleReader(None)
    loaded_fake = reader.read_all(fake_path)
    assert loaded_fake == fake
    assert loaded_fake.llm_model is None
    assert reader.read_meta(fake_path).llm_model is None

    with_model = replace(
        capsule_factory(session_id="s-real", seq=1, summary="real capsule"),
        llm_model="qwen2.5:1.5b-instruct",
    )
    model_path = tmp_path / "real.capsule"
    writer.write(with_model, model_path)
    loaded_model = reader.read_all(model_path)
    assert loaded_model == with_model
    assert loaded_model.llm_model == "qwen2.5:1.5b-instruct"
    assert reader.read_meta(model_path).llm_model == "qwen2.5:1.5b-instruct"
    assert reader.read_payload(model_path) == with_model.payload
    doc = msgpack.unpackb(
        codec.encode_meta(CapsuleMeta(
            capsule_id=with_model.capsule_id,
            content_hash=with_model.content_hash,
            timestamp=with_model.timestamp,
            session_id=with_model.session_id,
            seq=with_model.seq,
            tokenizer_id=with_model.tokenizer_id,
            model_id=with_model.model_id,
            nsi_version=with_model.nsi_version,
            llm_model=with_model.llm_model,
        )),
        raw=False,
    )
    assert doc["llm_model"] == "qwen2.5:1.5b-instruct"
