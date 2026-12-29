"""0.8.0 tests: embedding metadata (dim + model_name), schema migration from 0.7.0,
same-dim model switch detection, hash-space chunks and rebuild behavior."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import sys
import types
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.adapter import make_adapter
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.embedding import (
    HASH_MODEL_NAME,
    Embedder,
    HashEmbedder,
    adapter_embedding_text,
    embed_tokens,
)
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import EmbeddingRebuildReport, SqliteIndexRepository
from capsule_memory.logging import configure_logging

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


class _NamedFakeEmbedder:
    """Deterministic text embedder with explicit dim + model_name (same-dim model switch)."""

    def __init__(self, *, dim: int = 4, model_name: str = "model-A") -> None:
        self._dim = dim
        self._model_name = model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        idx = sum(ord(ch) for ch in text) % self._dim
        raw = [0.0] * self._dim
        raw[idx] = 1.0
        raw[(idx + 1) % self._dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


class _FakeFastEmbedding:
    """Minimal fake fastembed.TextEmbedding module for embed_backend='fastembed'."""

    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs

    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        for text in texts:
            idx = sum(ord(ch) for ch in text) % 8
            raw = [0.0] * 8
            raw[idx] = 1.0
            yield raw


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for record in caplog.records:
        try:
            data = json.loads(record.getMessage())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and data.get("event") == name:
            events.append(data)
    return events


def _adapter(name: str = "code-helper", role: str = "role") -> Any:
    return make_adapter(
        name=name,
        role=role,
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=T0,
        nsi_version=1,
    )


def _write_capsule_file(settings: Settings, capsule: Capsule) -> Path:
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    return path


def _drop_embedding_model_columns(db_path: Path) -> None:
    """Turn a current DB into a 0.7.0-shaped DB (no embedding_model columns)."""
    conn = sqlite3.connect(db_path)
    try:
        for table in ("capsules", "chunks", "adapters"):
            conn.execute(f"ALTER TABLE {table} DROP COLUMN embedding_model")
        conn.commit()
    finally:
        conn.close()


def test_migration_from_0_7_0_adds_embedding_model_and_warns_on_null_models(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-legacy", seq=0, summary="legacy capsule")
    path = _write_capsule_file(settings, capsule)
    adapter = _adapter()
    with SqliteIndexRepository.from_settings(settings) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        seeded.create_adapter(adapter, file_path=Path("legacy.adpt"))
        assert seeded.get_capsule(capsule.capsule_id).embedding_model == HASH_MODEL_NAME  # type: ignore[union-attr]
        assert seeded.get_adapter(adapter.adapter_id).embedding_model == HASH_MODEL_NAME  # type: ignore[union-attr]

    _drop_embedding_model_columns(settings.index_db_path)
    conn = sqlite3.connect(settings.index_db_path)
    try:
        for table in ("capsules", "chunks", "adapters"):
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            assert "embedding_model" not in cols
    finally:
        conn.close()

    caplog.clear()
    with SqliteIndexRepository.from_settings(settings) as repository:
        conn = repository.store.connection
        for table in ("capsules", "chunks", "adapters"):
            cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            assert "embedding_model" in cols
        capsule_row = repository.get_capsule(capsule.capsule_id)
        assert capsule_row is not None and capsule_row.embedding_model is None
        assert [c.embedding_model for c in repository.store.list_chunks(capsule.capsule_id)] == [
            None,
            None,
        ]
        adapter_row = repository.get_adapter(adapter.adapter_id)
        assert adapter_row is not None and adapter_row.embedding_model is None

        capsule_warn = _events(caplog, "capsule_embeddings_model_mismatch")
        assert len(capsule_warn) == 1
        assert capsule_warn[0]["count"] == 1
        assert capsule_warn[0]["expected"] == HASH_MODEL_NAME
        assert "--capsules-only" in capsule_warn[0]["hint"]
        chunk_warn = _events(caplog, "chunk_embeddings_model_mismatch")
        assert len(chunk_warn) == 1
        assert chunk_warn[0]["count"] == 2
        assert chunk_warn[0]["expected"] == HASH_MODEL_NAME
        assert "--chunks-only" in chunk_warn[0]["hint"]
        adapter_warn = _events(caplog, "adapter_embeddings_model_mismatch")
        assert len(adapter_warn) == 1
        assert adapter_warn[0]["count"] == 1
        assert adapter_warn[0]["expected"] == HASH_MODEL_NAME
        assert "--adapters-only" in adapter_warn[0]["hint"]
        assert _events(caplog, "capsule_embeddings_dim_mismatch") == []
        assert _events(caplog, "chunk_embeddings_dim_mismatch") == []

        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is True
        assert repository.adapter_embeddings_need_rebuild is True
        skipped = _events(caplog, "ann_vectors_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_vectors"] == 1
        assert skipped[0]["chunk_vectors"] == 2
        assert skipped[0]["adapter_vectors"] == 1
        assert repository.find_similar("legacy capsule", 5) == []
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 8), 5) == []
        adapter_query = repository.embedder.embed(adapter_embedding_text("code-helper", "role"))
        assert repository.find_similar_adapters(adapter_query, 5) == []

        report = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report == EmbeddingRebuildReport(
            capsules_rebuilt=1, chunks_rebuilt=2, adapters_rebuilt=1
        )
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False
        assert repository.adapter_embeddings_need_rebuild is False
        capsule_after = repository.get_capsule(capsule.capsule_id)
        assert capsule_after is not None and capsule_after.embedding_model == HASH_MODEL_NAME
        assert [
            c.embedding_model for c in repository.store.list_chunks(capsule.capsule_id)
        ] == [HASH_MODEL_NAME, HASH_MODEL_NAME]
        adapter_after = repository.get_adapter(adapter.adapter_id)
        assert adapter_after is not None and adapter_after.embedding_model == HASH_MODEL_NAME
        assert [h.capsule_id for h in repository.find_similar("legacy capsule", 5)] == [
            capsule.capsule_id
        ]
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 8), 5)
        adapter_hits = repository.find_similar_adapters(adapter_query, 5)
        assert adapter_hits[0].adapter_id == adapter.adapter_id
        assert repository.rebuild_embeddings() == EmbeddingRebuildReport()

    caplog.clear()
    with SqliteIndexRepository.from_settings(settings) as reopened:
        assert _events(caplog, "capsule_embeddings_model_mismatch") == []
        assert _events(caplog, "chunk_embeddings_model_mismatch") == []
        assert _events(caplog, "adapter_embeddings_model_mismatch") == []
        assert reopened.capsule_embeddings_need_rebuild is False
        assert reopened.chunk_embeddings_need_rebuild is False
        assert reopened.adapter_embeddings_need_rebuild is False


def test_same_dim_model_switch_warns_skips_ann_and_rebuild_updates_metadata(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-model", seq=0, summary="alpha capsule")
    path = _write_capsule_file(settings, capsule)
    adapter = _adapter()
    model_a = _NamedFakeEmbedder(dim=4, model_name="model-A")
    model_b = _NamedFakeEmbedder(dim=4, model_name="model-B")

    with SqliteIndexRepository.from_settings(settings, embedder=model_a) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        seeded.create_adapter(adapter, file_path=Path("a.adpt"))
        old_capsule_blob = seeded.get_capsule(capsule.capsule_id).embedding  # type: ignore[union-attr]
        old_adapter_blob = seeded.get_adapter(adapter.adapter_id).embedding  # type: ignore[union-attr]
        assert seeded.get_capsule(capsule.capsule_id).embedding_model == "model-A"  # type: ignore[union-attr]
        assert seeded.get_adapter(adapter.adapter_id).embedding_model == "model-A"  # type: ignore[union-attr]

    caplog.clear()
    with SqliteIndexRepository.from_settings(settings, embedder=model_b) as switched:
        # same dimension 4, different model_name: dim warnings are absent, model warnings fire
        assert _events(caplog, "capsule_embeddings_dim_mismatch") == []
        assert _events(caplog, "chunk_embeddings_dim_mismatch") == []
        cap_warn = _events(caplog, "capsule_embeddings_model_mismatch")
        assert len(cap_warn) == 1 and cap_warn[0]["count"] == 1
        assert cap_warn[0]["expected"] == "model-B"
        assert "--capsules-only" in cap_warn[0]["hint"]
        ad_warn = _events(caplog, "adapter_embeddings_model_mismatch")
        assert len(ad_warn) == 1 and ad_warn[0]["count"] == 1
        assert ad_warn[0]["expected"] == "model-B"
        assert "--adapters-only" in ad_warn[0]["hint"]
        # chunks live in the hash space regardless of the text model switch
        assert _events(caplog, "chunk_embeddings_model_mismatch") == []

        assert switched.capsule_embeddings_need_rebuild is True
        assert switched.chunk_embeddings_need_rebuild is False
        assert switched.adapter_embeddings_need_rebuild is True
        skipped = _events(caplog, "ann_vectors_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_vectors"] == 1
        assert skipped[0]["adapter_vectors"] == 1
        assert skipped[0]["chunk_vectors"] == 0
        assert switched.find_similar("alpha capsule", 5) == []
        assert switched.find_similar_adapters(
            model_b.embed(adapter_embedding_text("code-helper", "role")), 5
        ) == []
        assert switched.find_similar_chunks(embed_tokens((1, 2, 3), 8), 5)
        # old vectors stay in SQLite untouched (with the old model name)
        old_capsule = switched.get_capsule(capsule.capsule_id)
        assert old_capsule is not None
        assert old_capsule.embedding == old_capsule_blob
        assert old_capsule.embedding_model == "model-A"
        old_adapter = switched.get_adapter(adapter.adapter_id)
        assert old_adapter is not None
        assert old_adapter.embedding == old_adapter_blob
        assert old_adapter.embedding_model == "model-A"

        report = switched.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report == EmbeddingRebuildReport(
            capsules_rebuilt=1, chunks_rebuilt=0, adapters_rebuilt=1
        )
        assert switched.capsule_embeddings_need_rebuild is False
        assert switched.chunk_embeddings_need_rebuild is False
        assert switched.adapter_embeddings_need_rebuild is False
        new_capsule = switched.get_capsule(capsule.capsule_id)
        assert new_capsule is not None and new_capsule.embedding_model == "model-B"
        new_adapter = switched.get_adapter(adapter.adapter_id)
        assert new_adapter is not None and new_adapter.embedding_model == "model-B"
        assert [c.embedding_model for c in switched.store.list_chunks(capsule.capsule_id)] == [
            HASH_MODEL_NAME,
            HASH_MODEL_NAME,
        ]
        assert [h.capsule_id for h in switched.find_similar("alpha capsule", 5)] == [
            capsule.capsule_id
        ]
        assert switched.find_similar_adapters(
            model_b.embed(adapter_embedding_text("code-helper", "role")), 5
        )[0].adapter_id == adapter.adapter_id
        assert switched.rebuild_embeddings() == EmbeddingRebuildReport()


def test_hash_to_fastembed_with_same_dim_is_detected_and_chunks_stay_hash(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-hash", seq=0, summary="hash capsule")
    path = _write_capsule_file(settings, capsule)
    adapter = _adapter()
    with SqliteIndexRepository.from_settings(settings) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        seeded.create_adapter(adapter, file_path=Path("a.adpt"))

    # Switch from hash (dim 8) to a model embedder with the SAME dim 8.
    fake_model = _NamedFakeEmbedder(dim=8, model_name="fake/fastembed")
    caplog.clear()
    with SqliteIndexRepository.from_settings(settings, embedder=fake_model) as switched:
        assert _events(caplog, "capsule_embeddings_dim_mismatch") == []
        assert _events(caplog, "chunk_embeddings_dim_mismatch") == []
        cap_warn = _events(caplog, "capsule_embeddings_model_mismatch")
        assert len(cap_warn) == 1 and cap_warn[0]["count"] == 1
        assert cap_warn[0]["expected"] == "fake/fastembed"
        ad_warn = _events(caplog, "adapter_embeddings_model_mismatch")
        assert len(ad_warn) == 1 and ad_warn[0]["count"] == 1
        assert ad_warn[0]["expected"] == "fake/fastembed"
        assert _events(caplog, "chunk_embeddings_model_mismatch") == []
        assert switched.capsule_embeddings_need_rebuild is True
        assert switched.adapter_embeddings_need_rebuild is True
        assert switched.chunk_embeddings_need_rebuild is False

        report = switched.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report == EmbeddingRebuildReport(
            capsules_rebuilt=1, chunks_rebuilt=0, adapters_rebuilt=1
        )
        capsule_after = switched.get_capsule(capsule.capsule_id)
        assert capsule_after is not None
        assert capsule_after.embedding_model == "fake/fastembed"
        adapter_after = switched.get_adapter(adapter.adapter_id)
        assert adapter_after is not None and adapter_after.embedding_model == "fake/fastembed"
        assert [
            c.embedding_model for c in switched.store.list_chunks(capsule.capsule_id)
        ] == [HASH_MODEL_NAME, HASH_MODEL_NAME]
        assert [h.capsule_id for h in switched.find_similar("hash capsule", 5)] == [
            capsule.capsule_id
        ]
        assert switched.find_similar_chunks(embed_tokens((1, 2, 3), 8), 5)


def test_embed_backend_fastembed_writes_model_names_and_hash_chunks(
    monkeypatch: pytest.MonkeyPatch,
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
) -> None:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = _FakeFastEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    settings = make_settings(
        embedding_dim=8,
        ann_backend="brute",
        embed_backend="fastembed",
        fastembed_model="fake/model",
    )
    capsule = capsule_factory(session_id="s-fast", seq=0, summary="fast capsule")
    path = _write_capsule_file(settings, capsule)
    adapter = _adapter()
    with SqliteIndexRepository.from_settings(settings) as repository:
        assert isinstance(repository.embedder, Embedder)
        assert repository.embedder.model_name == "fake/model"
        repository.create_capsule(capsule, file_path=path)
        repository.create_adapter(adapter, file_path=Path("a.adpt"))
        cap = repository.get_capsule(capsule.capsule_id)
        assert cap is not None and cap.embedding_model == "fake/model"
        assert [
            c.embedding_model for c in repository.store.list_chunks(capsule.capsule_id)
        ] == [HASH_MODEL_NAME, HASH_MODEL_NAME]
        ad = repository.get_adapter(adapter.adapter_id)
        assert ad is not None and ad.embedding_model == "fake/model"
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False
        assert repository.adapter_embeddings_need_rebuild is False


def test_null_model_on_not_null_embedding_warns_and_store_validation(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert HashEmbedder().model_name == HASH_MODEL_NAME == "hash"
    assert isinstance(HashEmbedder(), Embedder)
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-null", seq=0, summary="null model capsule")
    path = _write_capsule_file(settings, capsule)
    with SqliteIndexRepository.from_settings(settings) as repository:
        repository.create_capsule(capsule, file_path=path)
        conn = repository.store.connection
        conn.execute("UPDATE capsules SET embedding_model = NULL WHERE capsule_id = ?", (
            str(capsule.capsule_id),
        ))
        conn.execute(
            "UPDATE chunks SET embedding_model = NULL WHERE capsule_id = ?",
            (str(capsule.capsule_id),),
        )
        assert repository.get_capsule(capsule.capsule_id).embedding_model is None  # type: ignore[union-attr]
        with pytest.raises(ValueError, match="embedding_model"):
            repository.store.set_capsule_embedding(
                capsule.capsule_id, b"\x00" * 32, "   "
            )
        with pytest.raises(ValueError, match="embedding_model"):
            repository.store.set_chunk_embedding(
                capsule.capsule_id, 0, b"\x00" * 32, ""
            )
        with pytest.raises(ValueError, match="embedding_model"):
            repository.store.set_adapter_embedding(UUID(int=0), b"\x00" * 32, "")

    caplog.clear()
    with SqliteIndexRepository.from_settings(settings) as reopened:
        cap_warn = _events(caplog, "capsule_embeddings_model_mismatch")
        assert len(cap_warn) == 1 and cap_warn[0]["count"] == 1
        chunk_warn = _events(caplog, "chunk_embeddings_model_mismatch")
        assert len(chunk_warn) == 1 and chunk_warn[0]["count"] == 2
        assert reopened.capsule_embeddings_need_rebuild is True
        assert reopened.chunk_embeddings_need_rebuild is True
        assert reopened.find_similar("null model capsule", 5) == []
        report = reopened.rebuild_embeddings(capsules=True, chunks=True, adapters=False)
        assert report.capsules_rebuilt == 1
        assert report.chunks_rebuilt == 2
        assert reopened.capsule_embeddings_need_rebuild is False
        assert reopened.chunk_embeddings_need_rebuild is False
        row = reopened.get_capsule(capsule.capsule_id)
        assert row is not None and row.content_status is ContentStatus.ACTIVE
        assert row.embedding_model == HASH_MODEL_NAME
