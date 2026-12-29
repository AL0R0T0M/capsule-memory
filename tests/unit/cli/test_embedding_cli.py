"""Phase 6 CLI tests for ``embedding rebuild`` (scopes, defaults, idempotency, errors)."""

from __future__ import annotations

import sqlite3
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.config import Settings
from capsule_memory.core.adapter import make_adapter
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    adapter_embedding_text,
    embed_tokens,
)
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository

runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


def _settings(data_dir: Path, embedding_dim: int = 8) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        data_dir=data_dir,
        embedding_dim=embedding_dim,
        ann_backend="brute",
    )


def _prepare(
    tmp_path: Path, capsule_factory: Callable[..., Capsule], embedding_dim: int = 8
) -> tuple[Path, UUID, UUID]:
    data_dir = tmp_path / "data"
    settings = _settings(data_dir, embedding_dim)
    capsule = capsule_factory(session_id="s-cli", seq=0, summary="alpha summary")
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    adapter = make_adapter(
        name="code-helper",
        role="role",
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=capsule.timestamp,
        nsi_version=1,
    )
    with SqliteIndexRepository.from_settings(settings) as repository:
        repository.create_capsule(capsule, file_path=path)
        repository.create_adapter(adapter, file_path=Path("code-helper.adpt"))
    return data_dir, capsule.capsule_id, adapter.adapter_id


def _blob_lengths(data_dir: Path) -> tuple[list[int], list[int], list[int]]:
    conn = sqlite3.connect(data_dir / "index.db")
    try:
        capsules = [
            row[0] for row in conn.execute("SELECT length(embedding) FROM capsules")
        ]
        chunks = [
            row[0]
            for row in conn.execute("SELECT length(embedding) FROM chunks ORDER BY chunk_id")
        ]
        adapters = [
            row[0] for row in conn.execute("SELECT length(embedding) FROM adapters")
        ]
    finally:
        conn.close()
    return capsules, chunks, adapters


def _models(data_dir: Path) -> tuple[list[str | None], list[str | None], list[str | None]]:
    conn = sqlite3.connect(data_dir / "index.db")
    try:
        capsules = [
            row[0] for row in conn.execute("SELECT embedding_model FROM capsules")
        ]
        chunks = [
            row[0]
            for row in conn.execute("SELECT embedding_model FROM chunks ORDER BY chunk_id")
        ]
        adapters = [
            row[0] for row in conn.execute("SELECT embedding_model FROM adapters")
        ]
    finally:
        conn.close()
    return capsules, chunks, adapters


def _set_env(monkeypatch: pytest.MonkeyPatch, embedding_dim: int = 16) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_EMBEDDING_DIM", str(embedding_dim))
    monkeypatch.setenv("CAPSULE_MEMORY_ANN_BACKEND", "brute")


class _FakeMultilingualEmbedding:
    """Deterministic fake fastembed.TextEmbedding with a 6-dim text space."""

    def __init__(self, *, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs

    def embed(self, texts: list[str]) -> Iterator[list[float]]:
        for text in texts:
            vector = [0.0] * 6
            vector[sum(ord(char) for char in text) % 6] = 1.0
            yield vector


def _install_fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = _FakeMultilingualEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)


def _set_fastembed_env(monkeypatch: pytest.MonkeyPatch, embedding_dim: int) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_EMBED_BACKEND", "fastembed")
    monkeypatch.setenv("CAPSULE_MEMORY_FASTEMBED_MODEL", MULTILINGUAL_FASTEMBED_MODEL)
    monkeypatch.setenv("CAPSULE_MEMORY_EMBEDDING_DIM", str(embedding_dim))
    monkeypatch.setenv("CAPSULE_MEMORY_ANN_BACKEND", "brute")


def test_embedding_rebuild_default_all_after_dim_change_and_idempotency(
    tmp_path: Path,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, _cid, _aid = _prepare(tmp_path, capsule_factory, embedding_dim=8)
    assert _blob_lengths(data_dir) == ([8 * 4], [8 * 4, 8 * 4], [8 * 4])
    _set_env(monkeypatch, embedding_dim=16)

    # no scope flags -> --all (capsules + chunks + adapters)
    result = _run("embedding", "rebuild", "--data-dir", str(data_dir))
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "embedding rebuild (capsules,chunks,adapters):" in out
    assert "capsules=1 (skipped 0)" in out
    assert "chunks=2 (skipped 0)" in out
    # adapters are auto-healed when the repository opens (Phase 5 backfill) -> 0 here
    assert "adapters=0 (skipped 0)" in out
    assert _blob_lengths(data_dir) == ([16 * 4], [16 * 4, 16 * 4], [16 * 4])

    # repeated rebuild is a strict no-op: all counters 0
    second = _run("embedding", "rebuild", "--all", "--data-dir", str(data_dir))
    assert second.exit_code == 0, _out(second)
    second_out = _out(second)
    assert (
        "capsules=0 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)"
        in second_out
    )
    assert "nothing to rebuild" in second_out
    assert _blob_lengths(data_dir) == ([16 * 4], [16 * 4, 16 * 4], [16 * 4])


def test_embedding_rebuild_scope_flags_select_only_requested_scope(
    tmp_path: Path,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, _cid, _aid = _prepare(tmp_path, capsule_factory, embedding_dim=8)
    _set_env(monkeypatch, embedding_dim=16)

    only_capsules = _run(
        "embedding", "rebuild", "--capsules-only", "--data-dir", str(data_dir)
    )
    assert only_capsules.exit_code == 0, _out(only_capsules)
    out = _out(only_capsules)
    assert "embedding rebuild (capsules):" in out
    assert "capsules=1 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)" in out
    # chunks stay old; adapters were already auto-healed on open
    assert _blob_lengths(data_dir) == ([16 * 4], [8 * 4, 8 * 4], [16 * 4])

    only_chunks = _run(
        "embedding", "rebuild", "--chunks-only", "--data-dir", str(data_dir)
    )
    assert only_chunks.exit_code == 0, _out(only_chunks)
    assert "embedding rebuild (chunks):" in _out(only_chunks)
    assert "chunks=2 (skipped 0)" in _out(only_chunks)
    assert _blob_lengths(data_dir) == ([16 * 4], [16 * 4, 16 * 4], [16 * 4])

    # --adapters-only: corrupt the adapter BLOB manually; opening the repository
    # auto-heals it (Phase 5), so rebuild reports 0 and the vector is restored.
    conn = sqlite3.connect(data_dir / "index.db")
    try:
        conn.execute("UPDATE adapters SET embedding = ?", (b"short",))
        conn.commit()
    finally:
        conn.close()
    only_adapters = _run(
        "embedding", "rebuild", "--adapters-only", "--data-dir", str(data_dir)
    )
    assert only_adapters.exit_code == 0, _out(only_adapters)
    adapters_out = _out(only_adapters)
    assert "embedding rebuild (adapters):" in adapters_out
    assert "capsules=0 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)" in adapters_out
    assert "nothing to rebuild" in adapters_out
    assert _blob_lengths(data_dir) == ([16 * 4], [16 * 4, 16 * 4], [16 * 4])


def test_embedding_rebuild_scopes_keep_text_and_hash_spaces_separate(
    tmp_path: Path,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, cid, aid = _prepare(tmp_path, capsule_factory, embedding_dim=8)
    assert _blob_lengths(data_dir) == ([8 * 4], [8 * 4, 8 * 4], [8 * 4])
    _install_fake_fastembed(monkeypatch)
    _set_fastembed_env(monkeypatch, embedding_dim=12)

    only_capsules = _run(
        "embedding", "rebuild", "--capsules-only", "--data-dir", str(data_dir)
    )
    assert only_capsules.exit_code == 0, _out(only_capsules)
    out = _out(only_capsules)
    assert "embedding rebuild (capsules):" in out
    assert "capsules=1 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)" in out
    # text space = fake embedder dim 6; chunks stay hash embedding_dim 8;
    # adapters are auto-healed on repository open (text space 6).
    assert _blob_lengths(data_dir) == ([6 * 4], [8 * 4, 8 * 4], [6 * 4])

    only_chunks = _run(
        "embedding", "rebuild", "--chunks-only", "--data-dir", str(data_dir)
    )
    assert only_chunks.exit_code == 0, _out(only_chunks)
    out = _out(only_chunks)
    assert "embedding rebuild (chunks):" in out
    assert "capsules=0 (skipped 0), chunks=2 (skipped 0), adapters=0 (skipped 0)" in out
    # chunks are rebuilt in hash embedding_dim 12; text-space rows stay at dim 6.
    assert _blob_lengths(data_dir) == ([6 * 4], [12 * 4, 12 * 4], [6 * 4])

    only_adapters = _run(
        "embedding", "rebuild", "--adapters-only", "--data-dir", str(data_dir)
    )
    assert only_adapters.exit_code == 0, _out(only_adapters)
    out = _out(only_adapters)
    assert "embedding rebuild (adapters):" in out
    assert "capsules=0 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)" in out
    assert _blob_lengths(data_dir) == ([6 * 4], [12 * 4, 12 * 4], [6 * 4])
    assert _models(data_dir) == (
        [MULTILINGUAL_FASTEMBED_MODEL],
        ["hash", "hash"],
        [MULTILINGUAL_FASTEMBED_MODEL],
    )

    # Reopening the rebuilt DB rebuilds the ANNs from SQLite: both spaces are searchable.
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        data_dir=data_dir,
        embed_backend="fastembed",
        fastembed_model=MULTILINGUAL_FASTEMBED_MODEL,
        embedding_dim=12,
        ann_backend="brute",
    )
    with SqliteIndexRepository.from_settings(settings) as repository:
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False
        capsule_hits = repository.find_similar("alpha summary", 5)
        assert [hit.capsule_id for hit in capsule_hits] == [cid]
        assert capsule_hits[0].score == pytest.approx(1.0, abs=1e-6)
        chunk_hits = repository.find_similar_chunks(embed_tokens((1, 2, 3), 12), 5)
        assert chunk_hits and chunk_hits[0].score == pytest.approx(1.0, abs=1e-6)
        adapter_query = repository.embedder.embed(adapter_embedding_text("code-helper", "role"))
        adapter_hits = repository.find_similar_adapters(adapter_query, 1)
        assert [hit.adapter_id for hit in adapter_hits] == [aid]


def test_embedding_rebuild_empty_database_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_env(monkeypatch, embedding_dim=16)
    data_dir = tmp_path / "empty"
    result = _run("embedding", "rebuild", "--data-dir", str(data_dir))
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "capsules=0 (skipped 0), chunks=0 (skipped 0), adapters=0 (skipped 0)" in out
    assert "nothing to rebuild" in out


@pytest.mark.parametrize(
    "flags",
    [
        ("--capsules-only", "--chunks-only"),
        ("--capsules-only", "--adapters-only"),
        ("--chunks-only", "--adapters-only"),
        ("--all", "--capsules-only"),
        ("--capsules-only", "--chunks-only", "--adapters-only", "--all"),
    ],
)
def test_embedding_rebuild_rejects_conflicting_flags(
    tmp_path: Path, flags: tuple[str, ...]
) -> None:
    result = _run(
        "embedding", "rebuild", *flags, "--data-dir", str(tmp_path / "data")
    )
    assert result.exit_code == 1
    out = _out(result)
    assert "choose only one scope flag" in out
    assert "error:" in out


def test_embedding_rebuild_fastembed_unavailable_is_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setenv("CAPSULE_MEMORY_EMBED_BACKEND", "fastembed")
    monkeypatch.setenv("CAPSULE_MEMORY_ANN_BACKEND", "brute")
    result = _run("embedding", "rebuild", "--data-dir", str(tmp_path / "missing-extra"))
    assert result.exit_code == 1
    out = _out(result)
    assert "uv sync --extra fastembed" in out


def test_embedding_cli_help() -> None:
    helper = _out(_run("embedding", "--help"))
    assert "rebuild" in helper
    rebuild_help = _out(_run("embedding", "rebuild", "--help"))
    for flag in ("--capsules-only", "--chunks-only", "--adapters-only", "--all", "--data-dir"):
        assert flag in rebuild_help
    root_help = _out(_run("--help"))
    assert "embedding" in root_help
