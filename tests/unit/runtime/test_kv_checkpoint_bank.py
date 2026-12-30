"""Tests for KvCheckpointBank: create/load/delete/exists, lost-file fallback, identity checks."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import KvCheckpoint, KvCheckpointDtype
from capsule_memory.format.header import ChunkNotFoundError, CorruptDataError, TruncatedFileError
from capsule_memory.format.kv_checkpoint import KvCheckpointReader, KvCheckpointWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import (
    KvCheckpointBank,
    KvCheckpointBankError,
    KvCheckpointLoader,
    KvCheckpointNotFoundError,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
CHUNK0 = TokenRange(0, 3)
CHUNK1 = TokenRange(3, 5)


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    bank: KvCheckpointBank
    capsule: Capsule

    @property
    def cid(self) -> UUID:
        return self.capsule.capsule_id


@pytest.fixture
def make_env(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> Iterator[Callable[..., _Env]]:
    created: list[SqliteIndexRepository] = []

    def _factory(**overrides: Any) -> _Env:
        params: dict[str, Any] = {
            "data_dir": tmp_path / f"env-{len(created)}",
            "ann_backend": "brute",
            "embedding_dim": 8,
            "kv_n_layers": 2,
            "kv_n_heads": 4,
            "kv_d_kv": 8,
        }
        params.update(overrides)
        settings = make_settings(**params)
        repository = SqliteIndexRepository.from_settings(settings)
        created.append(repository)
        capsule = capsule_factory(seq=0, session_id=f"s-{len(created)}")
        repository.create_capsule(capsule)
        bank = KvCheckpointBank.from_settings(repository, settings, clock=lambda: T0)
        return _Env(settings=settings, repository=repository, bank=bank, capsule=capsule)

    try:
        yield _factory
    finally:
        for repository in created:
            repository.close()


# --- create ------------------------------------------------------------------------------


def test_create_writes_artifact_and_index_link(make_env) -> None:
    env = make_env()
    bank = env.bank
    assert issubclass(KvCheckpointNotFoundError, KvCheckpointBankError)
    assert isinstance(bank, KvCheckpointLoader)
    assert bank.repository is env.repository
    assert bank.kv_dir == env.settings.kv_dir == env.settings.data_dir / "kv"

    checkpoint = bank.create(env.cid, 0, CHUNK0)
    meta = checkpoint.meta
    assert isinstance(checkpoint, KvCheckpoint)
    assert checkpoint.capsule_id == env.cid
    assert checkpoint.chunk_id == 0
    assert checkpoint.token_range == CHUNK0
    assert (meta.n_layers, meta.n_heads, meta.d_kv) == (2, 4, 8)  # from settings
    assert meta.dtype is KvCheckpointDtype.FLOAT32
    assert meta.created_at == T0  # injected clock
    assert len(checkpoint.layers) == 2
    assert all(len(layer) == 3 and len(layer[0]) == 8 for layer in checkpoint.layers)

    path = env.settings.kv_dir / f"{env.cid}.0.kvpt"
    assert path.exists()
    assert bank.path_for(env.cid, 0) == path
    assert bank.exists(env.cid, 0) is True
    assert bank.exists(env.cid, 1) is False
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path
    assert env.repository.list_kv_checkpoints(env.cid) == [(0, path, T0)]
    # the artifact is a real KVPT file: header/meta/layers round-trip
    reader = KvCheckpointReader.from_dict_path(env.settings.zstd_dict_path)
    assert reader.read_all(path) == checkpoint
    assert reader.read_header(path).comp_id == 0x01  # configured dictionary is used


def test_create_float16_explicit_and_from_settings(make_env) -> None:
    env = make_env()
    explicit = env.bank.create(env.cid, 0, CHUNK0, dtype=KvCheckpointDtype.FLOAT16)
    assert explicit.meta.dtype is KvCheckpointDtype.FLOAT16
    path = env.bank.path_for(env.cid, 0)
    reader = KvCheckpointReader.from_dict_path(env.settings.zstd_dict_path)
    elements = CHUNK0.length * env.settings.kv_d_kv
    assert [entry.uncompressed_len for entry in reader.read_chunk_table(path)] == [
        elements * 2,
        elements * 2,
    ]
    assert reader.read_all(path) == explicit
    assert env.bank.load(env.cid, 0) == explicit
    assert env.bank.load_layer(env.cid, 0, 0) == explicit.layers[0]
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path

    # Settings default (kv_dtype=float16) is used when dtype is not passed explicitly.
    env16 = make_env(kv_dtype="float16")
    from_settings = env16.bank.create(env16.cid, 0, CHUNK0)
    assert from_settings.meta.dtype is KvCheckpointDtype.FLOAT16
    path16 = env16.bank.path_for(env16.cid, 0)
    assert reader.read_all(path16) == from_settings
    assert reader.read_meta(path16).dtype is KvCheckpointDtype.FLOAT16
    # explicit float32 override still wins over the float16 default
    override32 = env16.bank.create(env16.cid, 1, CHUNK1, dtype=KvCheckpointDtype.FLOAT32)
    assert override32.meta.dtype is KvCheckpointDtype.FLOAT32
    assert reader.read_all(env16.bank.path_for(env16.cid, 1)) == override32


def test_create_overrides_clock_and_overwrites(make_env) -> None:
    env = make_env()
    bank = env.bank
    custom = bank.create(
        env.cid, 1, CHUNK1, n_layers=3, n_heads=2, d_kv=4, dtype=KvCheckpointDtype.FLOAT32,
        now=T1,
    )
    assert (custom.meta.n_layers, custom.meta.n_heads, custom.meta.d_kv) == (3, 2, 4)
    assert custom.meta.created_at == T1
    assert len(custom.layers) == 3
    _ = bank.create(env.cid, 0, CHUNK0, now=T0)

    # bank-level create overwrites an existing chunk checkpoint atomically
    again = bank.create(env.cid, 1, CHUNK1, d_kv=6, now=T1)
    assert again.meta.d_kv == 6
    assert env.repository.list_kv_checkpoints(env.cid) == [
        (0, bank.path_for(env.cid, 0), T0),
        (1, bank.path_for(env.cid, 1), T1),
    ]
    assert KvCheckpointReader.from_dict_path(env.settings.zstd_dict_path).read_all(
        bank.path_for(env.cid, 1)
    ) == again
    assert sorted(p.name for p in env.settings.kv_dir.iterdir()) == sorted(
        [f"{env.cid}.0.kvpt", f"{env.cid}.1.kvpt"]
    )


def test_create_rejects_unknown_chunk_and_leaves_no_orphan(make_env) -> None:
    env = make_env()
    with pytest.raises(KvCheckpointNotFoundError, match="chunk 7 of capsule"):
        env.bank.create(env.cid, 7, TokenRange(0, 2))
    assert not (env.settings.kv_dir / f"{env.cid}.7.kvpt").exists()
    assert env.repository.list_kv_checkpoints(env.cid) == []
    assert not env.settings.kv_dir.exists() or list(env.settings.kv_dir.glob("*.kvpt")) == []

    unknown_capsule = UUID("0195b7a0-0000-7000-8000-0000000000aa")
    with pytest.raises(KvCheckpointNotFoundError, match="not found in the index"):
        env.bank.create(unknown_capsule, 0, CHUNK0)
    assert list(env.settings.kv_dir.glob(f"{unknown_capsule}.*.kvpt")) == []


def test_create_validation_errors(make_env) -> None:
    env = make_env()
    with pytest.raises(ValueError, match="timezone-aware"):
        env.bank.create(env.cid, 0, CHUNK0, now=datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="n_layers"):
        env.bank.create(env.cid, 0, CHUNK0, n_layers=0)
    with pytest.raises(ValueError, match="n_heads"):
        env.bank.create(env.cid, 0, CHUNK0, n_heads=0)
    with pytest.raises(ValueError, match="d_kv"):
        env.bank.create(env.cid, 0, CHUNK0, d_kv=0)
    with pytest.raises(ValueError, match="dtype"):
        env.bank.create(env.cid, 0, CHUNK0, dtype="bfloat16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dtype"):
        env.bank.create(env.cid, 0, CHUNK0, dtype="int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        env.bank.create(env.cid, 0, TokenRange(1, 1))
    assert env.repository.list_kv_checkpoints(env.cid) == []
    assert not env.settings.kv_dir.exists() or list(env.settings.kv_dir.glob("*.kvpt")) == []


def test_constructor_validation_and_from_settings(make_env, tmp_path: Path) -> None:
    env = make_env()
    base: dict[str, Any] = {
        "kv_dir": tmp_path / "kv",
        "writer": KvCheckpointWriter(None),
        "reader": KvCheckpointReader(None),
    }
    for bad in (
        {"default_n_layers": 0},
        {"default_n_heads": 0},
        {"default_d_kv": 0},
        {"default_n_layers": True},
        {"default_dtype": "bfloat16"},
        {"default_dtype": "int8"},
    ):
        with pytest.raises(ValueError):
            KvCheckpointBank(env.repository, **base, **bad)

    plain = make_env(zstd_dict_path=None, kv_n_layers=3, kv_n_heads=2, kv_d_kv=4)
    created = plain.bank.create(plain.cid, 0, CHUNK0)
    assert (created.meta.n_layers, created.meta.n_heads, created.meta.d_kv) == (3, 2, 4)
    path = plain.bank.path_for(plain.cid, 0)
    assert KvCheckpointReader(None).read_header(path).comp_id == 0x02


# --- load / exists -----------------------------------------------------------------------


def test_exists_and_load_variants(make_env, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    bank = env.bank
    assert bank.exists(env.cid, 0) is False
    assert bank.exists(env.cid, 9) is False

    with pytest.raises(KvCheckpointNotFoundError, match="no kv checkpoint"):
        bank.load(env.cid, 0)
    with pytest.raises(KvCheckpointNotFoundError, match="no kv checkpoint"):
        bank.load_layer(env.cid, 0, 0)

    capsys.readouterr()
    checkpoint = bank.create(env.cid, 0, CHUNK0)
    loaded = bank.load(env.cid, 0)
    assert loaded == checkpoint
    # whole checkpoint load verifies content_hash and carries all layers
    assert loaded.layers == checkpoint.layers
    # single-layer load returns only that layer (pread of one layer frame)
    assert bank.load_layer(env.cid, 0, 0) == checkpoint.layers[0]
    assert bank.load_layer(env.cid, 0, 1) == checkpoint.layers[1]
    with pytest.raises(ChunkNotFoundError):
        bank.load_layer(env.cid, 0, 9)

    out = capsys.readouterr().out
    assert "kv_checkpoint_created" in out
    assert "kv_checkpoint_loaded" in out
    assert f'"capsule_id": "{env.cid}"' in out


def test_load_missing_file_resets_link_and_falls_back(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    bank.create(env.cid, 1, CHUNK1)
    path0 = bank.path_for(env.cid, 0)
    path1 = bank.path_for(env.cid, 1)
    capsys.readouterr()

    # simulate a lost file: index still links it
    path0.unlink()
    assert bank.exists(env.cid, 0) is True  # exists() is index-only
    with pytest.raises(KvCheckpointNotFoundError, match="file is missing"):
        bank.load(env.cid, 0)
    # link reset to NULL, other chunk untouched, warning logged
    assert env.repository.kv_checkpoint_path(env.cid, 0) is None
    assert bank.exists(env.cid, 0) is False
    assert env.repository.list_kv_checkpoints(env.cid) == [(1, path1, T0)]
    assert bank.exists(env.cid, 1) is True and path1.exists()
    out = capsys.readouterr().out
    assert "kv_checkpoint_file_missing" in out
    assert '"chunk_id": 0' in out

    # same fallback for load_layer on the second chunk
    path1.unlink()
    with pytest.raises(KvCheckpointNotFoundError, match="file is missing"):
        bank.load_layer(env.cid, 1, 0)
    assert env.repository.kv_checkpoint_path(env.cid, 1) is None
    assert "kv_checkpoint_file_missing" in capsys.readouterr().out

    # after the fallback the caller can create a fresh checkpoint again
    fresh = bank.create(env.cid, 0, CHUNK0, now=T1)
    assert bank.load(env.cid, 0) == fresh
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path0


def test_load_detects_artifact_identity_mismatch(make_env) -> None:
    env = make_env()
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    bank.create(env.cid, 1, CHUNK1)
    path0 = bank.path_for(env.cid, 0)
    path1 = bank.path_for(env.cid, 1)

    # artifact of chunk 1 copied over chunk 0's path
    original = path0.read_bytes()
    path0.write_bytes(path1.read_bytes())
    with pytest.raises(CorruptDataError, match="contains capsule"):
        bank.load(env.cid, 0)
    path0.write_bytes(original)

    # artifact of another capsule
    from capsule_memory.core.kv_checkpoint import make_kv_checkpoint

    other_id = UUID("0195b7a0-0000-7000-8000-0000000000bb")
    foreign = make_kv_checkpoint(
        capsule_id=other_id, chunk_id=0, token_range=CHUNK0, created_at=T0
    )
    KvCheckpointWriter(None).write(foreign, path0)
    with pytest.raises(CorruptDataError, match="contains capsule"):
        bank.load(env.cid, 0)
    # the link is kept on corruption (only a missing file resets it)
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path0


def test_load_corrupt_file_propagates_format_error(make_env) -> None:
    env = make_env()
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    path = bank.path_for(env.cid, 0)
    path.write_bytes(path.read_bytes()[:20])  # truncated artifact
    with pytest.raises(TruncatedFileError):
        bank.load(env.cid, 0)
    with pytest.raises(TruncatedFileError):
        bank.load_layer(env.cid, 0, 0)
    # format corruption is not treated as a lost file: index link stays
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path


# --- delete ------------------------------------------------------------------------------


def test_delete_single_chunk_all_chunks_and_orphans(make_env) -> None:
    env = make_env()
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    bank.create(env.cid, 1, CHUNK1)
    path0 = bank.path_for(env.cid, 0)
    path1 = bank.path_for(env.cid, 1)

    # deleting one chunk removes only its link and file
    assert bank.delete(env.cid, 0) == 1
    assert not path0.exists() and path1.exists()
    assert bank.exists(env.cid, 0) is False and bank.exists(env.cid, 1) is True
    assert env.repository.list_kv_checkpoints(env.cid) == [(1, path1, T0)]
    assert bank.delete(env.cid, 0) == 0

    # an orphan file (no index link) is cleaned by full-capsule delete, not counted
    orphan = env.settings.kv_dir / f"{env.cid}.5.kvpt"
    orphan.write_bytes(b"orphan")
    assert bank.delete(env.cid) == 1
    assert not path1.exists() and not orphan.exists()
    assert list(env.settings.kv_dir.glob("*.kvpt")) == []
    assert env.repository.list_kv_checkpoints(env.cid) == []
    assert bank.delete(env.cid) == 0

    # stale orphan for a specific chunk is removed by single-chunk delete too
    stray = bank.path_for(env.cid, 0)
    stray.write_bytes(b"stray")
    assert bank.delete(env.cid, 0) == 0
    assert not stray.exists()


def test_delete_keeps_other_capsules(make_env, capsule_factory) -> None:
    env = make_env()
    other = capsule_factory(seq=1, session_id=env.capsule.session_id)
    env.repository.create_capsule(other)
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    bank.create(other.capsule_id, 0, CHUNK0)
    assert bank.delete(env.cid) == 1
    assert bank.exists(env.cid, 0) is False
    assert bank.exists(other.capsule_id, 0) is True
    assert bank.path_for(other.capsule_id, 0).exists()


def test_delete_unlink_failure_is_warning_not_error(
    make_env, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    bank = env.bank
    bank.create(env.cid, 0, CHUNK0)
    path = bank.path_for(env.cid, 0)
    original_unlink = Path.unlink

    def failing_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == path:
            raise OSError("disk is read-only")
        original_unlink(self, *args, **kwargs)

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", failing_unlink)
        assert bank.delete(env.cid) == 1  # index link removed despite the FS error
    assert env.repository.list_kv_checkpoints(env.cid) == []
    assert bank.exists(env.cid, 0) is False
    out = capsys.readouterr().out
    assert "kv_checkpoint_unlink_failed" in out
    assert "disk is read-only" in out
