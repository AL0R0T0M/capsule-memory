"""Tests for KVPT v2 real-state support in KvCheckpointBank (create/load/validation/fallback)."""

from __future__ import annotations

import hashlib
import logging
import struct
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.kv_checkpoint import (
    KvCheckpointDtype,
    KvCheckpointState,
    KvCheckpointStateMeta,
    compute_prefix_sha256,
    make_kv_state_checkpoint,
)
from capsule_memory.format.header import (
    ChecksumMismatchError,
    CorruptDataError,
    UnsupportedVersionError,
)
from capsule_memory.format.kv_checkpoint import (
    KV_HEADER_SIZE,
    KvCheckpointReader,
    KvCheckpointWriter,
)
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.runtime.kv_checkpoint_bank import (
    KvCheckpointBank,
    KvCheckpointBankError,
    KVCheckpointIncompatibleError,
    KvCheckpointLoader,
    KvCheckpointNotFoundError,
    RealKvCheckpointLoader,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
CHUNK0 = TokenRange(0, 3)
CHUNK1 = TokenRange(3, 5)
FP = "a" * 64
PREFIX = (1, 2, 3)


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


class _Provider:
    def __init__(
        self,
        *,
        fingerprint: str = FP,
        n_ctx: int = 4096,
        rope_theta: float | None = 10000.0,
        tokenizer_id: str = "tok-1",
        state: bytes = b"raw-llama-state",
    ) -> None:
        self.fingerprint = fingerprint
        self._n_ctx = n_ctx
        self._rope = rope_theta
        self._tokenizer = tokenizer_id
        self.state = state
        self.loaded: list[bytes] = []

    @property
    def n_ctx(self) -> int:
        return self._n_ctx

    def model_fingerprint(self) -> str:
        return self.fingerprint

    def rope_theta(self) -> float | None:
        return self._rope

    def tokenizer_id(self) -> str:
        return self._tokenizer

    def save_state(self) -> bytes:
        return self.state

    def load_state(self, state: bytes) -> None:
        self.loaded.append(state)


class _Env:
    def __init__(
        self,
        settings: Settings,
        repository: SqliteIndexRepository,
        bank: KvCheckpointBank,
        capsule: Capsule,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.bank = bank
        self.capsule = capsule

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
        return _Env(settings, repository, bank, capsule)

    try:
        yield _factory
    finally:
        for repository in created:
            repository.close()


def _capture(
    bank: KvCheckpointBank,
    env: _Env,
    provider: _Provider | None = None,
    *,
    chunk_id: int = 0,
    token_range: TokenRange = CHUNK0,
    prefix: tuple[int, ...] = PREFIX,
    now: datetime | None = None,
    **kwargs: Any,
) -> KvCheckpointState:
    provider = provider or _Provider()
    return bank.create_real_state(
        env.cid,
        chunk_id,
        token_range,
        provider=provider,
        state=kwargs.pop("state", b"raw-llama-state"),
        prefix_tokens=prefix,
        now=now,
        **kwargs,
    )


def _forged(
    state: KvCheckpointState, meta: KvCheckpointStateMeta
) -> KvCheckpointState:
    forged = object.__new__(KvCheckpointState)
    object.__setattr__(forged, "meta", meta)
    object.__setattr__(forged, "state", state.state)
    return forged


def _frame_offset(path: Path) -> int:
    raw = path.read_bytes()
    reader = KvCheckpointReader(None)
    header = reader.read_header(path)
    entry_offset = KV_HEADER_SIZE + header.meta_comp_len + 4
    (offset,) = struct.unpack_from("<Q", raw, entry_offset + 4)
    return int(offset)


# --- create ------------------------------------------------------------------------------


def test_bank_supports_real_state_protocols(make_env) -> None:
    env = make_env()
    assert isinstance(env.bank, KvCheckpointLoader)
    assert isinstance(env.bank, RealKvCheckpointLoader)
    assert issubclass(KVCheckpointIncompatibleError, KvCheckpointBankError)


def test_create_real_state_writes_v2_and_links(make_env, caplog) -> None:
    env = make_env()
    provider = _Provider()
    created = _capture(env.bank, env, provider)
    meta = created.meta
    assert isinstance(created, KvCheckpointState)
    assert meta.capsule_id == env.cid and meta.chunk_id == 0
    assert meta.token_range == CHUNK0 and meta.created_at == T0
    assert meta.model_fingerprint == FP
    assert meta.n_ctx == 4096
    assert meta.rope_theta == 10000.0
    assert meta.tokenizer_id == "tok-1"
    assert meta.prefix_token_count == 3
    assert meta.prefix_sha256 == compute_prefix_sha256(PREFIX)
    assert meta.state_sha256 == hashlib.sha256(b"raw-llama-state").hexdigest()
    assert meta.dtype is KvCheckpointDtype.FLOAT32
    path = env.settings.kv_dir / f"{env.cid}.0.kvpt"
    assert env.bank.path_for(env.cid, 0) == path
    assert env.repository.kv_checkpoint_path(env.cid, 0) == path
    assert env.repository.list_kv_checkpoints(env.cid) == [(0, path, T0)]
    reader = KvCheckpointReader.from_dict_path(env.settings.zstd_dict_path)
    assert reader.read_header(path).version == 2
    assert reader.read_state(path) == created
    assert any(
        '"event": "kv_real_state_checkpoint_created"' in r.getMessage()
        for r in caplog.records
    )
    # the real path coexists with v1 methods for same/different chunks
    fake = env.bank.create(env.cid, 1, CHUNK1, now=T1)
    assert reader.read_header(env.bank.path_for(env.cid, 1)).version == 1
    assert fake.meta.chunk_id == 1


def test_create_real_state_unknown_chunk_cleans_up(make_env) -> None:
    env = make_env()
    with pytest.raises(KvCheckpointNotFoundError):
        _capture(env.bank, env, chunk_id=7, token_range=TokenRange(0, 1))
    assert not env.settings.kv_dir.joinpath(f"{env.cid}.7.kvpt").exists()
    assert env.repository.kv_checkpoint_path(env.cid, 7) is None


def test_create_real_state_validation_and_dtype(make_env) -> None:
    env = make_env()
    provider = _Provider()
    explicit = _capture(
        env.bank, env, provider, chunk_id=1, token_range=CHUNK1,
        dtype=KvCheckpointDtype.FLOAT16, now=T1,
    )
    assert explicit.meta.dtype is KvCheckpointDtype.FLOAT16
    assert explicit.meta.created_at == T1
    with pytest.raises(ValueError, match="timezone-aware"):
        _capture(env.bank, env, provider, now=datetime(2026, 1, 1, 12, 0, 0))
    with pytest.raises(ValueError):
        _capture(env.bank, env, provider, chunk_id=0, token_range=CHUNK0,
                 prefix=(), state=b"x")
    path = env.bank.path_for(env.cid, 0)
    assert not path.exists()  # failed creation leaves no file (and did not overwrite)
    with pytest.raises(ValueError):
        _capture(env.bank, env, provider, dtype="int8")  # type: ignore[arg-type]


# --- load and compatibility ---------------------------------------------------------------


def test_load_real_state_success_and_logs(make_env, caplog) -> None:
    env = make_env()
    provider = _Provider()
    created = _capture(env.bank, env, provider)
    loaded = env.bank.load_real_state(env.cid, 0, provider=provider, prefix_tokens=PREFIX)
    assert loaded == created
    # prefix_tokens is optional (metadata-only compatibility check)
    loaded_no_prefix = env.bank.load_real_state(env.cid, 0, provider=provider)
    assert loaded_no_prefix == created
    assert provider.loaded == []  # bank validates; executor calls provider.load_state
    assert any(
        '"event": "kv_real_state_checkpoint_loaded"' in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize(
    ("provider_kwargs", "match"),
    [
        ({"fingerprint": "b" * 64}, "model_fingerprint mismatch"),
        ({"n_ctx": 2048}, "n_ctx mismatch"),
        ({"tokenizer_id": "other-tokenizer"}, "tokenizer_id mismatch"),
        ({"rope_theta": 500000.0}, "rope_theta mismatch"),
    ],
)
def test_load_real_state_incompatible_provider(
    make_env, provider_kwargs: dict[str, Any], match: str
) -> None:
    env = make_env()
    _capture(env.bank, env, _Provider())
    with pytest.raises(KVCheckpointIncompatibleError, match=match):
        env.bank.load_real_state(env.cid, 0, provider=_Provider(**provider_kwargs))


def test_load_real_state_rope_unknown_is_allowed_and_prefix_is_checked(make_env) -> None:
    env = make_env()
    _capture(env.bank, env, _Provider(rope_theta=None))
    # stored rope None: any current value is accepted
    env.bank.load_real_state(env.cid, 0, provider=_Provider(rope_theta=12345.0))
    # stored rope known, current unknown: cannot compare -> accepted
    _capture(env.bank, env, _Provider(rope_theta=10000.0), chunk_id=1, token_range=CHUNK1)
    env.bank.load_real_state(env.cid, 1, provider=_Provider(rope_theta=None))
    for bad_prefix in ((1, 2), (1, 2, 3, 4), (3, 2, 1)):
        with pytest.raises(KVCheckpointIncompatibleError, match="token prefix mismatch"):
            env.bank.load_real_state(
                env.cid, 0, provider=_Provider(rope_theta=None), prefix_tokens=bad_prefix
            )


def test_load_real_state_v1_artifact_is_incompatible(make_env) -> None:
    env = make_env()
    env.bank.create(env.cid, 0, CHUNK0)
    with pytest.raises(KVCheckpointIncompatibleError, match="KVPT v1"):
        env.bank.load_real_state(env.cid, 0, provider=_Provider())
    # old v1 path still works for the fake artifact
    assert env.bank.load(env.cid, 0).chunk_id == 0


def test_load_real_state_missing_file_resets_link_and_falls_back(make_env) -> None:
    env = make_env()
    _capture(env.bank, env, _Provider())
    path = env.bank.path_for(env.cid, 0)
    path.unlink()
    with pytest.raises(KvCheckpointNotFoundError):
        env.bank.load_real_state(env.cid, 0, provider=_Provider())
    assert env.repository.kv_checkpoint_path(env.cid, 0) is None
    # no index link -> not found
    with pytest.raises(KvCheckpointNotFoundError):
        env.bank.load_real_state(env.cid, 0, provider=_Provider())


def test_load_real_state_identity_corruption_and_tamper(make_env) -> None:
    env = make_env()
    provider = _Provider()
    created = _capture(env.bank, env, provider)
    path0 = env.bank.path_for(env.cid, 0)

    # identity mismatch: link chunk 1 to the artifact of chunk 0
    path1 = env.bank.path_for(env.cid, 1)
    path1.write_bytes(path0.read_bytes())
    assert env.repository.set_kv_checkpoint(env.cid, 1, path1, now=T1)
    with pytest.raises(CorruptDataError, match="expected capsule"):
        env.bank.load_real_state(env.cid, 1, provider=provider)
    path1.unlink()

    # CRC tamper in the state frame
    original = path0.read_bytes()
    raw = bytearray(original)
    raw[_frame_offset(path0) + 2] ^= 0xFF
    path0.write_bytes(bytes(raw))
    with pytest.raises(ChecksumMismatchError, match="chunk 0"):
        env.bank.load_real_state(env.cid, 0, provider=provider)

    # forged content_hash / state_sha256 caught by the reader
    bad_content = _forged(created, replace(created.meta, content_hash="0" * 64))
    writer = KvCheckpointWriter.from_dict_path(env.settings.zstd_dict_path)
    writer.write_state(bad_content, path0)
    with pytest.raises(CorruptDataError, match="content_hash mismatch"):
        env.bank.load_real_state(env.cid, 0, provider=provider)
    bad_sha = _forged(created, replace(created.meta, state_sha256="0" * 64))
    writer.write_state(bad_sha, path0)
    with pytest.raises(CorruptDataError, match="state_sha256 mismatch"):
        env.bank.load_real_state(env.cid, 0, provider=provider)

    # restored good v2 artifact works again
    writer.write_state(created, path0)
    assert env.bank.load_real_state(env.cid, 0, provider=provider) == created


def test_delete_removes_v2_artifact_and_link(make_env) -> None:
    env = make_env()
    _capture(env.bank, env, _Provider())
    path = env.bank.path_for(env.cid, 0)
    assert path.exists()
    assert env.bank.delete(env.cid, 0) == 1
    assert not path.exists()
    assert env.repository.kv_checkpoint_path(env.cid, 0) is None
    assert env.bank.delete(env.cid, 0) == 0


def test_v1_methods_reject_v2_file(make_env) -> None:
    env = make_env()
    _capture(env.bank, env, _Provider())
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v1"):
        env.bank.load(env.cid, 0)
    with pytest.raises(UnsupportedVersionError, match="requires KVPT v1"):
        env.bank.load_layer(env.cid, 0, 0)


def test_metadata_document_contains_expected_fields(tmp_path: Path) -> None:
    import msgpack

    from capsule_memory.format.kv_checkpoint import encode_kv_state_meta

    state = make_kv_state_checkpoint(
        capsule_id=uuid7(),
        chunk_id=2,
        token_range=TokenRange(4, 8),
        created_at=T0,
        state=b"abc",
        model_fingerprint=FP,
        n_ctx=8192,
        rope_theta=None,
        tokenizer_id="tok-x",
        prefix_tokens=(5, 6),
    )
    doc = msgpack.unpackb(encode_kv_state_meta(state.meta), raw=False)
    expected = {
        "checkpoint_id",
        "capsule_id",
        "chunk_id",
        "token_range",
        "model_fingerprint",
        "n_ctx",
        "rope_theta",
        "tokenizer_id",
        "state_sha256",
        "prefix_sha256",
        "prefix_token_count",
        "dtype",
        "content_hash",
        "created_at",
    }
    assert set(doc) == expected
    assert doc["rope_theta"] is None
    assert doc["prefix_token_count"] == 2
