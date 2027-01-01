"""Executor tests for opt-in real KV state (KVPT v2 + llama_cpp, same-prefix, fallbacks)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.llm import LLMUnavailableError
from capsule_memory.format.kv_checkpoint import KvCheckpointReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.kv_checkpoint_bank import KvCheckpointBank

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
QUERY = "уникальный запрос про борщ"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
FP = "f" * 64
THREE_CHUNKS = (
    Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),
    Chunk(chunk_id=1, token_range=TokenRange(2, 4), tokens=(3, 4)),
    Chunk(chunk_id=2, token_range=TokenRange(4, 5), tokens=(5,)),
)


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


def _settings(
    make_settings: Callable[..., Settings],
    *,
    kv_real_state: bool,
    **overrides: Any,
) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "buffer_max_tokens": 10_000,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
        "prefetch_min_score": 0.5,
        "prefetch_semantic_top_k": 2,
        "kv_checkpoints_enabled": True,
        "kv_real_state": kv_real_state,
        "kv_n_layers": 2,
        "kv_n_heads": 2,
        "kv_d_kv": 8,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


class _RealKvBackend:
    """Test double satisfying LLMBackend + RealKvPrefixProvider without llama_cpp."""

    backend_name = "llama_cpp"
    model_name = "mock.gguf"

    def __init__(
        self,
        *,
        fingerprint: str = FP,
        n_ctx: int = 4096,
        rope_theta: float | None = 10000.0,
        tokenizer_id: str = "tok-1",
        state: bytes = b"mock-llama-state",
        tokens: tuple[int, ...] = (1, 2, 3),
        fail_capture: bool = False,
        fail_tokenize: bool = False,
    ) -> None:
        self.fingerprint = fingerprint
        self._n_ctx = n_ctx
        self._rope = rope_theta
        self._tokenizer = tokenizer_id
        self.state = state
        self.tokens = tokens
        self.fail_capture = fail_capture
        self.fail_tokenize = fail_tokenize
        self.checks = 0
        self.loaded_states: list[bytes] = []
        self.capture_texts: list[str] = []
        self.tokenized_texts: list[str] = []
        self.generate_calls: list[str] = []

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
        self.loaded_states.append(state)

    def tokenize_text(self, text: str) -> tuple[int, ...]:
        self.tokenized_texts.append(text)
        if self.fail_tokenize:
            raise LLMUnavailableError("tokenizer unavailable")
        return self.tokens

    def capture_prefix_state(self, text: str) -> tuple[bytes, tuple[int, ...]]:
        if self.fail_capture:
            raise LLMUnavailableError("capture unavailable")
        self.capture_texts.append(text)
        return self.state, self.tokens

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        self.checks += 1

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
        warnings: Sequence[str] = (),
    ) -> str:
        self.generate_calls.append(query)
        return "real answer"


def _put_capsule(executor: TurnExecutor, capsule: Capsule) -> Path:
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return path


def _seed_capsule(executor: TurnExecutor, capsule_factory: Callable[..., Capsule]) -> Capsule:
    capsule = capsule_factory(
        session_id="seed-session", seq=0, summary=QUERY, chunks=THREE_CHUNKS
    )
    _put_capsule(executor, capsule)
    return capsule


def _turn(executor: TurnExecutor, clock, text: str = QUERY) -> Any:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


def test_real_kv_created_then_loaded(make_settings, fake_clock, capsule_factory, caplog) -> None:
    settings = _settings(make_settings, kv_real_state=True)
    backend = _RealKvBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-real", llm_backend=backend
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        out1 = _turn(executor, fake_clock)
        assert [c.capsule_id for c in out1.routed] == [sid]
        assert out1.kv_checkpoint_created is True
        assert out1.kv_checkpoint_used is False
        assert len(backend.capture_texts) == 3
        assert backend.loaded_states == []
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        links = executor.repository.list_kv_checkpoints(sid)
        assert [chunk_id for chunk_id, _path, _created in links] == [0, 1, 2]
        for _chunk_id, path, created in links:
            assert path.exists()
            assert created == fake_clock()
            assert reader.read_header(path).version == 2
            meta = reader.read_state_meta(path)
            assert meta.model_fingerprint == FP
            assert meta.n_ctx == 4096
            assert meta.tokenizer_id == "tok-1"
            assert meta.prefix_token_count == 3
            assert meta.state_sha256
        assert len(_events(caplog, "kv_real_state_created")) == 3
        caplog.clear()
        t1 = fake_clock()

        # Turn 2: the same prefix -> v2 artifacts are loaded into the backend.
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_used is True
        assert out2.kv_checkpoint_created is False
        assert backend.loaded_states == [b"mock-llama-state"] * 3
        assert len(_events(caplog, "kv_real_state_loaded")) == 3
        # links were not rewritten
        assert [created for _c, _p, created in executor.repository.list_kv_checkpoints(sid)] == [
            t1
        ] * 3


def test_real_kv_disabled_uses_fake_v1(make_settings, fake_clock, capsule_factory) -> None:
    settings = _settings(make_settings, kv_real_state=False)
    backend = _RealKvBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-fake", llm_backend=backend
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        out1 = _turn(executor, fake_clock)
        assert out1.kv_checkpoint_created is True and out1.kv_checkpoint_used is False
        assert backend.capture_texts == []
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        for _chunk_id, path, _created in executor.repository.list_kv_checkpoints(sid):
            assert reader.read_header(path).version == 1
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_used is True and out2.kv_checkpoint_created is False
        assert backend.loaded_states == []


def test_real_kv_ignored_for_non_llama_backend(
    make_settings, fake_clock, capsule_factory, caplog
) -> None:
    settings = _settings(make_settings, kv_real_state=True)  # default fake LLM backend
    with TurnExecutor(settings, clock=fake_clock, session_id="kv-fake-llm") as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        out = _turn(executor, fake_clock)
        assert out.kv_checkpoint_created is True
        assert len(_events(caplog, "kv_real_state_ignored")) == 1
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        for _chunk_id, path, _created in executor.repository.list_kv_checkpoints(sid):
            assert reader.read_header(path).version == 1


def test_real_kv_fingerprint_mismatch_falls_back_to_prefill(
    make_settings, fake_clock, capsule_factory, caplog
) -> None:
    settings = _settings(make_settings, kv_real_state=True)
    backend = _RealKvBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-mismatch", llm_backend=backend
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        _turn(executor, fake_clock)
        caplog.clear()
        backend.fingerprint = "e" * 64
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_used is False
        assert out2.kv_checkpoint_created is True
        assert backend.loaded_states == []
        assert len(backend.capture_texts) == 6  # 3 on turn 1 + 3 re-prefills
        assert len(_events(caplog, "kv_real_state_load_failed")) == 3
        assert len(_events(caplog, "kv_real_state_created")) == 3
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        for _chunk_id, path, _created in executor.repository.list_kv_checkpoints(sid):
            assert reader.read_header(path).version == 2
            assert reader.read_state_meta(path).model_fingerprint == "e" * 64


def test_real_kv_replaces_v1_fake_checkpoint(
    make_settings, fake_clock, capsule_factory, caplog
) -> None:
    settings = _settings(make_settings, kv_real_state=True)
    backend = _RealKvBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-v1", llm_backend=backend
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        bank = KvCheckpointBank.from_settings(executor.repository, settings)
        ranges = ((0, TokenRange(0, 2)), (1, TokenRange(2, 4)), (2, TokenRange(4, 5)))
        for chunk_id, token_range in ranges:
            bank.create(sid, chunk_id, token_range)
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        assert all(
            reader.read_header(path).version == 1
            for _c, path, _t in executor.repository.list_kv_checkpoints(sid)
        )
        caplog.clear()
        out = _turn(executor, fake_clock)
        assert out.kv_checkpoint_used is False
        assert out.kv_checkpoint_created is True
        assert len(_events(caplog, "kv_real_state_load_failed")) == 3
        assert all(
            reader.read_header(path).version == 2
            for _c, path, _t in executor.repository.list_kv_checkpoints(sid)
        )


def test_real_kv_corrupt_artifact_falls_back_mixed_flags(
    make_settings, fake_clock, capsule_factory, caplog
) -> None:
    settings = _settings(make_settings, kv_real_state=True)
    backend = _RealKvBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-corrupt", llm_backend=backend
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        _turn(executor, fake_clock)
        caplog.clear()
        path0 = settings.kv_dir / f"{sid}.0.kvpt"
        raw = bytearray(path0.read_bytes())
        raw[-1] ^= 0xFF
        path0.write_bytes(bytes(raw))
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_used is True   # chunks 1 and 2 loaded
        assert out2.kv_checkpoint_created is True  # chunk 0 re-prefilled as v2
        assert backend.loaded_states == [b"mock-llama-state"] * 2
        assert len(_events(caplog, "kv_real_state_load_failed")) == 1
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        assert reader.read_header(path0).version == 2


def test_real_kv_capture_or_tokenize_failure_falls_back_to_fake(
    make_settings, fake_clock, capsule_factory, caplog
) -> None:
    # tokenize failure: no real load/create attempt, fallback to the fake v1 path
    settings = _settings(make_settings, kv_real_state=True)
    failing_tokenize = _RealKvBackend(fail_tokenize=True)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="kv-tokerr", llm_backend=failing_tokenize
    ) as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        out = _turn(executor, fake_clock)
        assert out.kv_checkpoint_created is True and out.kv_checkpoint_used is False
        assert len(_events(caplog, "kv_real_state_tokenize_failed")) == 1
        reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        assert all(
            reader.read_header(path).version == 1
            for _c, path, _t in executor.repository.list_kv_checkpoints(sid)
        )

    # capture failure on a fresh data dir: fallback to fake v1 prefill
    settings2 = _settings(
        make_settings, kv_real_state=True, data_dir=settings.data_dir.parent / "data2"
    )
    failing_capture = _RealKvBackend(fail_capture=True)
    with TurnExecutor(
        settings2, clock=fake_clock, session_id="kv-caperr", llm_backend=failing_capture
    ) as executor:
        seed2 = _seed_capsule(executor, capsule_factory)
        caplog.clear()
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_created is True and out2.kv_checkpoint_used is False
        assert len(_events(caplog, "kv_real_prefill_failed")) == 3
        reader2 = KvCheckpointReader.from_dict_path(settings2.zstd_dict_path)
        assert all(
            reader2.read_header(path).version == 1
            for _c, path, _t in executor.repository.list_kv_checkpoints(seed2.capsule_id)
        )
