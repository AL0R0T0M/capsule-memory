"""Executor integration tests for the opt-in attention provider (#14)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.attention import (
    MAX_ATTENTION_TOKENS,
    AttentionProvider,
    AttentionResult,
    AttentionUnavailableError,
    ProxyAttentionProvider,
)
from capsule_memory.core.capsule import Capsule, CapsulePayload, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import hash_tokens
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DIM = 64


def _settings(
    make_settings: Callable[..., Settings], tmp_path: Path, *, seed: bool = True, **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "ann_backend": "brute",
        "embedding_dim": DIM,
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
    }
    params.update(overrides)
    settings = make_settings(**params)
    if seed:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, SEED_PATH)
    return settings


def _seed_capsule(executor: TurnExecutor, summary: str, tokens: Sequence[int]) -> Capsule:
    chunk = Chunk(chunk_id=0, token_range=TokenRange(0, len(tokens)), tokens=tuple(tokens))
    capsule = Capsule(
        capsule_id=uuid7(),
        timestamp=T0,
        session_id="seed-session",
        seq=0,
        tokenizer_id=executor.settings.tokenizer_id,
        model_id=executor.settings.model_id,
        nsi_version=1,
        payload=CapsulePayload(query=summary, answer=summary),
        chunks=(chunk,),
        summary=summary,
    )
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return capsule


class _RecordingAttention:
    """Return synthetic weights; half/other mass split configurable per call."""

    def __init__(
        self,
        *,
        masses: Sequence[float] = (0.5,),
        raise_error: Exception | None = None,
        result_override: Any = None,
        backend_name: str = "transformers",
        model_name: str = "org/test-attn",
        check_error: Exception | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.model_name = model_name
        self.masses = list(masses)
        self.raise_error = raise_error
        self.result_override = result_override
        self.check_error = check_error
        self.calls: list[list[int]] = []
        self.checks = 0

    def is_available(self) -> bool:
        return self.check_error is None

    def check_available(self) -> None:
        self.checks += 1
        if self.check_error is not None:
            raise self.check_error

    def get_attention(
        self, token_ids: Sequence[int], *, layer: int | None = None
    ) -> AttentionResult | None:
        del layer
        self.calls.append(list(token_ids))
        if self.raise_error is not None:
            raise self.raise_error
        if self.result_override is not None:
            return self.result_override  # type: ignore[no-any-return]
        call_index = min(len(self.calls) - 1, len(self.masses) - 1)
        mass = self.masses[call_index]
        n = len(token_ids)
        slice_len = n // 2  # seed slice tokens == query tokens in this test
        other_len = n - slice_len
        weights: list[float] = []
        if slice_len:
            weights.extend([mass / slice_len] * slice_len)
        if other_len:
            weights.extend([(1.0 - mass) / other_len] * other_len)
        return AttentionResult.from_weights(
            backend_name=self.backend_name,
            model_name=self.model_name,
            weights=weights,
        )


def test_default_proxy_attention_keeps_previous_behavior(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    settings = _settings(make_settings, tmp_path)
    with TurnExecutor(settings, clock=fake_clock, session_id="attn-proxy") as executor:
        assert isinstance(executor.attention_provider, ProxyAttentionProvider)
        assert executor.attention_source == "proxy"
        assert isinstance(executor.attention_provider, AttentionProvider)
        query = "alpha beta"
        tokens = hash_tokens(query)
        seed = _seed_capsule(executor, query, tokens)
        out = executor.execute(TurnInput(query))
        assert out.attention_source == "proxy"
        assert out.attention_fallbacks == 0
        use = out.slice_uses[0]
        payload = executor.cache.peek((seed.capsule_id, (0, len(tokens))))
        assert payload is not None
        assert payload.attention_ema == pytest.approx(use.score or 0.0)
        row = executor.repository.get_capsule(seed.capsule_id)
        assert row is not None and row.attention_ema == pytest.approx(0.3)


def test_real_attention_updates_slice_and_capsule_ema(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    settings = _settings(make_settings, tmp_path)
    provider = _RecordingAttention(masses=(0.5, 0.8))
    with TurnExecutor(
        settings, clock=fake_clock, session_id="attn-real", attention_provider=provider
    ) as executor:
        assert executor.attention_source == "transformers"
        query = "alpha beta"
        tokens = hash_tokens(query)
        seed = _seed_capsule(executor, query, tokens)
        first = executor.execute(TurnInput(query))
        assert first.attention_source == "transformers"
        assert first.attention_fallbacks == 0
        assert len(first.slice_uses) == 1 and first.slice_uses[0].cache_hit is False
        assert provider.calls[0] == tokens + tokens
        key = (seed.capsule_id, (0, len(tokens)))
        payload = executor.cache.peek(key)
        assert payload is not None
        assert payload.attention_ema == pytest.approx(0.5)  # initial value on first access
        row = executor.repository.get_capsule(seed.capsule_id)
        assert row is not None
        assert row.access_count == 1
        assert row.attention_ema == pytest.approx(0.3 * 0.5)

        fake_clock.advance(1.0)
        second = executor.execute(TurnInput(query))
        assert second.attention_fallbacks == 0
        assert len(second.slice_uses) == 1 and second.slice_uses[0].cache_hit is True
        assert provider.calls[1] == tokens + tokens
        assert payload.attention_ema == pytest.approx(0.3 * 0.8 + 0.7 * 0.5)
        row = executor.repository.get_capsule(seed.capsule_id)
        assert row is not None
        assert row.access_count == 2
        assert row.attention_ema == pytest.approx(0.3 * 0.8 + 0.7 * (0.3 * 0.5))


def test_attention_mass_is_bounded_to_last_512_tokens(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    settings = _settings(make_settings, tmp_path)
    provider = _RecordingAttention()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="attn-bound", attention_provider=provider
    ) as executor:
        query = "alpha beta"
        tokens = hash_tokens(query)
        seed = _seed_capsule(executor, query, tokens)
        query_tokens = tuple(hash_tokens("q" * 400))
        # Direct helper check: slice + query capped to MAX_ATTENTION_TOKENS.
        bounded = executor._attention_sequence(list(range(1000)), query_tokens)
        assert bounded is not None
        ids, slice_len = bounded
        assert len(ids) == MAX_ATTENTION_TOKENS
        assert len(query_tokens) < MAX_ATTENTION_TOKENS
        assert slice_len == MAX_ATTENTION_TOKENS - len(query_tokens)
        assert ids[-len(query_tokens):] == list(query_tokens)
        assert executor._attention_sequence([], tokens) is None
        assert executor._attention_sequence(tokens, list(range(MAX_ATTENTION_TOKENS))) is None
        # real turn still works with the seeded capsule
        out = executor.execute(TurnInput(query))
        assert out.attention_fallbacks == 0
        assert executor.repository.get_capsule(seed.capsule_id) is not None


def test_provider_error_falls_back_to_proxy_and_warns(
    make_settings: Callable[..., Settings],
    fake_clock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _settings(make_settings, tmp_path)
    provider = _RecordingAttention(raise_error=RuntimeError("provider boom"))
    with TurnExecutor(
        settings, clock=fake_clock, session_id="attn-fail", attention_provider=provider
    ) as executor:
        assert provider.checks == 1
        query = "alpha beta"
        tokens = hash_tokens(query)
        seed = _seed_capsule(executor, query, tokens)
        capsys.readouterr()
        out = executor.execute(TurnInput(query))
        assert out.attention_source == "transformers"
        assert out.attention_fallbacks == 1
        payload = executor.cache.peek((seed.capsule_id, (0, len(tokens))))
        assert payload is not None
        # missed slice falls back to the historical initial plan/router score
        assert payload.attention_ema == pytest.approx(out.slice_uses[0].score or 0.0)
        row = executor.repository.get_capsule(seed.capsule_id)
        assert row is not None and row.attention_ema == pytest.approx(0.3)
        events: list[dict[str, Any]] = []
        for line in capsys.readouterr().out.splitlines():
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("event") == "attention_provider_fallback":
                events.append(data)
        assert len(events) == 1
        assert events[0]["backend"] == "transformers"
        assert events[0]["model"] == "org/test-attn"
        assert events[0]["using"] == "proxy"
        assert "provider boom" in events[0]["error"]


def test_provider_none_or_mismatched_result_falls_back(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    class _NoneResult(_RecordingAttention):
        def get_attention(
            self, token_ids: Sequence[int], *, layer: int | None = None
        ) -> AttentionResult | None:
            del layer
            self.calls.append(list(token_ids))
            return None

    class _MismatchResult(_RecordingAttention):
        def get_attention(
            self, token_ids: Sequence[int], *, layer: int | None = None
        ) -> AttentionResult | None:
            del layer
            self.calls.append(list(token_ids))
            return AttentionResult(
                backend_name="transformers",
                model_name="org/test-attn",
                token_count=1,
                weights=(1.0,),
            )

    class _BadObject(_RecordingAttention):
        def get_attention(self, token_ids: Sequence[int], *, layer: int | None = None) -> Any:
            del layer
            self.calls.append(list(token_ids))
            return SimpleNamespace(token_count=len(token_ids), weights=None)

    for index, provider in enumerate((_NoneResult(), _MismatchResult(), _BadObject())):
        settings = _settings(make_settings, tmp_path / f"case-{index}")
        with TurnExecutor(
            settings, clock=fake_clock, session_id="attn-fallback", attention_provider=provider
        ) as executor:
            query = "alpha beta"
            tokens = hash_tokens(query)
            _seed_capsule(executor, query, tokens)
            out = executor.execute(TurnInput(query))
            assert out.attention_fallbacks == 1
            assert out.attention_source == "transformers"


def test_attention_fail_fast_closes_repository_and_compat(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    # transformers attention with hash tokenizer is rejected before loading a model
    settings = _settings(
        make_settings,
        tmp_path / "compat",
        attention_backend="transformers",
        attention_model="org/model",
    )
    with pytest.raises(AttentionUnavailableError, match="requires tokenizer_backend"):
        TurnExecutor(settings, clock=fake_clock, session_id="attn-compat")
    reopened = SqliteIndexRepository.from_settings(settings)
    reopened.close()

    # llama_cpp attention is an explicit TODO error; repository is closed too
    llama = _settings(
        make_settings,
        tmp_path / "llama",
        attention_backend="llama_cpp",
    )
    with pytest.raises(AttentionUnavailableError, match=r"llama_cpp.*TODO"):
        TurnExecutor(llama, clock=fake_clock, session_id="attn-llama")
    reopened = SqliteIndexRepository.from_settings(llama)
    reopened.close()

    # injected provider failing check_available is fail-fast with repository cleanup
    failing = _RecordingAttention(
        check_error=AttentionUnavailableError("custom provider unavailable")
    )
    injected = _settings(make_settings, tmp_path / "injected")
    with pytest.raises(AttentionUnavailableError, match="custom provider unavailable"):
        TurnExecutor(
            injected,
            clock=fake_clock,
            session_id="attn-injected",
            attention_provider=failing,
        )
    reopened = SqliteIndexRepository.from_settings(injected)
    reopened.close()
