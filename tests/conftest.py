"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsulePayload, TraceEvent, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DICT_PATH = FIXTURES_DIR / "zstd.dict"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def default_payload() -> CapsulePayload:
    return CapsulePayload(
        query="что такое капсульная память?",
        trace=(
            TraceEvent(kind="user", content="что такое капсульная память?"),
            TraceEvent(
                kind="tool_call", tool_name="memory.demand_load", content='{"capsules": []}'
            ),
            TraceEvent(kind="assistant", content="краткий ответ"),
        ),
        answer="краткий ответ",
    )


def default_chunks() -> tuple[Chunk, ...]:
    return (
        Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
        Chunk(chunk_id=1, token_range=TokenRange(3, 5), tokens=(4, 5)),
    )


@pytest.fixture
def capsule_factory() -> Callable[..., Capsule]:
    """Build a valid Capsule with sensible defaults and per-test overrides."""

    def _factory(**overrides: Any) -> Capsule:
        params: dict[str, Any] = {
            "capsule_id": uuid7(),
            "timestamp": T0,
            "session_id": "session-1",
            "seq": 0,
            "tokenizer_id": "fake-tokenizer-v1",
            "model_id": "fake-llm-v1",
            "nsi_version": "nsi-0.1",
            "payload": default_payload(),
            "chunks": default_chunks(),
            "summary": "капсульная память",
            "provenance_edges": (),
        }
        params.update(overrides)
        return Capsule(**params)

    return _factory


class FakeClock:
    """Controllable clock: callable returning an aware UTC datetime."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        """Move the clock forward and return the new time."""
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fixed_now() -> datetime:
    """A fixed timezone-aware instant for deterministic NSI tests."""
    return T0


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    """Build isolated Settings pointing at ``tmp_path`` (and the fixture dictionary)."""

    def _factory(**overrides: Any) -> Settings:
        params: dict[str, Any] = {
            "data_dir": tmp_path / "data",
            "zstd_dict_path": DICT_PATH if DICT_PATH.exists() else None,
        }
        params.update(overrides)
        return Settings(_env_file=None, **params)

    return _factory
