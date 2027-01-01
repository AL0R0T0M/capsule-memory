"""0.11.0 executor tests: LLMBackend integration, fake regression, capsule meta/trace."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsulePayload
from capsule_memory.core.llm import (
    FakeLLMBackend,
    LLMBackend,
    LLMUnavailableError,
)
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.llm_ollama import OllamaBackend

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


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
    tmp_path: Path,
    *,
    seed: bool = True,
    **overrides: Any,
) -> Settings:
    params: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "ann_backend": "brute",
        "embedding_dim": 8,
        "vocab_size": 200,
        "zstd_dict_path": None,
        "buffer_max_tokens": 10_000,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "prefetch_enabled": False,
        "kv_checkpoints_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
    }
    params.update(overrides)
    settings = make_settings(**params)
    if seed:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, SEED_PATH, now=T0)
    return settings


class _RecordingBackend:
    """Real-like test backend satisfying LLMBackend (records calls; no network)."""

    def __init__(
        self,
        *,
        backend_name: str = "mock",
        model_name: str = "mock-model",
        answer: str = "real answer",
        fail_generate: Exception | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.model_name = model_name
        self.answer = answer
        self.fail_generate = fail_generate
        self.calls: list[dict[str, Any]] = []
        self.checks = 0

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
    ) -> str:
        self.calls.append(
            {
                "query": query,
                "context": tuple(context),
                "context_tokens": tuple(context_tokens),
            }
        )
        if self.fail_generate is not None:
            raise self.fail_generate
        return self.answer


def test_fake_default_behavior_trace_and_capsule_bytes_unchanged(
    make_settings: Callable[..., Settings],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    settings = _settings(make_settings, tmp_path, buffer_max_tokens=1)
    with TurnExecutor(settings, clock=fake_clock, session_id="llm-fake") as executor:
        assert isinstance(executor.llm_backend, FakeLLMBackend)
        assert isinstance(executor.llm_backend, LLMBackend)
        caplog.clear()
        out = executor.execute(TurnInput("привет"))
        assert out.llm_backend == "fake"
        assert out.llm_model is None
        assert out.answer.startswith("Мок-ответ")
        assert out.answer_tokens == tuple(executor.encoder.encode(out.answer))
        assert out.rotated_capsule_id is not None
        capsule_path = settings.capsules_dir / f"{out.rotated_capsule_id}.capsule"
        capsule = CapsuleReader(None).read_all(capsule_path)
        assert capsule.llm_model is None
        assert capsule.payload.answer == out.answer
        kinds = [event.kind for event in capsule.payload.trace]
        assert kinds == ["user", "assistant"]
        assert "llm_generated" not in kinds
        # fake default does not probe any real backend; logs carry fake/None
        completed = _events(caplog, "turn_completed")
        assert len(completed) == 1
        assert completed[0]["llm_backend"] == "fake"
        assert completed[0]["llm_model"] is None
        created = _events(caplog, "capsule_created")
        assert len(created) == 1
        assert created[0]["llm_backend"] == "fake"
        assert created[0]["llm_model"] is None


def test_fake_backend_is_never_availability_checked(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    class _NoProbeFake(FakeLLMBackend):
        def check_available(self) -> None:
            raise AssertionError("fake backend must not be probed")

    settings = _settings(make_settings, tmp_path)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="no-probe", llm_backend=_NoProbeFake()
    ) as executor:
        out = executor.execute(TurnInput("привет"))
        assert out.llm_backend == "fake"
        assert out.answer.startswith("Мок-ответ")


def test_mock_real_backend_answer_trace_meta_and_hash_tokens(
    make_settings: Callable[..., Settings],
    fake_clock,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    backend = _RecordingBackend(answer="Ответ реальной модели")
    settings = _settings(make_settings, tmp_path, buffer_max_tokens=1)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="llm-real", llm_backend=backend
    ) as executor:
        caplog.clear()
        out = executor.execute(TurnInput("вопрос к модели"))
        assert backend.checks == 1
        assert len(backend.calls) == 1
        call = backend.calls[0]
        assert call["query"] == "вопрос к модели"
        assert call["context"] == ()
        assert out.answer == "Ответ реальной модели"
        # capsule/chunk tokens are still hash tokens, not a real tokenizer
        assert out.answer_tokens == tuple(executor.encoder.encode(out.answer))
        assert out.llm_backend == "mock"
        assert out.llm_model == "mock-model"
        assert out.rotated_capsule_id is not None
        capsule_path = settings.capsules_dir / f"{out.rotated_capsule_id}.capsule"
        reader = CapsuleReader(None)
        capsule = reader.read_all(capsule_path)
        assert capsule.llm_model == "mock-model"
        assert reader.read_meta(capsule_path).llm_model == "mock-model"
        assert capsule.payload.query == "вопрос к модели"
        assert capsule.payload.answer == "Ответ реальной модели"
        trace = capsule.payload.trace
        kinds = [event.kind for event in trace]
        assert "llm_generated" in kinds
        llm_event = next(event for event in trace if event.kind == "llm_generated")
        assert json.loads(llm_event.content) == {
            "backend": "mock",
            "model": "mock-model",
        }
        assistant = next(event for event in trace if event.kind == "assistant")
        assert assistant.content == "Ответ реальной модели"
        assert kinds.index("llm_generated") < kinds.index("assistant")
        completed = _events(caplog, "turn_completed")
        assert completed[0]["llm_backend"] == "mock"
        assert completed[0]["llm_model"] == "mock-model"
        created = _events(caplog, "capsule_created")
        assert created[0]["llm_backend"] == "mock"
        assert created[0]["llm_model"] == "mock-model"


def test_real_backend_context_contains_history_and_retrieved_capsule_text(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
    tmp_path: Path,
) -> None:
    backend = _RecordingBackend(answer="answer from context")
    settings = _settings(make_settings, tmp_path)
    writer = CapsuleWriter(None)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="llm-context", llm_backend=backend
    ) as executor:
        fake_clock.advance(1.0)
        first = executor.execute(TurnInput("first question"))
        assert backend.calls[0]["context"] == ()
        assert first.routed == ()

        seed: Capsule = capsule_factory(
            session_id="seed",
            seq=0,
            summary="memory query",
            payload=CapsulePayload(
                query="memory query", answer="retrieved memory answer"
            ),
        )
        seed_path = settings.capsules_dir / f"{seed.capsule_id}.capsule"
        writer.write(seed, seed_path)
        executor.repository.create_capsule(seed, file_path=seed_path)

        fake_clock.advance(1.0)
        second = executor.execute(TurnInput("memory query"))
        assert second.routed and second.routed[0].capsule_id == seed.capsule_id
        assert len(backend.calls) == 2
        call = backend.calls[1]
        assert call["query"] == "memory query"
        context = call["context"]
        assert "first question" in context
        assert "answer from context" in context
        assert "retrieved memory answer" in context
        assert len(call["context_tokens"]) > 0


def test_ollama_backend_unavailable_fails_fast_and_closes_repository(
    make_settings: Callable[..., Settings],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _settings(
        make_settings,
        tmp_path,
        llm_backend="ollama",
        llm_base_url="http://127.0.0.1:9",
        llm_timeout_seconds=0.2,
    )

    def _down(self: OllamaBackend) -> None:
        raise LLMUnavailableError(
            "cannot connect to Ollama at http://127.0.0.1:9; `ollama serve`"
        )

    monkeypatch.setattr(OllamaBackend, "check_available", _down)
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        TurnExecutor(settings)
    # failed constructor closed the repository: it can be reopened cleanly
    with SqliteIndexRepository.from_settings(settings) as repository:
        assert repository.nsi_current_version() == 1


def test_real_backend_generate_error_does_not_fall_back_to_fake(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    backend = _RecordingBackend(
        fail_generate=LLMUnavailableError("ollama connection dropped")
    )
    settings = _settings(make_settings, tmp_path)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="llm-no-fallback", llm_backend=backend
    ) as executor:
        with pytest.raises(LLMUnavailableError, match="ollama connection dropped"):
            executor.execute(TurnInput("привет"))
        assert len(backend.calls) == 1


def test_llama_cpp_turn(make_settings, tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    model = tmp_path / "local.gguf"
    model.touch()
    module = Mock()
    module.Llama.return_value.create_completion.return_value = {"choices": [{"text": "hello"}]}
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    settings = _settings(make_settings, tmp_path, llm_backend="llama_cpp", llm_model_path=model)
    with TurnExecutor(settings) as executor:
        out = executor.execute(TurnInput("greeting"))
        assert (out.answer, out.llm_backend, out.llm_model) == ("hello", "llama_cpp", model.name)
