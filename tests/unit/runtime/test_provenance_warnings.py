"""Provenance/NSI/dangling/status warnings in real-LLM context (issue #29)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.llm import FakeLLMBackend
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
QUERY = "provenance warning query"


class _RecordingWarningsBackend:
    """Real-like backend that records context and warning lines."""

    backend_name = "mock"
    model_name = "mock-model"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return True

    def check_available(self) -> None:
        return None

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
        warnings: Sequence[str] = (),
    ) -> str:
        self.calls.append(
            {
                "query": query,
                "context": tuple(context),
                "context_tokens": tuple(context_tokens),
                "warnings": tuple(warnings),
            }
        )
        return "mock answer"


def _settings(
    make_settings: Callable[..., Settings],
    *,
    include_provenance_in_context: bool = True,
    router_top_k: int = 1,
) -> Settings:
    settings = make_settings(
        ann_backend="brute",
        embedding_dim=8,
        vocab_size=200,
        zstd_dict_path=None,
        buffer_max_tokens=10_000,
        slice_fallback_tokens=64,
        prefetch_enabled=False,
        kv_checkpoints_enabled=False,
        router_top_k=router_top_k,
        include_provenance_in_context=include_provenance_in_context,
    )
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _put_capsule(
    executor: TurnExecutor, capsule: Capsule, *, group_id: str | None = None
) -> None:
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path, group_id=group_id)


def test_default_flag_keeps_real_backend_context_without_warnings(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings, include_provenance_in_context=False)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-default", llm_backend=backend
    ) as executor:
        seed = capsule_factory(
            session_id="seed",
            seq=0,
            summary=QUERY,
            outcome=Outcome.FAILED,
            content_status=ContentStatus.STALE,
        )
        _put_capsule(executor, seed)
        output = executor.execute(TurnInput(QUERY))
        assert output.routed and output.routed[0].capsule_id == seed.capsule_id
        assert backend.calls[-1]["warnings"] == ()


def test_include_provenance_surfaces_dangling_status_and_failed_outcome(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-dangling", llm_backend=backend
    ) as executor:
        archived_source = capsule_factory(
            session_id="source",
            seq=0,
            summary="archived source",
            content_status=ContentStatus.ARCHIVED,
        )
        _put_capsule(executor, archived_source)
        missing_source_id = uuid7()
        dependent = capsule_factory(
            session_id="dependent",
            seq=0,
            summary=QUERY,
            outcome=Outcome.FAILED,
            content_status=ContentStatus.STALE,
            provenance_edges=(
                ProvenanceEdge(
                    source_capsule_id=archived_source.capsule_id,
                    slice_range=TokenRange(0, 2),
                    reason="ann_chunk",
                ),
                ProvenanceEdge(
                    source_capsule_id=missing_source_id,
                    slice_range=TokenRange(1, 3),
                    reason="fallback_tail",
                ),
            ),
        )
        _put_capsule(executor, dependent)
        output = executor.execute(TurnInput(QUERY))
        assert output.routed and output.routed[0].capsule_id == dependent.capsule_id
        warnings = backend.calls[-1]["warnings"]
        joined = "\n".join(warnings)
        assert f"capsule {dependent.capsule_id}: content_status=stale" in warnings
        assert f"capsule {dependent.capsule_id}: outcome=failed" in warnings
        assert (
            f"capsule {dependent.capsule_id}: dangling provenance from archived capsule "
            f"{archived_source.capsule_id} (tokens 0-2, reason=ann_chunk)"
        ) in warnings
        assert (
            f"capsule {dependent.capsule_id}: dangling provenance from missing capsule "
            f"{missing_source_id} (tokens 1-3, reason=fallback_tail)"
        ) in warnings
        assert "content_status=stale" in joined


def test_include_provenance_warns_on_nsi_rename(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-rename", llm_backend=backend
    ) as executor:
        version = executor.repository.nsi_current_version()
        seed = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version=version
        )
        _put_capsule(executor, seed, group_id="general")
        executor.repository.nsi_store.rename_entry("general", "general-renamed", now=T0)
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert (
            f"capsule {seed.capsule_id}: NSI group general renamed from 'general' "
            "to 'general-renamed'"
        ) in warnings


def test_include_provenance_warns_on_nsi_merge(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-merge", llm_backend=backend
    ) as executor:
        version = executor.repository.nsi_current_version()
        seed = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version=version
        )
        _put_capsule(executor, seed, group_id="math")
        executor.repository.nsi_store.merge_entries("math", "general", now=T0)
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert (
            f"capsule {seed.capsule_id}: NSI group math resolved to general "
            "(general) via merged"
        ) in warnings


def test_include_provenance_warns_on_nsi_split(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-split", llm_backend=backend
    ) as executor:
        version = executor.repository.nsi_current_version()
        seed = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version=version
        )
        _put_capsule(executor, seed, group_id="general")
        executor.repository.nsi_store.split_entry("general", ["misc", "code"], now=T0)
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert (
            f"capsule {seed.capsule_id}: NSI group general (general) was split into "
            "misc, code"
        ) in warnings


def test_include_provenance_warns_on_nsi_deprecated(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-deprecated", llm_backend=backend
    ) as executor:
        version = executor.repository.nsi_current_version()
        seed = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version=version
        )
        _put_capsule(executor, seed, group_id="general")
        executor.repository.nsi_store.deprecate_entry("general", now=T0)
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert (
            f"capsule {seed.capsule_id}: NSI group general (general) is deprecated"
        ) in warnings


def test_include_provenance_warns_on_nsi_fallback_and_kind_mismatch(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-fallback", llm_backend=backend
    ) as executor:
        legacy = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version="nsi-0.1"
        )
        _put_capsule(executor, legacy, group_id="general")
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert (
            f"capsule {legacy.capsule_id}: NSI group general fallback -> misc (misc) "
            "[dangling]"
        ) in warnings


def test_include_provenance_warns_on_nsi_kind_mismatch(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    settings = _settings(make_settings)
    backend = _RecordingWarningsBackend()
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-kind", llm_backend=backend
    ) as executor:
        version = executor.repository.nsi_current_version()
        seed = capsule_factory(
            session_id="seed", seq=0, summary=QUERY, nsi_version=version
        )
        _put_capsule(executor, seed, group_id="math-agent")
        executor.execute(TurnInput(QUERY))
        warnings = backend.calls[-1]["warnings"]
        assert any(
            f"capsule {seed.capsule_id}: NSI group resolution failed:" in w
            for w in warnings
        )


def test_fake_backend_receives_no_warnings_even_when_flag_is_true(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    fake_clock,
) -> None:
    class _SpyFake(FakeLLMBackend):
        def __init__(self) -> None:
            super().__init__()
            self.saw_warnings: list[tuple[str, ...]] = []

        def generate(
            self,
            query: str,
            *,
            context: Sequence[str] = (),
            context_tokens: Sequence[int] = (),
            warnings: Sequence[str] = (),
        ) -> str:
            self.saw_warnings.append(tuple(warnings))
            return super().generate(
                query,
                context=context,
                context_tokens=context_tokens,
                warnings=warnings,
            )

    backend = _SpyFake()
    settings = _settings(make_settings, include_provenance_in_context=True)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-fake", llm_backend=backend
    ) as executor:
        seed = capsule_factory(
            session_id="seed",
            seq=0,
            summary=QUERY,
            outcome=Outcome.FAILED,
            content_status=ContentStatus.STALE,
        )
        _put_capsule(executor, seed)
        output = executor.execute(TurnInput(QUERY))
        assert output.answer.startswith("Мок-ответ")
        assert backend.saw_warnings == [()]


def test_warnings_only_sent_when_non_empty_for_real_backend(
    make_settings: Callable[..., Settings],
    fake_clock,
) -> None:
    class _OldStyleBackend:
        backend_name = "mock"
        model_name = "old-model"

        def __init__(self) -> None:
            self.contexts: list[tuple[str, ...]] = []

        def is_available(self) -> bool:
            return True

        def check_available(self) -> None:
            return None

        def generate(
            self,
            query: str,
            *,
            context: Sequence[str] = (),
            context_tokens: Sequence[int] = (),
        ) -> str:
            del query, context_tokens
            self.contexts.append(tuple(context))
            return "old answer"

    backend = _OldStyleBackend()
    settings = _settings(make_settings, include_provenance_in_context=True)
    with TurnExecutor(
        settings, clock=fake_clock, session_id="warn-empty", llm_backend=backend
    ) as executor:
        output = executor.execute(TurnInput(QUERY))
        assert output.routed == ()
        assert output.answer == "old answer"
        assert len(backend.contexts) == 1
