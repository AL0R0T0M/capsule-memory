"""Phase 3 runtime tests: TurnExecutor with LoRA adapters (routing, fake stack, cache, meta)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import NsiEntryKind
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.adapter_bank import AdapterNameConflictError
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.router import AdapterNotFoundError, AgentNotFoundError

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
QUERY_A = "рецепт борща"
QUERY_B = "погода на завтра"
MISSING_ADAPTER = "ffffffff-ffff-7fff-8fff-ffffffffffff"


def _p3_settings(make_settings: Callable[..., Settings], **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "buffer_max_tokens": 80,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
        "adapter_cache_max_adapters": 16,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=datetime(2026, 1, 1, tzinfo=UTC))
    return settings


@pytest.fixture
def make_executor(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> Iterator[Callable[..., TurnExecutor]]:
    created: list[TurnExecutor] = []

    def _factory(*, session_id: str = "p3-session", **overrides: Any) -> TurnExecutor:
        overrides.setdefault("data_dir", tmp_path / f"exec-{len(created)}")
        settings = _p3_settings(make_settings, **overrides)
        executor = TurnExecutor(settings, clock=fake_clock, session_id=session_id)
        created.append(executor)
        return executor

    try:
        yield _factory
    finally:
        for executor in created:
            executor.close()


def _add_adapter(executor: TurnExecutor, name: str, agents: tuple[str, ...] = ()) -> Adapter:
    return executor.adapter_bank.create(name=name, role=f"{name}-role", agent_ids=agents)


def _turn(executor: TurnExecutor, clock, text: str, **kwargs: Any):
    clock.advance(1.0)
    return executor.execute(TurnInput(text, **kwargs))


def _capsule_meta(executor: TurnExecutor, capsule_id: UUID) -> Any:
    path = executor.settings.capsules_dir / f"{capsule_id}.capsule"
    reader = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path)
    return reader.read_meta(path)


def _capsule(executor: TurnExecutor, capsule_id: UUID) -> Any:
    path = executor.settings.capsules_dir / f"{capsule_id}.capsule"
    reader = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path)
    return reader.read_all(path)


def test_executor_exposes_adapter_components(make_executor) -> None:
    executor = make_executor()
    assert executor.adapter_cache is executor.adapter_bank.cache
    assert executor.adapter_cache.max_adapters == 16
    assert executor.adapter_bank.repository is executor.repository
    assert executor.adapter_bank.adapters_dir == executor.settings.adapters_dir


def test_explicit_adapter_stack_is_applied_in_order_and_stored_in_meta(
    make_executor, fake_clock, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    executor = make_executor()
    alpha = _add_adapter(executor, "alpha-helper")
    beta = _add_adapter(executor, "beta-helper")
    capsys.readouterr()

    assert _turn(executor, fake_clock, QUERY_A).rotated_capsule_id is None
    assert _turn(executor, fake_clock, QUERY_B).rotated_capsule_id is None
    # explicit stack: order as in adapter_ids, NOT sorted by name
    out = _turn(
        executor, fake_clock, QUERY_A, adapter_ids=(str(beta.adapter_id), str(alpha.adapter_id))
    )
    c0 = out.rotated_capsule_id
    assert c0 is not None
    assert out.applied_adapters == (str(beta.adapter_id), str(alpha.adapter_id))

    # fake application is observable: 2 cache misses (first load of each adapter), access stats
    assert (executor.adapter_cache.stats().misses, executor.adapter_cache.stats().hits) == (2, 0)
    for adapter in (alpha, beta):
        row = executor.repository.get_adapter(adapter.adapter_id)
        assert row is not None and row.access_count == 1 and row.last_accessed_at == fake_clock()
    logs = capsys.readouterr().out
    applied_logs = [json.loads(line) for line in logs.splitlines() if "adapter_applied" in line]
    assert [(entry["name"], entry["order"]) for entry in applied_logs] == [
        ("beta-helper", 0),
        ("alpha-helper", 1),
    ]
    assert all(entry["composition"] == "fake" for entry in applied_logs)
    assert all(entry["source"] == "explicit" for entry in applied_logs)
    assert [entry["alpha"] for entry in applied_logs] == [4.0, 4.0]
    routing_logs = [json.loads(line) for line in logs.splitlines() if "adapter_routing" in line]
    assert routing_logs[-1]["source"] == "explicit"

    # capsule meta: adapter_ids in application order, no agent
    meta = _capsule_meta(executor, c0)
    assert meta.adapter_ids == (str(beta.adapter_id), str(alpha.adapter_id))
    assert meta.agent_id is None
    capsule = _capsule(executor, c0)
    assert capsule.adapter_ids == meta.adapter_ids

    # payload trace contains adapter_applied events in application order
    trace = capsule.payload.trace
    kinds = [event.kind for event in trace]
    first_adapter = kinds.index("adapter_applied")
    assert kinds[first_adapter : first_adapter + 2] == ["adapter_applied", "adapter_applied"]
    events = [json.loads(event.content) for event in trace if event.kind == "adapter_applied"]
    assert [(event["name"], event["order"], event["source"]) for event in events] == [
        ("beta-helper", 0, "explicit"),
        ("alpha-helper", 1, "explicit"),
    ]
    assert events[0]["adapter_id"] == str(beta.adapter_id)
    # adapter events come before the assistant answer
    assert kinds[first_adapter + 2] == "assistant"


def test_agent_routing_stack_sorted_by_name_and_cache_hits(
    make_executor, fake_clock
) -> None:
    executor = make_executor()
    zeta = _add_adapter(executor, "zeta-helper", agents=("code-agent",))
    alpha = _add_adapter(executor, "alpha-helper", agents=("code-agent",))
    math = _add_adapter(executor, "math-reasoner", agents=("math-agent",))

    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    out = _turn(executor, fake_clock, QUERY_A, agent_id="code-agent")
    c0 = out.rotated_capsule_id
    assert c0 is not None
    # stack of 2 via the agent, sorted by adapter name (alpha before zeta despite creation order)
    assert out.applied_adapters == (str(alpha.adapter_id), str(zeta.adapter_id))
    assert str(math.adapter_id) not in out.applied_adapters
    meta0 = _capsule_meta(executor, c0)
    assert meta0.adapter_ids == out.applied_adapters
    assert meta0.agent_id == "code-agent"
    stats = executor.adapter_cache.stats()
    assert (stats.misses, stats.hits, stats.evictions) == (2, 0, 0)

    # the same agent on the next turn reuses the cached adapters -> 2 hits
    out2 = _turn(executor, fake_clock, QUERY_B, agent_id="code-agent")
    assert out2.rotated_capsule_id is not None
    assert out2.applied_adapters == out.applied_adapters
    stats = executor.adapter_cache.stats()
    assert (stats.misses, stats.hits, stats.evictions) == (2, 2, 0)
    meta1 = _capsule_meta(executor, out2.rotated_capsule_id)
    assert meta1.agent_id == "code-agent"
    assert meta1.adapter_ids == out.applied_adapters
    # both adapters were accessed twice
    for adapter in (alpha, zeta):
        row = executor.repository.get_adapter(adapter.adapter_id)
        assert row is not None and row.access_count == 2

    # a turn without adapters records an empty stack but still no agent
    out3 = _turn(executor, fake_clock, QUERY_A)
    assert out3.applied_adapters == ()
    meta2 = _capsule_meta(executor, out3.rotated_capsule_id)
    assert meta2.adapter_ids == () and meta2.agent_id is None


def test_explicit_adapters_win_and_agent_is_recorded_as_context(
    make_executor, fake_clock, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    executor = make_executor()
    code_helper = _add_adapter(executor, "code-helper", agents=("code-agent",))
    math_reasoner = _add_adapter(executor, "math-reasoner", agents=("math-agent",))
    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    capsys.readouterr()

    # explicit adapters from another agent + agent_id context: explicit stack only
    out = _turn(
        executor,
        fake_clock,
        QUERY_A,
        adapter_ids=(str(math_reasoner.adapter_id),),
        agent_id="code-agent",
    )
    c0 = out.rotated_capsule_id
    assert c0 is not None
    assert out.applied_adapters == (str(math_reasoner.adapter_id),)
    meta = _capsule_meta(executor, c0)
    assert meta.adapter_ids == (str(math_reasoner.adapter_id),)
    # Q3 (B): agent_id is validated and kept in the meta as context even though explicit won
    assert meta.agent_id == "code-agent"
    logs = capsys.readouterr().out
    applied = [json.loads(line) for line in logs.splitlines() if "adapter_applied" in line]
    assert [entry["name"] for entry in applied] == ["math-reasoner"]
    assert applied[0]["agent_id"] == "code-agent"
    assert applied[0]["source"] == "explicit"
    routing = [json.loads(line) for line in logs.splitlines() if "adapter_routing" in line]
    assert routing[-1]["source"] == "explicit"
    assert routing[-1]["agent_id"] == "code-agent"
    # the agent's own adapter was not loaded or touched
    row = executor.repository.get_adapter(code_helper.adapter_id)
    assert row is not None and row.access_count == 0


def test_invalid_adapter_or_agent_rejects_turn_without_side_effects(
    make_executor, fake_clock
) -> None:
    executor = make_executor()
    helper = _add_adapter(executor, "alpha-helper", agents=("code-agent",))
    good_id = str(helper.adapter_id)

    def snapshot() -> tuple[Any, ...]:
        stats = executor.adapter_cache.stats()
        return (
            executor.turn_index,
            executor.buffer.total_tokens,
            executor.tracker.open_drafts(),
            len(executor.repository.list_capsules()),
            (stats.entries, stats.hits, stats.misses, stats.puts, stats.evictions),
            executor.repository.get_adapter(helper.adapter_id).access_count,  # type: ignore[union-attr]
        )

    before = snapshot()
    bad_turns: list[tuple[dict[str, Any], type[Exception]]] = [
        ({"adapter_ids": (MISSING_ADAPTER,)}, AdapterNotFoundError),
        ({"adapter_ids": ("not-a-uuid",)}, AdapterNotFoundError),
        ({"adapter_ids": (good_id,), "agent_id": "ghost-agent"}, AgentNotFoundError),
        ({"agent_id": "code"}, AgentNotFoundError),  # a group is not an agent
        ({"agent_id": ""}, AgentNotFoundError),
        ({"adapter_ids": (MISSING_ADAPTER,), "agent_id": "ghost-agent"}, AdapterNotFoundError),
    ]
    for kwargs, error in bad_turns:
        with pytest.raises(error):
            _turn(executor, fake_clock, "привет", **kwargs)
        assert snapshot() == before, kwargs

    # the executor is still healthy and the adapter is loaded only on a valid turn
    out = _turn(executor, fake_clock, "привет", adapter_ids=(good_id,))
    assert out.applied_adapters == (good_id,)
    assert executor.turn_index == 1
    assert executor.adapter_cache.stats().misses == 1


def test_deleted_adapter_errors_for_explicit_and_agent_turns_fall_back_to_empty_stack(
    make_executor, fake_clock, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    executor = make_executor()
    only = _add_adapter(executor, "only-helper", agents=("math-agent",))
    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    out = _turn(executor, fake_clock, QUERY_A, agent_id="math-agent")
    c0 = out.rotated_capsule_id
    assert c0 is not None
    assert out.applied_adapters == (str(only.adapter_id),)
    assert only.adapter_id in executor.adapter_cache
    capsys.readouterr()

    # delete via the bank: row + AGENT_USES + file + cache entry are gone
    assert executor.adapter_bank.delete(only.adapter_id) is True
    assert only.adapter_id not in executor.adapter_cache
    assert not (executor.settings.adapters_dir / f"{only.adapter_id}.adpt").exists()

    # explicit reference to the deleted adapter -> error, turn not executed
    before = (
        executor.turn_index,
        executor.buffer.total_tokens,
        len(executor.repository.list_capsules()),
    )
    with pytest.raises(AdapterNotFoundError, match="not found"):
        _turn(executor, fake_clock, "вопрос", adapter_ids=(str(only.adapter_id),))
    assert (
        executor.turn_index,
        executor.buffer.total_tokens,
        len(executor.repository.list_capsules()),
    ) == before

    # the agent now has no adapters: warning, empty stack, the turn still runs
    out2 = _turn(executor, fake_clock, QUERY_B, agent_id="math-agent")
    assert out2.rotated_capsule_id is not None
    assert out2.applied_adapters == ()
    meta = _capsule_meta(executor, out2.rotated_capsule_id)
    assert meta.adapter_ids == () and meta.agent_id == "math-agent"
    logs = capsys.readouterr().out
    assert '"event": "agent_has_no_adapters"' in logs
    assert '"agent_id": "math-agent"' in logs


def test_adapter_cache_eviction_with_small_cache(make_executor, fake_clock) -> None:
    executor = make_executor(adapter_cache_max_adapters=1)
    first = _add_adapter(executor, "a-helper", agents=("code-agent",))
    second = _add_adapter(executor, "b-helper", agents=("code-agent",))
    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    out = _turn(executor, fake_clock, QUERY_A, agent_id="code-agent")
    # both adapters are applied (stack of 2); the cache holds only the most recent one
    assert out.applied_adapters == (str(first.adapter_id), str(second.adapter_id))
    stats = executor.adapter_cache.stats()
    assert (stats.misses, stats.hits, stats.evictions, stats.entries) == (2, 0, 1, 1)
    assert second.adapter_id in executor.adapter_cache
    assert first.adapter_id not in executor.adapter_cache
    # next turn: "a-helper" misses again and evicts "b-helper"; then "b-helper" misses again
    out2 = _turn(executor, fake_clock, QUERY_B, agent_id="code-agent")
    assert out2.applied_adapters == out.applied_adapters
    stats = executor.adapter_cache.stats()
    assert (stats.misses, stats.hits, stats.evictions, stats.entries) == (4, 0, 3, 1)


def test_duplicate_adapter_ids_are_applied_once(make_executor, fake_clock) -> None:
    executor = make_executor()
    helper = _add_adapter(executor, "solo-helper")
    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    out = _turn(
        executor,
        fake_clock,
        QUERY_A,
        adapter_ids=(str(helper.adapter_id), str(helper.adapter_id)),
    )
    assert out.applied_adapters == (str(helper.adapter_id),)
    row = executor.repository.get_adapter(helper.adapter_id)
    assert row is not None and row.access_count == 1
    assert _capsule_meta(executor, out.rotated_capsule_id).adapter_ids == (  # type: ignore[arg-type]
        str(helper.adapter_id),
    )


def test_turn_input_adapter_validation() -> None:
    turn = TurnInput("текст", adapter_ids=["a", "b"], agent_id="code-agent")  # type: ignore[arg-type]
    assert turn.adapter_ids == ("a", "b")
    assert turn.agent_id == "code-agent"
    default = TurnInput("текст")
    assert default.adapter_ids == () and default.agent_id is None
    bad_kwargs: list[dict[str, Any]] = [
        {"text": 5},
        {"group_id": 5},
        {"adapter_ids": "a"},
        {"adapter_ids": {"a"}},
        {"adapter_ids": (1,)},
        {"adapter_ids": ("",)},
        {"adapter_ids": (" ",)},
        {"agent_id": 5},
    ]
    for kwargs in bad_kwargs:
        params = {"text": "т"} | kwargs
        with pytest.raises(ValueError):
            TurnInput(**params)


def test_agent_merged_reference_in_turn_is_resolved_in_meta(make_executor, fake_clock) -> None:
    executor = make_executor()
    _add_adapter(executor, "math-reasoner", agents=("math-agent",))
    nsi = executor.repository.nsi_store
    nsi.add_entry(
        "old-math-agent",
        entry_id="old-math-agent",
        entry_kind=NsiEntryKind.AGENT,
        now=fake_clock(),
    )
    nsi.merge_entries("old-math-agent", "math-agent", now=fake_clock())
    _turn(executor, fake_clock, QUERY_A)
    _turn(executor, fake_clock, QUERY_B)
    out = _turn(executor, fake_clock, QUERY_A, agent_id="old-math-agent")
    c0 = out.rotated_capsule_id
    assert c0 is not None
    assert out.applied_adapters and len(out.applied_adapters) == 1
    meta = _capsule_meta(executor, c0)
    # the resolved active agent id is recorded, not the merged alias
    assert meta.agent_id == "math-agent"
    assert len(meta.adapter_ids) == 1


def test_adapter_name_conflict_surfaces_from_executor_bank(make_executor) -> None:
    executor = make_executor()
    _add_adapter(executor, "dup-helper")
    with pytest.raises(AdapterNameConflictError):
        _add_adapter(executor, "dup-helper")
