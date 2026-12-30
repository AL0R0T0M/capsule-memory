"""Tests for AdapterRouter + AdapterBank: routing priorities, validation, cache, lifecycle."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.cache.adapter_cache import AdapterCache
from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter, AdapterDtype
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.adapter import AdapterReader, AdapterWriter
from capsule_memory.format.header import CorruptDataError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import (
    NsiEntryKind,
    NsiEntryNotFoundError,
    NsiKindMismatchError,
    NsiNotSeededError,
)
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.adapter_bank import (
    AdapterBank,
    AdapterBankError,
    AdapterNameConflictError,
)
from capsule_memory.runtime.executor import TurnInput
from capsule_memory.runtime.router import (
    AdapterArchivedError,
    AdapterLoader,
    AdapterNotFoundError,
    AdapterRequest,
    AdapterRouter,
    AdapterRouterError,
    AdapterRouting,
    AgentNotFoundError,
)

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    cache: AdapterCache
    bank: AdapterBank
    router: AdapterRouter


def _p3_settings(make_settings: Callable[..., Settings], **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 8,
        "prefetch_enabled": False,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 3,
        "adapter_cache_max_adapters": 8,
    }
    params.update(overrides)
    return make_settings(**params)


@pytest.fixture
def make_env(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> Iterator[Callable[..., _Env]]:
    """Factory of isolated (settings, repository, cache, bank, router) environments."""

    created: list[SqliteIndexRepository] = []

    def _factory(
        *, seed: bool = True, data_dir: Path | None = None, **overrides: Any
    ) -> _Env:
        if data_dir is None:
            data_dir = tmp_path / f"env-{len(created)}"
            overrides.setdefault("data_dir", data_dir)
        settings = _p3_settings(make_settings, **overrides)
        if seed:
            with NsiStore.open(settings.index_db_path) as store:
                seed_nsi(store, SEED_PATH, now=T0)
        repository = SqliteIndexRepository.from_settings(settings)
        created.append(repository)
        cache = AdapterCache(settings.adapter_cache_max_adapters)
        bank = AdapterBank.from_settings(repository, settings, cache=cache, clock=lambda: T0)
        router = AdapterRouter(repository, bank)
        return _Env(settings=settings, repository=repository, cache=cache, bank=bank, router=router)

    try:
        yield _factory
    finally:
        for repository in created:
            repository.close()


def _make_adapter(env: _Env, name: str, *, agents: tuple[str, ...] = ()) -> Adapter:
    return env.bank.create(name=name, role=f"{name}-role", agent_ids=agents)


# --- protocols ---------------------------------------------------------------------------


def test_turn_input_satisfies_adapter_request_and_bank_satisfies_loader(make_env) -> None:
    env = make_env()
    turn = TurnInput("привет", adapter_ids=["a"], agent_id="code-agent")
    assert isinstance(turn, AdapterRequest)
    assert turn.adapter_ids == ("a",)
    assert turn.agent_id == "code-agent"
    assert isinstance(env.bank, AdapterLoader)
    assert isinstance(env.router, AdapterRouter)


# --- routing -----------------------------------------------------------------------------


def test_route_empty_turn(make_env) -> None:
    env = make_env()
    decision = env.router.route_decision(TurnInput("просто ход"))
    assert decision == AdapterRouting(adapters=(), source="none", agent_id=None)
    assert env.router.route(TurnInput("просто ход")) == ()
    assert env.cache.stats().lookups == 0


def test_explicit_adapter_order_is_preserved_and_deduplicated(make_env) -> None:
    env = make_env()
    a = _make_adapter(env, "alpha-helper")
    b = _make_adapter(env, "beta-helper")
    c = _make_adapter(env, "gamma-helper")
    # deliberately not sorted by name; duplicates are dropped keeping the first occurrence
    turn = TurnInput(
        "вопрос", adapter_ids=(str(c.adapter_id), str(a.adapter_id), str(c.adapter_id))
    )
    decision = env.router.route_decision(turn)
    assert decision.source == "explicit"
    assert decision.agent_id is None
    assert [adapter.adapter_id for adapter in decision.adapters] == [
        c.adapter_id,
        a.adapter_id,
    ]
    assert b.adapter_id not in [adapter.adapter_id for adapter in decision.adapters]
    # adapters were loaded on demand into the cache: 2 misses, then 2 hits on a repeat
    stats = env.cache.stats()
    assert (stats.misses, stats.hits, stats.entries) == (2, 0, 2)
    assert env.router.route(turn) == decision.adapters
    stats = env.cache.stats()
    assert (stats.misses, stats.hits) == (2, 2)


@pytest.mark.parametrize(
    "raw_ids",
    [
        ("not-a-uuid",),
        ("ffffffff-ffff-7fff-8fff-ffffffffffff",),  # valid UUID, no such adapter
        ("00000000-0000-0000-0000-000000000000",),
    ],
)
def test_explicit_unknown_or_invalid_adapter_raises(make_env, raw_ids: tuple[str, ...]) -> None:
    env = make_env()
    with pytest.raises(AdapterNotFoundError):
        env.router.route(TurnInput("вопрос", adapter_ids=raw_ids))
    assert env.cache.stats().lookups == 0


def test_router_guards_blank_adapter_id_on_duck_typed_request(make_env) -> None:
    # TurnInput itself rejects blank ids; the router guards them for any AdapterRequest
    env = make_env()
    request = SimpleNamespace(adapter_ids=("   ",), agent_id=None)
    with pytest.raises(AdapterNotFoundError, match="invalid adapter id"):
        env.router.route(request)  # type: ignore[arg-type]
    assert env.cache.stats().lookups == 0


def test_explicit_adapter_must_exist_in_db_even_if_cached(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "cached-helper")
    turn = TurnInput("вопрос", adapter_ids=(str(adapter.adapter_id),))
    assert env.router.route(turn) == (adapter,)
    assert adapter.adapter_id in env.cache
    # delete removes the cache entry too ...
    assert env.bank.delete(adapter.adapter_id) is True
    assert adapter.adapter_id not in env.cache
    with pytest.raises(AdapterNotFoundError, match="not found"):
        env.router.route(turn)
    # ... and even if a stale copy is put back into the cache manually, the DB check wins
    env.cache.put(adapter.adapter_id, adapter)
    assert env.cache.get(adapter.adapter_id) is adapter
    with pytest.raises(AdapterNotFoundError, match="not found"):
        env.router.route(turn)


def test_agent_routing_sorts_adapters_by_name(make_env) -> None:
    env = make_env()
    zeta = _make_adapter(env, "zeta-helper", agents=("code-agent",))
    alpha = _make_adapter(env, "alpha-helper", agents=("code-agent",))
    math = _make_adapter(env, "math-reasoner", agents=("math-agent",))

    decision = env.router.route_decision(TurnInput("вопрос", agent_id="code-agent"))
    assert decision.source == "agent"
    assert decision.agent_id == "code-agent"
    # creation order was zeta, alpha; routing order is sorted by name
    assert [adapter.name for adapter in decision.adapters] == ["alpha-helper", "zeta-helper"]
    assert [adapter.adapter_id for adapter in decision.adapters] == [
        alpha.adapter_id,
        zeta.adapter_id,
    ]
    # no adapter leakage across agents
    math_decision = env.router.route_decision(TurnInput("вопрос", agent_id="math-agent"))
    assert [adapter.adapter_id for adapter in math_decision.adapters] == [math.adapter_id]
    assert math.adapter_id not in {adapter.adapter_id for adapter in decision.adapters}


def test_explicit_adapters_win_but_agent_is_still_validated_and_reported(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    explicit = _make_adapter(env, "explicit-helper", agents=("math-agent",))
    _make_adapter(env, "math-reasoner", agents=("math-agent",))
    capsys.readouterr()

    turn = TurnInput(
        "вопрос", adapter_ids=(str(explicit.adapter_id),), agent_id="math-agent"
    )
    decision = env.router.route_decision(turn)
    assert decision.source == "explicit"
    assert [adapter.adapter_id for adapter in decision.adapters] == [explicit.adapter_id]
    # the agent is context ("on behalf of"), not an adapter selector, and is reported
    assert decision.agent_id == "math-agent"
    out = capsys.readouterr().out
    assert '"event": "adapter_routing"' in out
    assert '"source": "explicit"' in out
    assert '"agent_id": "math-agent"' in out

    # invalid agent_id is still an error even when explicit adapters are valid
    with pytest.raises(AgentNotFoundError):
        env.router.route(
            TurnInput("вопрос", adapter_ids=(str(explicit.adapter_id),), agent_id="ghost")
        )
    # validation order: explicit adapter_ids are checked before agent_id
    with pytest.raises(AdapterNotFoundError):
        env.router.route(
            TurnInput(
                "вопрос",
                adapter_ids=("ffffffff-ffff-7fff-8fff-ffffffffffff",),
                agent_id="ghost",
            )
        )


def test_agent_without_adapters_warns_and_returns_empty(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    env.repository.nsi_store.add_entry(
        "empty-agent", entry_id="empty-agent", entry_kind=NsiEntryKind.AGENT, now=T0
    )
    capsys.readouterr()
    decision = env.router.route_decision(TurnInput("вопрос", agent_id="empty-agent"))
    assert decision.adapters == ()
    assert decision.source == "agent"
    assert decision.agent_id == "empty-agent"
    out = capsys.readouterr().out
    assert '"event": "agent_has_no_adapters"' in out
    assert '"agent_id": "empty-agent"' in out


@pytest.mark.parametrize(
    "agent_id",
    ["", "   ", "ghost-agent", "code", "misc", "code-agent-renamed"],
)
def test_invalid_agent_id_raises_agent_not_found(make_env, agent_id: str) -> None:
    env = make_env()
    with pytest.raises(AgentNotFoundError):
        env.router.route(TurnInput("вопрос", agent_id=agent_id))
    assert env.cache.stats().lookups == 0


def test_non_agent_nsi_entries_are_rejected_with_reason(make_env) -> None:
    env = make_env()
    # a group entry is not an agent
    with pytest.raises(AgentNotFoundError, match="not an agent"):
        env.router.route(TurnInput("вопрос", agent_id="code"))
    # a deprecated agent cannot be resolved anymore
    env.repository.nsi_store.deprecate_entry("math-agent", now=T0)
    with pytest.raises(AgentNotFoundError, match="cannot be resolved"):
        env.router.route(TurnInput("вопрос", agent_id="math-agent"))
    # a split agent is terminal for assignment too
    env.repository.nsi_store.add_entry(
        "two-faced", entry_id="two-faced", entry_kind=NsiEntryKind.AGENT, now=T0
    )
    env.repository.nsi_store.split_entry("two-faced", ["code-agent", "math-agent"], now=T0)
    with pytest.raises(AgentNotFoundError, match="cannot be resolved"):
        env.router.route(TurnInput("вопрос", agent_id="two-faced"))


def test_merged_agent_resolves_to_active_target(make_env) -> None:
    env = make_env()
    _make_adapter(env, "code-helper", agents=("code-agent",))
    env.repository.nsi_store.add_entry(
        "old-code-agent", entry_id="old-code-agent", entry_kind=NsiEntryKind.AGENT, now=T0
    )
    env.repository.nsi_store.merge_entries("old-code-agent", "code-agent", now=T0)
    decision = env.router.route_decision(TurnInput("вопрос", agent_id="old-code-agent"))
    assert decision.agent_id == "code-agent"  # resolved active agent id, not the old alias
    assert decision.source == "agent"
    assert [adapter.name for adapter in decision.adapters] == ["code-helper"]


def test_archived_adapter_explicit_request_raises_archived_error(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "alpha-helper", agents=("code-agent",))
    assert env.repository.update_adapter_content_status(
        adapter.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    with pytest.raises(AdapterArchivedError, match="archived") as excinfo:
        env.router.route(TurnInput("вопрос", adapter_ids=(str(adapter.adapter_id),)))
    # AdapterArchivedError is a router error, not "not found"
    assert isinstance(excinfo.value, AdapterRouterError)
    assert not isinstance(excinfo.value, AdapterNotFoundError)
    assert env.cache.stats().lookups == 0
    # validation order: explicit archived adapter is reported before an invalid agent_id
    with pytest.raises(AdapterArchivedError):
        env.router.route(
            TurnInput("вопрос", adapter_ids=(str(adapter.adapter_id),), agent_id="ghost")
        )
    # unknown explicit adapters still raise AdapterNotFoundError
    with pytest.raises(AdapterNotFoundError):
        env.router.route(
            TurnInput("вопрос", adapter_ids=("ffffffff-ffff-7fff-8fff-ffffffffffff",))
        )


def test_archived_adapter_is_skipped_in_agent_routing(
    make_env, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    env = make_env()
    alpha = _make_adapter(env, "alpha-helper", agents=("code-agent",))
    beta = _make_adapter(env, "beta-helper", agents=("code-agent",))
    gamma = _make_adapter(env, "gamma-helper", agents=("code-agent",))
    assert env.repository.update_adapter_content_status(
        beta.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    capsys.readouterr()
    decision = env.router.route_decision(TurnInput("вопрос", agent_id="code-agent"))
    assert decision.source == "agent" and decision.agent_id == "code-agent"
    # agent routing is soft: the archived adapter is skipped, active ones keep name order
    assert [adapter.adapter_id for adapter in decision.adapters] == [
        alpha.adapter_id,
        gamma.adapter_id,
    ]
    assert beta.adapter_id not in env.cache  # archived adapter was never loaded
    out = capsys.readouterr().out
    assert '"event": "adapter_archived_skipped"' in out
    assert str(beta.adapter_id) in out
    assert '"agent_has_no_adapters"' not in out

    # all adapters of the agent archived -> one warning each + empty stack, not an error
    for adapter in (alpha, gamma):
        env.repository.update_adapter_content_status(
            adapter.adapter_id, ContentStatus.ARCHIVED, now=T1
        )
    capsys.readouterr()
    decision2 = env.router.route_decision(TurnInput("вопрос", agent_id="code-agent"))
    assert decision2.adapters == ()
    assert decision2.source == "agent" and decision2.agent_id == "code-agent"
    out2 = capsys.readouterr().out
    assert out2.count('"event": "adapter_archived_skipped"') == 3
    assert '"event": "agent_has_no_adapters"' in out2


def test_stale_adapter_is_routed_and_access_revives_it(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "stale-helper", agents=("code-agent",))
    assert env.repository.update_adapter_content_status(
        adapter.adapter_id, ContentStatus.STALE, now=T1
    )
    # stale adapters stay routable via both paths
    agent_decision = env.router.route_decision(TurnInput("вопрос", agent_id="code-agent"))
    assert [item.adapter_id for item in agent_decision.adapters] == [adapter.adapter_id]
    explicit_decision = env.router.route_decision(
        TurnInput("вопрос", adapter_ids=(str(adapter.adapter_id),))
    )
    assert [item.adapter_id for item in explicit_decision.adapters] == [adapter.adapter_id]
    # routing itself does not write: the adapter is still stale until the executor records access
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.content_status is ContentStatus.STALE
    assert env.repository.record_adapter_access(adapter.adapter_id, now=T1) is True
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.content_status is ContentStatus.ACTIVE


def test_route_does_not_change_access_stats(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "ro-helper", agents=("code-agent",))
    env.router.route(TurnInput("вопрос", agent_id="code-agent"))
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.access_count == 0
    assert row.last_accessed_at == T0  # routing loads into cache only; executor records access


# --- AdapterBank lifecycle ---------------------------------------------------------------


def test_bank_create_uses_defaults_and_settings(make_env) -> None:
    env = make_env(
        adapter_rank=3, adapter_alpha=6.0, adapter_d_model=4, adapter_target_modules=("q_proj",)
    )
    adapter = env.bank.create(name="default-helper", role="assistant")
    assert adapter.rank == 3 and adapter.alpha == 6.0 and adapter.d_model == 4
    assert adapter.target_modules == ("q_proj",)
    assert adapter.dtype is AdapterDtype.FLOAT32
    assert adapter.agent_ids == ()
    assert adapter.created_at == T0
    assert adapter.nsi_version == env.repository.nsi_current_version() == 1

    path = env.settings.adapters_dir / f"{adapter.adapter_id}.adpt"
    assert path.exists() and path.parent == env.settings.adapters_dir
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.file_path == path
    assert row.content_hash == adapter.content_hash
    # the artifact is a real ADPT file: header/meta/matrices round-trip
    reader = AdapterReader.from_dict_path(env.settings.zstd_dict_path)
    assert reader.read_all(path) == adapter
    assert reader.read_header(path).comp_id == 0x01  # configured zstd dictionary is used

    # explicit overrides per adapter
    custom = env.bank.create(
        name="custom-helper",
        role="custom",
        rank=2,
        alpha=1.5,
        d_model=5,
        target_modules=("v_proj",),
        dtype=AdapterDtype.FLOAT32,
        now=T1,
    )
    assert (custom.rank, custom.alpha, custom.d_model) == (2, 1.5, 5)
    assert custom.target_modules == ("v_proj",)
    assert custom.created_at == T1 and custom.nsi_version == 1


def test_bank_create_float16_from_settings_and_explicit(make_env) -> None:
    env16 = make_env(adapter_dtype="float16")
    from_settings = env16.bank.create(name="f16-default", role="r")
    assert from_settings.dtype is AdapterDtype.FLOAT16
    row = env16.repository.get_adapter(from_settings.adapter_id)
    assert row is not None and row.dtype == "float16"
    path = env16.settings.adapters_dir / f"{from_settings.adapter_id}.adpt"
    reader = AdapterReader.from_dict_path(env16.settings.zstd_dict_path)
    assert reader.read_meta(path).dtype is AdapterDtype.FLOAT16
    assert [entry.uncompressed_len for entry in reader.read_chunk_table(path)] == [
        from_settings.d_model * from_settings.rank * 2,
        from_settings.rank * from_settings.d_model * 2,
    ]
    assert env16.bank.load(from_settings.adapter_id) == from_settings
    override32 = env16.bank.create(
        name="f32-override", role="r", dtype=AdapterDtype.FLOAT32
    )
    assert override32.dtype is AdapterDtype.FLOAT32
    override_row = env16.repository.get_adapter(override32.adapter_id)
    assert override_row is not None and override_row.dtype == "float32"

    env32 = make_env()
    explicit16 = env32.bank.create(
        name="f16-explicit", role="r", dtype=AdapterDtype.FLOAT16
    )
    assert explicit16.dtype is AdapterDtype.FLOAT16
    row16 = env32.repository.get_adapter(explicit16.adapter_id)
    assert row16 is not None and row16.dtype == "float16"
    assert env32.bank.load(explicit16.adapter_id) == explicit16
    # validation fails before anything is written/registered
    before_files = (
        set(env32.settings.adapters_dir.glob("*.adpt"))
        if env32.settings.adapters_dir.exists()
        else set()
    )
    with pytest.raises(ValueError, match="dtype"):
        env32.bank.create(
            name="bad-dtype", role="r", dtype="bfloat16"  # type: ignore[arg-type]
        )
    after_files = (
        set(env32.settings.adapters_dir.glob("*.adpt"))
        if env32.settings.adapters_dir.exists()
        else set()
    )
    assert after_files == before_files
    assert env32.repository.get_adapter_by_name("bad-dtype") is None


def test_bank_create_validates_name_agents_and_nsi(make_env) -> None:
    env = make_env()
    for bad_name in ("", "   ", 5):
        with pytest.raises(ValueError, match="name"):
            env.bank.create(name=bad_name, role="r")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="role"):
        env.bank.create(name="bad-role", role="")
    with pytest.raises(ValueError, match="timezone-aware"):
        env.bank.create(name="bad-time", role="r", now=datetime(2026, 1, 1))
    # unknown agent, group-as-agent and duplicate name
    with pytest.raises(NsiEntryNotFoundError, match="ghost"):
        env.bank.create(name="ghost-helper", role="r", agent_ids=["ghost"])
    with pytest.raises(NsiKindMismatchError, match="agent was expected"):
        env.bank.create(name="group-helper", role="r", agent_ids=["code"])
    env.bank.create(name="taken", role="r")
    with pytest.raises(AdapterNameConflictError, match="already exists"):
        env.bank.create(name="taken", role="r")
    assert len(env.repository.list_adapters()) == 1
    assert len(list(env.settings.adapters_dir.glob("*.adpt"))) == 1

    # empty NSI database is a hard error
    unseeded = make_env(seed=False)
    with pytest.raises(NsiNotSeededError):
        unseeded.bank.create(name="no-nsi", role="r")


def test_bank_create_resolves_merged_agent_and_writes_agent_uses(make_env) -> None:
    env = make_env()
    env.repository.nsi_store.add_entry(
        "old-math", entry_id="old-math", entry_kind=NsiEntryKind.AGENT, now=T0
    )
    env.repository.nsi_store.merge_entries("old-math", "math-agent", now=T0)
    adapter = env.bank.create(
        name="merged-helper", role="r", agent_ids=["old-math", "code-agent", "code-agent"]
    )
    # edges/meta use the resolved active agent id, deduplicated
    assert adapter.agent_ids == ("code-agent", "math-agent")
    assert env.repository.agents_of_adapter(adapter.adapter_id) == ["code-agent", "math-agent"]
    assert env.repository.adapters_of_agent("math-agent")[0].adapter_id == adapter.adapter_id
    meta = AdapterReader.from_dict_path(env.settings.zstd_dict_path).read_meta(
        env.settings.adapters_dir / f"{adapter.adapter_id}.adpt"
    )
    assert meta.agent_ids == ("code-agent", "math-agent")


def test_bank_load_cache_miss_and_hit(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "loaded-helper", agents=("code-agent",))
    assert env.cache.stats().lookups == 0
    loaded = env.bank.load(adapter.adapter_id)
    assert loaded == adapter
    assert (env.cache.stats().misses, env.cache.stats().hits, len(env.cache)) == (1, 0, 1)
    again = env.bank.load(adapter.adapter_id)
    assert again is loaded  # same object from the cache
    assert (env.cache.stats().misses, env.cache.stats().hits) == (1, 1)
    with pytest.raises(AdapterNotFoundError, match="not found"):
        env.bank.load(uuid4())


def test_bank_load_detects_missing_file_and_mismatches(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "broken-helper")
    path = env.settings.adapters_dir / f"{adapter.adapter_id}.adpt"

    # artifact missing while the index row exists
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(AdapterNotFoundError, match="artifact file not found"):
        env.bank.load(adapter.adapter_id)
    path.write_bytes(original)

    # artifact of another adapter under this adapter id
    other = _make_adapter(env, "other-helper")
    other_path = env.settings.adapters_dir / f"{other.adapter_id}.adpt"
    path.write_bytes(other_path.read_bytes())
    with pytest.raises(CorruptDataError, match="contains"):
        env.bank.load(adapter.adapter_id)
    path.write_bytes(original)

    # index row hash does not match the artifact
    env.repository.store._conn.execute(
        "UPDATE adapters SET content_hash = ? WHERE adapter_id = ?",
        ("0" * 64, str(adapter.adapter_id)),
    )
    with pytest.raises(CorruptDataError, match="content_hash"):
        env.bank.load(adapter.adapter_id)
    assert len(env.cache) == 0


def test_bank_delete_removes_row_edges_file_and_cache_entry(make_env) -> None:
    env = make_env()
    adapter = _make_adapter(env, "doomed-helper", agents=("code-agent",))
    path = env.settings.adapters_dir / f"{adapter.adapter_id}.adpt"
    env.bank.load(adapter.adapter_id)
    assert adapter.adapter_id in env.cache

    assert env.bank.delete(adapter.adapter_id) is True
    assert env.repository.get_adapter(adapter.adapter_id) is None
    assert env.repository.adapters_of_agent("code-agent") == []
    assert not path.exists()
    assert adapter.adapter_id not in env.cache
    with pytest.raises(AdapterNotFoundError):
        env.bank.load(adapter.adapter_id)
    assert env.bank.delete(adapter.adapter_id) is False


def test_bank_constructor_and_error_hierarchy(make_env) -> None:
    env = make_env()
    assert issubclass(AdapterNameConflictError, AdapterBankError)
    writer = AdapterWriter.from_dict_path(env.settings.zstd_dict_path)
    reader = AdapterReader.from_dict_path(env.settings.zstd_dict_path)
    base: dict[str, Any] = {
        "repository": env.repository,
        "adapters_dir": env.settings.adapters_dir,
        "writer": writer,
        "reader": reader,
        "cache": env.cache,
    }
    for bad in (
        {"default_rank": 0},
        {"default_d_model": 0},
        {"default_alpha": 0.0},
        {"default_target_modules": ()},
        {"default_target_modules": (" ",)},
        {"default_dtype": "bfloat16"},
        {"default_dtype": "int8"},
    ):
        with pytest.raises(ValueError):
            AdapterBank(**base, **bad)


def test_bank_survives_artifact_with_dictionaryless_reader_when_plain(make_env) -> None:
    env = make_env(zstd_dict_path=None)
    adapter = env.bank.create(name="plain-helper", role="r")
    path = env.settings.adapters_dir / f"{adapter.adapter_id}.adpt"
    reader = AdapterReader(None)
    assert reader.read_header(path).comp_id == 0x02
    assert reader.read_all(path) == adapter
    assert env.bank.load(adapter.adapter_id) == adapter
    # JSON list in the meta document uses the canonical hash fields
    assert json.loads(json.dumps({"name": adapter.name}))["name"] == "plain-helper"
    assert UUID(str(adapter.adapter_id)).version == 7
