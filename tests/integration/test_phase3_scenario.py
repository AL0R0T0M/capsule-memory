"""End-to-end Phase 3 scenario.

CLI: new agent via ``nsi add --kind agent`` -> adapters via ``adapter create --agent``
(AGENT_USES edges) -> turns through TurnExecutor: explicit stack (order kept), agent routing
(stack sorted by name), explicit + agent context -> capsule meta (adapter_ids / agent_id) is
read back from the .capsule files via CapsuleReader -> ``adapter list`` / ``adapter show``
-> ``adapter delete`` -> explicit turn with the deleted adapter fails (AdapterNotFoundError)
while the agent turn falls back to the remaining / empty stack.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.config import Settings
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.index.sqlite_store import EdgeKind
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.router import AdapterNotFoundError

SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
QUERY_A = "рецепт борща"
QUERY_B = "погода на завтра"
runner = CliRunner()


def _run(*args: str) -> Any:
    result = runner.invoke(app, list(args))
    return result


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _id_from_created(output: str) -> str:
    marker = "created adapter "
    start = output.index(marker) + len(marker)
    return output[start : output.index(":", start)]


def _settings(make_settings: Callable[..., Settings], data_dir: Path) -> Settings:
    return make_settings(
        data_dir=data_dir,
        ann_backend="brute",
        embedding_dim=64,
        buffer_max_tokens=80,
        slice_fallback_tokens=64,
        cache_capacity_bytes=10_000,
        outcome_window_turns=2,
        outcome_window_seconds=30.0,
        router_top_k=3,
        semantic_knn_k=2,
        slice_top_k=3,
        slice_min_score=0.5,
        prefetch_enabled=False,
        adapter_rank=2,
        adapter_alpha=4.0,
        adapter_d_model=4,
        adapter_cache_max_adapters=8,
    )


def test_phase3_end_to_end_scenario(
    make_settings: Callable[..., Settings],
    fake_clock,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "p3-data"
    data_dir_str = str(data_dir)
    # Phase 2 seed: groups + code-agent / math-agent
    with NsiStore.open(data_dir / "index.db") as store:
        seed_nsi(store, SEED_PATH, now=T0)

    # --- CLI: a new agent in the NSI dictionary (version 2) ------------------------------
    added = _run(
        "nsi",
        "add",
        "review-agent",
        "--kind",
        "agent",
        "--alias",
        "ревьюер",
        "--data-dir",
        data_dir_str,
    )
    assert added.exit_code == 0, _out(added)
    add_out = _out(added)
    assert "review-agent [agent] (aliases: ревьюер) in NSI version 2" in add_out
    agent_entry_id = add_out.split("added ", 1)[1].split(":", 1)[0]
    agents_list = _run("nsi", "list", "--kind", "agent", "--data-dir", data_dir_str)
    assert agents_list.exit_code == 0, _out(agents_list)
    assert "3 entries of kind agent" in _out(agents_list)
    assert "[active]  agent  review-agent  aliases: ревьюер" in _out(agents_list)

    # --- CLI: adapters for the new agent + one shared with code-agent --------------------
    created_z = _run(
        "adapter",
        "create",
        "--name",
        "zeta-reviewer",
        "--role",
        "code-review",
        "--agent",
        agent_entry_id,
        "--data-dir",
        data_dir_str,
    )
    assert created_z.exit_code == 0, _out(created_z)
    zeta_id = _id_from_created(_out(created_z))
    created_a = _run(
        "adapter",
        "create",
        "--name",
        "alpha-helper",
        "--role",
        "code-assistant",
        "--agent",
        agent_entry_id,
        "--agent",
        "code-agent",
        "--data-dir",
        data_dir_str,
    )
    assert created_a.exit_code == 0, _out(created_a)
    assert f"agents={agent_entry_id},code-agent" in _out(created_a)  # sorted agent ids
    alpha_id = _id_from_created(_out(created_a))
    created_m = _run(
        "adapter",
        "create",
        "--name",
        "math-reasoner",
        "--role",
        "math-reasoning",
        "--agent",
        "math-agent",
        "--data-dir",
        data_dir_str,
    )
    assert created_m.exit_code == 0, _out(created_m)
    math_id = _id_from_created(_out(created_m))
    assert len({zeta_id, alpha_id, math_id}) == 3
    for adapter_id in (zeta_id, alpha_id, math_id):
        UUID(adapter_id)
        assert (data_dir / "adapters" / f"{adapter_id}.adpt").exists()

    # the agent was added in NSI v2, so these adapters record nsi_version=2
    assert "nsi_version=2" in _out(created_z)

    settings = _settings(make_settings, data_dir)
    with TurnExecutor(settings, clock=fake_clock, session_id="p3-it") as executor:
        repository = executor.repository

        # AGENT_USES edges: source of truth for agent -> adapters (names sorted by query)
        review_edges = [
            (edge.src_id, edge.dst_id)
            for edge in repository.list_edges(kind=EdgeKind.AGENT_USES)
        ]
        assert sorted(review_edges) == sorted(
            [
                (agent_entry_id, zeta_id),
                (agent_entry_id, alpha_id),
                ("code-agent", alpha_id),
                ("math-agent", math_id),
            ]
        )
        assert [row.name for row in repository.adapters_of_agent(agent_entry_id)] == [
            "alpha-helper",
            "zeta-reviewer",
        ]
        assert [row.name for row in repository.adapters_of_agent("code-agent")] == [
            "alpha-helper"
        ]
        assert repository.agents_of_adapter(UUID(alpha_id)) == sorted(
            [agent_entry_id, "code-agent"]
        )

        def meta_of(capsule_id: UUID) -> Any:
            reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
            return reader.read_meta(settings.capsules_dir / f"{capsule_id}.capsule")

        def capsule_of(capsule_id: UUID) -> Any:
            reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
            return reader.read_all(settings.capsules_dir / f"{capsule_id}.capsule")

        def turn(text: str, **kwargs: Any) -> Any:
            fake_clock.advance(1.0)
            return executor.execute(TurnInput(text, **kwargs))

        # two warm-up turns so that the next rotation creates the first capsule
        assert turn(QUERY_A).rotated_capsule_id is None
        assert turn(QUERY_B).rotated_capsule_id is None

        # --- agent routing: stack sorted by adapter name, both cached (miss then miss) ---
        out_agent = turn(QUERY_A, agent_id=agent_entry_id)
        c_agent = out_agent.rotated_capsule_id
        assert c_agent is not None
        assert out_agent.applied_adapters == (alpha_id, zeta_id)
        stats = executor.adapter_cache.stats()
        assert (stats.hits, stats.misses, stats.entries) == (0, 2, 2)
        meta_agent = meta_of(c_agent)
        assert meta_agent.adapter_ids == (alpha_id, zeta_id)
        assert meta_agent.agent_id == agent_entry_id  # canonical active agent entry id
        capsule_agent = capsule_of(c_agent)
        assert capsule_agent.agent_id == agent_entry_id
        assert capsule_agent.adapter_ids == (alpha_id, zeta_id)
        trace_events = [
            json.loads(event.content)
            for event in capsule_agent.payload.trace
            if event.kind == "adapter_applied"
        ]
        assert [(event["name"], event["order"], event["source"]) for event in trace_events] == [
            ("alpha-helper", 0, "agent"),
            ("zeta-reviewer", 1, "agent"),
        ]

        # --- explicit stack wins (reverse order), agent is context only ------------------
        out_explicit = turn(
            QUERY_B,
            adapter_ids=(zeta_id, math_id),
            agent_id="code-agent",
        )
        c_explicit = out_explicit.rotated_capsule_id
        assert c_explicit is not None
        # explicit order is kept as given (not sorted by name), the agent's own stack is ignored
        assert out_explicit.applied_adapters == (zeta_id, math_id)
        meta_explicit = meta_of(c_explicit)
        assert meta_explicit.adapter_ids == (zeta_id, math_id)
        assert meta_explicit.agent_id == "code-agent"  # Q3 (B): context is recorded
        stats = executor.adapter_cache.stats()
        assert (stats.hits, stats.misses, stats.entries) == (1, 3, 3)

        # second agent turn: both adapters come from the cache
        out_again = turn(QUERY_A, agent_id=agent_entry_id)
        c_again = out_again.rotated_capsule_id
        assert c_again is not None
        assert out_again.applied_adapters == (alpha_id, zeta_id)
        stats = executor.adapter_cache.stats()
        assert (stats.hits, stats.misses) == (3, 3)
        assert meta_of(c_again).adapter_ids == (alpha_id, zeta_id)
        # access counters were bumped by the executor (fake application):
        # alpha-helper: 2 agent turns; zeta-reviewer: 2 agent turns + 1 explicit turn
        for adapter_id, expected in ((alpha_id, 2), (zeta_id, 3)):
            row = repository.get_adapter(UUID(adapter_id))
            assert row is not None and row.access_count == expected
        math_row = repository.get_adapter(UUID(math_id))
        assert math_row is not None and math_row.access_count == 1
        # "code-agent"'s own adapter was not applied by the explicit turn
        alpha_row = repository.get_adapter(UUID(alpha_id))
        assert alpha_row is not None and alpha_row.last_accessed_at == fake_clock()

    # --- CLI: list / show ----------------------------------------------------------------
    listing = _run("adapter", "list", "--data-dir", data_dir_str)
    assert listing.exit_code == 0, _out(listing)
    listing_out = _out(listing)
    assert "adapters: 3" in listing_out
    assert listing_out.index("alpha-helper") < listing_out.index("math-reasoner")
    assert listing_out.index("math-reasoner") < listing_out.index("zeta-reviewer")
    assert f"{alpha_id}  alpha-helper" in listing_out
    assert f"agents={agent_entry_id},code-agent" in listing_out

    shown = _run("adapter", "show", zeta_id, "--data-dir", data_dir_str)
    assert shown.exit_code == 0, _out(shown)
    shown_out = _out(shown)
    assert f"adapter {zeta_id}" in shown_out
    assert "  name: zeta-reviewer" in shown_out
    assert "  role: code-review" in shown_out
    assert "  rank=8 alpha=8 d_model=64 dtype=float32 scaling=1" in shown_out
    assert "  target_modules: q_proj, v_proj" in shown_out
    assert f"  agents: {agent_entry_id}" in shown_out
    assert "  nsi_version: 2  content_status: active  access_count: 3" in shown_out
    assert "  chunk 0 (A): offset=" in shown_out
    assert "  chunk 1 (B): offset=" in shown_out
    assert "comp_id=0x01" in shown_out

    # --- CLI: delete zeta-reviewer -> its AGENT_USES edge and file disappear -------------
    deleted = _run("adapter", "delete", zeta_id, "--data-dir", data_dir_str)
    assert deleted.exit_code == 0, _out(deleted)
    assert f"deleted adapter {zeta_id} (zeta-reviewer); AGENT_USES edges and file removed" in _out(
        deleted
    )
    assert not (data_dir / "adapters" / f"{zeta_id}.adpt").exists()
    assert (data_dir / "adapters" / f"{alpha_id}.adpt").exists()
    after_delete = _out(_run("adapter", "list", "--data-dir", data_dir_str))
    assert "adapters: 2" in after_delete and "zeta-reviewer" not in after_delete

    # --- the running executor sees the deletion: explicit fails, agent falls back -------
    with TurnExecutor(settings, clock=fake_clock, session_id="p3-it-2") as executor:
        repository = executor.repository
        assert repository.agents_of_adapter(UUID(zeta_id)) == []
        assert [row.name for row in repository.adapters_of_agent(agent_entry_id)] == [
            "alpha-helper"
        ]
        assert all(edge.dst_id != zeta_id for edge in repository.list_edges())

        def meta2(capsule_id: UUID) -> Any:
            reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
            return reader.read_meta(settings.capsules_dir / f"{capsule_id}.capsule")

        def turn2(text: str, **kwargs: Any) -> Any:
            fake_clock.advance(1.0)
            return executor.execute(TurnInput(text, **kwargs))

        turn2(QUERY_A)
        turn2(QUERY_B)
        before_state = (
            executor.turn_index,
            executor.buffer.total_tokens,
            len(repository.list_capsules()),
            executor.adapter_cache.stats().lookups,
        )
        with pytest.raises(AdapterNotFoundError, match="not found"):
            turn2(QUERY_A, adapter_ids=(zeta_id,))
        assert (
            executor.turn_index,
            executor.buffer.total_tokens,
            len(repository.list_capsules()),
            executor.adapter_cache.stats().lookups,
        ) == before_state

        # agent turn: only the remaining adapter is applied (alpha-helper)
        out_remaining = turn2(QUERY_A, agent_id=agent_entry_id)
        c_remaining = out_remaining.rotated_capsule_id
        assert c_remaining is not None
        assert out_remaining.applied_adapters == (alpha_id,)
        assert meta2(c_remaining).adapter_ids == (alpha_id,)
        assert meta2(c_remaining).agent_id == agent_entry_id

        # delete the last adapter of the agent: its next turn falls back to an empty stack
        deleted2 = _run("adapter", "delete", alpha_id, "--data-dir", data_dir_str)
        assert deleted2.exit_code == 0, _out(deleted2)
        out_empty = turn2(QUERY_B, agent_id=agent_entry_id)
        c_empty = out_empty.rotated_capsule_id
        assert c_empty is not None
        assert out_empty.applied_adapters == ()
        meta_empty = meta2(c_empty)
        assert meta_empty.adapter_ids == ()
        assert meta_empty.agent_id == agent_entry_id
        # math-agent still owns its adapter: routing still works there
        out_math = turn2(QUERY_A, agent_id="math-agent")
        assert out_math.applied_adapters == (math_id,)
        assert meta2(out_math.rotated_capsule_id).agent_id == "math-agent"  # type: ignore[arg-type]
