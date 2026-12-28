"""Phase 3 NSI tests: entry_kind (group/agent), kind-aware store, resolver and migration."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from capsule_memory.index.sqlite_store import SqliteIndex
from capsule_memory.nsi.models import (
    NsiEntry,
    NsiEntryKind,
    NsiEntryVersioned,
    NsiKindMismatchError,
    NsiResolutionError,
    NsiStatus,
    ResolvedEntry,
    ResolvedGroup,
)
from capsule_memory.nsi.resolver import NsiResolver
from capsule_memory.nsi.store import NsiStore

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def later(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _seed(store: NsiStore) -> None:
    """Version 1: groups misc/general and agents a1/a2."""
    store.create_initial_version(
        [
            NsiEntry("misc", "misc", created_at=T0),
            NsiEntry("general", "general", created_at=T0),
            NsiEntry("a1", "agent-one", created_at=T0, entry_kind=NsiEntryKind.AGENT),
            NsiEntry("a2", "agent-two", created_at=T0, entry_kind=NsiEntryKind.AGENT),
        ],
        comment="groups and agents",
        now=T0,
    )


# --- models ------------------------------------------------------------------------------


def test_entry_kind_defaults_and_coercion() -> None:
    group = NsiEntry("g", "group")
    assert group.entry_kind is NsiEntryKind.GROUP
    agent = NsiEntry("a", "agent", entry_kind="agent")  # type: ignore[arg-type]
    assert agent.entry_kind is NsiEntryKind.AGENT
    typed = NsiEntry("a2", "agent2", entry_kind=NsiEntryKind.AGENT)
    assert typed.entry_kind is NsiEntryKind.AGENT
    with pytest.raises(ValueError, match="entry_kind"):
        NsiEntry("x", "x", entry_kind="tool")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="entry_kind"):
        NsiEntry("x", "x", entry_kind=1)  # type: ignore[arg-type]
    versioned = NsiEntryVersioned(version_id=1, entry=agent)
    assert versioned.entry_kind is NsiEntryKind.AGENT
    assert {kind.value for kind in NsiEntryKind} == {"group", "agent"}


def test_resolved_entry_is_alias_of_resolved_group() -> None:
    assert ResolvedGroup is ResolvedEntry
    resolved = ResolvedEntry(
        entry_id="code-agent",
        canonical_name="code-agent",
        status=NsiStatus.ACTIVE,
        dangling=False,
        entry_kind=NsiEntryKind.AGENT,
    )
    assert resolved.entry_kind is NsiEntryKind.AGENT
    assert resolved.is_active is True
    default = ResolvedGroup(
        entry_id="misc", canonical_name="misc", status=NsiStatus.ACTIVE, dangling=False
    )
    assert default.entry_kind is NsiEntryKind.GROUP
    coerced = ResolvedEntry(
        entry_id="a",
        canonical_name="a",
        status=NsiStatus.ACTIVE,
        dangling=False,
        entry_kind="agent",  # type: ignore[arg-type]
    )
    assert coerced.entry_kind is NsiEntryKind.AGENT
    with pytest.raises(ValueError, match="entry_kind"):
        ResolvedEntry(
            entry_id="a",
            canonical_name="a",
            status=NsiStatus.ACTIVE,
            dangling=False,
            entry_kind="robot",  # type: ignore[arg-type]
        )


# --- store -------------------------------------------------------------------------------


def test_store_add_agent_and_list_by_kind(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    added = nsi_store.add_entry(
        "agent-three", entry_id="a3", entry_kind=NsiEntryKind.AGENT, now=later(1)
    )
    assert added.entry.entry_kind is NsiEntryKind.AGENT
    assert added.version_id == 2

    agents = nsi_store.list_agents_at_version(2)
    assert [item.entry_id for item in agents] == ["a1", "a2", "a3"]
    assert all(item.entry_kind is NsiEntryKind.AGENT for item in agents)
    groups = nsi_store.list_groups_at_version(2)
    assert [item.entry_id for item in groups] == ["general", "misc"]
    assert all(item.entry_kind is NsiEntryKind.GROUP for item in groups)
    # v1 snapshot is untouched: it does not contain the entry added in v2
    assert [item.entry_id for item in nsi_store.list_agents_at_version(1)] == ["a1", "a2"]
    assert [item.entry_id for item in nsi_store.list_current_agents()] == ["a1", "a2", "a3"]
    assert [item.entry_id for item in nsi_store.list_current_groups()] == ["general", "misc"]
    # default kind of add_entry is group
    default = nsi_store.add_entry("another-group", now=later(2))
    assert default.entry.entry_kind is NsiEntryKind.GROUP
    # empty dictionary convenience
    empty = NsiStore.open(":memory:")
    try:
        assert empty.list_agents_at_version(1) == []
        assert empty.list_current_agents() == []
        assert empty.list_current_groups() == []
    finally:
        empty.close()


def test_rename_deprecate_and_snapshots_preserve_kind(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    renamed = nsi_store.rename_entry("a1", "agent-uno", now=later(1))
    assert renamed.entry.entry_kind is NsiEntryKind.AGENT
    assert renamed.entry.canonical_name == "agent-uno"
    deprecated = nsi_store.deprecate_entry("a2", now=later(2))
    assert deprecated.entry.entry_kind is NsiEntryKind.AGENT
    assert deprecated.entry.status is NsiStatus.DEPRECATED
    # the v1 snapshot still shows the original name/status/kind
    v1 = nsi_store.get_entry_at_version("a1", 1)
    assert v1 is not None and v1.canonical_name == "agent-one"
    assert v1.entry_kind is NsiEntryKind.AGENT
    current = nsi_store.list_current_entries()
    kinds = {item.entry_id: item.entry_kind for item in current}
    assert kinds == {
        "misc": NsiEntryKind.GROUP,
        "general": NsiEntryKind.GROUP,
        "a1": NsiEntryKind.AGENT,
        "a2": NsiEntryKind.AGENT,
    }


def test_merge_requires_same_kind(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    # agent -> agent is fine (chains allowed)
    merged = nsi_store.merge_entries("a1", "a2", now=later(1))
    assert merged.entry.entry_kind is NsiEntryKind.AGENT
    assert merged.entry.merged_into_id == "a2"
    # group -> group is fine
    group_merged = nsi_store.merge_entries("general", "misc", now=later(2))
    assert group_merged.entry.entry_kind is NsiEntryKind.GROUP
    # cross-kind merges are rejected in both directions and publish nothing
    version_before = nsi_store.current_version()
    with pytest.raises(NsiKindMismatchError, match="kinds must match"):
        nsi_store.merge_entries("a2", "general", now=later(3))
    with pytest.raises(NsiKindMismatchError, match="kinds must match"):
        nsi_store.merge_entries("general", "a2", now=later(3))
    assert nsi_store.current_version() == version_before
    # the failed merges did not change anything
    a2 = nsi_store.get_current_entry("a2")
    assert a2 is not None and a2.status is NsiStatus.ACTIVE


def test_split_requires_same_kind(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    nsi_store.add_entry("agent-three", entry_id="a3", entry_kind=NsiEntryKind.AGENT, now=later(1))
    split = nsi_store.split_entry("a1", ["a2", "a3"], now=later(2))
    assert split.entry.entry_kind is NsiEntryKind.AGENT
    assert split.entry.split_into_ids == ("a2", "a3")
    version_before = nsi_store.current_version()
    with pytest.raises(NsiKindMismatchError, match="kinds must match"):
        nsi_store.split_entry("a2", ["general"], now=later(3))
    with pytest.raises(NsiKindMismatchError, match="kinds must match"):
        nsi_store.split_entry("general", ["misc", "a2"], now=later(3))
    assert nsi_store.current_version() == version_before


# --- resolver ----------------------------------------------------------------------------


def test_resolver_works_for_agents_like_for_groups(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    nsi_store.merge_entries("a1", "a2", now=later(1))  # v2
    resolver = NsiResolver(nsi_store)

    resolved = resolver.resolve(1, "a1")
    assert resolved.entry_id == "a2"
    assert resolved.entry_kind is NsiEntryKind.AGENT
    assert resolved.status is NsiStatus.ACTIVE
    assert not resolved.dangling and not resolved.fallback_used
    assert resolved.nsi_version == 1
    assert [(hop.from_id, hop.to_id, hop.reason) for hop in resolved.redirect_chain] == [
        ("a1", "a2", "merged")
    ]
    # agents take the same misc fallback when their anchor is unknown
    fallback = resolver.resolve(999, "a1")
    assert fallback.entry_id == "misc"
    assert fallback.entry_kind is NsiEntryKind.GROUP
    assert fallback.dangling is True and fallback.fallback_used is True


def test_resolve_for_assignment_expected_kind(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    nsi_store.merge_entries("a1", "a2", now=later(1))
    resolver = NsiResolver(nsi_store)

    agent = resolver.resolve_for_assignment("a1", expected_kind=NsiEntryKind.AGENT)
    assert agent.entry_id == "a2" and agent.entry_kind is NsiEntryKind.AGENT
    group = resolver.resolve_for_assignment("misc")  # default expected_kind=GROUP
    assert group.entry_id == "misc" and group.entry_kind is NsiEntryKind.GROUP

    # agent used as a capsule group -> kind mismatch (default GROUP)
    with pytest.raises(NsiKindMismatchError, match="group was expected"):
        resolver.resolve_for_assignment("a1")
    # group used as an agent -> kind mismatch
    with pytest.raises(NsiKindMismatchError, match="agent was expected"):
        resolver.resolve_for_assignment("general", expected_kind=NsiEntryKind.AGENT)
    # kind mismatch is not a resolution failure
    assert not issubclass(NsiKindMismatchError, NsiResolutionError)
    # a new agent can be added later; the merged agent chain still resolves
    nsi_store.add_entry("agent-three", entry_id="a3", entry_kind=NsiEntryKind.AGENT, now=later(2))
    assert resolver.resolve_for_assignment("a1", expected_kind=NsiEntryKind.AGENT).entry_id == "a2"


def test_resolve_for_assignment_kind_checked_only_after_active(nsi_store: NsiStore) -> None:
    _seed(nsi_store)
    nsi_store.deprecate_entry("a1", now=later(1))
    resolver = NsiResolver(nsi_store)
    # deprecated agent: resolution error wins over kind check
    with pytest.raises(NsiResolutionError, match="deprecated"):
        resolver.resolve_for_assignment("a1", expected_kind=NsiEntryKind.AGENT)
    with pytest.raises(NsiResolutionError, match="deprecated"):
        resolver.resolve_for_assignment("a1")  # even though expected kind is also wrong


# --- migration: Phase 2 NSI table without entry_kind -------------------------------------

_PHASE2_NSI_SCHEMA = """
CREATE TABLE nsi_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    comment    TEXT NOT NULL DEFAULT ''
);
CREATE TABLE nsi_entries_versioned (
    version_id     INTEGER NOT NULL REFERENCES nsi_versions(version_id),
    entry_id       TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    aliases        TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('active', 'deprecated', 'merged', 'split')),
    merged_into_id TEXT,
    split_into_ids TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (version_id, entry_id)
);
"""


def test_phase2_nsi_table_is_migrated_to_entry_kind(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_PHASE2_NSI_SCHEMA)
        conn.execute(
            "INSERT INTO nsi_versions (version_id, created_at, comment) VALUES (1, ?, 'v1')",
            (T0.isoformat(),),
        )
        for entry_id, name in (("misc", "misc"), ("general", "general")):
            conn.execute(
                "INSERT INTO nsi_entries_versioned (version_id, entry_id, canonical_name, "
                "aliases, status, merged_into_id, split_into_ids, created_at) "
                "VALUES (1, ?, ?, '[]', 'active', NULL, '[]', ?)",
                (entry_id, name, T0.isoformat()),
            )
        conn.commit()
    finally:
        conn.close()

    with SqliteIndex(db_path) as index:
        pragma = index.connection.execute("PRAGMA table_info(nsi_entries_versioned)")
        columns = {row["name"] for row in pragma}
        assert "entry_kind" in columns
        with NsiStore(index) as store:
            entries = store.list_current_entries()
            assert [(item.entry_id, item.entry_kind) for item in entries] == [
                ("general", NsiEntryKind.GROUP),
                ("misc", NsiEntryKind.GROUP),
            ]
            assert store.current_version() == 1
            # new versions can contain agents; the old snapshot stays all-group
            added = store.add_entry(
                "code-agent", entry_id="code-agent", entry_kind=NsiEntryKind.AGENT, now=later(1)
            )
            assert added.version_id == 2
            assert [item.entry.entry_id for item in store.list_agents_at_version(1)] == []
            assert [item.entry.entry_id for item in store.list_agents_at_version(2)] == [
                "code-agent"
            ]
            assert [item.entry.entry_id for item in store.list_groups_at_version(2)] == [
                "general",
                "misc",
            ]
    # migration is idempotent: reopening keeps the data
    with SqliteIndex(db_path) as index, NsiStore(index) as store:
        assert store.current_version() == 2
        agent = store.get_entry_at_version("code-agent", 2)
        assert agent is not None and agent.entry_kind is NsiEntryKind.AGENT
