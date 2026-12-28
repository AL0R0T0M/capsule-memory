"""Tests for the append-only versioned NSI store (full-snapshot-per-version model)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from capsule_memory.nsi.models import (
    NsiConflictError,
    NsiEntry,
    NsiEntryNotFoundError,
    NsiNotSeededError,
    NsiStatus,
    NsiVersion,
)
from capsule_memory.nsi.store import NsiStore

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def later(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def make_entries() -> list[NsiEntry]:
    return [
        NsiEntry("misc", "misc", ("разное",), created_at=T0),
        NsiEntry("general", "general", (), created_at=T0),
    ]


def test_empty_database_state(nsi_store: NsiStore) -> None:
    assert nsi_store.current_version() is None
    assert nsi_store.count_versions() == 0
    assert nsi_store.list_versions() == []
    assert nsi_store.get_version(1) is None
    assert nsi_store.get_entry_at_version("misc", 1) is None
    assert nsi_store.list_entries_at_version(1) == []
    assert nsi_store.get_current_entry("misc") is None
    assert nsi_store.list_current_entries() == []
    assert nsi_store.db is not None
    with pytest.raises(NsiNotSeededError, match="seed_nsi"):
        nsi_store.add_entry("борщ")
    with pytest.raises(NsiNotSeededError):
        nsi_store.rename_entry("misc", "другое")
    with pytest.raises(NsiNotSeededError):
        nsi_store.merge_entries("misc", "general")
    with pytest.raises(NsiNotSeededError):
        nsi_store.split_entry("misc", ["general"])
    with pytest.raises(NsiNotSeededError):
        nsi_store.deprecate_entry("misc")


def test_create_initial_version(nsi_store: NsiStore) -> None:
    version = nsi_store.create_initial_version(make_entries(), comment="init", now=T0)
    assert version == NsiVersion(version_id=1, created_at=T0, comment="init")
    assert nsi_store.current_version() == 1
    assert nsi_store.count_versions() == 1
    assert nsi_store.get_version(1) == version
    assert nsi_store.list_versions() == [version]

    entries = nsi_store.list_entries_at_version(1)
    assert [item.entry_id for item in entries] == ["general", "misc"]  # ordered by entry_id
    assert entries[1].entry.aliases == ("разное",)
    assert entries[0].entry.created_at == T0
    assert nsi_store.get_entry_at_version("general", 1) == entries[0]
    assert nsi_store.get_current_entry("misc") == entries[1]
    assert nsi_store.list_current_entries() == entries

    with pytest.raises(NsiConflictError, match="already has versions"):
        nsi_store.create_initial_version(make_entries(), now=later(1))


def test_initial_version_validates_snapshot(nsi_store: NsiStore) -> None:
    with pytest.raises(NsiConflictError, match="duplicate entry_id"):
        nsi_store.create_initial_version(
            [
                NsiEntry("a", "alpha", created_at=T0),
                NsiEntry("a", "beta", created_at=T0),
            ],
            now=T0,
        )
    with pytest.raises(NsiConflictError, match="duplicate canonical_name"):
        nsi_store.create_initial_version(
            [
                NsiEntry("a", "Alpha", created_at=T0),
                NsiEntry("b", "alpha", created_at=T0),
            ],
            now=T0,
        )
    with pytest.raises(ValueError, match="comment"):
        nsi_store.create_initial_version(
            [NsiEntry("a", "alpha", created_at=T0)], comment=5, now=T0  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        nsi_store.create_initial_version(
            [NsiEntry("a", "alpha", created_at=T0)], now=datetime(2026, 1, 1)
        )
    assert nsi_store.current_version() is None  # nothing was published


def test_entries_without_created_at_are_stamped(nsi_store: NsiStore) -> None:
    entries = [NsiEntry("misc", "misc"), NsiEntry("x", "x", created_at=T0)]
    nsi_store.create_initial_version(entries, now=later(5))
    misc = nsi_store.get_entry_at_version("misc", 1)
    x = nsi_store.get_entry_at_version("x", 1)
    assert misc is not None and misc.entry.created_at == later(5)
    assert x is not None and x.entry.created_at == T0


def test_add_entry_publishes_new_snapshot_and_keeps_old_version(
    nsi_store: NsiStore,
) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    v2 = nsi_store.add_entry(
        "борщ", aliases=["борщ украинский", "borscht"], entry_id="borsch", now=later(10)
    )
    assert v2.version_id == 2
    assert v2.entry.entry_id == "borsch"
    assert v2.entry.canonical_name == "борщ"
    assert v2.entry.aliases == ("борщ украинский", "borscht")
    assert v2.entry.status is NsiStatus.ACTIVE
    assert v2.entry.created_at == later(10)
    assert nsi_store.current_version() == 2
    assert nsi_store.get_version(2) == NsiVersion(2, later(10), "add borsch")

    # v1 is an untouched historical snapshot without the new entry
    assert [item.entry_id for item in nsi_store.list_entries_at_version(1)] == [
        "general",
        "misc",
    ]
    assert nsi_store.get_entry_at_version("borsch", 1) is None
    # v2 is a full snapshot: old entries are copied and keep their created_at
    v2_entries = {item.entry_id: item.entry for item in nsi_store.list_entries_at_version(2)}
    assert set(v2_entries) == {"general", "misc", "borsch"}
    assert v2_entries["misc"].created_at == T0
    assert v2_entries["misc"].aliases == ("разное",)
    assert v2_entries["general"].created_at == T0


def test_add_entry_generates_uuid7_id_by_default(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    added = nsi_store.add_entry("новое", now=later(1))
    assert added.entry.entry_id != ""
    assert added.entry.entry_id not in {"misc", "general"}
    assert len(added.entry.entry_id) == 36  # canonical UUID string
    assert added.entry.aliases == ()


def test_add_entry_conflicts(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    with pytest.raises(NsiConflictError, match="entry_id already exists"):
        nsi_store.add_entry("другое", entry_id="misc", now=later(1))
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        nsi_store.add_entry("MISC", now=later(1))
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        nsi_store.add_entry("General", now=later(1))
    with pytest.raises(ValueError, match="canonical_name"):
        nsi_store.add_entry(" ", now=later(1))
    with pytest.raises(ValueError, match="aliases"):
        nsi_store.add_entry("ok", aliases=[""], now=later(1))
    assert nsi_store.current_version() == 1  # failed mutations publish nothing


def test_rename_entry_keeps_entry_id_and_history(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    nsi_store.add_entry("борщ", aliases=["суп"], entry_id="borsch", now=later(1))
    renamed = nsi_store.rename_entry("borsch", "борщ красный", now=later(2))
    assert renamed.version_id == 3
    assert renamed.entry.entry_id == "borsch"
    assert renamed.entry.canonical_name == "борщ красный"
    assert renamed.entry.aliases == ("суп",)
    assert renamed.entry.created_at == later(1)  # first creation time preserved

    old = nsi_store.get_entry_at_version("borsch", 2)
    assert old is not None and old.canonical_name == "борщ"
    current = nsi_store.get_current_entry("borsch")
    assert current is not None and current.canonical_name == "борщ красный"

    # renaming to the same name is a no-op (no new version)
    same = nsi_store.rename_entry("borsch", "борщ красный", now=later(3))
    assert same.version_id == 3
    assert nsi_store.current_version() == 3

    # renaming onto another entry's name is a conflict
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        nsi_store.rename_entry("borsch", "general", now=later(4))
    with pytest.raises(NsiEntryNotFoundError, match="nope"):
        nsi_store.rename_entry("nope", "имя", now=later(4))
    with pytest.raises(ValueError, match="canonical_name"):
        nsi_store.rename_entry("borsch", "  ", now=later(4))
    assert nsi_store.current_version() == 3


def test_merge_entries_chain_and_split_reset(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    nsi_store.add_entry("борщ", entry_id="a", now=later(1))
    nsi_store.add_entry("суп", entry_id="b", now=later(2))
    nsi_store.add_entry("первые блюда", entry_id="c", now=later(3))

    first = nsi_store.merge_entries("a", "b", now=later(4))
    assert first.entry.status is NsiStatus.MERGED
    assert first.entry.merged_into_id == "b"
    assert first.entry.canonical_name == "борщ"  # name is not changed by merge
    assert first.entry.created_at == later(1)
    second = nsi_store.merge_entries("b", "c", now=later(5))
    assert second.entry.merged_into_id == "c"
    assert nsi_store.current_version() == 6
    # earlier snapshots still show the pre-merge state:
    # v4 = a,b,c active; v5 = a merged into b; v6 = b merged into c
    a_at_v4 = nsi_store.get_entry_at_version("a", 4)
    assert a_at_v4 is not None and a_at_v4.status is NsiStatus.ACTIVE
    a_at_v5 = nsi_store.get_entry_at_version("a", 5)
    assert a_at_v5 is not None and a_at_v5.status is NsiStatus.MERGED
    b_at_v5 = nsi_store.get_entry_at_version("b", 5)
    assert b_at_v5 is not None and b_at_v5.status is NsiStatus.ACTIVE
    b_at_v6 = nsi_store.get_entry_at_version("b", 6)
    assert b_at_v6 is not None and b_at_v6.entry.merged_into_id == "c"

    # merging a split entry replaces its split targets (split = v7, re-merge = v8)
    split_c = nsi_store.split_entry("c", ["a", "b"], now=later(6))
    assert split_c.version_id == 7
    remerged = nsi_store.merge_entries("c", "general", now=later(7))
    assert remerged.version_id == 8
    assert remerged.entry.status is NsiStatus.MERGED
    assert remerged.entry.merged_into_id == "general"
    assert remerged.entry.split_into_ids == ()
    c_at_v7 = nsi_store.get_entry_at_version("c", 7)
    assert c_at_v7 is not None and c_at_v7.entry.split_into_ids == ("a", "b")
    c_now = nsi_store.get_current_entry("c")
    assert c_now is not None and c_now.entry.split_into_ids == ()

    with pytest.raises(ValueError, match="itself"):
        nsi_store.merge_entries("a", "a", now=later(8))
    with pytest.raises(NsiEntryNotFoundError, match="missing"):
        nsi_store.merge_entries("missing", "a", now=later(8))
    with pytest.raises(NsiEntryNotFoundError, match="missing"):
        nsi_store.merge_entries("a", "missing", now=later(8))


def test_split_and_deprecate(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    nsi_store.add_entry("борщ", entry_id="a", now=later(1))
    nsi_store.add_entry("красный борщ", entry_id="b", now=later(2))
    nsi_store.add_entry("зелёный борщ", entry_id="c", now=later(3))

    split = nsi_store.split_entry("a", ["b", "c"], now=later(4))
    assert split.entry.status is NsiStatus.SPLIT
    assert split.entry.split_into_ids == ("b", "c")
    assert split.entry.merged_into_id is None
    stored = nsi_store.get_current_entry("a")
    assert stored is not None and stored.entry.split_into_ids == ("b", "c")

    deprecated = nsi_store.deprecate_entry("b", now=later(5))
    assert deprecated.entry.status is NsiStatus.DEPRECATED
    assert deprecated.entry.merged_into_id is None
    assert deprecated.entry.split_into_ids == ()
    assert nsi_store.get_current_entry("b").entry.status is NsiStatus.DEPRECATED  # type: ignore[union-attr]

    with pytest.raises(NsiEntryNotFoundError):
        nsi_store.split_entry("missing", ["b"], now=later(6))
    with pytest.raises(NsiEntryNotFoundError, match="ghost"):
        nsi_store.split_entry("a", ["b", "ghost"], now=later(6))
    with pytest.raises(ValueError, match="itself"):
        nsi_store.split_entry("a", ["a"], now=later(6))
    with pytest.raises(ValueError, match="split_into_ids"):
        nsi_store.split_entry("a", [], now=later(6))
    with pytest.raises(NsiEntryNotFoundError):
        nsi_store.deprecate_entry("missing", now=later(6))
    assert nsi_store.current_version() == 6


def test_add_entries_batch(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    batch = [
        NsiEntry("a", "alpha"),
        NsiEntry("b", "beta"),
    ]
    version = nsi_store.add_entries(batch, now=later(1))
    assert version.version_id == 2
    assert version.comment == "add entries"
    entries = nsi_store.list_entries_at_version(2)
    assert [item.entry_id for item in entries] == ["a", "b", "general", "misc"]
    assert all(item.entry.created_at == later(1) for item in entries[:2])

    with pytest.raises(NsiConflictError, match="entry_id already exists"):
        nsi_store.add_entries([NsiEntry("a", "alpha2", created_at=T0)], now=later(2))
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        nsi_store.add_entries([NsiEntry("x", "Beta", created_at=T0)], now=later(2))
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        nsi_store.add_entries(
            [NsiEntry("x", "same", created_at=T0), NsiEntry("y", "same", created_at=T0)],
            now=later(2),
        )
    assert nsi_store.current_version() == 2


def test_versions_are_append_only(nsi_store: NsiStore) -> None:
    nsi_store.create_initial_version(make_entries(), now=T0)
    snapshots: dict[int, list[tuple[object, ...]]] = {}

    def capture() -> None:
        conn = nsi_store.db.connection
        snapshots.clear()
        rows = conn.execute(
            "SELECT * FROM nsi_entries_versioned ORDER BY version_id, entry_id"
        ).fetchall()
        for row in rows:
            snapshots.setdefault(int(row["version_id"]), []).append(tuple(row))

    capture()
    nsi_store.add_entry("a", entry_id="a", now=later(1))
    capture()
    nsi_store.rename_entry("a", "alpha", now=later(2))
    capture()
    nsi_store.merge_entries("a", "general", now=later(3))
    capture()
    nsi_store.deprecate_entry("general", now=later(4))
    capture()

    conn = nsi_store.db.connection
    assert nsi_store.count_versions() == 5
    for version_id, rows in snapshots.items():
        stored = [
            tuple(row)
            for row in conn.execute(
                "SELECT * FROM nsi_entries_versioned WHERE version_id = ? ORDER BY entry_id",
                (version_id,),
            )
        ]
        assert stored == rows, f"version {version_id} was modified"
    # v1 has the 2 seed entries; v2..v5 are full snapshots with 2 seed + 1 added entry
    assert sorted(snapshots) == [1, 2, 3, 4, 5]
    assert len(snapshots[1]) == 2
    assert all(len(snapshots[vid]) == 3 for vid in (2, 3, 4, 5))
    versions = nsi_store.list_versions()
    assert [v.version_id for v in versions] == [1, 2, 3, 4, 5]
    assert [v.comment for v in versions] == [
        "",
        "add a",
        "rename a -> alpha",
        "merge a -> general",
        "deprecate general",
    ]


def test_persistence_across_reopen(tmp_path) -> None:
    db_path = tmp_path / "index.db"
    with NsiStore.open(db_path) as store:
        store.create_initial_version(make_entries(), now=T0)
        store.add_entry("борщ", entry_id="borsch", now=later(1))
    with NsiStore.open(db_path) as store:
        assert store.current_version() == 2
        current = store.get_current_entry("borsch")
        assert current is not None and current.canonical_name == "борщ"
        assert current.version_id == 2


def test_unknown_version_lookups(nsi_store: NsiStore) -> None:
    assert nsi_store.get_version(-1) is None
    assert nsi_store.get_version(999) is None
    assert nsi_store.get_entry_at_version("misc", 999) is None
    assert nsi_store.list_entries_at_version(999) == []
