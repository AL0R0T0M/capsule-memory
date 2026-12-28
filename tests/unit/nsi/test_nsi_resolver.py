"""Tests for NsiResolver: anchor check, redirect chains, terminals, fallback and audit logs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from capsule_memory.core.capsule import uuid7
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import (
    NsiEntry,
    NsiEntryNotFoundError,
    NsiNotSeededError,
    NsiResolutionError,
    NsiStatus,
    RedirectHop,
    ResolvedGroup,
)
from capsule_memory.nsi.resolver import NsiResolver
from capsule_memory.nsi.store import NsiStore

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _seed_simple(store: NsiStore) -> int:
    """Version 1: misc + general + a (борщ)."""
    entries = [
        NsiEntry("misc", "misc", ("разное",), created_at=T0),
        NsiEntry("general", "general", created_at=T0),
        NsiEntry("a", "борщ", ("borscht",), created_at=T0),
    ]
    store.create_initial_version(entries, comment="test base", now=T0)
    return 1


def _inject_version(
    store: NsiStore, rows: list[dict[str, object]], comment: str = "injected"
) -> int:
    """White-box: append a raw snapshot version (simulates DB drift / corrupted state)."""
    moment = T0 + timedelta(days=100)
    with store.db.transaction():
        conn = store.db.connection
        cursor = conn.execute(
            "INSERT INTO nsi_versions (created_at, comment) VALUES (?, ?)",
            (moment.isoformat(), comment),
        )
        version_id = int(cursor.lastrowid or 0)
        for row in rows:
            conn.execute(
                "INSERT INTO nsi_entries_versioned (version_id, entry_id, canonical_name, "
                "aliases, status, merged_into_id, split_into_ids, created_at) "
                "VALUES (?, ?, ?, '[]', ?, ?, '[]', ?)",
                (
                    version_id,
                    row["entry_id"],
                    row.get("canonical_name", row["entry_id"]),
                    row["status"],
                    row.get("merged_into_id"),
                    moment.isoformat(),
                ),
            )
    return version_id


# --- plain resolution -------------------------------------------------------------------


def test_resolve_active_entry(seeded_store: NsiStore, fixed_now: datetime) -> None:
    resolver = NsiResolver(seeded_store)
    assert resolver.default_group_id == "misc"
    result = resolver.resolve(1, "general")
    assert result == ResolvedGroup(
        entry_id="general",
        canonical_name="general",
        status=NsiStatus.ACTIVE,
        dangling=False,
        redirect_chain=(),
        fallback_used=False,
        origin_entry_id="general",
        nsi_version=1,
    )
    assert result.is_active is True
    # aliases do not affect resolution; entry_id is what the IN_GROUP edge stores
    assert resolver.resolve(1, "code").canonical_name == "code"


def test_resolve_merged_chain_uses_current_version(
    nsi_store: NsiStore, fixed_now: datetime
) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.add_entry("первые блюда", entry_id="c", now=T0 + timedelta(seconds=2))
    # capsule created at v1 points at "a" (which is active at v1)
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=3))
    nsi_store.merge_entries("b", "c", now=T0 + timedelta(seconds=4))
    resolver = NsiResolver(nsi_store)

    # following redirects through the current version: a -> b -> c (active)
    result = resolver.resolve(1, "a")
    assert result.entry_id == "c"
    assert result.canonical_name == "первые блюда"
    assert result.status is NsiStatus.ACTIVE
    assert result.dangling is False
    assert result.fallback_used is False
    assert result.origin_entry_id == "a"
    assert result.nsi_version == 1
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", "c", "merged"),
    )
    # resolving with the current version as the anchor yields the same group; only the
    # anchor version recorded in the result differs
    current = nsi_store.current_version()
    assert current is not None
    from_current = resolver.resolve(current, "a")
    assert from_current.entry_id == result.entry_id
    assert from_current.redirect_chain == result.redirect_chain
    assert from_current.nsi_version == current


def test_resolve_multi_hop_chain_of_exactly_max_hops_is_allowed(
    nsi_store: NsiStore,
) -> None:
    _seed_simple(nsi_store)
    # e0 -> e1 -> ... -> e32: 32 merged hops, resolver default max_hops=32
    ids = [f"e{i}" for i in range(33)]
    for index, entry_id in enumerate(ids):
        nsi_store.add_entry(f"entry {index}", entry_id=entry_id, now=T0 + timedelta(seconds=index))
    for index in range(32):
        nsi_store.merge_entries(ids[index], ids[index + 1], now=T0 + timedelta(seconds=100 + index))
    resolver = NsiResolver(nsi_store)
    result = resolver.resolve(nsi_store.current_version(), "e0")
    assert result.entry_id == "e32"
    assert result.status is NsiStatus.ACTIVE
    assert not result.dangling and not result.fallback_used
    assert len(result.redirect_chain) == 32
    assert result.redirect_chain[0] == RedirectHop("e0", "e1", "merged")
    assert result.redirect_chain[-1] == RedirectHop("e31", "e32", "merged")


# --- terminals: split / deprecated ------------------------------------------------------


def test_split_is_terminal_and_never_chosen_automatically(
    nsi_store: NsiStore, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    _seed_simple(nsi_store)
    nsi_store.add_entry("красный борщ", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.add_entry("зелёный борщ", entry_id="c", now=T0 + timedelta(seconds=2))
    nsi_store.split_entry("a", ["b", "c"], now=T0 + timedelta(seconds=3))
    capsys.readouterr()

    result = NsiResolver(nsi_store).resolve(1, "a")
    assert result.entry_id == "a"
    assert result.status is NsiStatus.SPLIT
    assert result.split_into_ids == ("b", "c")
    assert result.dangling is False
    assert result.fallback_used is False
    assert result.redirect_chain == (RedirectHop("a", None, "split"),)
    assert result.is_active is False
    out = capsys.readouterr().out
    assert '"event": "nsi_split_resolved"' in out
    assert '"split_into_ids": ["b", "c"]' in out


def test_merged_into_split_entry_resolves_to_split(
    nsi_store: NsiStore, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    _seed_simple(nsi_store)
    nsi_store.add_entry("красный борщ", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.add_entry("зелёный борщ", entry_id="c", now=T0 + timedelta(seconds=2))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=3))
    nsi_store.split_entry("b", ["c", "general"], now=T0 + timedelta(seconds=4))
    capsys.readouterr()

    result = NsiResolver(nsi_store).resolve(1, "a")
    assert result.entry_id == "b"
    assert result.status is NsiStatus.SPLIT
    assert result.split_into_ids == ("c", "general")
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", None, "split"),
    )
    assert result.dangling is False
    assert '"event": "nsi_split_resolved"' in capsys.readouterr().out


def test_deprecated_is_terminal(nsi_store: NsiStore, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    _seed_simple(nsi_store)
    nsi_store.merge_entries("a", "general", now=T0 + timedelta(seconds=1))
    nsi_store.deprecate_entry("general", now=T0 + timedelta(seconds=2))
    capsys.readouterr()

    result = NsiResolver(nsi_store).resolve(1, "a")
    assert result.entry_id == "general"
    assert result.canonical_name == "general"
    assert result.status is NsiStatus.DEPRECATED
    assert result.dangling is False
    assert result.redirect_chain == (
        RedirectHop("a", "general", "merged"),
        RedirectHop("general", None, "deprecated"),
    )
    out = capsys.readouterr().out
    assert '"event": "nsi_deprecated_resolved"' in out


def test_audit_log_for_successful_redirect_chain(nsi_store: NsiStore, capsys) -> None:
    configure_logging(level="INFO", json=True)
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=2))
    capsys.readouterr()

    NsiResolver(nsi_store).resolve(1, "a")
    out = capsys.readouterr().out
    assert '"event": "nsi_redirect_resolved"' in out
    assert '"origin_entry_id": "a"' in out
    assert '"resolved_entry_id": "b"' in out
    assert '"hops": 1' in out


# --- fallback to misc -------------------------------------------------------------------


def _assert_misc_fallback(result: ResolvedGroup, origin: str | None, version: int | None) -> None:
    assert result.entry_id == "misc"
    assert result.canonical_name == "misc"
    assert result.status is NsiStatus.ACTIVE
    assert result.dangling is True
    assert result.fallback_used is True
    assert result.origin_entry_id == origin
    assert result.nsi_version == version
    assert result.is_active is False


def test_fallback_for_phase1_string_version(seeded_store: NsiStore, capsys) -> None:
    configure_logging(level="INFO", json=True)
    capsys.readouterr()
    result = NsiResolver(seeded_store).resolve("nsi-0.1", "general")
    _assert_misc_fallback(result, origin="general", version=None)
    out = capsys.readouterr().out
    assert '"event": "nsi_resolution_broken"' in out
    assert '"reason": "unknown_nsi_version"' in out
    assert '"event": "nsi_fallback_misc"' in out


def test_fallback_for_unknown_int_version(seeded_store: NsiStore) -> None:
    result = NsiResolver(seeded_store).resolve(999, "general")
    _assert_misc_fallback(result, origin="general", version=None)


def test_fallback_when_entry_missing_at_capsule_version(seeded_store: NsiStore) -> None:
    # "later" exists only from version 2; a capsule anchored at v1 cannot reference it
    seeded_store.add_entry("суп", entry_id="later", now=T0 + timedelta(seconds=1))
    result = NsiResolver(seeded_store).resolve(1, "later")
    _assert_misc_fallback(result, origin="later", version=1)
    # the same reference anchored at v2 resolves normally
    ok = NsiResolver(seeded_store).resolve(2, "later")
    assert ok.entry_id == "later" and ok.is_active


def test_fallback_when_entry_missing_at_all(seeded_store: NsiStore) -> None:
    result = NsiResolver(seeded_store).resolve(1, "does-not-exist")
    _assert_misc_fallback(result, origin="does-not-exist", version=1)


def test_fallback_without_group_reference(seeded_store: NsiStore) -> None:
    result = NsiResolver(seeded_store).resolve(1, None)
    _assert_misc_fallback(result, origin=None, version=1)
    result_none = NsiResolver(seeded_store).resolve(None, None)
    _assert_misc_fallback(result_none, origin=None, version=None)


def test_fallback_with_bool_version_is_treated_as_unknown(seeded_store: NsiStore) -> None:
    result = NsiResolver(seeded_store).resolve(True, "general")  # type: ignore[arg-type]
    _assert_misc_fallback(result, origin="general", version=None)


def test_fallback_when_misc_was_merged_into_general(
    seeded_store: NsiStore, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    seeded_store.merge_entries("misc", "general", now=T0 + timedelta(seconds=1))
    capsys.readouterr()
    result = NsiResolver(seeded_store).resolve("nsi-0.1", "x")
    assert result.entry_id == "general"
    assert result.canonical_name == "general"
    assert result.dangling is True and result.fallback_used is True
    assert result.redirect_chain == (RedirectHop("misc", "general", "merged"),)
    out = capsys.readouterr().out
    assert '"event": "nsi_fallback_misc"' in out
    assert '"reason": "unknown_nsi_version"' in out
    assert '"from": "misc", "to": "general"' in out


def test_misc_split_makes_fallback_impossible(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("x", entry_id="x", now=T0 + timedelta(seconds=1))
    nsi_store.split_entry("misc", ["general", "x"], now=T0 + timedelta(seconds=2))
    # valid references still resolve normally
    direct = NsiResolver(nsi_store).resolve(1, "a")
    assert direct.entry_id == "a" and direct.is_active
    # an unresolvable reference needs the misc fallback, but misc is no longer active
    with pytest.raises(NsiResolutionError, match="default group 'misc' is not active"):
        NsiResolver(nsi_store).resolve(1, "ghost")


def test_resolution_error_when_misc_is_missing(nsi_store: NsiStore) -> None:
    # dictionary without the mandatory misc entry (white-box: bypass seed validation)
    nsi_store.create_initial_version([NsiEntry("general", "general", created_at=T0)], now=T0)
    with pytest.raises(NsiResolutionError, match="default group 'misc'"):
        NsiResolver(nsi_store).resolve(1, "ghost")


def test_resolution_error_when_misc_chain_is_broken(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    _inject_version(
        nsi_store,
        [
            {"entry_id": "misc", "status": "merged", "merged_into_id": "ghost"},
            {"entry_id": "general", "status": "active"},
            {"entry_id": "a", "status": "active"},
        ],
    )
    with pytest.raises(NsiResolutionError, match="default group 'misc' is not active"):
        NsiResolver(nsi_store).resolve(1, "ghost")


def test_empty_store_raises_not_seeded(nsi_store: NsiStore) -> None:
    resolver = NsiResolver(nsi_store)
    with pytest.raises(NsiNotSeededError, match="seed_nsi"):
        resolver.resolve(1, "general")
    with pytest.raises(NsiNotSeededError):
        resolver.resolve_for_assignment("general")


# --- broken chains ----------------------------------------------------------------------


def test_cycle_a_b_a_falls_back(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=2))
    nsi_store.merge_entries("b", "a", now=T0 + timedelta(seconds=3))
    result = NsiResolver(nsi_store).resolve(1, "a")
    _assert_misc_fallback(result, origin="a", version=1)
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", "a", "merged"),
    )


def test_cycle_via_injected_snapshot(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    _inject_version(
        nsi_store,
        [
            {"entry_id": "misc", "status": "active"},
            {"entry_id": "a", "status": "merged", "merged_into_id": "b"},
            {"entry_id": "b", "status": "merged", "merged_into_id": "a"},
        ],
    )
    result = NsiResolver(nsi_store).resolve(1, "a")
    assert result.dangling is True and result.entry_id == "misc"
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", "a", "merged"),
    )


def test_self_merged_row_is_rejected_by_model(nsi_store: NsiStore) -> None:
    # A self-merge cannot even be constructed; raw DB drift with such a row would fail
    # loudly on read instead of looping in the resolver.
    _seed_simple(nsi_store)
    _inject_version(
        nsi_store,
        [
            {"entry_id": "misc", "status": "active"},
            {"entry_id": "a", "status": "merged", "merged_into_id": "a"},
        ],
    )
    with pytest.raises(ValueError, match="itself"):
        nsi_store.get_current_entry("a")


def test_chain_longer_than_32_hops_falls_back(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    ids = [f"e{i}" for i in range(34)]
    for index, entry_id in enumerate(ids, start=1):
        nsi_store.add_entry(f"entry {index}", entry_id=entry_id, now=T0 + timedelta(seconds=index))
    for index in range(33):  # e0 -> e1 -> ... -> e33: 33 merged hops
        nsi_store.merge_entries(
            ids[index], ids[index + 1], now=T0 + timedelta(seconds=100 + index)
        )
    resolver = NsiResolver(nsi_store)
    # e1 -> e33 needs 32 hops: allowed
    ok = resolver.resolve(nsi_store.current_version(), "e1")
    assert ok.entry_id == "e33" and ok.is_active and not ok.dangling
    assert len(ok.redirect_chain) == 32
    # e0 -> e33 needs 33 hops: chain_too_long -> fallback
    result = resolver.resolve(nsi_store.current_version(), "e0")
    assert result.entry_id == "misc" and result.dangling and result.fallback_used
    assert len(result.redirect_chain) == 33
    assert result.redirect_chain[-1] == RedirectHop("e32", "e33", "merged")


def test_custom_max_hops(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.add_entry("первые", entry_id="c", now=T0 + timedelta(seconds=2))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=3))
    nsi_store.merge_entries("b", "c", now=T0 + timedelta(seconds=4))
    resolver = NsiResolver(nsi_store, max_hops=1)
    result = resolver.resolve(1, "a")
    assert result.dangling is True and result.entry_id == "misc"
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", "c", "merged"),
    )
    with pytest.raises(ValueError, match="max_hops"):
        NsiResolver(nsi_store, max_hops=0)
    with pytest.raises(ValueError, match="default_group_id"):
        NsiResolver(nsi_store, default_group_id=" ")


def test_merged_into_missing_target_falls_back(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    _inject_version(
        nsi_store,
        [
            {"entry_id": "misc", "status": "active"},
            {"entry_id": "a", "status": "merged", "merged_into_id": "ghost"},
        ],
    )
    result = NsiResolver(nsi_store).resolve(1, "a")
    _assert_misc_fallback(result, origin="a", version=1)
    assert result.redirect_chain == (RedirectHop("a", "ghost", "merged"),)


def test_merged_into_missing_target_in_middle_of_chain(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    _inject_version(
        nsi_store,
        [
            {"entry_id": "misc", "status": "active"},
            {"entry_id": "a", "status": "merged", "merged_into_id": "b"},
            {"entry_id": "b", "status": "merged", "merged_into_id": "ghost"},
        ],
    )
    result = NsiResolver(nsi_store).resolve(1, "a")
    assert result.dangling is True and result.entry_id == "misc"
    assert result.redirect_chain == (
        RedirectHop("a", "b", "merged"),
        RedirectHop("b", "ghost", "merged"),
    )


# --- resolve_for_assignment --------------------------------------------------------------


def test_resolve_for_assignment_follows_merge(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=2))
    resolver = NsiResolver(nsi_store)
    entry = resolver.resolve_for_assignment("a")
    assert entry.entry_id == "b" and entry.status is NsiStatus.ACTIVE
    # active entries are returned as-is
    direct = resolver.resolve_for_assignment("general")
    assert direct.entry_id == "general"
    assert resolver.resolve_for_assignment("misc").entry_id == "misc"


def test_resolve_for_assignment_rejects_unusable_groups(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("красный", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.add_entry("зелёный", entry_id="c", now=T0 + timedelta(seconds=2))
    nsi_store.split_entry("a", ["b", "c"], now=T0 + timedelta(seconds=3))
    nsi_store.deprecate_entry("b", now=T0 + timedelta(seconds=4))
    resolver = NsiResolver(nsi_store)

    with pytest.raises(NsiResolutionError, match="split"):
        resolver.resolve_for_assignment("a")
    with pytest.raises(NsiResolutionError, match="deprecated"):
        resolver.resolve_for_assignment("b")
    with pytest.raises(NsiEntryNotFoundError, match="missing"):
        resolver.resolve_for_assignment("missing")
    for bad in ("", "   ", 5):
        with pytest.raises(NsiResolutionError, match="non-empty string"):
            resolver.resolve_for_assignment(bad)  # type: ignore[arg-type]


def test_resolve_for_assignment_rejects_broken_chain(nsi_store: NsiStore) -> None:
    _seed_simple(nsi_store)
    nsi_store.add_entry("суп", entry_id="b", now=T0 + timedelta(seconds=1))
    nsi_store.merge_entries("a", "b", now=T0 + timedelta(seconds=2))
    nsi_store.merge_entries("b", "a", now=T0 + timedelta(seconds=3))
    with pytest.raises(NsiResolutionError, match="cycle"):
        NsiResolver(nsi_store).resolve_for_assignment("a")


def test_unrelated_ids_do_not_collide_with_capsule_ids() -> None:
    # entry ids are plain strings, capsule ids are UUIDs: entry ids are never parsed as UUID
    capsule_id = uuid7()
    assert str(capsule_id) != "misc"
