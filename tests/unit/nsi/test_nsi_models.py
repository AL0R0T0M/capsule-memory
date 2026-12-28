"""Tests for NSI domain models and errors."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from capsule_memory.nsi.models import (
    DEFAULT_GROUP_ID,
    MAX_REDIRECT_HOPS,
    NsiConflictError,
    NsiEntry,
    NsiEntryNotFoundError,
    NsiEntryVersioned,
    NsiError,
    NsiNotSeededError,
    NsiResolutionError,
    NsiSeedError,
    NsiStatus,
    NsiVersion,
    RedirectHop,
    ResolvedGroup,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def entry(**overrides: object) -> NsiEntry:
    params: dict[str, object] = {
        "entry_id": "a",
        "canonical_name": "alpha",
        "aliases": ("альфа",),
        "status": NsiStatus.ACTIVE,
        "created_at": T0,
    }
    params.update(overrides)
    return NsiEntry(**params)  # type: ignore[arg-type]


def test_error_hierarchy_and_constants() -> None:
    for error in (
        NsiNotSeededError,
        NsiSeedError,
        NsiEntryNotFoundError,
        NsiConflictError,
        NsiResolutionError,
    ):
        assert issubclass(error, NsiError)
    assert DEFAULT_GROUP_ID == "misc"
    assert MAX_REDIRECT_HOPS == 32
    assert {status.value for status in NsiStatus} == {"active", "deprecated", "merged", "split"}


def test_active_and_deprecated_entries() -> None:
    active = entry()
    assert active.aliases == ("альфа",)
    assert active.merged_into_id is None and active.split_into_ids == ()
    assert entry(status=NsiStatus.DEPRECATED, aliases=[]).aliases == ()  # type: ignore[arg-type]
    assert entry(created_at=None).created_at is None


def test_merged_and_split_entries() -> None:
    merged = entry(status=NsiStatus.MERGED, merged_into_id="b")
    assert merged.merged_into_id == "b"
    split = entry(status=NsiStatus.SPLIT, split_into_ids=["b", "c"])
    assert split.split_into_ids == ("b", "c")
    assert split.merged_into_id is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"entry_id": ""}, "entry_id"),
        ({"entry_id": "  "}, "entry_id"),
        ({"canonical_name": ""}, "canonical_name"),
        ({"canonical_name": 5}, "canonical_name"),
        ({"aliases": ["ok", ""]}, "aliases item"),
        ({"aliases": ["a", "a"]}, "duplicates"),
        ({"aliases": "not-a-list"}, "list or tuple"),
        ({"status": "active"}, "status"),
        ({"status": NsiStatus.MERGED}, "merged_into_id"),
        ({"status": NsiStatus.MERGED, "merged_into_id": "a"}, "itself"),
        ({"status": NsiStatus.MERGED, "merged_into_id": "b", "split_into_ids": ["c"]}, "split"),
        ({"status": NsiStatus.SPLIT}, "split_into_ids"),
        ({"status": NsiStatus.SPLIT, "split_into_ids": ["a"]}, "itself"),
        (
            {"status": NsiStatus.SPLIT, "split_into_ids": ["b"], "merged_into_id": "c"},
            "merged_into_id",
        ),
        ({"status": NsiStatus.SPLIT, "split_into_ids": ["b", "b"]}, "duplicates"),
        ({"merged_into_id": "b"}, "merged_into_id"),
        ({"split_into_ids": ["b"]}, "split_into_ids"),
        ({"created_at": datetime(2026, 1, 1)}, "timezone-aware"),
    ],
)
def test_entry_validation(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        entry(**overrides)


def test_version_and_versioned_entry() -> None:
    version = NsiVersion(version_id=1, created_at=T0, comment="init")
    assert version.comment == "init"
    assert NsiVersion(version_id=1, created_at=T0).comment == ""
    with pytest.raises(ValueError, match="version_id"):
        NsiVersion(version_id=0, created_at=T0)
    with pytest.raises(ValueError, match="version_id"):
        NsiVersion(version_id=True, created_at=T0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        NsiVersion(version_id=1, created_at=datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="comment"):
        NsiVersion(version_id=1, created_at=T0, comment=5)  # type: ignore[arg-type]

    versioned = NsiEntryVersioned(version_id=3, entry=entry())
    assert versioned.entry_id == "a"
    assert versioned.canonical_name == "alpha"
    assert versioned.status is NsiStatus.ACTIVE
    with pytest.raises(ValueError, match="version_id"):
        NsiEntryVersioned(version_id=0, entry=entry())
    with pytest.raises(ValueError, match="entry"):
        NsiEntryVersioned(version_id=1, entry="nope")  # type: ignore[arg-type]


def test_redirect_hop_validation() -> None:
    merged = RedirectHop(from_id="a", to_id="b", reason="merged")
    assert merged.to_id == "b"
    assert RedirectHop(from_id="a", to_id=None, reason="split").to_id is None
    assert RedirectHop(from_id="a", to_id=None, reason="deprecated").to_id is None
    with pytest.raises(ValueError, match="merged hop requires to_id"):
        RedirectHop(from_id="a", to_id=None, reason="merged")
    with pytest.raises(ValueError, match="must not have to_id"):
        RedirectHop(from_id="a", to_id="b", reason="split")
    with pytest.raises(ValueError, match="must not have to_id"):
        RedirectHop(from_id="a", to_id="b", reason="deprecated")
    with pytest.raises(ValueError, match="from_id"):
        RedirectHop(from_id="", to_id="b", reason="merged")
    with pytest.raises(ValueError, match="reason"):
        RedirectHop(from_id="a", to_id="b", reason=" ")


def test_resolved_group() -> None:
    group = ResolvedGroup(
        entry_id="misc",
        canonical_name="misc",
        status=NsiStatus.ACTIVE,
        dangling=False,
    )
    assert group.is_active is True
    assert group.redirect_chain == () and group.fallback_used is False
    assert group.origin_entry_id is None and group.nsi_version is None
    assert group.split_into_ids == ()

    hop = RedirectHop(from_id="a", to_id="misc", reason="merged")
    fallback = ResolvedGroup(
        entry_id="misc",
        canonical_name="misc",
        status=NsiStatus.ACTIVE,
        dangling=True,
        redirect_chain=(hop,),
        fallback_used=True,
        origin_entry_id="a",
        nsi_version=2,
    )
    assert fallback.is_active is False  # dangling disqualifies
    dangling_active = ResolvedGroup(
        entry_id="misc", canonical_name="misc", status=NsiStatus.ACTIVE, dangling=True
    )
    assert dangling_active.is_active is False
    pending = ResolvedGroup(
        entry_id="a",
        canonical_name="alpha",
        status=NsiStatus.SPLIT,
        dangling=False,
        split_into_ids=["b", "c"],
    )
    assert pending.status is NsiStatus.SPLIT and pending.split_into_ids == ("b", "c")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_id": "", "canonical_name": "x", "status": NsiStatus.ACTIVE, "dangling": False},
        {"entry_id": "x", "canonical_name": "", "status": NsiStatus.ACTIVE, "dangling": False},
        {"entry_id": "x", "canonical_name": "y", "status": "active", "dangling": False},
        {"entry_id": "x", "canonical_name": "y", "status": NsiStatus.ACTIVE, "dangling": 1},
        {
            "entry_id": "x",
            "canonical_name": "y",
            "status": NsiStatus.ACTIVE,
            "dangling": False,
            "redirect_chain": ["not-a-hop"],
        },
        {
            "entry_id": "x",
            "canonical_name": "y",
            "status": NsiStatus.ACTIVE,
            "dangling": False,
            "split_into_ids": [""],
        },
    ],
)
def test_resolved_group_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ResolvedGroup(**kwargs)  # type: ignore[arg-type]
