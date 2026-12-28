"""Tests for NSI seeding (seed file parsing, idempotency, seed_nsi.py script)."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest

from capsule_memory.nsi.models import (
    NsiConflictError,
    NsiEntry,
    NsiEntryKind,
    NsiEntryNotFoundError,
    NsiSeedError,
)
from capsule_memory.nsi.seed import SeedResult, load_seed_file, seed_nsi
from capsule_memory.nsi.store import NsiStore

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_SEED_PATH = REPO_ROOT / "config" / "nsi_seed.yaml"
SCRIPT_PATH = REPO_ROOT / "scripts" / "seed_nsi.py"


def write_seed(tmp_path: Path, text: str, name: str = "seed.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


BASE_SEED = """
comment: "test seed"
entries:
  - entry_id: misc
    canonical_name: misc
    aliases: [разное]
  - entry_id: general
    canonical_name: general
"""


def test_repo_seed_file_is_valid_and_has_misc() -> None:
    comment, specs = load_seed_file(REPO_SEED_PATH)
    assert comment == "initial NSI seed"
    ids = [spec.entry_id for spec in specs]
    assert ids == ["misc", "general", "code", "math", "code-agent", "math-agent"]
    assert "misc" in ids
    misc = next(spec for spec in specs if spec.entry_id == "misc")
    assert misc.canonical_name == "misc"
    assert "разное" in misc.aliases
    assert all(spec.canonical_name for spec in specs)
    # Phase 3: two agents, everything else is a group
    by_id = {spec.entry_id: spec for spec in specs}
    assert by_id["misc"].entry_kind is NsiEntryKind.GROUP
    assert by_id["code-agent"].entry_kind is NsiEntryKind.AGENT
    assert by_id["math-agent"].entry_kind is NsiEntryKind.AGENT
    assert sum(1 for spec in specs if spec.entry_kind is NsiEntryKind.GROUP) == 4


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "mapping"),
        ("- a\n- b\n", "mapping"),
        ("comment: x\n", "non-empty 'entries'"),
        ("entries: []\n", "non-empty 'entries'"),
        ("entries: not-a-list\n", "non-empty 'entries'"),
        ("entries:\n  - just-a-string\n", "must be a mapping"),
        ("entries:\n  - canonical_name: misc\n", "'entry_id'"),
        ("entries:\n  - entry_id: misc\n", "'canonical_name'"),
        ("entries:\n  - entry_id: ' '\n    canonical_name: misc\n", "'entry_id'"),
        ("entries:\n  - entry_id: a\n    canonical_name: b\n    aliases: nope\n", "'aliases'"),
        (
            "entries:\n  - entry_id: a\n    canonical_name: b\n    aliases: [ok, ' ']\n",
            "'aliases'",
        ),
        (
            "entries:\n  - entry_id: a\n    canonical_name: x\n"
            "  - entry_id: a\n    canonical_name: y\n",
            "duplicate entry_id",
        ),
        (
            "entries:\n  - entry_id: a\n    canonical_name: X\n"
            "  - entry_id: b\n    canonical_name: x\n",
            "duplicate canonical_name",
        ),
        (
            "entries:\n  - entry_id: general\n    canonical_name: general\n",
            "mandatory default group",
        ),
        ("comment: [unclosed\nentries: []\n", "invalid YAML"),
        ("comment: 5\nentries:\n  - entry_id: misc\n    canonical_name: misc\n", "'comment'"),
        (
            "entries:\n  - entry_id: misc\n    canonical_name: misc\n"
            "  - entry_id: a\n    canonical_name: a\n    kind: tool\n",
            "'kind'",
        ),
        (
            "entries:\n  - entry_id: misc\n    canonical_name: misc\n    kind: agent\n",
            "must be a group",
        ),
    ],
)
def test_load_seed_file_rejects_malformed(tmp_path: Path, text: str, message: str) -> None:
    path = write_seed(tmp_path, text)
    with pytest.raises(NsiSeedError, match=message):
        load_seed_file(path)


def test_load_seed_file_missing(tmp_path: Path) -> None:
    with pytest.raises(NsiSeedError, match="cannot read"):
        load_seed_file(tmp_path / "missing.yaml")


def test_first_seed_creates_version_one(nsi_store: NsiStore) -> None:
    result = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0)
    assert isinstance(result, SeedResult)
    assert result.created_version is True
    assert result.version.version_id == 1
    assert result.version.created_at == T0
    assert result.version.comment == "initial NSI seed"
    assert result.added_entry_ids == (
        "misc",
        "general",
        "code",
        "math",
        "code-agent",
        "math-agent",
    )
    assert nsi_store.current_version() == 1
    entries = {item.entry.entry_id: item.entry for item in nsi_store.list_current_entries()}
    assert set(entries) == {"misc", "general", "code", "math", "code-agent", "math-agent"}
    assert entries["misc"].aliases == ("разное", "прочее", "other")
    assert entries["misc"].entry_kind is NsiEntryKind.GROUP
    assert entries["code-agent"].entry_kind is NsiEntryKind.AGENT
    assert entries["math-agent"].entry_kind is NsiEntryKind.AGENT
    assert all(entry.created_at == T0 for entry in entries.values())


def test_seed_is_idempotent(nsi_store: NsiStore) -> None:
    first = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0)
    before = nsi_store.list_entries_at_version(first.version.version_id)
    second = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0 + timedelta(days=1))
    assert second.created_version is False
    assert second.version == first.version
    assert second.added_entry_ids == ()
    assert nsi_store.count_versions() == 1
    assert nsi_store.list_entries_at_version(1) == before


def test_seed_does_not_overwrite_user_changes(nsi_store: NsiStore) -> None:
    seed_nsi(nsi_store, REPO_SEED_PATH, now=T0)
    nsi_store.rename_entry("general", "общее (переименовано)", now=T0 + timedelta(seconds=1))
    nsi_store.merge_entries("code", "math", now=T0 + timedelta(seconds=2))
    version_before = nsi_store.current_version()
    snapshot_before = nsi_store.list_current_entries()

    again = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0 + timedelta(seconds=3))
    assert again.created_version is False
    assert nsi_store.current_version() == version_before
    assert nsi_store.list_current_entries() == snapshot_before
    general = nsi_store.get_current_entry("general")
    assert general is not None and general.canonical_name == "общее (переименовано)"
    code = nsi_store.get_current_entry("code")
    assert code is not None and code.entry.merged_into_id == "math"


def test_seed_adds_only_missing_entry_ids_in_a_new_version(
    nsi_store: NsiStore, tmp_path: Path
) -> None:
    small_seed = write_seed(tmp_path, BASE_SEED)
    first = seed_nsi(nsi_store, small_seed, now=T0)
    assert first.added_entry_ids == ("misc", "general")
    assert nsi_store.count_versions() == 1

    second = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0 + timedelta(seconds=5))
    assert second.created_version is True
    assert second.version.version_id == 2
    assert second.version.comment == "seed: add code, math, code-agent, math-agent"
    assert second.added_entry_ids == ("code", "math", "code-agent", "math-agent")
    assert nsi_store.count_versions() == 2
    # v1 untouched, v2 = old entries + added ones
    assert [item.entry_id for item in nsi_store.list_entries_at_version(1)] == [
        "general",
        "misc",
    ]
    assert [item.entry_id for item in nsi_store.list_entries_at_version(2)] == [
        "code",
        "code-agent",
        "general",
        "math",
        "math-agent",
        "misc",
    ]
    # another run is a no-op again
    third = seed_nsi(nsi_store, REPO_SEED_PATH, now=T0 + timedelta(seconds=6))
    assert third.created_version is False and third.version.version_id == 2


def test_seed_raises_conflict_when_seed_name_is_taken(
    nsi_store: NsiStore, tmp_path: Path
) -> None:
    nsi_store.create_initial_version(
        [NsiEntry("misc", "misc", created_at=T0), NsiEntry("custom-id", "math", created_at=T0)],
        now=T0,
    )
    with pytest.raises(NsiConflictError, match="canonical_name already exists"):
        seed_nsi(nsi_store, REPO_SEED_PATH, now=T0 + timedelta(seconds=1))
    assert nsi_store.current_version() == 1


def test_seed_validates_now(nsi_store: NsiStore) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        seed_nsi(nsi_store, REPO_SEED_PATH, now=datetime(2026, 1, 1))


def test_custom_seed_without_misc_is_rejected(nsi_store: NsiStore, tmp_path: Path) -> None:
    path = write_seed(
        tmp_path, "entries:\n  - entry_id: only\n    canonical_name: only\n"
    )
    with pytest.raises(NsiSeedError, match="misc"):
        seed_nsi(nsi_store, path, now=T0)
    assert nsi_store.current_version() is None


# --- scripts/seed_nsi.py -----------------------------------------------------------------


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_nsi_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_script_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    data_dir = tmp_path / "data"

    assert script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)]) == 0
    first_out = capsys.readouterr().out
    assert "NSI seed applied: version 1" in first_out
    assert "6 entries added: misc, general, code, math, code-agent, math-agent" in first_out

    with NsiStore.open(data_dir / "index.db") as store:
        assert store.current_version() == 1
        assert store.get_current_entry("misc") is not None

    assert script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)]) == 0
    second_out = capsys.readouterr().out
    assert "NSI seed already applied: current version 1, nothing to do" in second_out

    with NsiStore.open(data_dir / "index.db") as store:
        assert store.count_versions() == 1


def test_seed_script_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    code = script.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "--seed",
            str(tmp_path / "missing.yaml"),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "NSI seed failed" in captured.err

    bad_seed = write_seed(tmp_path, "entries: []\n")
    assert script.main(["--data-dir", str(tmp_path / "data"), "--seed", str(bad_seed)]) == 1
    assert "NSI seed failed" in capsys.readouterr().err


def test_seed_script_default_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    monkeypatch.setenv("CAPSULE_MEMORY_DATA_DIR", str(tmp_path / "env-data"))
    monkeypatch.setenv("CAPSULE_MEMORY_NSI_SEED_PATH", str(REPO_SEED_PATH))
    assert script.main([]) == 0
    assert "NSI seed applied: version 1" in capsys.readouterr().out
    assert (tmp_path / "env-data" / "index.db").exists()


def test_nsi_store_missing_entry_error_is_importable() -> None:
    assert issubclass(NsiEntryNotFoundError, Exception)
