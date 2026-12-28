"""CLI tests for the root app: ``nsi`` and ``gc`` subcommands, shared helpers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.cli.common import resolve_capsule_id, settings_for, short_capsule
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


@pytest.fixture
def seeded_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir)  # type: ignore[call-arg]
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH)
    return data_dir


def _settings(data_dir: Path) -> Settings:
    return Settings(data_dir=data_dir)  # type: ignore[call-arg]


def _prefix(capsule_id: UUID, *others: UUID) -> str:
    """Shortest prefix of ``capsule_id`` that is not a prefix of any of ``others``."""
    text = str(capsule_id)
    length = 1
    for other in others:
        other_text = str(other)
        common = 0
        limit = min(len(text), len(other_text))
        while common < limit and text[common] == other_text[common]:
            common += 1
        length = max(length, common + 1)
    return text[:length]


def _add_capsule(
    data_dir: Path,
    capsule_factory: Callable[..., Capsule],
    *,
    seq: int = 0,
    nsi_version: int | str = 1,
    group_id: str | None = None,
    provenance_edges: tuple[ProvenanceEdge, ...] = (),
    timestamp: datetime | None = None,
) -> Capsule:
    settings = _settings(data_dir)
    capsule = capsule_factory(
        seq=seq,
        nsi_version=nsi_version,
        provenance_edges=provenance_edges,
        **({"timestamp": timestamp} if timestamp is not None else {}),
    )
    with SqliteIndexRepository.from_settings(settings) as repository:
        repository.create_capsule(capsule, group_id=group_id)
    return capsule


# --- helpers -----------------------------------------------------------------------------


def test_settings_for_and_short_helpers(tmp_path: Path) -> None:
    assert settings_for(tmp_path).data_dir == tmp_path
    default = settings_for(None)
    assert isinstance(default, Settings)
    capsule_id = uuid7()
    assert short_capsule(capsule_id) == str(capsule_id)[:8]


def test_resolve_capsule_id_accepts_full_uuid_and_unique_prefix() -> None:
    first = UUID("0195b7a0-0000-7000-8000-000000000001")
    second = UUID("0195b7a0-1111-7000-8000-000000000002")
    repository = SimpleNamespace(
        list_capsules=lambda: [
            SimpleNamespace(capsule_id=first),
            SimpleNamespace(capsule_id=second),
        ]
    )
    assert resolve_capsule_id(repository, str(first)) == first
    assert resolve_capsule_id(repository, str(first).upper()) == first
    # unique prefixes: "0195b7a0-0" only matches the first, "0195B7A0-1111" only the second
    assert resolve_capsule_id(repository, "0195b7a0-0") == first
    assert resolve_capsule_id(repository, "0195B7A0-1111") == second

    # errors go through fail() -> typer.Exit(1) with a message
    for token in ("ffffffff", "0195b7a0-", "   "):
        with pytest.raises(Exception) as excinfo:  # typer.Exit
            resolve_capsule_id(repository, token)
        assert getattr(excinfo.value, "exit_code", None) == 1


# --- nsi commands ------------------------------------------------------------------------


def test_nsi_list_and_history_empty_database(tmp_path: Path) -> None:
    data_dir = tmp_path / "empty"
    for command in ("list", "history"):
        result = _run("nsi", command, "--data-dir", str(data_dir))
        assert result.exit_code == 1
        assert "seed_nsi.py" in _out(result)


def test_nsi_list_and_history_seeded(seeded_dir: Path) -> None:
    result = _run("nsi", "list", "--data-dir", str(seeded_dir))
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "NSI version 1" in out
    assert "6 entries" in out
    for entry_id in ("misc", "general", "code", "math"):
        assert f"  {entry_id}  [active]  group" in out
    assert "  code-agent  [active]  agent  code-agent" in out
    assert "  math-agent  [active]  agent  math-agent" in out
    assert "aliases: разное, прочее, other" in out

    history = _run("nsi", "history", "--data-dir", str(seeded_dir))
    assert history.exit_code == 0
    history_out = _out(history)
    assert "* v1" in history_out
    assert "6 entries" in history_out
    assert "initial NSI seed" in history_out


def test_nsi_add_rename_merge_list_flow(seeded_dir: Path) -> None:
    add = _run(
        "nsi",
        "add",
        "борщ",
        "--alias",
        "borscht",
        "--alias",
        "свекольный суп",
        "--data-dir",
        str(seeded_dir),
    )
    assert add.exit_code == 0, _out(add)
    add_out = _out(add)
    assert "added " in add_out
    assert "борщ [group] (aliases: borscht, свекольный суп) in NSI version 2" in add_out
    borsch_id = add_out.split("added ", 1)[1].split(":", 1)[0]
    UUID(borsch_id)  # generated UUIDv7 string

    listing = _out(_run("nsi", "list", "--data-dir", str(seeded_dir)))
    assert "NSI version 2" in listing
    assert "7 entries" in listing
    assert f"{borsch_id}  [active]  group  борщ" in listing

    rename = _run("nsi", "rename", borsch_id, "борщ красный", "--data-dir", str(seeded_dir))
    assert rename.exit_code == 0, _out(rename)
    assert f"renamed {borsch_id} -> борщ красный in NSI version 3" in _out(rename)

    merge = _run("nsi", "merge", borsch_id, "general", "--data-dir", str(seeded_dir))
    assert merge.exit_code == 0, _out(merge)
    assert f"merged {borsch_id} -> general in NSI version 4" in _out(merge)
    assert "status of " + borsch_id + " is now merged" in _out(merge)

    listing = _out(_run("nsi", "list", "--data-dir", str(seeded_dir)))
    assert "NSI version 4" in listing
    assert f"{borsch_id}  [merged]  group  борщ красный -> general" in listing
    # the entry id is stable across rename, the canonical name changed
    with NsiStore.open(_settings(seeded_dir).index_db_path) as store:
        current = store.get_current_entry(borsch_id)
        v2 = store.get_entry_at_version(borsch_id, 2)
        assert current is not None and current.entry.canonical_name == "борщ красный"
        assert current.entry.merged_into_id == "general"
        assert v2 is not None and v2.entry.canonical_name == "борщ"

    history = _out(_run("nsi", "history", "--data-dir", str(seeded_dir)))
    assert "* v4" in history
    assert "v2" in history and "add " in history


def test_nsi_add_split_deprecate_commands(seeded_dir: Path) -> None:
    with NsiStore.open(_settings(seeded_dir).index_db_path) as store:
        store.add_entry("красный борщ", entry_id="red_borsch")
        store.add_entry("зелёный борщ", entry_id="green_borsch")
    split = _run(
        "nsi", "split", "general", "red_borsch", "green_borsch", "--data-dir", str(seeded_dir)
    )
    assert split.exit_code == 0, _out(split)
    # v1 seed, v2/v3 added entries, v4 split
    assert "split general -> red_borsch, green_borsch in NSI version 4" in _out(split)

    deprecate = _run("nsi", "deprecate", "code", "--data-dir", str(seeded_dir))
    assert deprecate.exit_code == 0, _out(deprecate)
    assert "deprecated code in NSI version 5 (status: deprecated)" in _out(deprecate)

    listing = _out(_run("nsi", "list", "--data-dir", str(seeded_dir)))
    assert "general  [split]  group  general -> red_borsch, green_borsch" in listing
    assert "code  [deprecated]  group  code" in listing


def test_nsi_command_errors(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    cases = [
        ("nsi", "add", "general", "--data-dir", data_dir),  # duplicate canonical name
        ("nsi", "add", "  ", "--data-dir", data_dir),
        ("nsi", "rename", "ghost", "новое имя", "--data-dir", data_dir),
        ("nsi", "merge", "general", "general", "--data-dir", data_dir),
        ("nsi", "merge", "general", "ghost", "--data-dir", data_dir),
        ("nsi", "split", "general", "ghost", "--data-dir", data_dir),
        ("nsi", "deprecate", "ghost", "--data-dir", data_dir),
    ]
    for args in cases:
        result = _run(*args)
        assert result.exit_code == 1, args
        assert "error:" in _out(result), (args, _out(result))


def test_nsi_add_and_list_with_kind(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    add = _run(
        "nsi",
        "add",
        "review-agent",
        "--kind",
        "agent",
        "--alias",
        "ревьюер",
        "--data-dir",
        data_dir,
    )
    assert add.exit_code == 0, _out(add)
    assert "review-agent [agent] (aliases: ревьюер) in NSI version 2" in _out(add)

    agents = _out(_run("nsi", "list", "--kind", "agent", "--data-dir", data_dir))
    assert "NSI version 2" in agents
    assert "3 entries of kind agent" in agents
    for entry_id in ("code-agent", "math-agent"):
        assert f"  {entry_id}  [active]  agent  {entry_id}" in agents
    # generated UUIDv7 entry_id, canonical name review-agent
    assert "  [active]  agent  review-agent  aliases: ревьюер" in agents
    assert "  misc  " not in agents and "[active]  group" not in agents

    groups = _out(_run("nsi", "list", "--kind", "group", "--data-dir", data_dir))
    assert "4 entries of kind group" in groups
    for entry_id in ("misc", "general", "code", "math"):
        assert f"  {entry_id}  [active]  group  {entry_id}" in groups
    assert "[active]  agent" not in groups

    default_add = _run("nsi", "add", "cooking", "--data-dir", data_dir)
    assert default_add.exit_code == 0, _out(default_add)
    assert "cooking [group]" in _out(default_add)

    bad = _run("nsi", "add", "x", "--kind", "tool", "--data-dir", data_dir)
    assert bad.exit_code == 2  # invalid enum value rejected by the CLI parser


def test_nsi_resolve_command(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _add_capsule(seeded_dir, capsule_factory, seq=0, group_id="general")
    data_dir = str(seeded_dir)

    # resolve before the merge: direct active entry
    direct = _run("nsi", "resolve", str(capsule.capsule_id)[:8], "--data-dir", data_dir)
    assert direct.exit_code == 0, _out(direct)
    out = _out(direct)
    assert f"capsule {capsule.capsule_id}  nsi_version=1  IN_GROUP -> general" in out
    assert (
        "resolved: general (general)  kind=group  status=active  dangling=False  "
        "fallback_used=False"
    ) in out
    assert "redirect chain: —" in out

    # after merging general into math the capsule resolves through the redirect chain
    assert _run("nsi", "merge", "general", "math", "--data-dir", data_dir).exit_code == 0
    merged = _run("nsi", "resolve", str(capsule.capsule_id), "--data-dir", data_dir)
    assert merged.exit_code == 0, _out(merged)
    merged_out = _out(merged)
    assert (
        "resolved: math (math)  kind=group  status=active  dangling=False  "
        "fallback_used=False"
    ) in merged_out
    assert "redirect chain: general -> math (merged)" in merged_out

    # splitting the target is terminal: resolver returns the list and does not choose
    assert (
        _run("nsi", "split", "math", "code", "misc", "--data-dir", data_dir).exit_code == 0
    )
    split = _run("nsi", "resolve", str(capsule.capsule_id), "--data-dir", data_dir)
    assert split.exit_code == 0, _out(split)
    split_out = _out(split)
    assert (
        "resolved: math (math)  kind=group  status=split  dangling=False  "
        "fallback_used=False"
    ) in split_out
    assert "general -> math (merged); math -> ∅ (split)" in split_out
    assert "split into: code, misc" in split_out


def test_nsi_resolve_fallback_for_legacy_capsule_and_errors(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    legacy = _add_capsule(seeded_dir, capsule_factory, seq=0, nsi_version="nsi-0.1")
    data_dir = str(seeded_dir)
    result = _run("nsi", "resolve", str(legacy.capsule_id), "--data-dir", data_dir)
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "nsi_version=nsi-0.1" in out
    assert "IN_GROUP -> misc" in out  # create_capsule writes the default misc edge
    assert (
        "resolved: misc (misc)  kind=group  status=active  dangling=True  "
        "fallback_used=True"
    ) in out
    assert "redirect chain: —" in out

    missing = _run("nsi", "resolve", "ffffffff", "--data-dir", data_dir)
    assert missing.exit_code == 1
    assert "capsule not found" in _out(missing)


# --- gc commands -------------------------------------------------------------------------


def test_gc_run_mark_stale_archive_restore_flow(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    data_dir = str(seeded_dir)
    now = datetime.now(UTC)
    old = _add_capsule(
        seeded_dir, capsule_factory, seq=0, timestamp=now - timedelta(days=40)
    )
    fresh = _add_capsule(
        seeded_dir,
        capsule_factory,
        seq=1,
        timestamp=now,
        provenance_edges=(ProvenanceEdge(old.capsule_id, TokenRange(0, 1), "rotation_carry"),),
    )

    run = _run("gc", "run", "--data-dir", data_dir)
    assert run.exit_code == 0, _out(run)
    run_out = _out(run)
    assert "scanned 2 active capsule(s), marked stale 1" in run_out
    assert f"{old.capsule_id}: active -> stale (ttl)" in run_out

    # explicit mark-stale (prefix works), then a repeated call is a no-op
    fresh_prefix = _prefix(fresh.capsule_id, old.capsule_id)
    assert len(fresh_prefix) > 8  # same UUIDv7 millisecond -> needs the distinguishing char
    marked = _run("gc", "mark-stale", fresh_prefix, "--data-dir", data_dir)
    assert marked.exit_code == 0, _out(marked)
    assert f"capsule {fresh.capsule_id} marked stale" in _out(marked)
    assert "active -> stale (manual)" in _out(marked)
    again = _run("gc", "mark-stale", str(fresh.capsule_id), "--data-dir", data_dir)
    assert again.exit_code == 0
    assert "is already stale (no change)" in _out(again)

    # archiving the source (old) makes the dependent's provenance edge dangling
    old_prefix = _prefix(old.capsule_id, fresh.capsule_id)
    archived = _run("gc", "archive", old_prefix, "--data-dir", data_dir)
    assert archived.exit_code == 0, _out(archived)
    archived_out = _out(archived)
    assert f"capsule {old.capsule_id} archived; no cascade to derived capsules" in archived_out
    assert "stale -> archived (archive)" in archived_out
    assert "capsules with dangling provenance now: 1" in archived_out
    assert str(fresh.capsule_id) in archived_out
    again_archived = _run("gc", "archive", str(old.capsule_id), "--data-dir", data_dir)
    assert again_archived.exit_code == 0
    assert "is already archived (no change)" in _out(again_archived)

    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(old.capsule_id).content_status is ContentStatus.ARCHIVED  # type: ignore[union-attr]
        assert repository.get_capsule(fresh.capsule_id).content_status is ContentStatus.STALE  # type: ignore[union-attr]
        assert repository.capsules_with_dangling_provenance() == [str(fresh.capsule_id)]

    restore = _run("gc", "restore", str(old.capsule_id)[:30], "--data-dir", data_dir)
    assert restore.exit_code == 0, _out(restore)
    restore_out = _out(restore)
    assert f"capsule {old.capsule_id} restored to active" in restore_out
    assert "archived -> active (restore)" in restore_out
    assert "capsules with dangling provenance now: 0" in restore_out

    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        row = repository.get_capsule(old.capsule_id)
        assert row is not None and row.content_status is ContentStatus.ACTIVE
        assert row.last_accessed_at > now  # restore refreshes the TTL anchor
        assert repository.capsules_with_dangling_provenance() == []


def test_gc_command_errors(seeded_dir: Path, capsule_factory: Callable[..., Capsule]) -> None:
    data_dir = str(seeded_dir)
    capsule = _add_capsule(seeded_dir, capsule_factory, seq=0, timestamp=datetime.now(UTC))
    assert _run("gc", "archive", str(capsule.capsule_id), "--data-dir", data_dir).exit_code == 0

    cases = [
        ("gc", "mark-stale", str(capsule.capsule_id), "--data-dir", data_dir),  # archived
        ("gc", "mark-stale", "ffffffff", "--data-dir", data_dir),  # missing
        ("gc", "archive", "ffffffff", "--data-dir", data_dir),
        ("gc", "restore", "ffffffff", "--data-dir", data_dir),
    ]
    for args in cases:
        result = _run(*args)
        assert result.exit_code == 1, args
        assert "error:" in _out(result), (args, _out(result))

    # restore of an active capsule is rejected
    active = _add_capsule(seeded_dir, capsule_factory, seq=1, timestamp=datetime.now(UTC))
    rejected = _run("gc", "restore", str(active.capsule_id), "--data-dir", data_dir)
    assert rejected.exit_code == 1
    assert "not archived" in _out(rejected)


def test_gc_run_with_empty_database(tmp_path: Path) -> None:
    result = _run("gc", "run", "--data-dir", str(tmp_path / "fresh"))
    assert result.exit_code == 0, _out(result)
    assert "scanned 0 active capsule(s), marked stale 0" in _out(result)


def test_gc_adapter_commands_and_checked_delete_capsule(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    data_dir = str(seeded_dir)
    # --- adapter GC commands (adapter created through the CLI) ---------------------------
    created = _run(
        "adapter",
        "create",
        "--name",
        "gc-helper",
        "--role",
        "assistant",
        "--agent",
        "code-agent",
        "--data-dir",
        data_dir,
    )
    assert created.exit_code == 0, _out(created)
    adapter_id = _out(created).split("created adapter ", 1)[1].split(":", 1)[0]
    a_prefix = adapter_id[:8] if len(adapter_id) > 8 else adapter_id

    stale = _run("gc", "mark-adapter-stale", a_prefix, "--data-dir", data_dir)
    assert stale.exit_code == 0, _out(stale)
    stale_out = _out(stale)
    assert f"adapter {adapter_id} marked stale" in stale_out
    assert f"adapter {adapter_id}: active -> stale (manual)" in stale_out
    again = _run("gc", "mark-adapter-stale", adapter_id, "--data-dir", data_dir)
    assert again.exit_code == 0
    assert f"adapter {adapter_id} is already stale (no change)" in _out(again)

    archived = _run("gc", "archive-adapter", adapter_id, "--data-dir", data_dir)
    assert archived.exit_code == 0, _out(archived)
    archived_out = _out(archived)
    assert f"adapter {adapter_id} archived; agent routing skips it, explicit requests fail" in (
        archived_out
    )
    assert f"adapter {adapter_id}: stale -> archived (archive)" in archived_out
    again_arch = _run("gc", "archive-adapter", adapter_id, "--data-dir", data_dir)
    assert again_arch.exit_code == 0
    assert f"adapter {adapter_id} is already archived (no change)" in _out(again_arch)

    # archived adapter cannot be marked stale; unknown adapter -> error
    rejected = _run("gc", "mark-adapter-stale", adapter_id, "--data-dir", data_dir)
    assert rejected.exit_code == 1
    assert "cannot mark archived adapter" in _out(rejected)
    for command in ("mark-adapter-stale", "archive-adapter", "restore-adapter"):
        missing = _run("gc", command, "ffffffff", "--data-dir", data_dir)
        assert missing.exit_code == 1, command
        assert "error:" in _out(missing)

    restored = _run("gc", "restore-adapter", adapter_id, "--data-dir", data_dir)
    assert restored.exit_code == 0, _out(restored)
    restored_out = _out(restored)
    assert f"adapter {adapter_id} restored to active" in restored_out
    assert f"adapter {adapter_id}: archived -> active (restore)" in restored_out
    again_restore = _run("gc", "restore-adapter", adapter_id, "--data-dir", data_dir)
    assert again_restore.exit_code == 1
    assert "not archived" in _out(again_restore)

    # gc run marks a TTL-expired active adapter stale (age its last_accessed_at)
    now = datetime.now(UTC)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        repository.store._conn.execute(
            "UPDATE adapters SET last_accessed_at = ? WHERE adapter_id = ?",
            ((now - timedelta(days=40)).isoformat(), adapter_id),
        )
    run = _run("gc", "run", "--data-dir", data_dir)
    assert run.exit_code == 0, _out(run)
    run_out = _out(run)
    assert "scanned 1 active adapter(s), marked stale 1" in run_out
    assert f"adapter {adapter_id}: active -> stale (ttl)" in run_out
    assert "adapter_stale_after_days=30" in run_out

    # --- delete-capsule: blocked by live PROVENANCE, allowed after archiving -------------
    source = capsule_factory(seq=0, timestamp=now)
    source_file = seeded_dir / "capsules" / f"{source.capsule_id}.capsule"
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        CapsuleWriter.from_dict_path(_settings(seeded_dir).zstd_dict_path).write(
            source, source_file
        )
        repository.create_capsule(source, file_path=source_file)
    dependent = _add_capsule(
        seeded_dir,
        capsule_factory,
        seq=1,
        timestamp=now,
        provenance_edges=(ProvenanceEdge(source.capsule_id, TokenRange(0, 1), "ann_chunk"),),
    )
    assert source_file.exists()
    blocked = _run("gc", "delete-capsule", str(source.capsule_id), "--data-dir", data_dir)
    assert blocked.exit_code == 1
    blocked_out = _out(blocked)
    assert "error:" in blocked_out
    assert "live PROVENANCE" in blocked_out
    assert str(dependent.capsule_id) in blocked_out
    assert source_file.exists()

    # archiving the dependent makes it a non-live (dangling) reference
    assert _run("gc", "archive", str(dependent.capsule_id), "--data-dir", data_dir).exit_code == 0
    deleted = _run("gc", "delete-capsule", str(source.capsule_id)[:30], "--data-dir", data_dir)
    assert deleted.exit_code == 0, _out(deleted)
    deleted_out = _out(deleted)
    assert f"deleted capsule {source.capsule_id}: row, chunks, touching edges" in deleted_out
    assert "archived PROVENANCE edges stay dangling" in deleted_out
    assert not source_file.exists()
    assert _run("gc", "delete-capsule", "ffffffff", "--data-dir", data_dir).exit_code == 1
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(source.capsule_id) is None
        dangling = repository.dangling_provenance(dependent.capsule_id)
        assert [(e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling] == [
            (source.capsule_id, True, None)
        ]
        assert str(dependent.capsule_id) in repository.capsules_with_dangling_provenance()


def test_python_m_cli_entrypoints() -> None:
    """``python -m capsule_memory.cli[.nsi|.gc|.adapter|.kv] --help`` works as a process."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONUTF8="1")
    modules = {
        "capsule_memory.cli": ("demo", "nsi", "gc", "adapter", "kv", "embedding"),
        "capsule_memory.cli.nsi": ("list", "history", "add", "resolve"),
        "capsule_memory.cli.gc": (
            "run",
            "mark-stale",
            "archive",
            "restore",
            "delete-capsule",
            "mark-adapter-stale",
            "archive-adapter",
            "restore-adapter",
        ),
        "capsule_memory.cli.adapter": ("create", "list", "show", "delete"),
        "capsule_memory.cli.kv": ("create", "show", "delete"),
        "capsule_memory.cli.embedding": ("rebuild",),
    }
    for module, words in modules.items():
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (module, result.stderr)
        for word in words:
            assert word in result.stdout, (module, word)


def test_cli_module_main_entrypoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -m capsule_memory.cli`` runs ``__main__.py`` -> ``app()``."""
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["capsule-memory", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("capsule_memory.cli", run_name="__main__")
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for word in ("demo", "nsi", "gc", "adapter", "kv", "embedding"):
        assert word in out


def test_root_cli_help_and_subcommand_help() -> None:
    root = _run("--help")
    assert root.exit_code == 0
    root_out = _out(root)
    for word in ("demo", "nsi", "gc", "adapter", "kv", "embedding"):
        assert word in root_out
    help_pairs = (
        ("nsi", "list"),
        ("gc", "run"),
        ("kv", "create"),
        ("gc", "delete-capsule"),
        ("gc", "archive-adapter"),
        ("embedding", "rebuild"),
    )
    for sub, command in help_pairs:
        helper = _run(sub, command, "--help")
        assert helper.exit_code == 0, _out(helper)
        assert "--data-dir" in _out(helper)
