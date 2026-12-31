"""CLI tests for the ``adapter`` subcommand (create / list / show / delete)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.cli.common import resolve_adapter_id
from capsule_memory.config import Settings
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


def _create(
    data_dir: Path, *extra: str, name: str = "code-helper", role: str = "code-assistant"
) -> Any:
    return _run(
        "adapter",
        "create",
        "--name",
        name,
        "--role",
        role,
        "--data-dir",
        str(data_dir),
        *extra,
    )


def _id_from_created(stdout: str) -> str:
    marker = "created adapter "
    start = stdout.index(marker) + len(marker)
    return stdout[start : stdout.index(":", start)]


def test_adapter_create_list_show_delete_flow(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    empty = _run("adapter", "list", "--data-dir", data_dir)
    assert empty.exit_code == 0, _out(empty)
    assert "no adapters" in _out(empty)

    created = _create(
        seeded_dir,
        "--agent",
        "code-agent",
        "--rank",
        "2",
        "--alpha",
        "4",
        "--d-model",
        "4",
    )
    assert created.exit_code == 0, _out(created)
    created_out = _out(created)
    adapter_id = _id_from_created(created_out)
    UUID(adapter_id)
    assert (
        f"created adapter {adapter_id}: name=code-helper role=code-assistant rank=2 alpha=4 "
        "d_model=4 target_modules=q_proj,v_proj agents=code-agent nsi_version=1"
    ) in created_out
    assert "dtype=float32" in created_out
    artifact = seeded_dir / "adapters" / f"{adapter_id}.adpt"
    assert artifact.exists()
    assert f"file: {artifact}" in created_out

    # defaults from settings for rank/alpha/d_model/target_modules; explicit target module
    second = _create(
        seeded_dir,
        "--agent",
        "math-agent",
        "--target-module",
        "v_proj",
        name="zeta-helper",
        role="math",
    )
    assert second.exit_code == 0, _out(second)
    second_out = _out(second)
    second_id = _id_from_created(second_out)
    assert (
        "rank=8 alpha=8 d_model=64 target_modules=v_proj agents=math-agent nsi_version=1"
    ) in second_out
    assert second_id != adapter_id

    listing = _run("adapter", "list", "--data-dir", data_dir)
    assert listing.exit_code == 0, _out(listing)
    listing_out = _out(listing)
    assert "adapters: 2" in listing_out
    # ordered by name: code-helper before zeta-helper
    assert listing_out.index("code-helper") < listing_out.index("zeta-helper")
    assert (
        f"{adapter_id}  code-helper" in listing_out
    )
    assert "role=code-assistant" in listing_out
    assert "agents=code-agent" in listing_out
    assert "status=active" in listing_out

    # show by a unique prefix (the two UUIDv7 ids share a millisecond prefix, so use the id)
    shown = _run("adapter", "show", adapter_id, "--data-dir", data_dir)
    assert shown.exit_code == 0, _out(shown)
    shown_out = _out(shown)
    assert f"adapter {adapter_id}" in shown_out
    assert "  name: code-helper" in shown_out
    assert "  role: code-assistant" in shown_out
    assert "  rank=2 alpha=4 d_model=4 dtype=float32 scaling=2" in shown_out
    assert "  target_modules: q_proj, v_proj" in shown_out
    assert "  agents: code-agent" in shown_out
    assert "  nsi_version: 1  content_status: active  access_count: 0" in shown_out
    assert f"  file: {artifact}" in shown_out
    assert "comp_id=0x01" in shown_out
    assert "  chunk 0 (A): offset=" in shown_out
    assert "  chunk 1 (B): offset=" in shown_out
    assert "created_at: " in shown_out and "last_accessed_at: " in shown_out

    # show a prefix that only matches the second adapter ("zeta" vs "code" have distinct ids)
    prefix = _unique_prefix(UUID(second_id), UUID(adapter_id))
    by_prefix = _run("adapter", "show", prefix.upper(), "--data-dir", data_dir)
    assert by_prefix.exit_code == 0, _out(by_prefix)
    assert f"adapter {second_id}" in _out(by_prefix)
    assert "  agents: math-agent" in _out(by_prefix)

    deleted = _run("adapter", "delete", prefix, "--data-dir", data_dir)
    assert deleted.exit_code == 0, _out(deleted)
    assert f"deleted adapter {second_id} (zeta-helper); AGENT_USES edges and file removed" in _out(
        deleted
    )
    assert not (seeded_dir / "adapters" / f"{second_id}.adpt").exists()
    assert artifact.exists()

    listing = _out(_run("adapter", "list", "--data-dir", data_dir))
    assert "adapters: 1" in listing
    assert "zeta-helper" not in listing
    gone = _run("adapter", "show", second_id, "--data-dir", data_dir)
    assert gone.exit_code == 1
    assert "adapter not found" in _out(gone)
    again = _run("adapter", "delete", second_id, "--data-dir", data_dir)
    assert again.exit_code == 1
    assert "adapter not found" in _out(again)


def _unique_prefix(adapter_id: UUID, *others: UUID) -> str:
    text = str(adapter_id)
    length = 1
    for other in others:
        other_text = str(other)
        common = 0
        limit = min(len(text), len(other_text))
        while common < limit and text[common] == other_text[common]:
            common += 1
        length = max(length, common + 1)
    return text[:length]


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_adapter_create_dtype_flag_compact_dtype_and_invalid(
    dtype_name: str,
    seeded_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = str(seeded_dir)
    created = _create(
        seeded_dir, "--dtype", dtype_name, name=f"{dtype_name}-helper", role="compact"
    )
    assert created.exit_code == 0, _out(created)
    created_out = _out(created)
    assert f"dtype={dtype_name}" in created_out
    adapter_id = _id_from_created(created_out)
    artifact = seeded_dir / "adapters" / f"{adapter_id}.adpt"
    assert artifact.exists()
    shown = _run("adapter", "show", adapter_id, "--data-dir", data_dir)
    assert shown.exit_code == 0, _out(shown)
    shown_out = _out(shown)
    assert f"dtype={dtype_name}" in shown_out
    # Compact dtypes halve the uncompressed matrix bytes: d_model=64, rank=8 -> 1024 B per matrix
    assert shown_out.count("uncomp_len=1024") == 2

    # invalid dtype is rejected by the Typer enum with the standard exit code 2
    invalid = _create(seeded_dir, "--dtype", "int8", name="bad-dtype-helper")
    assert invalid.exit_code == 2
    invalid_out = _out(invalid)
    assert "int8" in invalid_out or "invalid value" in invalid_out.lower()
    listing = _run("adapter", "list", "--data-dir", data_dir)
    assert "bad-dtype-helper" not in _out(listing)

    # Settings default (env CAPSULE_MEMORY_ADAPTER_DTYPE) is used without --dtype
    monkeypatch.setenv("CAPSULE_MEMORY_ADAPTER_DTYPE", dtype_name)
    from_env = _create(seeded_dir, name=f"env-{dtype_name}-helper", role="env")
    assert from_env.exit_code == 0, _out(from_env)
    assert f"dtype={dtype_name}" in _out(from_env)
    env_id = _id_from_created(_out(from_env))
    env_shown = _run("adapter", "show", env_id, "--data-dir", data_dir)
    assert env_shown.exit_code == 0, _out(env_shown)
    assert f"dtype={dtype_name}" in _out(env_shown)


def test_adapter_create_errors(seeded_dir: Path, tmp_path: Path) -> None:
    data_dir = str(seeded_dir)
    assert _create(seeded_dir).exit_code == 0

    duplicate = _create(seeded_dir)
    assert duplicate.exit_code == 1
    assert "already exists" in _out(duplicate)

    unknown_agent = _create(seeded_dir, "--agent", "ghost", name="ghost-helper")
    assert unknown_agent.exit_code == 1
    assert "error:" in _out(unknown_agent)
    assert "ghost" in _out(unknown_agent)

    group_agent = _create(seeded_dir, "--agent", "code", name="group-helper")
    assert group_agent.exit_code == 1
    assert "agent was expected" in _out(group_agent)

    invalid_name = _create(seeded_dir, name=" ", role="r")
    assert invalid_name.exit_code == 1
    assert "error:" in _out(invalid_name)

    missing_role = _run(
        "adapter", "create", "--name", "no-role", "--data-dir", data_dir
    )
    assert missing_role.exit_code == 2  # missing required option

    unseeded = tmp_path / "unseeded"
    no_nsi = _create(unseeded, name="no-nsi", role="r")
    assert no_nsi.exit_code == 1
    assert "seed_nsi.py" in _out(no_nsi)
    assert not (unseeded / "adapters").exists()


def test_adapter_show_and_delete_errors(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    missing = _run("adapter", "show", "ffffffff", "--data-dir", data_dir)
    assert missing.exit_code == 1
    assert "adapter not found" in _out(missing)
    missing_delete = _run("adapter", "delete", "ffffffff", "--data-dir", data_dir)
    assert missing_delete.exit_code == 1
    assert "adapter not found" in _out(missing_delete)
    blank = _run("adapter", "show", "   ", "--data-dir", data_dir)
    assert blank.exit_code == 1
    # a valid UUID that is not in the index: the id parses, then lookup fails
    unknown = _run(
        "adapter", "show", "00000000-0000-7000-8000-000000000000", "--data-dir", data_dir
    )
    assert unknown.exit_code == 1
    assert "adapter not found" in _out(unknown)


def test_adapter_show_reports_missing_artifact_file(seeded_dir: Path) -> None:
    assert _create(seeded_dir).exit_code == 0
    artifact = next((seeded_dir / "adapters").glob("*.adpt"))
    adapter_id = artifact.stem
    artifact.unlink()
    shown = _run("adapter", "show", adapter_id, "--data-dir", str(seeded_dir))
    assert shown.exit_code == 1
    assert "artifact file not found" in _out(shown)


def test_resolve_adapter_id_helper() -> None:
    first = UUID("0195b7a0-0000-7000-8000-000000000001")
    second = UUID("0195b7a0-1111-7000-8000-000000000002")
    repository = SimpleNamespace(
        list_adapters=lambda: [
            SimpleNamespace(adapter_id=first),
            SimpleNamespace(adapter_id=second),
        ]
    )
    assert resolve_adapter_id(repository, str(first)) == first  # type: ignore[arg-type]
    assert resolve_adapter_id(repository, "0195B7A0-1111") == second  # type: ignore[arg-type]
    for token in ("ffffffff", "0195b7a0-", "   "):
        with pytest.raises(Exception) as excinfo:  # typer.Exit
            resolve_adapter_id(repository, token)  # type: ignore[arg-type]
        assert getattr(excinfo.value, "exit_code", None) == 1


def test_adapter_help() -> None:
    helper = _run("adapter", "--help")
    assert helper.exit_code == 0
    out = _out(helper)
    for command in ("create", "list", "show", "delete"):
        assert command in out
    create_help = _out(_run("adapter", "create", "--help"))
    assert "--agent" in create_help and "--rank" in create_help
    assert "--dtype" in create_help
    assert all(dtype in create_help for dtype in ("float16", "float32", "bfloat16"))
