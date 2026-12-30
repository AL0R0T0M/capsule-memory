"""Phase 5 CLI tests: ``gc delete-capsule --cascade`` and ``adapter list --with-scores
--query TEXT`` (semantic adapter search with cosine scores)."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, ProvenanceEdge
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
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


def _prov(source: Capsule) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source.capsule_id,
        slice_range=TokenRange(0, 2),
        reason="ann_chunk",
    )


def _write_capsule(data_dir: Path, capsule: Capsule) -> Path:
    settings = _settings(data_dir)
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    path.parent.mkdir(parents=True, exist_ok=True)
    CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    # CLI commands reconfigure logging on Click's captured stream; rebind before direct use
    configure_logging(level="WARNING", json=True)
    with SqliteIndexRepository.from_settings(settings) as repository:
        repository.create_capsule(capsule, file_path=path)
    return path


# --- gc delete-capsule --cascade ---------------------------------------------------------


def test_gc_delete_capsule_cascade_archive_cli(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    data_dir = str(seeded_dir)
    source = capsule_factory(session_id="s1", seq=0, summary="source")
    source_path = _write_capsule(seeded_dir, source)
    active_dep = capsule_factory(
        session_id="s2", seq=0, summary="active-dep", provenance_edges=(_prov(source),)
    )
    active_path = _write_capsule(seeded_dir, active_dep)
    archived_dep = capsule_factory(
        session_id="s3",
        seq=0,
        summary="archived-dep",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source),),
    )
    archived_path = _write_capsule(seeded_dir, archived_dep)

    # default dangling cascade: active dependent blocks the delete
    blocked = _run("gc", "delete-capsule", str(source.capsule_id), "--data-dir", data_dir)
    assert blocked.exit_code == 1
    blocked_out = _out(blocked)
    assert "live PROVENANCE" in blocked_out and str(active_dep.capsule_id) in blocked_out
    assert source_path.exists()

    # --cascade archive: archives active/stale direct dependents and prints their ids
    deleted = _run(
        "gc",
        "delete-capsule",
        str(source.capsule_id),
        "--cascade",
        "archive",
        "--data-dir",
        data_dir,
    )
    assert deleted.exit_code == 0, _out(deleted)
    deleted_out = _out(deleted)
    assert f"deleted capsule {source.capsule_id}: row, chunks, touching edges" in deleted_out
    assert (
        f"cascade archive: archived 1 direct dependent(s): {active_dep.capsule_id}"
        in deleted_out
    )
    assert str(archived_dep.capsule_id) not in deleted_out.split("deleted capsule", 1)[1]
    assert not source_path.exists()
    assert active_path.exists() and archived_path.exists()
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(source.capsule_id) is None
        dep_row = repository.get_capsule(active_dep.capsule_id)
        assert dep_row is not None and dep_row.content_status is ContentStatus.ARCHIVED
        # dangling provenance from both archived dependents to the deleted source
        for dep in (active_dep, archived_dep):
            dangling = repository.dangling_provenance(dep.capsule_id)
            assert [(e.source_capsule_id, e.dangling) for e in dangling] == [
                (source.capsule_id, True)
            ]


def test_gc_delete_capsule_cascade_archive_transitive_cli(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    data_dir = str(seeded_dir)
    source = capsule_factory(session_id="s1", seq=0, summary="source")
    source_path = _write_capsule(seeded_dir, source)
    middle = capsule_factory(
        session_id="s2", seq=0, summary="middle", provenance_edges=(_prov(source),)
    )
    middle_path = _write_capsule(seeded_dir, middle)
    leaf = capsule_factory(
        session_id="s3", seq=0, summary="leaf", provenance_edges=(_prov(middle),)
    )
    leaf_path = _write_capsule(seeded_dir, leaf)

    deleted = _run(
        "gc",
        "delete-capsule",
        str(source.capsule_id),
        "--cascade",
        "archive_transitive",
        "--data-dir",
        data_dir,
    )
    assert deleted.exit_code == 0, _out(deleted)
    deleted_out = _out(deleted)
    assert f"deleted capsule {source.capsule_id}: row, chunks, touching edges" in deleted_out
    expected_list = ", ".join(sorted([str(middle.capsule_id), str(leaf.capsule_id)]))
    assert (
        f"cascade archive_transitive: archived 2 transitive dependent(s): {expected_list}"
        in deleted_out
    )
    assert not source_path.exists()
    assert middle_path.exists() and leaf_path.exists()
    configure_logging(level="WARNING", json=True)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(source.capsule_id) is None
        for dep in (middle, leaf):
            row = repository.get_capsule(dep.capsule_id)
            assert row is not None and row.content_status is ContentStatus.ARCHIVED

    # no transitive dependents: prints that nothing was archived
    solo = capsule_factory(session_id="s4", seq=0, summary="solo")
    solo_path = _write_capsule(seeded_dir, solo)
    solo_deleted = _run(
        "gc",
        "delete-capsule",
        str(solo.capsule_id),
        "--cascade",
        "archive_transitive",
        "--data-dir",
        data_dir,
    )
    assert solo_deleted.exit_code == 0, _out(solo_deleted)
    assert (
        "cascade archive_transitive: no transitive dependents archived" in _out(solo_deleted)
    )
    assert not solo_path.exists()


def test_gc_delete_capsule_cascade_strict_and_archive_without_dependents_cli(
    seeded_dir: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    data_dir = str(seeded_dir)
    source = capsule_factory(session_id="s1", seq=0, summary="source")
    _write_capsule(seeded_dir, source)
    active_dep = capsule_factory(
        session_id="s2",
        seq=0,
        summary="active-dep",
        provenance_edges=(_prov(source),),
    )
    _write_capsule(seeded_dir, active_dep)

    strict = _run(
        "gc",
        "delete-capsule",
        str(source.capsule_id),
        "--cascade",
        "strict",
        "--data-dir",
        data_dir,
    )
    assert strict.exit_code == 1
    strict_out = _out(strict)
    assert "strict" in strict_out and str(active_dep.capsule_id) in strict_out
    # CLI configured logging on Click's captured stream; rebind before direct repository use
    configure_logging(level="WARNING", json=True)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(source.capsule_id) is not None

    # archive cascade archives the live direct dependent and prints its id
    deleted = _run(
        "gc",
        "delete-capsule",
        str(source.capsule_id),
        "--cascade",
        "archive",
        "--data-dir",
        data_dir,
    )
    assert deleted.exit_code == 0, _out(deleted)
    assert f"archived 1 direct dependent(s): {active_dep.capsule_id}" in _out(deleted)
    configure_logging(level="WARNING", json=True)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        row = repository.get_capsule(active_dep.capsule_id)
        assert row is not None and row.content_status is ContentStatus.ARCHIVED

    # strict on an archived-only dependent succeeds in Phase 6 (breaking change vs Phase 5)
    source_arch = capsule_factory(session_id="s4", seq=0, summary="source-arch")
    _write_capsule(seeded_dir, source_arch)
    archived_child = capsule_factory(
        session_id="s5",
        seq=0,
        summary="archived-child",
        content_status=ContentStatus.ARCHIVED,
        provenance_edges=(_prov(source_arch),),
    )
    _write_capsule(seeded_dir, archived_child)
    strict_ok = _run(
        "gc",
        "delete-capsule",
        str(source_arch.capsule_id),
        "--cascade",
        "strict",
        "--data-dir",
        data_dir,
    )
    assert strict_ok.exit_code == 0, _out(strict_ok)
    configure_logging(level="WARNING", json=True)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert repository.get_capsule(source_arch.capsule_id) is None
        assert repository.get_capsule(archived_child.capsule_id) is not None

    # archive cascade with no direct dependents prints that nothing was archived
    solo = capsule_factory(session_id="s3", seq=0, summary="solo")
    solo_path = _write_capsule(seeded_dir, solo)
    solo_deleted = _run(
        "gc",
        "delete-capsule",
        str(solo.capsule_id),
        "--cascade",
        "archive",
        "--data-dir",
        data_dir,
    )
    assert solo_deleted.exit_code == 0, _out(solo_deleted)
    assert "cascade archive: no direct dependents archived" in _out(solo_deleted)
    assert not solo_path.exists()


def test_gc_delete_capsule_invalid_cascade_and_help(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    bad = _run(
        "gc",
        "delete-capsule",
        "ffffffff",
        "--cascade",
        "explode",
        "--data-dir",
        data_dir,
    )
    assert bad.exit_code == 2
    assert "explode" in _out(bad) or "invalid value" in _out(bad).lower()
    helper = _out(_run("gc", "delete-capsule", "--help"))
    assert "--cascade" in helper
    for word in ("dangling", "archive", "archive_transitive", "strict"):
        assert word in helper
    assert "delete-capsule" in _out(_run("gc", "--help"))


# --- adapter list --with-scores --query --------------------------------------------------


def _create_adapter(data_dir: Path, name: str, role: str) -> UUID:
    created = _run(
        "adapter",
        "create",
        "--name",
        name,
        "--role",
        role,
        "--rank",
        "2",
        "--alpha",
        "4",
        "--d-model",
        "4",
        "--data-dir",
        str(data_dir),
    )
    assert created.exit_code == 0, _out(created)
    out = _out(created)
    marker = "created adapter "
    start = out.index(marker) + len(marker)
    return UUID(out[start : out.index(":", start)])


def _score_of_line(output: str, name: str) -> float:
    for line in output.splitlines():
        if name in line and "score=" in line:
            match = re.search(r"score=([0-9.]+)", line)
            assert match is not None, line
            return float(match.group(1))
    raise AssertionError(f"no scored line with {name!r} in:\n{output}")


def test_adapter_list_with_scores_and_query_cli(seeded_dir: Path) -> None:
    data_dir = str(seeded_dir)
    # empty index: semantic list reports no adapters
    empty = _run("adapter", "list", "--query", "anything", "--data-dir", data_dir)
    assert empty.exit_code == 0
    assert "no adapters" in _out(empty)

    review_id = _create_adapter(seeded_dir, "code-reviewer", "code-review")
    math_id = _create_adapter(seeded_dir, "math-reasoner", "math")
    # CLI `create` configures logging on Click's captured stream; rebind to this test's
    # stdout so later repository warnings (archived skip) don't hit a closed stream.
    configure_logging(level="WARNING", json=True)
    query = "code-reviewer code-review"

    searched = _run(
        "adapter",
        "list",
        "--with-scores",
        "--query",
        query,
        "--data-dir",
        data_dir,
    )
    assert searched.exit_code == 0, _out(searched)
    out = _out(searched)
    assert f"semantic search for {query!r}: 2 adapter(s)" in out
    assert "embedder=hash" in out
    assert out.index("code-reviewer") < out.index("math-reasoner")
    review_score = _score_of_line(out, "code-reviewer")
    math_score = _score_of_line(out, "math-reasoner")
    assert review_score == pytest.approx(1.0, abs=1e-3)
    assert math_score < review_score
    assert str(review_id) in out and str(math_id) in out

    # --query without --with-scores still ranks semantically with scores
    no_flag = _run("adapter", "list", "--query", query, "--data-dir", data_dir)
    assert no_flag.exit_code == 0, _out(no_flag)
    assert "score=" in _out(no_flag)

    # --with-scores without --query keeps the plain listing and explains the flag
    plain = _run("adapter", "list", "--with-scores", "--data-dir", data_dir)
    assert plain.exit_code == 0, _out(plain)
    plain_out = _out(plain)
    assert "adapters: 2" in plain_out
    assert "--with-scores needs --query TEXT" in plain_out

    # blank query text is rejected
    blank = _run("adapter", "list", "--query", "   ", "--data-dir", data_dir)
    assert blank.exit_code == 1
    assert "non-empty" in _out(blank)

    # archived adapters are skipped in the semantic ranking (and reported)
    with SqliteIndexRepository.from_settings(_settings(seeded_dir)) as repository:
        assert (
            repository.update_adapter_content_status(
                math_id, ContentStatus.ARCHIVED, now=datetime.now(UTC)
            )
            is True
        )
    filtered = _run("adapter", "list", "--with-scores", "--query", query, "--data-dir", data_dir)
    assert filtered.exit_code == 0, _out(filtered)
    filtered_out = _out(filtered)
    assert f"semantic search for {query!r}: 1 adapter(s)" in filtered_out
    assert "archived adapters skipped: 1" in filtered_out
    assert "math-reasoner" not in filtered_out
    assert _score_of_line(filtered_out, "code-reviewer") == pytest.approx(1.0, abs=1e-3)

    helper = _out(_run("adapter", "list", "--help"))
    assert "--with-scores" in helper and "--query" in helper
