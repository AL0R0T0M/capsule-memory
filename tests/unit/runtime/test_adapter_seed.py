"""Tests for adapter seeding: seed file parsing, idempotent ``seed_adapters`` and
``scripts/seed_adapters.py``."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

from capsule_memory.config import Settings
from capsule_memory.format.adapter import AdapterReader
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.models import (
    NsiEntryNotFoundError,
    NsiKindMismatchError,
    NsiNotSeededError,
)
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.adapter_bank import AdapterBank
from capsule_memory.runtime.adapter_seed import (
    AdapterSeedError,
    AdapterSeedSpec,
    load_adapter_seed_file,
    seed_adapters,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_SEED_PATH = REPO_ROOT / "config" / "adapter_seed.yaml"
NSI_SEED_PATH = REPO_ROOT / "config" / "nsi_seed.yaml"
SCRIPT_PATH = REPO_ROOT / "scripts" / "seed_adapters.py"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _write(tmp_path: Path, text: str, name: str = "adapter_seed.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _env(
    make_settings: Callable[..., Settings], tmp_path: Path, *, seed_nsi_first: bool = True
) -> tuple[Settings, SqliteIndexRepository, AdapterBank]:
    settings = make_settings(
        data_dir=tmp_path / "data",
        ann_backend="brute",
        embedding_dim=8,
        adapter_rank=2,
        adapter_alpha=4.0,
        adapter_d_model=3,
        adapter_cache_max_adapters=8,
    )
    if seed_nsi_first:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, NSI_SEED_PATH, now=T0)
    repository = SqliteIndexRepository.from_settings(settings)
    bank = AdapterBank.from_settings(repository, settings, clock=lambda: T0)
    return settings, repository, bank


# --- seed file parsing -------------------------------------------------------------------


def test_repo_seed_file_is_valid() -> None:
    comment, specs = load_adapter_seed_file(REPO_SEED_PATH)
    assert comment == "starter adapter bank"
    assert [spec.name for spec in specs] == ["code-helper", "code-reviewer", "math-reasoner"]
    by_name = {spec.name: spec for spec in specs}
    assert by_name["code-helper"].agents == ("code-agent",)
    assert by_name["code-reviewer"].agents == ("code-agent",)
    assert by_name["math-reasoner"].agents == ("math-agent",)
    for spec in specs:
        assert spec.rank == 8 and spec.alpha == 8.0
        assert spec.target_modules == ("q_proj", "v_proj")
        assert spec.d_model is None  # bank/settings default
        assert spec.role


def test_seed_file_defaults_and_full_spec(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "adapters:\n"
        "  - name: minimal\n"
        "    role: bare\n"
        "  - name: full\n"
        "    role: complete\n"
        "    agents: [code-agent, math-agent]\n"
        "    rank: 4\n"
        "    alpha: 2.5\n"
        "    d_model: 16\n"
        "    target_modules: [q_proj]\n",
    )
    comment, specs = load_adapter_seed_file(path)
    assert comment == "adapter seed"  # optional comment defaults
    assert specs[0] == AdapterSeedSpec(name="minimal", role="bare")
    assert specs[0].agents == ()
    assert specs[0].rank is None and specs[0].alpha is None
    assert specs[0].d_model is None and specs[0].target_modules is None
    assert specs[1] == AdapterSeedSpec(
        name="full",
        role="complete",
        agents=("code-agent", "math-agent"),
        rank=4,
        alpha=2.5,
        d_model=16,
        target_modules=("q_proj",),
    )


def test_seed_file_whitespace_is_trimmed(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "comment: ' c '\n"
        "adapters:\n"
        "  - name: ' spaced '\n"
        "    role: ' role '\n"
        "    agents: [' code-agent ']\n"
        "    target_modules: [' q_proj ', ' v_proj ']\n",
    )
    comment, specs = load_adapter_seed_file(path)
    assert comment == " c "
    assert specs == (
        AdapterSeedSpec(
            name="spaced",
            role="role",
            agents=("code-agent",),
            target_modules=("q_proj", "v_proj"),
        ),
    )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("adapters: [", "invalid YAML"),
        ("- just\n- a\n- list\n", "mapping"),
        ("comment: 5\nadapters: []\n", "'comment'"),
        ("comment: ok\n", "'adapters'"),
        ("adapters: []\n", "'adapters'"),
        ("adapters: {}\n", "'adapters'"),
        ("adapters: [not-a-mapping]\n", "mapping"),
        ("adapters:\n  - role: r\n", "'name'"),
        ("adapters:\n  - name: ' '\n    role: r\n", "'name'"),
        ("adapters:\n  - name: n\n", "'role'"),
        ("adapters:\n  - name: n\n    role: 5\n", "'role'"),
        ("adapters:\n  - name: n\n    role: r\n    agents: code-agent\n", "'agents'"),
        ("adapters:\n  - name: n\n    role: r\n    agents: [' ']\n", "agents"),
        ("adapters:\n  - name: n\n    role: r\n    rank: 0\n", "'rank'"),
        ("adapters:\n  - name: n\n    role: r\n    rank: true\n", "'rank'"),
        ("adapters:\n  - name: n\n    role: r\n    rank: '4'\n", "'rank'"),
        ("adapters:\n  - name: n\n    role: r\n    alpha: 0\n", "'alpha'"),
        ("adapters:\n  - name: n\n    role: r\n    alpha: -1\n", "'alpha'"),
        ("adapters:\n  - name: n\n    role: r\n    alpha: true\n", "'alpha'"),
        ("adapters:\n  - name: n\n    role: r\n    alpha: x\n", "'alpha'"),
        ("adapters:\n  - name: n\n    role: r\n    d_model: 0\n", "'d_model'"),
        ("adapters:\n  - name: n\n    role: r\n    d_model: 1.5\n", "'d_model'"),
        ("adapters:\n  - name: n\n    role: r\n    target_modules: q_proj\n", "target_modules"),
        ("adapters:\n  - name: n\n    role: r\n    target_modules: []\n", "target_modules"),
        (
            "adapters:\n  - name: n\n    role: r\n    target_modules: [q_proj, q_proj]\n",
            "duplicates",
        ),
        ("adapters:\n  - name: n\n    role: r\n    target_modules: [1]\n", "target_modules"),
        (
            "adapters:\n  - name: same\n    role: r\n  - name: same\n    role: r2\n",
            "duplicate names",
        ),
    ],
)
def test_malformed_seed_files_are_rejected(tmp_path: Path, text: str, match: str) -> None:
    path = _write(tmp_path, text)
    with pytest.raises(AdapterSeedError, match=match):
        load_adapter_seed_file(path)


def test_missing_seed_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(AdapterSeedError, match="cannot read"):
        load_adapter_seed_file(tmp_path / "nope.yaml")


# --- seed_adapters -----------------------------------------------------------------------


def test_seed_adapters_creates_artifacts_edges_and_is_idempotent(
    make_settings, tmp_path: Path
) -> None:
    settings, repository, bank = _env(make_settings, tmp_path)
    try:
        first = seed_adapters(bank, REPO_SEED_PATH, now=T0)
        assert first.created_names == ("code-helper", "code-reviewer", "math-reasoner")
        assert first.skipped == ()
        rows = {row.name: row for row in repository.list_adapters()}
        assert list(rows) == ["code-helper", "code-reviewer", "math-reasoner"]
        for name, row in rows.items():
            assert row.access_count == 0
            assert row.created_at == T0 and row.updated_at == T0
            assert row.nsi_version == repository.nsi_current_version() == 1
            assert row.rank == 8 and row.alpha == 8.0 and row.d_model == 3
            assert row.file_path == settings.adapters_dir / f"{row.adapter_id}.adpt"
            assert row.file_path.exists()
            adapter = AdapterReader.from_dict_path(settings.zstd_dict_path).read_all(row.file_path)
            assert adapter.name == name and adapter.content_hash == row.content_hash
            assert adapter.agent_ids == (
                ("code-agent",) if name != "math-reasoner" else ("math-agent",)
            )
        assert len(list(settings.adapters_dir.glob("*.adpt"))) == 3
        assert [row.name for row in repository.adapters_of_agent("code-agent")] == [
            "code-helper",
            "code-reviewer",
        ]
        assert [row.name for row in repository.adapters_of_agent("math-agent")] == [
            "math-reasoner"
        ]

        # second run skips everything: no new rows, files or edges; ids unchanged
        second = seed_adapters(bank, REPO_SEED_PATH, now=T0)
        assert second.created == ()
        assert second.skipped == ("code-helper", "code-reviewer", "math-reasoner")
        assert {row.name: row.adapter_id for row in repository.list_adapters()} == {
            name: row.adapter_id for name, row in rows.items()
        }
        assert len(list(settings.adapters_dir.glob("*.adpt"))) == 3
        assert len(repository.list_edges()) == 3
    finally:
        repository.close()


def test_seed_adapters_skips_existing_and_creates_missing(
    make_settings, tmp_path: Path
) -> None:
    _, repository, bank = _env(make_settings, tmp_path)
    try:
        existing = bank.create(name="code-helper", role="custom-role", agent_ids=(), now=T0)
        seed_path = _write(
            tmp_path,
            "adapters:\n"
            "  - name: code-helper\n"
            "    role: code-assistant\n"
            "  - name: fresh-helper\n"
            "    role: fresh\n"
            "    agents: [math-agent]\n"
            "    rank: 2\n"
            "    alpha: 1.5\n"
            "    d_model: 4\n"
            "    target_modules: [k_proj]\n",
        )
        result = seed_adapters(bank, seed_path, now=T0)
        assert result.created_names == ("fresh-helper",)
        assert result.skipped == ("code-helper",)
        kept = repository.get_adapter(existing.adapter_id)
        assert kept is not None and kept.role == "custom-role"  # never overwritten
        assert repository.agents_of_adapter(existing.adapter_id) == []
        fresh = repository.get_adapter_by_name("fresh-helper")
        assert fresh is not None
        assert (fresh.role, fresh.rank, fresh.alpha, fresh.d_model) == ("fresh", 2, 1.5, 4)
        assert fresh.target_modules == ("k_proj",)
        assert repository.agents_of_adapter(fresh.adapter_id) == ["math-agent"]
    finally:
        repository.close()


def test_seed_adapters_requires_seeded_nsi(make_settings, tmp_path: Path) -> None:
    _, repository, bank = _env(make_settings, tmp_path, seed_nsi_first=False)
    try:
        # the file has no agents -> still requires the NSI dictionary for nsi_version
        path = _write(tmp_path, "adapters:\n  - name: lone\n    role: r\n")
        with pytest.raises(NsiNotSeededError):
            seed_adapters(bank, path, now=T0)
        assert repository.list_adapters() == []
    finally:
        repository.close()


def test_seed_adapters_rejects_unknown_and_non_agent_agents(
    make_settings, tmp_path: Path
) -> None:
    _, repository, bank = _env(make_settings, tmp_path)
    try:
        unknown = _write(
            tmp_path,
            "adapters:\n  - name: bad\n    role: r\n    agents: [ghost-agent]\n",
            "unknown.yaml",
        )
        with pytest.raises(NsiEntryNotFoundError, match="ghost-agent"):
            seed_adapters(bank, unknown, now=T0)
        group = _write(
            tmp_path,
            "adapters:\n  - name: bad\n    role: r\n    agents: [code]\n",
            "group.yaml",
        )
        with pytest.raises(NsiKindMismatchError, match="agent was expected"):
            seed_adapters(bank, group, now=T0)
        assert repository.list_adapters() == []
        assert list((tmp_path / "data" / "adapters").glob("*.adpt")) == []
    finally:
        repository.close()


def test_seed_adapters_naive_now_is_rejected(make_settings, tmp_path: Path) -> None:
    _, repository, bank = _env(make_settings, tmp_path)
    try:
        with pytest.raises(ValueError, match="timezone-aware"):
            seed_adapters(bank, REPO_SEED_PATH, now=datetime(2026, 1, 1))
    finally:
        repository.close()


# --- scripts/seed_adapters.py ------------------------------------------------------------


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("seed_adapters_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_script_requires_nsi_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    data_dir = tmp_path / "data"
    code = script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)])
    assert code == 1
    err = capsys.readouterr().err
    assert "Adapter seed failed" in err
    assert "seed_nsi.py" in err
    assert not (data_dir / "adapters").exists()


def test_seed_script_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    data_dir = tmp_path / "data"
    with NsiStore.open(data_dir / "index.db") as store:
        seed_nsi(store, NSI_SEED_PATH, now=T0)

    assert script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)]) == 0
    first_out = capsys.readouterr().out
    assert (
        "Adapter seed applied: 3 created (code-helper, code-reviewer, math-reasoner), "
        "0 skipped (—)"
    ) in first_out
    assert str(data_dir / "adapters") in first_out

    with SqliteIndexRepository.from_settings(Settings(data_dir=data_dir)) as repository:  # type: ignore[call-arg]
        assert len(repository.list_adapters()) == 3
        assert len(list((data_dir / "adapters").glob("*.adpt"))) == 3
        assert len(repository.list_edges()) == 3

    assert script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)]) == 0
    second_out = capsys.readouterr().out
    assert (
        "Adapter seed already applied: nothing to create "
        "(3 skipped: code-helper, code-reviewer, math-reasoner)"
    ) in second_out
    assert "Adapter seed applied:" not in second_out

    with SqliteIndexRepository.from_settings(Settings(data_dir=data_dir)) as repository:  # type: ignore[call-arg]
        assert len(repository.list_adapters()) == 3


def test_seed_script_reports_partial_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    data_dir = tmp_path / "data"
    with NsiStore.open(data_dir / "index.db") as store:
        seed_nsi(store, NSI_SEED_PATH, now=T0)
    partial = _write(
        tmp_path,
        "adapters:\n"
        "  - name: code-helper\n"
        "    role: code-assistant\n"
        "    agents: [code-agent]\n"
        "  - name: extra-helper\n"
        "    role: extra\n"
        "    agents: [math-agent]\n",
    )
    assert script.main(["--data-dir", str(data_dir), "--seed", str(partial)]) == 0
    capsys.readouterr()
    assert script.main(["--data-dir", str(data_dir), "--seed", str(REPO_SEED_PATH)]) == 0
    out = capsys.readouterr().out
    assert "2 created (code-reviewer, math-reasoner)" in out
    assert "1 skipped (code-helper)" in out


def test_seed_script_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    data_dir = tmp_path / "data"
    code = script.main(
        ["--data-dir", str(data_dir), "--seed", str(tmp_path / "missing.yaml")]
    )
    assert code == 1
    assert "Adapter seed failed" in capsys.readouterr().err

    with NsiStore.open(data_dir / "index.db") as store:
        seed_nsi(store, NSI_SEED_PATH, now=T0)
    bad_seed = _write(tmp_path, "adapters: []\n", "bad.yaml")
    assert script.main(["--data-dir", str(data_dir), "--seed", str(bad_seed)]) == 1
    assert "Adapter seed failed" in capsys.readouterr().err

    bad_agent = _write(
        tmp_path,
        "adapters:\n  - name: x\n    role: r\n    agents: [ghost]\n",
        "bad_agent.yaml",
    )
    assert script.main(["--data-dir", str(data_dir), "--seed", str(bad_agent)]) == 1
    assert "Adapter seed failed" in capsys.readouterr().err


def test_seed_script_default_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _load_script()
    monkeypatch.setenv("CAPSULE_MEMORY_DATA_DIR", str(tmp_path / "env-data"))
    monkeypatch.setenv("CAPSULE_MEMORY_ADAPTER_SEED_PATH", str(REPO_SEED_PATH))
    dict_path = REPO_ROOT / "tests" / "fixtures" / "zstd.dict"
    monkeypatch.setenv("CAPSULE_MEMORY_ZSTD_DICT_PATH", str(dict_path))
    # the NSI dictionary in the env data dir must be seeded first
    with NsiStore.open(tmp_path / "env-data" / "index.db") as store:
        seed_nsi(store, NSI_SEED_PATH, now=T0)
    assert script.main([]) == 0
    out = capsys.readouterr().out
    assert "Adapter seed applied: 3 created" in out
    assert (tmp_path / "env-data" / "index.db").exists()
    assert len(list((tmp_path / "env-data" / "adapters").glob("*.adpt"))) == 3
    # the default seed path (without CAPSULE_MEMORY_ADAPTER_SEED_PATH) is config/adapter_seed.yaml
    monkeypatch.delenv("CAPSULE_MEMORY_ADAPTER_SEED_PATH")
    default_seed = Settings().adapter_seed_path
    assert default_seed.name == "adapter_seed.yaml" and default_seed.parent.name == "config"


def test_adapter_seed_error_hierarchy() -> None:
    from capsule_memory.runtime.adapter_bank import AdapterBankError

    assert issubclass(AdapterSeedError, AdapterBankError)
