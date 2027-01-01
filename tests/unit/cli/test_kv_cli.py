"""CLI tests for the ``kv`` subcommand (create / show / delete-chunk / delete)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule
from capsule_memory.core.chunk import TokenRange
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.kv_checkpoint_bank import KvCheckpointBank

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


def _unique_prefix(target: UUID, *others: UUID) -> str:
    text = str(target)
    length = 1
    for other in others:
        other_text = str(other)
        common = 0
        limit = min(len(text), len(other_text))
        while common < limit and text[common] == other_text[common]:
            common += 1
        length = max(length, common + 1)
    return text[:length]


@pytest.fixture
def prepared(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    tmp_path: Path,
) -> tuple[Path, Capsule]:
    data_dir = tmp_path / "data"
    settings = make_settings(
        data_dir=data_dir,
        ann_backend="brute",
    )
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH)
    capsule = capsule_factory(seq=0, session_id="s", summary="capsule for kv cli")
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    with SqliteIndexRepository.from_settings(settings) as repository:
        repository.create_capsule(capsule, file_path=path)
    return data_dir, capsule


def test_kv_create_show_delete_flow(prepared: tuple[Path, Capsule]) -> None:
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    data_arg = str(data_dir)
    prefix = _unique_prefix(cid)

    # nothing exists yet
    empty = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert empty.exit_code == 1
    assert "no kv checkpoint" in _out(empty)

    created = _run("kv", "create", prefix, "0", "--data-dir", data_arg)
    assert created.exit_code == 0, _out(created)
    created_out = _out(created)
    path0 = data_dir / "kv" / f"{cid}.0.kvpt"
    assert "created kv checkpoint " in created_out
    assert (
        f"capsule={cid} chunk=0 tokens=[0,3) n_layers=2 n_heads=4 d_kv=64 dtype=float32"
        in created_out
    )
    assert f"file: {path0}" in created_out
    assert path0.exists()

    # duplicate create on an existing artifact is an error
    duplicate = _run("kv", "create", str(cid), "0", "--data-dir", data_arg)
    assert duplicate.exit_code == 1
    assert "already exists" in _out(duplicate)

    second = _run("kv", "create", str(cid), "1", "--data-dir", data_arg)
    assert second.exit_code == 0, _out(second)
    assert "chunk=1 tokens=[3,5) n_layers=2 n_heads=4 d_kv=64" in _out(second)
    assert (data_dir / "kv" / f"{cid}.1.kvpt").exists()

    # unknown chunk / unknown capsule / invalid prefix
    no_chunk = _run("kv", "create", str(cid), "9", "--data-dir", data_arg)
    assert no_chunk.exit_code == 1
    assert "chunk 9 not found in capsule" in _out(no_chunk)
    assert "chunks: 0, 1" in _out(no_chunk)
    assert _run("kv", "create", "ffffffff", "0", "--data-dir", data_arg).exit_code == 1
    bad_chunk = _run("kv", "create", str(cid), "abc", "--data-dir", data_arg)
    assert bad_chunk.exit_code == 2  # argument parse error (int expected)

    shown = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert shown.exit_code == 0, _out(shown)
    shown_out = _out(shown)
    assert "kv checkpoint " in shown_out
    assert f"  capsule: {cid}  chunk: 0  tokens: [0,3) (3 tokens)" in shown_out
    assert "  n_layers=2 n_heads=4 d_kv=64 dtype=float32" in shown_out
    assert "  content_hash: " in shown_out
    assert "  created_at: " in shown_out and "  linked_at: " in shown_out
    assert f"  file: {path0}" in shown_out and "comp_id=0x01" in shown_out
    assert "  layer 0: offset=" in shown_out
    assert "  layer 1: offset=" in shown_out
    assert "comp_len=" in shown_out and "uncomp_len=" in shown_out and "checksum=" in shown_out

    # show by capsule prefix works too
    by_prefix = _run("kv", "show", prefix, "1", "--data-dir", data_arg)
    assert by_prefix.exit_code == 0, _out(by_prefix)
    assert f"  capsule: {cid}  chunk: 1  tokens: [3,5) (2 tokens)" in _out(by_prefix)

    no_show = _run("kv", "show", str(cid), "5", "--data-dir", data_arg)
    assert no_show.exit_code == 1
    assert "no kv checkpoint" in _out(no_show)

    deleted = _run("kv", "delete", prefix, "--data-dir", data_arg)
    assert deleted.exit_code == 0, _out(deleted)
    assert f"deleted 2 kv checkpoint(s) for capsule {cid}" in _out(deleted)
    assert not path0.exists()
    assert not (data_dir / "kv" / f"{cid}.1.kvpt").exists()
    after = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert after.exit_code == 1 and "no kv checkpoint" in _out(after)

    again = _run("kv", "delete", str(cid), "--data-dir", data_arg)
    assert again.exit_code == 0, _out(again)
    assert f"no kv checkpoints for capsule {cid} (nothing to delete)" in _out(again)
    missing = _run("kv", "delete", "ffffffff", "--data-dir", data_arg)
    assert missing.exit_code == 1 and "capsule not found" in _out(missing)


def test_kv_create_errors_when_capsule_file_is_missing(
    prepared: tuple[Path, Capsule],
) -> None:
    data_dir, capsule = prepared
    (data_dir / "capsules" / f"{capsule.capsule_id}.capsule").unlink()
    result = _run("kv", "create", str(capsule.capsule_id), "0", "--data-dir", str(data_dir))
    assert result.exit_code == 1
    assert "capsule file not found" in _out(result)
    assert not (data_dir / "kv" / f"{capsule.capsule_id}.0.kvpt").exists()


def test_kv_show_reports_missing_and_corrupt_files(
    prepared: tuple[Path, Capsule],
) -> None:
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    data_arg = str(data_dir)
    assert _run("kv", "create", str(cid), "0", "--data-dir", data_arg).exit_code == 0
    path = data_dir / "kv" / f"{cid}.0.kvpt"

    # lost artifact: show fails with a hint, create rebuilds it (link without file is ok)
    path.unlink()
    missing = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert missing.exit_code == 1
    assert "kv checkpoint file is missing" in _out(missing)
    assert "kv create" in _out(missing)
    rebuilt = _run("kv", "create", str(cid), "0", "--data-dir", data_arg)
    assert rebuilt.exit_code == 0, _out(rebuilt)
    assert path.exists()
    assert _run("kv", "show", str(cid), "0", "--data-dir", data_arg).exit_code == 0

    # corrupt artifact: show fails cleanly
    path.write_bytes(b"not a kvpt artifact" * 4)
    corrupt = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert corrupt.exit_code == 1
    assert "cannot read kv checkpoint" in _out(corrupt)


def test_kv_help() -> None:
    helper = _run("kv", "--help")
    assert helper.exit_code == 0, _out(helper)
    for command in ("create", "show", "delete", "delete-chunk"):
        assert command in _out(helper)
    create_help = _out(_run("kv", "create", "--help"))
    assert "chunk" in create_help.lower() and "--data-dir" in create_help
    assert "capsule" in create_help.lower()
    assert "--dtype" in create_help
    assert all(dtype in create_help for dtype in ("float16", "float32", "bfloat16"))


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_kv_create_dtype_flag_compact_dtype_invalid_and_env(
    dtype_name: str,
    prepared: tuple[Path, Capsule], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    data_arg = str(data_dir)

    created = _run(
        "kv", "create", str(cid), "0", "--dtype", dtype_name, "--data-dir", data_arg
    )
    assert created.exit_code == 0, _out(created)
    created_out = _out(created)
    assert f"dtype={dtype_name}" in created_out
    path0 = data_dir / "kv" / f"{cid}.0.kvpt"
    assert path0.exists()
    shown = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert shown.exit_code == 0, _out(shown)
    shown_out = _out(shown)
    assert f"dtype={dtype_name}" in shown_out
    # 3 tokens * d_kv=64 * 2 bytes (compact dtype) = 384 B per layer
    assert shown_out.count("uncomp_len=384") == 2

    invalid = _run(
        "kv", "create", str(cid), "1", "--dtype", "int8", "--data-dir", data_arg
    )
    assert invalid.exit_code == 2
    invalid_out = _out(invalid)
    assert "int8" in invalid_out or "invalid value" in invalid_out.lower()
    assert not (data_dir / "kv" / f"{cid}.1.kvpt").exists()

    monkeypatch.setenv("CAPSULE_MEMORY_KV_DTYPE", dtype_name)
    from_env = _run("kv", "create", str(cid), "1", "--data-dir", data_arg)
    assert from_env.exit_code == 0, _out(from_env)
    assert f"dtype={dtype_name}" in _out(from_env)
    assert (data_dir / "kv" / f"{cid}.1.kvpt").exists()


def test_kv_delete_chunk_removes_only_that_chunk(
    prepared: tuple[Path, Capsule],
) -> None:
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    data_arg = str(data_dir)
    prefix = _unique_prefix(cid)
    for chunk in ("0", "1"):
        assert _run("kv", "create", str(cid), chunk, "--data-dir", data_arg).exit_code == 0
    path0 = data_dir / "kv" / f"{cid}.0.kvpt"
    path1 = data_dir / "kv" / f"{cid}.1.kvpt"

    # Capsule id prefix resolution works for delete-chunk too.
    deleted = _run("kv", "delete-chunk", prefix, "0", "--data-dir", data_arg)
    assert deleted.exit_code == 0, _out(deleted)
    assert f"deleted kv checkpoint for capsule {cid} chunk 0" in _out(deleted)
    assert not path0.exists()
    assert path1.exists()
    gone = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert gone.exit_code == 1 and "no kv checkpoint" in _out(gone)
    assert _run("kv", "show", str(cid), "1", "--data-dir", data_arg).exit_code == 0

    # Deleting again (or an unknown chunk/capsule) is clean, no traceback.
    again = _run("kv", "delete-chunk", str(cid), "0", "--data-dir", data_arg)
    assert again.exit_code == 0 and "nothing to delete" in _out(again)
    unknown = _run("kv", "delete-chunk", str(cid), "9", "--data-dir", data_arg)
    assert unknown.exit_code == 0 and "nothing to delete" in _out(unknown)
    missing = _run("kv", "delete-chunk", "ffffffff", "0", "--data-dir", data_arg)
    assert missing.exit_code == 1 and "capsule not found" in _out(missing)
    assert "Traceback" not in _out(missing)


def test_kv_delete_chunk_handles_missing_and_corrupt_files(
    prepared: tuple[Path, Capsule],
) -> None:
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    data_arg = str(data_dir)
    for chunk in ("0", "1"):
        assert _run("kv", "create", str(cid), chunk, "--data-dir", data_arg).exit_code == 0
    (data_dir / "kv" / f"{cid}.0.kvpt").unlink()  # missing file, live index link
    (data_dir / "kv" / f"{cid}.1.kvpt").write_bytes(b"not a kvpt artifact" * 4)

    for chunk in ("0", "1"):
        result = _run("kv", "delete-chunk", str(cid), chunk, "--data-dir", data_arg)
        assert result.exit_code == 0, _out(result)
        assert "Traceback" not in _out(result)
        shown = _run("kv", "show", str(cid), chunk, "--data-dir", data_arg)
        assert shown.exit_code == 1 and "no kv checkpoint" in _out(shown)
    assert not (data_dir / "kv" / f"{cid}.1.kvpt").exists()


class _CliStateProvider:
    @property
    def n_ctx(self) -> int:
        return 4096

    def model_fingerprint(self) -> str:
        return "a" * 64

    def rope_theta(self) -> float:
        return 10000.0

    def tokenizer_id(self) -> str:
        return "llama_cpp:gguf:cli-test"

    def save_state(self) -> bytes:
        return b"raw-state"

    def load_state(self, state: bytes) -> None:
        del state


def test_kv_show_real_state_v2(prepared: tuple[Path, Capsule], make_settings) -> None:
    configure_logging(level="INFO", json=False)
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    settings = make_settings(data_dir=data_dir, ann_backend="brute")
    with SqliteIndexRepository.from_settings(settings) as repository:
        bank = KvCheckpointBank.from_settings(repository, settings)
        created = bank.create_real_state(
            cid,
            0,
            TokenRange(0, 3),
            provider=_CliStateProvider(),
            state=b"raw-state",
            prefix_tokens=(1, 2, 3),
        )
    result = _run("kv", "show", str(cid), "0", "--data-dir", str(data_dir))
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "(real state, KVPT v2)" in out
    assert f"model_fingerprint: {'a' * 64}" in out
    assert "n_ctx=4096" in out and "rope_theta=10000.0" in out
    assert "tokenizer_id=llama_cpp:gguf:cli-test" in out
    assert "prefix_token_count=3" in out
    assert f"prefix_sha256={created.meta.prefix_sha256}" in out
    assert f"state_sha256: {created.meta.state_sha256}" in out
    assert f"content_hash: {created.meta.content_hash}" in out
    assert "state frame 0:" in out and "version=2" in out
    assert "n_layers" not in out
    deleted = _run("kv", "delete", str(cid), "--data-dir", str(data_dir))
    assert deleted.exit_code == 0 and "deleted 1 kv checkpoint" in _out(deleted)
    shown = _run("kv", "show", str(cid), "0", "--data-dir", str(data_dir))
    assert shown.exit_code == 1 and "no kv checkpoint" in _out(shown)


def test_kv_show_reports_corrupt_v2_and_v1_artifacts(
    prepared: tuple[Path, Capsule], make_settings
) -> None:
    configure_logging(level="INFO", json=False)
    data_dir, capsule = prepared
    cid = capsule.capsule_id
    settings = make_settings(data_dir=data_dir, ann_backend="brute")
    data_arg = str(data_dir)
    with SqliteIndexRepository.from_settings(settings) as repository:
        bank = KvCheckpointBank.from_settings(repository, settings)
        bank.create_real_state(
            cid,
            0,
            TokenRange(0, 3),
            provider=_CliStateProvider(),
            state=b"raw-state",
            prefix_tokens=(1, 2, 3),
        )
        bank.create(cid, 1, TokenRange(3, 5))
    # v2: header is intact, META frame CRC is corrupted -> read_state_meta fails
    path_v2 = data_dir / "kv" / f"{cid}.0.kvpt"
    raw = bytearray(path_v2.read_bytes())
    raw[41] ^= 0xFF
    path_v2.write_bytes(bytes(raw))
    shown_v2 = _run("kv", "show", str(cid), "0", "--data-dir", data_arg)
    assert shown_v2.exit_code == 1
    assert "cannot read kv checkpoint" in _out(shown_v2)
    assert "Traceback" not in _out(shown_v2)
    # v1: corrupt the META frame of a fake checkpoint for chunk 1
    path_v1 = data_dir / "kv" / f"{cid}.1.kvpt"
    raw = bytearray(path_v1.read_bytes())
    raw[41] ^= 0xFF
    path_v1.write_bytes(bytes(raw))
    shown_v1 = _run("kv", "show", str(cid), "1", "--data-dir", data_arg)
    assert shown_v1.exit_code == 1
    assert "cannot read kv checkpoint" in _out(shown_v1)
