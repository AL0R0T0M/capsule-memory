"""Phase 4 executor tests: KV checkpoints on demand load, PrefetchCache hits, prefetch
candidates (SEQ_NEXT first + SEMANTIC_KNN top-k without outcome filter), observability."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.cache.prefetch_cache import PrefetchCache
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.prefetch import Prefetcher

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
QUERY = "уникальный запрос про борщ"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
THREE_CHUNKS = (
    Chunk(chunk_id=0, token_range=TokenRange(0, 2), tokens=(1, 2)),
    Chunk(chunk_id=1, token_range=TokenRange(2, 4), tokens=(3, 4)),
    Chunk(chunk_id=2, token_range=TokenRange(4, 5), tokens=(5,)),
)


def _p4_settings(
    make_settings: Callable[..., Settings], **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": 64,
        "buffer_max_tokens": 10_000,  # no rotation: only seeded capsules exist
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
        "prefetch_min_score": 0.5,
        "prefetch_semantic_top_k": 2,
        "kv_checkpoints_enabled": True,
        "kv_n_layers": 2,
        "kv_n_heads": 2,
        "kv_d_kv": 8,
        "adapter_rank": 2,
        "adapter_alpha": 4.0,
        "adapter_d_model": 4,
    }
    params.update(overrides)
    settings = make_settings(**params)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, SEED_PATH, now=T0)
    return settings


def _put_capsule(
    executor: TurnExecutor, capsule: Capsule, *, write_file: bool = True
) -> Path:
    """Write the capsule file and register it in the executor's repository (ANN)."""
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    if write_file:
        CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return path


def _seed_capsule(executor: TurnExecutor, capsule_factory: Callable[..., Capsule]) -> Capsule:
    capsule = capsule_factory(
        session_id="seed-session", seq=0, summary=QUERY, chunks=THREE_CHUNKS
    )
    _put_capsule(executor, capsule)
    return capsule


def _turn(executor: TurnExecutor, clock, text: str = QUERY) -> Any:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


class _SyncHarness:
    """Executor + synchronous prefetcher sharing one PrefetchCache."""

    def __init__(self, settings: Settings, clock, session_id: str = "p4") -> None:
        self.settings = settings
        self.cache = PrefetchCache(
            settings.prefetch_cache_max_bytes, clock=lambda: clock().timestamp()
        )
        self.prefetch_repo = SqliteIndexRepository.from_settings(settings)
        self.prefetcher = Prefetcher.from_settings(
            self.prefetch_repo, self.cache, settings, sync=True, clock=lambda: 0.0
        )
        self.executor = TurnExecutor(
            settings,
            clock=clock,
            session_id=session_id,
            prefetcher=self.prefetcher,
            prefetch_cache=self.cache,
        )

    def close(self) -> None:
        self.executor.close()
        self.prefetcher.close()
        self.prefetch_repo.close()


# --- KV checkpoints on demand load -------------------------------------------------------


def test_kv_checkpoints_created_then_reused(make_settings, fake_clock, capsule_factory) -> None:
    settings = _p4_settings(make_settings)
    with TurnExecutor(settings, clock=fake_clock, session_id="p4") as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id

        # Turn 1: no checkpoint exists -> fake prefill + create for all overlapping chunks.
        out1 = _turn(executor, fake_clock)
        assert [c.capsule_id for c in out1.routed] == [sid]
        assert out1.kv_checkpoint_created is True
        assert out1.kv_checkpoint_used is False
        assert out1.prefetch_hit is False
        assert out1.cache_misses == 1 and out1.cache_hits == 0
        links = executor.repository.list_kv_checkpoints(sid)
        assert [chunk_id for chunk_id, _path, _created in links] == [0, 1, 2]
        t1 = fake_clock()
        for chunk_id, path, created in links:
            assert path == settings.kv_dir / f"{sid}.{chunk_id}.kvpt"
            assert path.exists()
            assert created == t1
            assert executor.repository.kv_checkpoint_path(sid, chunk_id) == path

        # Turn 2: both KV links exist -> loaded via bank.load (pread), nothing created.
        out2 = _turn(executor, fake_clock)
        assert out2.kv_checkpoint_used is True
        assert out2.kv_checkpoint_created is False
        assert out2.prefetch_hit is False
        assert out2.cache_hits == 1 and out2.cache_misses == 0  # slice came from SliceCache
        # the index links were not rewritten (created_at of turn 1 is preserved)
        assert [created for _c, _p, created in executor.repository.list_kv_checkpoints(sid)] == [
            t1,
            t1,
            t1,
        ]

        # Turn 3: chunk 0's file is lost, chunk 1's file is corrupted, chunk 2 is intact.
        # Lost file -> index link reset + warning + re-prefill/create; corrupt file -> warning
        # + re-prefill/create (atomic overwrite); intact chunk -> used via pread.
        # So both flags are true independently on the same turn.
        path0 = settings.kv_dir / f"{sid}.0.kvpt"
        path1 = settings.kv_dir / f"{sid}.1.kvpt"
        path2 = settings.kv_dir / f"{sid}.2.kvpt"
        bytes2 = path2.read_bytes()
        path0.unlink()
        path1.write_bytes(b"corrupted kvpt file" * 4)
        out3 = _turn(executor, fake_clock)
        assert out3.kv_checkpoint_used is True  # chunk 2
        assert out3.kv_checkpoint_created is True  # chunks 0 and 1
        t3 = fake_clock()
        assert [created for _c, _p, created in executor.repository.list_kv_checkpoints(sid)] == [
            t3,
            t3,
            t1,
        ]
        assert path0.exists() and path1.exists()
        assert path2.read_bytes() == bytes2  # intact checkpoint was not rewritten

        # Turn 4: every chunk is served from existing checkpoints again.
        out4 = _turn(executor, fake_clock)
        assert out4.kv_checkpoint_used is True
        assert out4.kv_checkpoint_created is False
        assert [created for _c, _p, created in executor.repository.list_kv_checkpoints(sid)] == [
            t3,
            t3,
            t1,
        ]


def test_kv_checkpoint_load_and_create_logs(
    make_settings, fake_clock, capsule_factory, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _p4_settings(make_settings)
    with TurnExecutor(settings, clock=fake_clock, session_id="p4") as executor:
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id
        capsys.readouterr()
        _turn(executor, fake_clock)
        out1 = capsys.readouterr().out
        assert out1.count('"event": "kv_prefill"') == 3
        assert out1.count('"event": "kv_checkpoint_created"') == 3
        assert '"event": "kv_checkpoint_loaded"' not in out1

        # Turn 2 is a SliceCache hit: only KV loading happens (no mock_prefill, no kv_prefill)
        capsys.readouterr()
        _turn(executor, fake_clock)
        out2 = capsys.readouterr().out
        assert out2.count('"event": "kv_checkpoint_loaded"') == 3
        assert '"event": "kv_prefill"' not in out2
        assert '"event": "mock_prefill"' not in out2

        # Turn 3: lost chunk 0 file -> fallback warning + re-create; corrupt chunk 1 -> warning
        (settings.kv_dir / f"{sid}.0.kvpt").unlink()
        (settings.kv_dir / f"{sid}.1.kvpt").write_bytes(b"corrupt")
        capsys.readouterr()
        _turn(executor, fake_clock)
        out3 = capsys.readouterr().out
        assert "kv_checkpoint_file_missing" in out3
        assert "kv_checkpoint_load_failed" in out3
        assert out3.count('"event": "kv_prefill"') == 2
        assert out3.count('"event": "kv_checkpoint_created"') == 2
        events = [json.loads(line) for line in out3.splitlines() if line.startswith("{")]
        turn_log = next(e for e in events if e.get("event") == "turn_completed")
        assert turn_log["kv_checkpoint_used"] is True
        assert turn_log["kv_checkpoint_created"] is True


def test_kv_demand_load_skips_when_disabled(make_settings, fake_clock, capsule_factory) -> None:
    settings = _p4_settings(make_settings, kv_checkpoints_enabled=False)
    with TurnExecutor(settings, clock=fake_clock, session_id="p4") as executor:
        assert executor.kv_checkpoint_bank is None
        seed = _seed_capsule(executor, capsule_factory)
        out = _turn(executor, fake_clock)
        assert out.kv_checkpoint_created is False and out.kv_checkpoint_used is False
        assert executor.repository.list_kv_checkpoints(seed.capsule_id) == []
        assert not settings.kv_dir.exists() or list(settings.kv_dir.glob("*.kvpt")) == []


# --- PrefetchCache on demand load --------------------------------------------------------


def test_prefetch_hit_serves_capsule_from_ram_then_kv_from_prefetch(
    make_settings,
    fake_clock,
    capsule_factory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _p4_settings(make_settings)
    harness = _SyncHarness(settings, fake_clock)
    try:
        executor = harness.executor
        seed = _seed_capsule(executor, capsule_factory)
        sid = seed.capsule_id

        # Spy on file reads: a prefetched capsule must be served without reading chunks.
        calls: dict[str, list[Any]] = {"tokens": [], "table": []}
        original_tokens = CapsuleReader.read_chunk_tokens
        original_table = CapsuleReader.read_chunk_table

        def spy_tokens(self: CapsuleReader, path: Path, chunk_id: int) -> tuple[int, ...]:
            calls["tokens"].append(chunk_id)
            return original_tokens(self, path, chunk_id)

        def spy_table(self: CapsuleReader, path: Path) -> Any:
            calls["table"].append(path.name)
            return original_table(self, path)

        monkeypatch.setattr(CapsuleReader, "read_chunk_tokens", spy_tokens)
        monkeypatch.setattr(CapsuleReader, "read_chunk_table", spy_table)

        # Prefetch the capsule (no KV links yet -> the capsule file is unpacked into RAM).
        assert harness.prefetcher.schedule(sid) == (sid,)
        entry = harness.cache.peek(sid)
        assert entry is not None and entry.capsule == seed and entry.kv_checkpoints == ()
        capsys.readouterr()
        calls["tokens"].clear()  # ignore the prefetcher's own CapsuleReader.read_all call
        calls["table"].clear()

        # Turn 1: demand load consumes the prefetched capsule:
        #  - tokens come from RAM (slice_from_prefetch, no read_chunk_tokens/read_chunk_table)
        #  - there are still no KV checkpoints -> fake prefill + create (created=True)
        out1 = _turn(executor, fake_clock)
        assert out1.prefetch_hit is True
        assert out1.kv_checkpoint_used is False
        assert out1.kv_checkpoint_created is True
        assert sid not in harness.cache  # consumed (invalidated) and not kept twice
        assert calls["tokens"] == [] and calls["table"] == []
        payload = executor.cache.peek((sid, (0, 5)))
        assert payload is not None and payload.tokens == (1, 2, 3, 4, 5)
        out1_log = capsys.readouterr().out
        assert "prefetch_consumed" in out1_log
        assert "slice_from_prefetch" in out1_log
        assert "mock_prefill" not in out1_log
        assert out1_log.count('"event": "kv_prefill"') == 3
        assert '"event": "kv_checkpoint_loaded"' not in out1_log

        # Prefetch again: now the capsule has KV links -> unpacked checkpoints are cached.
        assert harness.prefetcher.schedule(sid) == (sid,)
        kv_entry = harness.cache.peek(sid)
        assert kv_entry is not None and kv_entry.capsule is None
        assert [cp.chunk_id for cp in kv_entry.kv_checkpoints] == [0, 1, 2]
        capsys.readouterr()

        # Turn 2: KV checkpoints come from the prefetched entry: no bank.load (pread), no
        # kv_prefill, no index rewrite. (Slice is a SliceCache hit -> no capsule reads.)
        links_before = executor.repository.list_kv_checkpoints(sid)
        out2 = _turn(executor, fake_clock)
        assert out2.prefetch_hit is True
        assert out2.kv_checkpoint_used is True
        assert out2.kv_checkpoint_created is False
        assert sid not in harness.cache
        # no chunk payloads were read; only the tiny chunk table maps slices to chunks
        assert calls["tokens"] == []
        assert calls["table"] == [f"{sid}.capsule"]
        assert executor.repository.list_kv_checkpoints(sid) == links_before
        out2_log = capsys.readouterr().out
        assert "prefetch_consumed" in out2_log
        assert out2_log.count('"event": "kv_checkpoint_from_prefetch"') == 3
        assert '"event": "kv_checkpoint_loaded"' not in out2_log
        assert '"event": "kv_prefill"' not in out2_log

        # Turn 3: nothing is prefetched this time -> existing checkpoints are loaded via
        # bank.load (pread): used=True, created=False, prefetch_hit=False.
        out3 = _turn(executor, fake_clock)
        assert out3.prefetch_hit is False
        assert out3.kv_checkpoint_used is True
        assert out3.kv_checkpoint_created is False
        out3_log = capsys.readouterr().out
        assert out3_log.count('"event": "kv_checkpoint_loaded"') == 3
        assert "prefetch_consumed" not in out3_log
        assert calls["tokens"] == []  # slice is still in the SliceCache
    finally:
        harness.close()


def test_prefetch_hit_turn_log_fields(
    make_settings, fake_clock, capsule_factory, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _p4_settings(make_settings)
    harness = _SyncHarness(settings, fake_clock)
    try:
        seed = _seed_capsule(harness.executor, capsule_factory)
        assert harness.prefetcher.schedule(seed.capsule_id) == (seed.capsule_id,)
        capsys.readouterr()
        out = _turn(harness.executor, fake_clock)
        assert out.prefetch_hit is True
        lines = capsys.readouterr().out.splitlines()
        events = [json.loads(line) for line in lines if line.startswith("{")]
        turn_log = next(e for e in events if e.get("event") == "turn_completed")
        assert turn_log["prefetch_hit"] is True
        assert turn_log["kv_checkpoint_created"] is True
        assert turn_log["kv_checkpoint_used"] is False
    finally:
        harness.close()


def test_slice_miss_with_prefetched_capsule_uses_ram_tokens(
    make_settings, fake_clock, capsule_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # KV checkpoints are disabled so the prefetch job unpacks the whole capsule file.
    # After the first turn the slice cache is cleared: the second turn has a slice miss and
    # must read tokens from the prefetched Capsule object in RAM instead of the file.
    settings = _p4_settings(make_settings, router_top_k=1, kv_checkpoints_enabled=False)
    harness = _SyncHarness(settings, fake_clock)
    try:
        executor = harness.executor
        seed = _seed_capsule(executor, capsule_factory)
        _turn(executor, fake_clock)
        # force the slice cache miss path on the next turn (SliceCache has no clear())
        for key in list(executor.cache):
            executor.cache.remove(key)
        assert harness.prefetcher.schedule(seed.capsule_id) == (seed.capsule_id,)
        entry = harness.cache.peek(seed.capsule_id)
        assert entry is not None and entry.capsule == seed and entry.kv_checkpoints == ()

        calls: list[int] = []
        original_tokens = CapsuleReader.read_chunk_tokens

        def spy_tokens(self: CapsuleReader, path: Path, chunk_id: int) -> tuple[int, ...]:
            calls.append(chunk_id)
            return original_tokens(self, path, chunk_id)

        monkeypatch.setattr(CapsuleReader, "read_chunk_tokens", spy_tokens)
        out = _turn(executor, fake_clock)
        assert out.prefetch_hit is True
        assert out.cache_misses == 1 and out.cache_hits == 0
        assert calls == []  # tokens came from the prefetched Capsule in RAM
        payload = executor.cache.peek((seed.capsule_id, (0, 5)))
        assert payload is not None and payload.tokens == (1, 2, 3, 4, 5)
    finally:
        harness.close()


# --- prefetch candidates (Q3): SEQ_NEXT first, SEMANTIC_KNN top-k, no outcome filter ----


def _build_anchor_scenario(
    executor: TurnExecutor, capsule_factory: Callable[..., Capsule]
) -> dict[str, Any]:
    """One routed anchor (summary == QUERY, history of session p4) + controlled neighbours."""
    repo = executor.repository
    anchor = capsule_factory(session_id="p4", seq=0, summary=QUERY)
    _put_capsule(executor, anchor)
    # Neighbours, each in its own session (no accidental SEQ edges between them).
    seq_next = capsule_factory(session_id="n1", seq=0, summary="сосед по seq")
    k1 = capsule_factory(session_id="n2", seq=0, summary="сосед один")
    k2 = capsule_factory(session_id="n3", seq=0, summary="сосед два")
    k3 = capsule_factory(session_id="n4", seq=0, summary="сосед три")
    low = capsule_factory(session_id="n5", seq=0, summary="сосед четыре")
    archived = capsule_factory(
        session_id="n6", seq=0, summary="архивный сосед", content_status=ContentStatus.ARCHIVED
    )
    for capsule in (seq_next, k1, k2, k3, low, archived):
        _put_capsule(executor, capsule)
    # Drop the automatically created outgoing KNN edges of the anchor, then add
    # controlled weights: archived 0.99 and a missing capsule 0.98 must be excluded; k1
    # 0.90 and k2 0.70 are the KNN top-2 above prefetch_min_score=0.5; low 0.40 and k3
    # 0.30 are below the threshold.
    for edge in repo.list_edges(src_id=str(anchor.capsule_id), kind=EdgeKind.SEMANTIC_KNN):
        repo.remove_edge(str(anchor.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN)
    missing_id = uuid7()
    for dst, weight in (
        (archived.capsule_id, 0.99),
        (missing_id, 0.98),
        (k1.capsule_id, 0.90),
        (k2.capsule_id, 0.70),
        (low.capsule_id, 0.40),
        (k3.capsule_id, 0.30),
    ):
        repo.add_edge(
            str(anchor.capsule_id),
            NodeType.CAPSULE,
            str(dst),
            NodeType.CAPSULE,
            EdgeKind.SEMANTIC_KNN,
            weight=weight,
        )
    repo.add_edge(
        str(anchor.capsule_id),
        NodeType.CAPSULE,
        str(seq_next.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.SEQ_NEXT,
    )
    return {
        "anchor": anchor,
        "seq_next": seq_next,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "low": low,
        "archived": archived,
        "missing_id": missing_id,
    }


def test_prefetch_candidates_seq_next_first_then_semantic_knn(
    make_settings, fake_clock, capsule_factory, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    settings = _p4_settings(make_settings, router_top_k=1, prefetch_min_score=0.5)
    harness = _SyncHarness(settings, fake_clock, session_id="p4")
    try:
        executor = harness.executor
        c = _build_anchor_scenario(executor, capsule_factory)
        capsys.readouterr()
        out = _turn(executor, fake_clock)
        assert [item.capsule_id for item in out.routed] == [c["anchor"].capsule_id]

        # SEQ_NEXT (limit 1) first, then SEMANTIC_KNN top-2 by edge weight above 0.5.
        assert out.prefetched == (
            c["seq_next"].capsule_id,
            c["k1"].capsule_id,
            c["k2"].capsule_id,
        )
        # sync prefetcher: unpacked capsules are cached in that order
        assert harness.cache.keys() == [
            c["seq_next"].capsule_id,
            c["k1"].capsule_id,
            c["k2"].capsule_id,
        ]
        for capsule_id in out.prefetched:
            entry = harness.cache.peek(capsule_id)
            assert entry is not None and entry.capsule is not None
        # below the threshold, archived, missing and the anchor itself are not candidates
        for name in ("k3", "low", "archived", "anchor"):
            assert c[name].capsule_id not in harness.cache
        assert c["missing_id"] not in harness.cache
        stats = harness.prefetcher.stats()
        assert (stats.scheduled, stats.completed, stats.failed) == (3, 3, 0)
        out_log = capsys.readouterr().out
        assert "prefetch_requested" in out_log
        assert '"candidates": 3' in out_log
    finally:
        harness.close()


def test_prefetch_candidates_dedupe_seq_next_and_knn(
    make_settings, fake_clock, capsule_factory
) -> None:
    settings = _p4_settings(make_settings, router_top_k=1, prefetch_min_score=0.5)
    harness = _SyncHarness(settings, fake_clock, session_id="p4")
    try:
        executor = harness.executor
        c = _build_anchor_scenario(executor, capsule_factory)
        # put SEQ_NEXT on the same capsule as the top KNN neighbour (k1): deduplicated
        executor.repository.remove_edge(
            str(c["anchor"].capsule_id), str(c["seq_next"].capsule_id), EdgeKind.SEQ_NEXT
        )
        executor.repository.add_edge(
            str(c["anchor"].capsule_id),
            NodeType.CAPSULE,
            str(c["k1"].capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEQ_NEXT,
        )
        out = _turn(executor, fake_clock)
        assert out.prefetched == (c["k1"].capsule_id, c["k2"].capsule_id)
        assert c["seq_next"].capsule_id not in harness.cache
    finally:
        harness.close()


def test_archived_capsule_is_not_a_prefetch_candidate(
    make_settings, fake_clock, capsule_factory
) -> None:
    settings = _p4_settings(make_settings, router_top_k=1)
    harness = _SyncHarness(settings, fake_clock, session_id="p4")
    try:
        executor = harness.executor
        seed = _seed_capsule(executor, capsule_factory)
        archived = capsule_factory(
            session_id="arch", seq=0, summary="архив", content_status=ContentStatus.ARCHIVED
        )
        _put_capsule(executor, archived)
        for edge in executor.repository.list_edges(
            src_id=str(seed.capsule_id), kind=EdgeKind.SEMANTIC_KNN
        ):
            executor.repository.remove_edge(
                str(seed.capsule_id), edge.dst_id, EdgeKind.SEMANTIC_KNN
            )
        executor.repository.add_edge(
            str(seed.capsule_id),
            NodeType.CAPSULE,
            str(archived.capsule_id),
            NodeType.CAPSULE,
            EdgeKind.SEQ_NEXT,
        )
        out = _turn(executor, fake_clock)
        assert out.prefetched == ()
        assert len(harness.cache) == 0
        assert harness.prefetcher.stats().scheduled == 0
    finally:
        harness.close()
