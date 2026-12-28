"""End-to-end tests of TurnExecutor on the mock model (real SQLite, files, zstd, cache)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest

from capsule_memory.buffer.sliding import SegmentKind
from capsule_memory.cache.eviction import SliceKey
from capsule_memory.cache.prefetch_cache import PrefetchCache
from capsule_memory.config import Settings
from capsule_memory.core.capsule import (
    Capsule,
    CapsulePayload,
    ProvenanceEdge,
    TraceEvent,
    uuid7,
)
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.header import DictionaryError
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import (
    FakeEncoder,
    SliceSelection,
    TurnExecutor,
    TurnInput,
    TurnOutput,
)
from capsule_memory.runtime.prefetch import Prefetcher

# Texts chosen so that FakeEncoder gives a stable rotation schedule with the settings below:
# turns 1-2 stay in the buffer, turn 3 rotates the first capsule; after that each turn rotates
# (the carried last turn + the new turn exceeds buffer_max_tokens=80).
QUERY_A = "рецепт борща"
QUERY_B = "погода на завтра"
NSI_SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"


def seed_nsi_database(settings: Settings) -> None:
    """Seed the NSI dictionary (TurnExecutor fails fast on an empty NSI database)."""
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, NSI_SEED_PATH)


def make_exec_settings(
    make_settings: Callable[..., Settings], **overrides: object
) -> Settings:
    params: dict[str, object] = {
        "ann_backend": "brute",
        # 64 dims keeps feature-hash collision noise low: the cosine std of unrelated
        # token bags is ~1/sqrt(dim), so with 64 the 0.5 slice threshold is ~4 sigma.
        "embedding_dim": 64,
        "buffer_max_tokens": 80,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "prefetch_enabled": True,
        "prefetch_queue_size": 32,
    }
    params.update(overrides)
    settings = make_settings(**params)
    seed_nsi_database(settings)
    return settings


@pytest.fixture
def executor(
    make_settings: Callable[..., Settings], fake_clock
) -> Iterator[TurnExecutor]:
    ex = TurnExecutor(
        make_exec_settings(make_settings), clock=fake_clock, session_id="it-session"
    )
    try:
        yield ex
    finally:
        ex.close()


def run_turn(executor: TurnExecutor, clock, text: str) -> TurnOutput:
    clock.advance(1.0)
    return executor.execute(TurnInput(text))


# --- FakeEncoder ------------------------------------------------------------------------


def test_fake_encoder_is_deterministic_and_validated() -> None:
    encoder = FakeEncoder(vocab_size=1000, embedding_dim=8)
    with pytest.raises(ValueError, match="vocab_size"):
        FakeEncoder(vocab_size=0)
    with pytest.raises(ValueError, match="embedding_dim"):
        FakeEncoder(embedding_dim=0)
    assert encoder.vocab_size == 1000 and encoder.embedding_dim == 8
    assert encoder.encode("") == []
    tokens = encoder.encode("капсульная память")
    assert tokens == encoder.encode("капсульная память")
    assert tokens == encoder.encode("капсульная память")  # repeatable, not random
    assert len(tokens) == (len("капсульная память".encode()) + 3) // 4
    assert all(0 <= token < 1000 for token in tokens)
    assert encoder.encode("другое") != tokens

    embedding = encoder.embed("текст")
    assert len(embedding) == 8
    assert embedding == encoder.embed("текст")
    assert sum(v * v for v in embedding) == pytest.approx(1.0)

    answer = encoder.generate("вопрос", tokens)
    assert answer == encoder.generate("вопрос", tokens)
    assert answer != encoder.generate("вопрос", [])
    assert answer != encoder.generate("другой вопрос", tokens)


# --- cold start, rotation, capsule file and index ---------------------------------------


def test_first_turns_rotate_buffer_into_draft_capsule(
    executor: TurnExecutor, fake_clock
) -> None:
    out1 = run_turn(executor, fake_clock, QUERY_A)
    assert out1.turn_index == 1
    assert out1.routed == () and out1.slice_uses == ()
    assert out1.rotated_capsule_id is None
    assert out1.cache_hits == 0 and out1.cache_misses == 0
    assert out1.answer.startswith("Мок-ответ на «рецепт борща»")
    assert len(out1.answer_tokens) > 0
    assert out1.buffer_tokens == len(executor.encoder.encode(QUERY_A)) + len(out1.answer_tokens)

    out2 = run_turn(executor, fake_clock, QUERY_B)
    assert out2.rotated_capsule_id is None  # 78 tokens < 80 threshold
    assert executor.repository.list_session("it-session") == []

    out3 = run_turn(executor, fake_clock, QUERY_A)
    capsule_id = out3.rotated_capsule_id
    assert capsule_id is not None
    assert out3.rotation_retention is not None
    assert out3.rotation_retention.value == "last_turn"
    assert out3.rotation_tokens > executor.settings.buffer_max_tokens
    # last turn stays as the seed of the next buffer
    assert out3.buffer_tokens < executor.settings.buffer_max_tokens
    assert [segment.kind for segment in executor.buffer.segments] == [
        SegmentKind.USER,
        SegmentKind.ANSWER,
    ]
    assert all(
        segment.provenance is not None
        and segment.provenance.source_capsule_id == capsule_id
        and segment.provenance.reason == "rotation_carry"
        for segment in executor.buffer.segments
    )

    # Index node
    record = executor.repository.get_capsule(capsule_id)
    assert record is not None
    assert record.session_id == "it-session"
    assert record.seq == 0
    assert record.outcome is Outcome.DRAFT
    assert record.content_status is ContentStatus.ACTIVE
    assert record.summary == QUERY_A
    assert record.token_count == out3.rotation_tokens
    assert record.file_path is not None and record.file_path.exists()
    assert record.file_path.parent == executor.settings.capsules_dir
    assert len(record.content_hash) == 64

    # Capsule file roundtrip
    reader = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path)
    capsule = reader.read_all(record.file_path)
    assert capsule.capsule_id == capsule_id
    assert capsule.outcome is Outcome.DRAFT
    assert capsule.token_count == out3.rotation_tokens
    assert capsule.payload.query == QUERY_A
    assert capsule.payload.answer == out3.answer
    # Turns 1-2 happened before any rotation, so their events are all in C0's trace.
    assert [event.kind for event in capsule.payload.trace] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [event.content for event in capsule.payload.trace if event.kind == "user"] == [
        QUERY_A,
        QUERY_B,
        QUERY_A,
    ]
    assert capsule.provenance_edges == ()
    # Six segments went into C0: user+answer of turns 1, 2 and 3 -> six contiguous chunks.
    user_a = len(executor.encoder.encode(QUERY_A))
    user_b = len(executor.encoder.encode(QUERY_B))
    expected_ranges: list[TokenRange] = []
    offset = 0
    for size in (
        user_a,
        len(out1.answer_tokens),
        user_b,
        len(out2.answer_tokens),
        user_a,
        len(out3.answer_tokens),
    ):
        expected_ranges.append(TokenRange(offset, offset + size))
        offset += size
    assert offset == out3.rotation_tokens == 115
    assert [chunk.token_range for chunk in capsule.chunks] == expected_ranges
    assert [chunk.chunk_id for chunk in capsule.chunks] == [0, 1, 2, 3, 4, 5]

    # Edges: CHUNK_OF per chunk, no SEQ/PROVENANCE/KNN for the very first capsule
    chunk_of = executor.repository.list_edges(str(capsule_id), kind=EdgeKind.CHUNK_OF)
    assert len(chunk_of) == len(capsule.chunks) == 6
    assert executor.repository.list_edges(str(capsule_id), kind=EdgeKind.PROVENANCE) == []
    assert executor.repository.list_edges(str(capsule_id), kind=EdgeKind.SEQ_PREV) == []
    assert executor.repository.list_edges(str(capsule_id), kind=EdgeKind.SEMANTIC_KNN) == []

    # Outcome window opened for the new draft; router can see it later
    assert executor.tracker.open_drafts() == (capsule_id,)
    assert [hit.capsule_id for hit in executor.repository.find_similar(QUERY_A, 1)] == [
        capsule_id
    ]


# --- cache hits, outcomes, prefetch eligibility, provenance edges -----------------------


def _run_standard_scenario(executor: TurnExecutor, clock) -> dict[str, TurnOutput]:
    texts = [
        QUERY_A,  # t1
        QUERY_B,  # t2
        QUERY_A,  # t3 -> C0 draft
        "спасибо, всё верно",  # t4 -> C0 obs 1 (positive); C1 draft
        "ок, продолжай",  # t5 -> C0 confirmed; C1 obs 1; C2 draft
        QUERY_A,  # t6 -> C1 inferred; C2 obs 1; C3 draft
    ]
    outputs: dict[str, TurnOutput] = {}
    for index, text in enumerate(texts, start=1):
        outputs[f"t{index}"] = run_turn(executor, clock, text)
    return outputs


def test_slice_cache_hits_and_access_stats(
    executor: TurnExecutor, fake_clock
) -> None:
    outputs = _run_standard_scenario(executor, fake_clock)
    c0 = outputs["t3"].rotated_capsule_id
    c1 = outputs["t4"].rotated_capsule_id
    c2 = outputs["t5"].rotated_capsule_id
    assert c0 is not None and c1 is not None and c2 is not None

    # t4: history capsule C0 is loaded from disk; no query match -> fallback tail -> miss
    t4_uses = outputs["t4"].slice_uses
    assert [(u.capsule_id, u.selection, u.cache_hit) for u in t4_uses] == [
        (c0, SliceSelection.FALLBACK_TAIL, False)
    ]
    assert t4_uses[0].score is None and t4_uses[0].chunk_id is None
    assert outputs["t4"].cache_hits == 0 and outputs["t4"].cache_misses == 1

    # t5: history C1 is a fallback miss; C0 (ANN-routed) has no chunk match either -> its
    # identical fallback tail is served from the slice cache
    t5_uses = {(u.capsule_id, u.selection): u for u in outputs["t5"].slice_uses}
    assert len(t5_uses) == len(outputs["t5"].slice_uses) == 2
    assert t5_uses[(c1, SliceSelection.FALLBACK_TAIL)].cache_hit is False
    cached_c0 = t5_uses[(c0, SliceSelection.FALLBACK_TAIL)]
    assert cached_c0.cache_hit is True
    assert cached_c0.slice_range == t4_uses[0].slice_range
    assert outputs["t5"].cache_hits == 1 and outputs["t5"].cache_misses == 1

    # t6 repeats QUERY_A verbatim -> chunk ANN picks the chunks whose tokens are exactly
    # QUERY_A's tokens (score 1.0), one per capsule that contains a copy of that text:
    # C0's user chunks 0 and 4, and C1's carried-over chunk 0. C2 has no matching chunk
    # and falls back to the trailing window.
    t6_uses = outputs["t6"].slice_uses
    ann_uses = [u for u in t6_uses if u.selection is SliceSelection.ANN_CHUNK]
    fallback_uses = [u for u in t6_uses if u.selection is SliceSelection.FALLBACK_TAIL]
    assert {(u.capsule_id, u.chunk_id) for u in ann_uses} == {(c0, 0), (c0, 4), (c1, 0)}
    assert all(
        u.score is not None and u.score == pytest.approx(1.0, abs=1e-5) for u in ann_uses
    )
    assert [(u.capsule_id, u.cache_hit) for u in fallback_uses] == [(c2, False)]
    assert outputs["t6"].cache_hits == 0 and outputs["t6"].cache_misses == len(t6_uses)
    query_tokens = tuple(executor.encoder.encode(QUERY_A))
    for use in ann_uses:
        # an ANN slice is exactly the selected chunk of the source capsule
        chunks = executor.repository.store.list_chunks(use.capsule_id)
        chunk = next(c for c in chunks if c.chunk_id == use.chunk_id)
        assert use.slice_range == TokenRange(chunk.token_start, chunk.token_end)
        assert chunk.token_end - chunk.token_start == len(query_tokens)
        key = (use.capsule_id, (use.slice_range.start, use.slice_range.end))
        payload = executor.cache.peek(key)
        assert payload is not None and payload.tokens == query_tokens
        assert payload.reason == "ann_chunk"
        assert payload.metadata["selection"] == "ann_chunk"
    fallback = fallback_uses[0]
    assert fallback.score is None and fallback.chunk_id is None
    c2_row = executor.repository.get_capsule(c2)
    assert c2_row is not None
    assert fallback.slice_range == TokenRange(
        c2_row.token_count - executor.settings.slice_fallback_tokens, c2_row.token_count
    )

    # Router: history wins with score 1.0; t6 finds C0 by ANN (identical summary text).
    assert outputs["t5"].routed[0].capsule_id == c1
    assert outputs["t5"].routed[0].source == "history"
    t6_top = outputs["t6"].routed[0]
    assert t6_top.score == pytest.approx(1.0, abs=1e-5)
    assert t6_top.source in {"history", "ann"}
    assert {c.capsule_id for c in outputs["t6"].routed} >= {c0, c1, c2}

    # Step 9: access_count and attention_ema updated once per demand-loaded capsule.
    # C0 is used at t4, t5, t6 -> count 3, ema: 0 -> 0.3 -> 0.51 -> 0.657
    record_c0 = executor.repository.get_capsule(c0)
    assert record_c0 is not None
    assert record_c0.access_count == 3
    assert record_c0.attention_ema == pytest.approx(0.3 + 0.7 * (0.3 + 0.7 * 0.3))
    record_c1 = executor.repository.get_capsule(c1)
    assert record_c1 is not None and record_c1.access_count == 2  # t5, t6
    record_c2 = executor.repository.get_capsule(c2)
    assert record_c2 is not None and record_c2.access_count == 1  # t6

    stats = executor.cache.stats()
    assert stats.evictions == 0
    assert stats.hits == 1
    assert stats.misses == 6
    assert stats.hit_rate == pytest.approx(1 / 7)
    assert stats.entries == 6  # C0 tail, C1 tail, C0#0, C0#4, C1#0, C2 tail
    assert stats.pinned_entries == 0  # nothing is active after the last rotation


def test_outcome_finalization_and_prefetch_candidates(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    """Phase 4: the confirmed/inferred prefetch filter is gone (drafts are prefetched).

    A synchronous prefetcher keeps candidate/prefetch_hit assertions deterministic.
    """
    settings = make_exec_settings(make_settings)
    cache = PrefetchCache(settings.prefetch_cache_max_bytes)
    prefetch_repo = SqliteIndexRepository.from_settings(settings)
    prefetcher = Prefetcher.from_settings(prefetch_repo, cache, settings, sync=True)
    try:
        with TurnExecutor(
            settings,
            clock=fake_clock,
            session_id="it-session",
            prefetcher=prefetcher,
            prefetch_cache=cache,
        ) as executor:
            assert executor.prefetch_cache is cache
            outputs = _run_standard_scenario(executor, fake_clock)
            c0 = outputs["t3"].rotated_capsule_id
            c1 = outputs["t4"].rotated_capsule_id
            c2 = outputs["t5"].rotated_capsule_id
            c3 = outputs["t6"].rotated_capsule_id
            assert c0 and c1 and c2 and c3

            # Finalizations happen in the turn that observes the closing signal.
            assert outputs["t4"].finalized == ()
            assert [(t.capsule_id, t.outcome, t.reason) for t in outputs["t5"].finalized] == [
                (c0, Outcome.CONFIRMED, "window_turns")
            ]
            assert [(t.capsule_id, t.outcome, t.reason) for t in outputs["t6"].finalized] == [
                (c1, Outcome.INFERRED, "window_turns")
            ]
            assert executor.repository.get_capsule(c0).outcome is Outcome.CONFIRMED  # type: ignore[union-attr]
            assert executor.repository.get_capsule(c1).outcome is Outcome.INFERRED  # type: ignore[union-attr]
            assert executor.repository.get_capsule(c2).outcome is Outcome.DRAFT  # type: ignore[union-attr]
            assert executor.repository.get_capsule(c3).outcome is Outcome.DRAFT  # type: ignore[union-attr]
            assert executor.tracker.open_drafts() == (c2, c3)
            assert executor.repository.list_session("it-session")[0].outcome is Outcome.CONFIRMED
            # Storage file still has the original draft outcome; final outcome lives in index.
            c0_path = executor.settings.capsules_dir / f"{c0}.capsule"
            c0_meta = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path).read_meta(
                c0_path
            )
            assert c0_meta.outcome is Outcome.DRAFT

            # Draft capsules are visible to the router (history at t4 is C0, still draft) ...
            assert outputs["t4"].routed[0].capsule_id == c0
            assert outputs["t4"].routed[0].source == "history"

            # Phase 4 (Q3): prefetch has no outcome filter. Anchors are the capsules touched
            # this turn; candidates are their SEQ_NEXT (1) + SEMANTIC_KNN top-k above the
            # threshold. Fresh draft capsules are exactly the useful prefetch targets.
            assert outputs["t3"].prefetched == ()
            # t4 creates C1 (still draft at that moment) after C0: C0's SEQ_NEXT candidate
            # C1 is prefetched even though its outcome is draft (checked live in
            # test_draft_capsules_are_prefetched_regardless_of_outcome).
            assert c1 in outputs["t4"].prefetched
            # t5 demand-loads the prefetched C1 -> prefetch hit; no outcome needed.
            assert outputs["t5"].prefetch_hit is True
            # t5 creates a fresh draft C2 after C1 -> C2 is prefetched via C1's SEQ_NEXT.
            assert c2 in outputs["t5"].prefetched
            # t6 consumes the prefetched C2 and prefetches the new draft C3.
            assert outputs["t6"].prefetch_hit is True
            assert c3 in outputs["t6"].prefetched

            # Every prefetched capsule exists and is not archived (the only exclusion).
            for output in outputs.values():
                for capsule_id in output.prefetched:
                    row = executor.repository.get_capsule(capsule_id)
                    assert row is not None
                    assert row.content_status is not ContentStatus.ARCHIVED
            stats = prefetcher.stats()
            assert stats.scheduled == stats.completed
            assert stats.failed == 0
            assert prefetcher.scheduled_count == 0
    finally:
        prefetcher.close()
        prefetch_repo.close()


def test_provenance_and_sequence_edges_are_persisted(
    executor: TurnExecutor, fake_clock
) -> None:
    outputs = _run_standard_scenario(executor, fake_clock)
    c0 = outputs["t3"].rotated_capsule_id
    c1 = outputs["t4"].rotated_capsule_id
    assert c0 is not None and c1 is not None

    # C1 was built from the carried last turn of C0 (two segments) plus the fallback slice
    # pasted from C0 at t4.
    edges = executor.repository.list_edges(str(c1), kind=EdgeKind.PROVENANCE)
    assert {edge.dst_id for edge in edges} == {str(c0)}
    reasons = sorted(edge.metadata["reason"] for edge in edges if edge.metadata is not None)
    assert reasons == ["fallback_tail", "rotation_carry", "rotation_carry"]
    for edge in edges:
        assert edge.metadata is not None
        start, end = edge.metadata["slice_range"]
        assert 0 <= start < end <= executor.repository.get_capsule(c0).token_count  # type: ignore[union-attr]

    # The same provenance edges are inside the capsule file META.
    c1_path = executor.settings.capsules_dir / f"{c1}.capsule"
    meta = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path).read_meta(c1_path)
    assert len(meta.provenance_edges) == 3
    assert {edge.source_capsule_id for edge in meta.provenance_edges} == {c0}
    assert any(
        edge.reason == "fallback_tail"
        and edge.slice_range == outputs["t4"].slice_uses[0].slice_range
        for edge in meta.provenance_edges
    )

    # C3 (rotated at t6) was built with chunk-ANN slices: its provenance reasons include
    # "ann_chunk" for C0 and C1 plus a "fallback_tail" for C2 and a "rotation_carry".
    c3 = outputs["t6"].rotated_capsule_id
    assert c3 is not None
    c3_edges = executor.repository.list_edges(str(c3), kind=EdgeKind.PROVENANCE)
    ann_edges = [
        edge
        for edge in c3_edges
        if edge.metadata is not None and edge.metadata.get("reason") == "ann_chunk"
    ]
    assert {edge.dst_id for edge in ann_edges} == {str(c0), str(c1)}
    assert len(ann_edges) == 3  # C0 chunk 0, C0 chunk 4, C1 chunk 0
    query_len = len(executor.encoder.encode(QUERY_A))
    for edge in ann_edges:
        assert edge.metadata is not None
        start, end = edge.metadata["slice_range"]
        assert end - start == query_len
    c3_reasons = sorted(edge.metadata["reason"] for edge in c3_edges if edge.metadata)
    assert c3_reasons == ["ann_chunk", "ann_chunk", "ann_chunk", "fallback_tail", "rotation_carry"]

    # SEQ_NEXT / SEQ_PREV chain.
    assert executor.repository.neighbors(c0, EdgeKind.SEQ_NEXT) == [c1]
    assert executor.repository.neighbors(c1, EdgeKind.SEQ_PREV) == [c0]
    # SEMANTIC_KNN edges are weighted by similarity and always bidirectional.
    knn_edges = executor.repository.list_edges(kind=EdgeKind.SEMANTIC_KNN)
    assert knn_edges
    for edge in knn_edges:
        assert edge.weight is not None and -1.0001 <= edge.weight <= 1.0001
        reverse = executor.repository.list_edges(edge.dst_id, kind=EdgeKind.SEMANTIC_KNN)
        assert any(back.dst_id == edge.src_id for back in reverse)
    assert len(executor.repository.list_session("it-session")) == 4


# --- eviction by watermark --------------------------------------------------------------


def test_watermark_eviction_evicts_slices_not_capsules(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    # capacity 1200 -> high 1080, low 840. A 64-token fallback slice is 576 bytes, an ANN
    # chunk slice of QUERY_A (6 tokens) is 112 bytes.
    settings = make_exec_settings(make_settings, cache_capacity_bytes=1200)
    with TurnExecutor(settings, clock=fake_clock, session_id="evict-session") as executor:
        outputs = _run_standard_scenario(executor, fake_clock)
        evictions: list[SliceKey] = [
            key for out in outputs.values() for key in out.evicted_keys
        ]
        assert evictions, "expected watermark eviction during the scenario"
        assert outputs["t4"].evicted_keys == ()
        # t5: the C0 fallback slice is evicted when C1+C0 slices do not fit, is re-loaded,
        # and is evicted again by the end-of-turn watermark pass after the rotation unpins it.
        assert len(outputs["t5"].evicted_keys) == 2
        assert {key[0] for key in outputs["t5"].evicted_keys} == {
            outputs["t3"].rotated_capsule_id
        }
        # t6: the C1 fallback slice is evicted to make room for the small ANN chunk slices.
        c1 = outputs["t4"].rotated_capsule_id
        assert [key[0] for key in outputs["t6"].evicted_keys] == [c1]
        stats = executor.cache.stats()
        assert stats.evictions == len(evictions) == 3
        assert stats.hits == 0  # the C0 slice was evicted before it could be reused
        # every evicted slice in this scenario is a 64-token fallback slice (576 B)
        assert stats.evicted_bytes == 3 * 576
        # Watermark invariant: after the turn the cache never exceeds the high watermark
        # (cutting down to the low watermark applies only once eviction has started).
        assert executor.cache.size_bytes <= executor.cache.high_watermark_bytes
        assert stats.entries == 4  # C0#0, C0#4, C1#0 (112 B each) + C2 fallback (576 B)
        # Evicted key = (capsule_id, slice_range); every evicted slice belonged to a
        # capsule that is still on disk and in the index as an active capsule.
        session_ids = {row.capsule_id for row in executor.repository.list_session("evict-session")}
        for capsule_id, slice_range in evictions:
            assert capsule_id in session_ids
            record = executor.repository.get_capsule(capsule_id)
            assert record is not None and record.content_status is ContentStatus.ACTIVE
            assert record.file_path is not None and record.file_path.exists()
            assert slice_range[1] - slice_range[0] == settings.slice_fallback_tokens
        # Cache eviction is not capsule eviction: all four capsules still exist.
        assert len(session_ids) == 4
        # No slice was served from the cache in this run (evicted before reuse).
        assert all(not use.cache_hit for out in outputs.values() for use in out.slice_uses)


def test_cache_status_is_derived_from_slice_cache(
    executor: TurnExecutor, fake_clock
) -> None:
    c0 = None
    for text in (QUERY_A, QUERY_B, QUERY_A):
        out = run_turn(executor, fake_clock, text)
        c0 = out.rotated_capsule_id or c0
    assert c0 is not None
    # C0 is not in the cache yet, but the capsule is active on disk.
    assert executor.cache.status_of_capsule(c0).value == "evicted"
    assert executor.repository.get_capsule(c0).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]

    out4 = run_turn(executor, fake_clock, "расскажи про суп")  # C0 is history -> slice loaded
    assert out4.slice_uses[0].capsule_id == c0
    c1 = out4.rotated_capsule_id
    assert c1 is not None
    # C0's slice stayed in the cache after rotation -> WARM; C1 has nothing cached -> EVICTED.
    assert executor.cache.status_of_capsule(c0).value == "warm"
    assert executor.cache.status_of_capsule(c1).value == "evicted"
    record_c0 = executor.repository.get_capsule(c0)
    assert record_c0 is not None and record_c0.content_status is ContentStatus.ACTIVE

    out5 = run_turn(executor, fake_clock, "ещё вопрос")  # C1 (draft history) -> slice loaded
    assert out5.slice_uses[0].capsule_id == c1
    assert executor.cache.status_of_capsule(c0).value == "warm"
    assert executor.cache.status_of_capsule(c1).value == "warm"
    # Cache status is ephemeral: it never leaks into the SQLite record.
    record_c1 = executor.repository.get_capsule(c1)
    assert record_c1 is not None and not hasattr(record_c1, "cache_status")


# --- time-based outcome windows ---------------------------------------------------------


def test_time_based_unknown_and_tick(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    settings = make_exec_settings(
        make_settings, outcome_window_turns=5, outcome_window_seconds=30.0
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="timed") as executor:
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            out = run_turn(executor, fake_clock, text)
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        assert executor.repository.get_capsule(c0).outcome is Outcome.DRAFT  # type: ignore[union-attr]

        fake_clock.advance(29.0)
        assert executor.tick() == []
        fake_clock.advance(2.0)  # 32s since the draft was registered
        transitions = executor.tick()
        assert [(t.capsule_id, t.outcome, t.reason) for t in transitions] == [
            (c0, Outcome.UNKNOWN, "window_seconds")
        ]
        assert executor.repository.get_capsule(c0).outcome is Outcome.UNKNOWN  # type: ignore[union-attr]
        assert executor.tracker.open_drafts() == ()
        assert executor.tick() == []


def test_window_with_observation_finalizes_as_inferred_by_time(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    settings = make_exec_settings(
        make_settings, outcome_window_turns=5, outcome_window_seconds=30.0
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="timed-inferred") as executor:
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            out = run_turn(executor, fake_clock, text)
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        fake_clock.advance(10.0)
        run_turn(executor, fake_clock, "продолжай")  # 1 observed turn, no signal
        assert executor.repository.get_capsule(c0).outcome is Outcome.DRAFT  # type: ignore[union-attr]
        fake_clock.advance(25.0)  # > 30s since registration
        transitions = executor.tick()
        outcomes = {t.capsule_id: t.outcome for t in transitions}
        assert outcomes[c0] is Outcome.INFERRED


# --- demand load: partial chunk reads ---------------------------------------------------


def test_demand_load_reads_only_chunks_overlapping_the_slice(
    make_settings: Callable[..., Settings],
    fake_clock,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_exec_settings(
        make_settings,
        buffer_max_tokens=10_000,  # no rotation: only the seeded capsule exists
        slice_fallback_tokens=64,
        router_top_k=1,
        semantic_knn_k=1,
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="reader-session") as executor:
        seed_id = uuid7()
        seed = capsule_factory(
            capsule_id=seed_id,
            session_id="seed-session",
            seq=0,
            summary="уникальный запрос про борщ",
            chunks=(
                Chunk(chunk_id=10, token_range=TokenRange(0, 100), tokens=tuple(range(0, 100))),
                Chunk(
                    chunk_id=20, token_range=TokenRange(100, 200), tokens=tuple(range(100, 200))
                ),
                Chunk(
                    chunk_id=30, token_range=TokenRange(200, 300), tokens=tuple(range(200, 300))
                ),
            ),
        )
        seed_path = settings.capsules_dir / "seed.capsule"
        CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(seed, seed_path)
        # Register through the executor's own repository so its in-memory ANN sees the seed.
        executor.repository.create_capsule(seed, file_path=seed_path)

        calls: dict[str, list[object]] = {
            "chunk_tokens": [],
            "chunk_table": [],
            "meta": [],
            "chunk": [],
        }
        original_tokens = CapsuleReader.read_chunk_tokens
        original_table = CapsuleReader.read_chunk_table
        original_meta = CapsuleReader.read_meta
        original_chunk = CapsuleReader.read_chunk

        def spy_tokens(
            self: CapsuleReader, path: Path, chunk_id: int
        ) -> tuple[int, ...]:
            calls["chunk_tokens"].append(chunk_id)
            return original_tokens(self, path, chunk_id)

        def spy_table(self: CapsuleReader, path: Path):
            calls["chunk_table"].append(path.name)
            return original_table(self, path)

        def spy_meta(self: CapsuleReader, path: Path):
            calls["meta"].append(path.name)
            return original_meta(self, path)

        def spy_chunk(self: CapsuleReader, path: Path, chunk_id: int) -> bytes:
            calls["chunk"].append(chunk_id)
            return original_chunk(self, path, chunk_id)

        monkeypatch.setattr(CapsuleReader, "read_chunk_tokens", spy_tokens)
        monkeypatch.setattr(CapsuleReader, "read_chunk_table", spy_table)
        monkeypatch.setattr(CapsuleReader, "read_meta", spy_meta)
        monkeypatch.setattr(CapsuleReader, "read_chunk", spy_chunk)

        fake_clock.advance(1.0)
        out = executor.execute(TurnInput("уникальный запрос про борщ"))

        assert [c.capsule_id for c in out.routed] == [seed_id]
        assert out.routed[0].source == "ann"
        assert out.cache_misses == 1 and out.cache_hits == 0
        use = out.slice_uses[0]
        # Tail window of 64 tokens: [236, 300) lies entirely inside chunk 30 (200..300).
        assert use.slice_range == TokenRange(236, 300)
        expected_tokens = tuple(range(236, 300))
        # Only the overlapping chunk was read; the other chunks, META and payload untouched.
        assert calls["chunk_tokens"] == [30]
        assert calls["chunk"] == []
        assert calls["meta"] == []
        assert calls["chunk_table"] == ["seed.capsule"]
        payload = executor.cache.peek((seed_id, (236, 300)))
        assert payload is not None
        assert payload.tokens == expected_tokens
        slice_segments = [s for s in executor.buffer.segments if s.kind is SegmentKind.SLICE]
        assert len(slice_segments) == 1
        assert slice_segments[0].tokens == expected_tokens
        assert slice_segments[0].provenance is not None
        assert slice_segments[0].provenance.slice_range == TokenRange(236, 300)
        # The slice is pinned while it is part of the active buffer.
        assert payload.pinned is True
        assert executor.cache.status_of_capsule(seed_id).value == "hot"
        # Seed capsule usage accounted in the index.
        record = executor.repository.get_capsule(seed_id)
        assert record is not None and record.access_count == 1
        assert record.attention_ema == pytest.approx(0.3)
        # no SEQ_NEXT / SEMANTIC_KNN edges from the seed -> no prefetch candidates
        assert out.prefetched == ()
        # Phase 4: the demanded chunk (30) got a KV checkpoint created by fake prefill
        assert out.kv_checkpoint_created is True and out.kv_checkpoint_used is False
        kv_link = executor.repository.kv_checkpoint_path(seed_id, 30)
        assert kv_link == settings.kv_dir / f"{seed_id}.30.kvpt"
        assert kv_link.exists()
        assert executor.repository.list_kv_checkpoints(seed_id) == [(30, kv_link, fake_clock())]


# --- restart, config and lifecycle ------------------------------------------------------


def test_restart_continues_session_sequence_and_rebuilds_ann(
    make_settings: Callable[..., Settings],
    fake_clock,
) -> None:
    settings = make_exec_settings(make_settings)
    with TurnExecutor(settings, clock=fake_clock, session_id="restart") as first:
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            out = run_turn(first, fake_clock, text)
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        out4 = run_turn(first, fake_clock, "ещё")
        c1 = out4.rotated_capsule_id
        assert c1 is not None
        assert first.repository.next_seq("restart") == 2

    with TurnExecutor(settings, clock=fake_clock, session_id="restart") as second:
        # ANN was rebuilt from SQLite: the old capsules are found again.
        hits = second.repository.find_similar(QUERY_A, 3)
        assert c0 in {hit.capsule_id for hit in hits}
        out5 = run_turn(second, fake_clock, "продолжаем разговор")
        assert out5.routed[0].capsule_id == c1  # session history restored from SQLite
        assert out5.routed[0].source == "history"
        c2 = out5.rotated_capsule_id
        assert c2 is not None
        record = second.repository.get_capsule(c2)
        assert record is not None and record.seq == 2
        assert second.repository.neighbors(c1, EdgeKind.SEQ_NEXT) == [c2]
        assert second.repository.neighbors(c2, EdgeKind.SEQ_PREV) == [c1]

    # Closing is idempotent and further turns are rejected.
    second.close()
    with pytest.raises(RuntimeError, match="closed"):
        second.execute(TurnInput("поздно"))


def test_executor_without_dictionary_writes_plain_capsules(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    settings = make_exec_settings(make_settings, zstd_dict_path=None)
    with TurnExecutor(settings, clock=fake_clock, session_id="plain") as executor:
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            out = run_turn(executor, fake_clock, text)
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        path = settings.capsules_dir / f"{c0}.capsule"
        assert CapsuleReader(None).read_header(path).comp_id == 0x02
        assert CapsuleReader(None).read_all(path).capsule_id == c0


def test_executor_fails_fast_on_missing_dictionary(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    settings = make_exec_settings(
        make_settings, zstd_dict_path=tmp_path / "missing.dict"
    )
    with pytest.raises(DictionaryError, match="not found"):
        TurnExecutor(settings, session_id="no-dict")


def test_executor_accepts_injected_prefetcher_and_can_disable_it(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> None:
    settings = make_exec_settings(make_settings)
    cache = PrefetchCache(settings.prefetch_cache_max_bytes)
    prefetch_repo = SqliteIndexRepository.from_settings(settings)
    injected = Prefetcher.from_settings(prefetch_repo, cache, settings, sync=True)
    try:
        with TurnExecutor(
            settings,
            clock=fake_clock,
            session_id="injected",
            prefetcher=injected,
            prefetch_cache=cache,
        ) as executor:
            assert executor.prefetcher is injected
            assert executor.prefetch_cache is cache
            outputs = _run_standard_scenario(executor, fake_clock)
            assert any(out.prefetched for out in outputs.values())  # sync prefetcher ran
            assert injected.stats().completed > 0
        # injected prefetcher is owned by the caller and stays open
        assert injected.is_closed is False
    finally:
        injected.close()
        prefetch_repo.close()

    disabled = make_exec_settings(
        make_settings,
        prefetch_enabled=False,
        kv_checkpoints_enabled=False,
        data_dir=tmp_path / "disabled-data",
    )
    with TurnExecutor(disabled, clock=fake_clock, session_id="no-prefetch") as executor:
        assert executor.prefetcher is None
        assert executor.kv_checkpoint_bank is None
        outputs = _run_standard_scenario(executor, fake_clock)
        assert all(out.prefetched == () for out in outputs.values())
        assert all(out.prefetch_hit is False for out in outputs.values())
        assert all(out.kv_checkpoint_used is False for out in outputs.values())
        assert all(out.kv_checkpoint_created is False for out in outputs.values())
        assert not disabled.kv_dir.exists() or list(disabled.kv_dir.glob("*.kvpt")) == []
        assert executor.execute(TurnInput("ещё")).turn_index == 7


def test_zero_token_capsule_is_skipped_by_demand_load(
    executor: TurnExecutor, fake_clock
) -> None:
    # A capsule with zero tokens in the index yields no slice and is skipped by demand load.
    empty = Capsule(
        capsule_id=uuid7(),
        timestamp=fake_clock(),
        session_id="it-session",
        seq=0,
        tokenizer_id=executor.settings.tokenizer_id,
        model_id=executor.settings.model_id,
        nsi_version=executor.settings.nsi_version,
        payload=CapsulePayload(query=QUERY_A, trace=(), answer=""),
        chunks=(),
    )
    executor.repository.create_capsule(empty)
    out = run_turn(executor, fake_clock, QUERY_A)
    assert out.slice_uses == ()
    assert out.cache_misses == 0
    assert out.rotated_capsule_id is None


def test_graph_metadata_uses_expected_node_types(executor: TurnExecutor, fake_clock) -> None:
    outputs = _run_standard_scenario(executor, fake_clock)
    c0 = outputs["t3"].rotated_capsule_id
    assert c0 is not None
    edges = executor.repository.list_edges()
    assert edges
    for edge in edges:
        if edge.kind is EdgeKind.CHUNK_OF:
            assert edge.src_type is NodeType.CAPSULE and edge.dst_type is NodeType.CHUNK
        elif edge.kind is EdgeKind.IN_GROUP:
            assert edge.src_type is NodeType.CAPSULE and edge.dst_type is NodeType.NSI_ENTRY
        else:
            assert edge.src_type is NodeType.CAPSULE and edge.dst_type is NodeType.CAPSULE
    # every PROVENANCE edge points to an existing capsule
    for edge in executor.repository.list_edges(kind=EdgeKind.PROVENANCE):
        assert executor.repository.get_capsule(UUID(edge.dst_id)) is not None


def test_capsule_payload_contains_trace_with_tool_call(
    executor: TurnExecutor, fake_clock
) -> None:
    outputs = _run_standard_scenario(executor, fake_clock)
    c1 = outputs["t4"].rotated_capsule_id
    assert c1 is not None
    path = executor.settings.capsules_dir / f"{c1}.capsule"
    capsule = CapsuleReader.from_dict_path(executor.settings.zstd_dict_path).read_all(path)
    kinds = [event.kind for event in capsule.payload.trace]
    assert "tool_call" in kinds
    tool_events = [event for event in capsule.payload.trace if event.kind == "tool_call"]
    assert tool_events[0].tool_name == "memory.demand_load"
    assert tool_events[0].content is not None
    assert '"cache_hit":false' in tool_events[0].content
    assert capsule.payload.query == "спасибо, всё верно"
    assert capsule.payload.answer == outputs["t4"].answer
    assert isinstance(capsule.provenance_edges[0], ProvenanceEdge)
    assert any(event == TraceEvent(kind="user", content=QUERY_A) for event in capsule.payload.trace)


def test_draft_capsules_are_prefetched_regardless_of_outcome(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    """Phase 4 (Q3): draft/failed/unknown outcomes do not block prefetch (only archived)."""
    settings = make_exec_settings(
        make_settings, outcome_window_turns=1, outcome_window_seconds=5.0
    )
    with TurnExecutor(settings, clock=fake_clock, session_id="elig") as executor:
        c0 = None
        for text in (QUERY_A, QUERY_B, QUERY_A):
            out = run_turn(executor, fake_clock, text)
            c0 = out.rotated_capsule_id or c0
        assert c0 is not None
        # One follow-up turn with a rework request closes C0's window as failed and
        # rotates a fresh draft C1.
        out4 = run_turn(executor, fake_clock, "переделай")
        c1 = out4.rotated_capsule_id
        assert c1 is not None
        assert [(t.capsule_id, t.outcome) for t in out4.finalized] == [(c0, Outcome.FAILED)]
        # Even though C0 just failed, the fresh draft C1 is a prefetch candidate (SEQ_NEXT).
        assert c1 in out4.prefetched
        row_c1 = executor.repository.get_capsule(c1)
        assert row_c1 is not None and row_c1.outcome is Outcome.DRAFT
        # Next turn: time jump beyond the window with no observations -> C1 becomes unknown;
        # the fresh draft C2 is prefetched too.
        fake_clock.advance(10.0)
        out5 = executor.execute(TurnInput("ок"))
        outcomes = {t.capsule_id: t.outcome for t in out5.finalized}
        assert outcomes[c1] is Outcome.UNKNOWN
        c2 = out5.rotated_capsule_id
        assert c2 is not None
        assert c2 in out5.prefetched
        for output in (out4, out5):
            for capsule_id in output.prefetched:
                row = executor.repository.get_capsule(capsule_id)
                assert row is not None
                assert row.content_status is not ContentStatus.ARCHIVED


class _DetClock:
    """Minimal deterministic clock for the reproducibility test."""

    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def test_turn_output_shape_is_reproducible_for_same_inputs(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    # UUIDv7 random bits differ between runs, so compare the deterministic telemetry shape.
    def run(data_dir: Path) -> list[tuple[int, int, int, int, int, int]]:
        clock = _DetClock()
        settings = make_exec_settings(make_settings, data_dir=data_dir, prefetch_enabled=False)
        with TurnExecutor(settings, clock=clock, session_id="det") as executor:
            rows: list[tuple[int, int, int, int, int, int]] = []
            for text in (QUERY_A, QUERY_B, QUERY_A, QUERY_A, "спасибо", QUERY_A):
                out = run_turn(executor, clock, text)
                rows.append(
                    (
                        out.buffer_tokens,
                        len(out.routed),
                        out.cache_hits,
                        out.cache_misses,
                        len(out.answer_tokens),
                        out.rotation_tokens,
                    )
                )
            return rows

    first = run(tmp_path / "run1")
    second = run(tmp_path / "run2")
    assert first == second
    assert first[2][5] > 0  # a rotation happened at turn 3 in both runs
