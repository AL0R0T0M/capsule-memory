"""Phase 2 runtime tests: chunk-ANN slices + fallback, NSI version/group on rotation,
stale -> active reactivation, fail-fast NSI requirement."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.buffer.sliding import SegmentKind
from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsulePayload, TraceEvent, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import embed_text, hash_tokens
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.sqlite_store import EdgeKind
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import (
    NsiEntryNotFoundError,
    NsiNotSeededError,
    NsiResolutionError,
)
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import (
    FakeEncoder,
    SliceSelection,
    TurnExecutor,
    TurnInput,
)

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DIM = 64


def make_p2_settings(
    make_settings: Callable[..., Settings], *, seed: bool = True, **overrides: Any
) -> Settings:
    params: dict[str, Any] = {
        "ann_backend": "brute",
        "embedding_dim": DIM,
        "buffer_max_tokens": 80,
        "slice_fallback_tokens": 64,
        "cache_capacity_bytes": 10_000,
        "outcome_window_turns": 2,
        "outcome_window_seconds": 30.0,
        "router_top_k": 3,
        "semantic_knn_k": 2,
        "slice_top_k": 3,
        "slice_min_score": 0.5,
        "prefetch_enabled": False,
    }
    params.update(overrides)
    settings = make_settings(**params)
    if seed:
        with NsiStore.open(settings.index_db_path) as store:
            seed_nsi(store, SEED_PATH)
    return settings


@pytest.fixture
def make_executor(
    make_settings: Callable[..., Settings], fake_clock, tmp_path: Path
) -> Iterator[Callable[..., TurnExecutor]]:
    """Factory of isolated executors (one seeded data_dir per executor, shared clock)."""
    created: list[TurnExecutor] = []

    def _factory(*, session_id: str = "p2-session", **overrides: Any) -> TurnExecutor:
        overrides.setdefault("data_dir", tmp_path / f"exec-{len(created)}")
        settings = make_p2_settings(make_settings, **overrides)
        executor = TurnExecutor(settings, clock=fake_clock, session_id=session_id)
        created.append(executor)
        return executor

    try:
        yield _factory
    finally:
        for executor in created:
            executor.close()


@pytest.fixture
def executor(make_executor: Callable[..., TurnExecutor]) -> TurnExecutor:
    return make_executor()


def _texts_capsule(
    executor: TurnExecutor,
    *,
    chunk_tokens: list[tuple[int, ...]],
    seq: int,
    session_id: str = "seed-session",
    summary: str,
) -> Capsule:
    """Persist an explicit capsule with the given chunk token tuples (file + index)."""
    chunks: list[Chunk] = []
    offset = 0
    for index, tokens in enumerate(chunk_tokens):
        chunks.append(
            Chunk(
                chunk_id=index,
                token_range=TokenRange(offset, offset + len(tokens)),
                tokens=tokens,
            )
        )
        offset += len(tokens)
    capsule = Capsule(
        capsule_id=uuid7(),
        timestamp=T0,
        session_id=session_id,
        seq=seq,
        tokenizer_id=executor.settings.tokenizer_id,
        model_id=executor.settings.model_id,
        nsi_version=executor.repository.nsi_current_version(),
        payload=CapsulePayload(
            query=summary,
            trace=(TraceEvent(kind="user", content=summary),),
            answer="seed answer",
        ),
        chunks=tuple(chunks),
        summary=summary,
    )
    path = executor.settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(executor.settings.zstd_dict_path).write(capsule, path)
    executor.repository.create_capsule(capsule, file_path=path)
    return capsule


# --- FakeEncoder / mock embeddings -------------------------------------------------------


def test_fake_encoder_decode_and_embed_roundtrip() -> None:
    encoder = FakeEncoder(vocab_size=32_000, embedding_dim=32)
    tokens = encoder.encode("как сварить борщ")
    assert encoder.decode(tokens) == " ".join(f"tok{t}" for t in tokens)
    assert encoder.decode([]) == ""
    # decoded pseudo-text encodes back to exactly the same tokens
    assert encoder.encode(encoder.decode(tokens)) == tokens
    # embed(decode(tokens)) is the token-bag feature hash: identical => cosine 1.0
    from_text = encoder.embed(encoder.decode(tokens))
    from_encoder = encoder.embed_tokens(tokens)
    assert from_text == from_encoder
    cosine = sum(a * b for a, b in zip(from_text, from_encoder, strict=True))
    assert math.isclose(cosine, 1.0, abs_tol=1e-9)
    # identical text scores 1.0; unrelated text stays below the slice threshold
    same = encoder.embed("как сварить борщ")
    assert math.isclose(sum(a * b for a, b in zip(same, from_text, strict=True)), 1.0, abs_tol=1e-9)
    other = encoder.embed("погода на завтра")
    assert sum(a * b for a, b in zip(other, same, strict=True)) < 0.5
    # embed uses the configured vocab_size (text path is tokenized with it)
    small = FakeEncoder(vocab_size=100, embedding_dim=16)
    assert small.embed("как сварить борщ") == embed_text("как сварить борщ", 16, vocab_size=100)
    assert small.embed("как сварить борщ") != embed_text("как сварить борщ", 16)


# --- NSI fail-fast -----------------------------------------------------------------------


def test_executor_fails_fast_without_seeded_nsi(
    make_settings: Callable[..., Settings], fake_clock
) -> None:
    settings = make_p2_settings(make_settings, seed=False)
    with pytest.raises(NsiNotSeededError, match="seed_nsi"):
        TurnExecutor(settings, clock=fake_clock, session_id="unseeded")


# --- chunk-ANN slice selection -----------------------------------------------------------


def test_ann_slice_picks_matching_chunk_and_skips_others(
    make_executor: Callable[..., TurnExecutor], fake_clock
) -> None:
    executor = make_executor(session_id="p2-ann")
    query_text = "рецепт борща"
    query_tokens = tuple(hash_tokens(query_text))
    other_tokens = tuple(hash_tokens("погода на завтра"))
    seed = _texts_capsule(
        executor,
        chunk_tokens=[query_tokens, other_tokens],
        seq=0,
        summary=query_text,
    )
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput(query_text))

    # router found the seed capsule through the capsule ANN (identical summary)
    assert [(c.capsule_id, c.source) for c in out.routed] == [(seed.capsule_id, "ann")]
    assert out.routed[0].score == pytest.approx(1.0, abs=1e-5)

    # chunk ANN restricted to the capsule picks only the matching user chunk
    assert len(out.slice_uses) == 1
    use = out.slice_uses[0]
    assert use.capsule_id == seed.capsule_id
    assert use.selection is SliceSelection.ANN_CHUNK
    assert use.chunk_id == 0
    assert use.score is not None and use.score == pytest.approx(1.0, abs=1e-5)
    assert use.slice_range == TokenRange(0, len(query_tokens))
    assert use.cache_hit is False
    assert out.cache_hits == 0 and out.cache_misses == 1

    # the slice segment carries the ann_chunk provenance and the chunk's tokens
    slice_segments = [s for s in executor.buffer.segments if s.kind is SegmentKind.SLICE]
    assert len(slice_segments) == 1
    provenance = slice_segments[0].provenance
    assert provenance is not None
    assert provenance.source_capsule_id == seed.capsule_id
    assert provenance.slice_range == TokenRange(0, len(query_tokens))
    assert provenance.reason == "ann_chunk"
    assert slice_segments[0].tokens == query_tokens

    payload = executor.cache.peek((seed.capsule_id, (0, len(query_tokens))))
    assert payload is not None
    assert payload.tokens == query_tokens
    assert payload.reason == "ann_chunk"
    assert payload.metadata == {"selection": "ann_chunk", "chunk_id": 0}
    assert payload.pinned is True

    # the second chunk (weather) was not attached at all
    other_key = (
        seed.capsule_id,
        (len(query_tokens), len(query_tokens) + len(other_tokens)),
    )
    assert executor.cache.peek(other_key) is None

    # access stats: one access per demand-loaded capsule
    row = executor.repository.get_capsule(seed.capsule_id)
    assert row is not None and row.access_count == 1 and row.attention_ema == pytest.approx(0.3)


def test_ann_slice_respects_top_k_and_min_score(
    make_executor: Callable[..., TurnExecutor], fake_clock
) -> None:
    executor = make_executor(session_id="p2-topk", slice_top_k=2, slice_min_score=0.5)
    base = tuple(hash_tokens("alpha beta"))
    extra = (30_001, 30_002, 30_003, 30_004)
    partial = base + extra  # shares 6 of 10 tokens with the query -> cosine ~0.77
    seed = _texts_capsule(
        executor,
        chunk_tokens=[base, base, base, partial],
        seq=0,
        summary="alpha beta",
    )
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput("alpha beta"))

    ann_uses = [u for u in out.slice_uses if u.selection is SliceSelection.ANN_CHUNK]
    # three exact chunks score 1.0 but top_k=2 caps the selection
    assert len(ann_uses) == 2
    assert {u.chunk_id for u in ann_uses} == {0, 1}
    assert all(u.score == pytest.approx(1.0, abs=1e-5) for u in ann_uses)
    assert [u.slice_range for u in ann_uses] == [
        TokenRange(0, len(base)),
        TokenRange(len(base), 2 * len(base)),
    ]
    # every selected chunk is cached separately and pinned while the buffer holds it
    for use in ann_uses:
        key = (seed.capsule_id, (use.slice_range.start, use.slice_range.end))
        assert executor.cache.peek(key) is not None
        assert executor.cache.peek(key).pinned is True  # type: ignore[union-attr]
    assert out.cache_hits == 0 and out.cache_misses == 2

    # with a strict threshold the partial chunk is dropped as well -> fallback tail
    strict = make_executor(
        session_id="p2-strict", slice_top_k=2, slice_min_score=0.9, slice_fallback_tokens=5
    )
    strict_seed = _texts_capsule(
        strict, chunk_tokens=[partial], seq=0, session_id="p2-strict", summary="alpha beta"
    )
    fake_clock.advance(1.0)
    strict_out = strict.execute(TurnInput("alpha beta"))
    assert [(u.capsule_id, u.selection) for u in strict_out.slice_uses] == [
        (strict_seed.capsule_id, SliceSelection.FALLBACK_TAIL)
    ]
    fallback = strict_out.slice_uses[0]
    assert fallback.score is None and fallback.chunk_id is None
    total = len(partial)  # the capsule has a single chunk of 7 tokens
    assert fallback.slice_range == TokenRange(total - 5, total)

    # loosening the threshold admits the partial-overlap chunk with its graded score
    lenient = make_executor(
        session_id="p2-lenient", slice_top_k=3, slice_min_score=0.5, slice_fallback_tokens=5
    )
    _texts_capsule(
        lenient, chunk_tokens=[partial], seq=0, session_id="p2-lenient", summary="alpha beta"
    )
    fake_clock.advance(1.0)
    lenient_out = lenient.execute(TurnInput("alpha beta"))
    assert [(u.selection, u.chunk_id) for u in lenient_out.slice_uses] == [
        (SliceSelection.ANN_CHUNK, 0)
    ]
    score = lenient_out.slice_uses[0].score
    assert score is not None
    assert score == pytest.approx(len(base) / math.sqrt(len(base) * len(partial)), abs=1e-3)
    assert 0.5 < score < 1.0


def test_fallback_tail_when_nothing_matches(
    make_executor: Callable[..., TurnExecutor], fake_clock
) -> None:
    executor = make_executor(session_id="p2-session", slice_fallback_tokens=5)
    # capsule in the executor's own session -> routed via history (score 1.0)
    chunk0 = tuple(hash_tokens("рецепт борща"))
    chunk1 = tuple(hash_tokens("погода на завтра"))
    seed = _texts_capsule(
        executor,
        chunk_tokens=[chunk0, chunk1],
        seq=0,
        session_id="p2-session",
        summary="seed",
    )
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput("совершенно другой вопрос"))

    assert out.routed[0].capsule_id == seed.capsule_id
    assert out.routed[0].source == "history"
    assert len(out.slice_uses) == 1
    use = out.slice_uses[0]
    assert use.selection is SliceSelection.FALLBACK_TAIL
    assert use.score is None and use.chunk_id is None
    total = len(chunk0) + len(chunk1)
    assert total > executor.settings.slice_fallback_tokens
    assert use.slice_range == TokenRange(
        total - executor.settings.slice_fallback_tokens, total
    )
    slice_segments = [s for s in executor.buffer.segments if s.kind is SegmentKind.SLICE]
    assert len(slice_segments) == 1
    assert slice_segments[0].tokens == (chunk0 + chunk1)[-executor.settings.slice_fallback_tokens :]
    assert slice_segments[0].provenance is not None
    assert slice_segments[0].provenance.reason == "fallback_tail"
    payload = executor.cache.peek(
        (seed.capsule_id, (use.slice_range.start, use.slice_range.end))
    )
    assert payload is not None
    assert payload.reason == "fallback_tail"
    assert payload.metadata == {"selection": "fallback_tail", "chunk_id": None}


def test_fallback_tail_shorter_capsule_takes_whole_capsule(
    make_executor: Callable[..., TurnExecutor], fake_clock
) -> None:
    executor = make_executor(session_id="short", slice_fallback_tokens=512)
    tokens = tuple(hash_tokens("совсем короткий"))
    seed = _texts_capsule(
        executor, chunk_tokens=[tokens], seq=0, session_id="short", summary="seed short"
    )
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput("не совпадающий запрос"))
    assert len(out.slice_uses) == 1
    use = out.slice_uses[0]
    assert use.selection is SliceSelection.FALLBACK_TAIL
    assert use.slice_range == TokenRange(0, len(tokens))
    assert seed.capsule_id == use.capsule_id


def test_slices_never_mix_chunks_of_different_capsules(
    make_executor: Callable[..., TurnExecutor], fake_clock
) -> None:
    executor = make_executor(session_id="mix", slice_top_k=2, slice_fallback_tokens=4)
    query_text = "общий запрос"
    query_tokens = tuple(hash_tokens(query_text))
    caps = []
    for index in range(2):
        caps.append(
            _texts_capsule(
                executor,
                chunk_tokens=[query_tokens, tuple(hash_tokens(f"шум {index}"))],
                seq=index,
                summary=query_text,  # both capsules match the query at capsule level
            )
        )
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput(query_text))
    assert {c.capsule_id for c in out.routed} == {cap.capsule_id for cap in caps}
    ann_uses = [u for u in out.slice_uses if u.selection is SliceSelection.ANN_CHUNK]
    # each capsule contributes exactly its own chunk 0; ranges are capsule-local
    assert sorted((str(u.capsule_id), u.chunk_id, u.slice_range.start) for u in ann_uses) == sorted(
        (str(cap.capsule_id), 0, 0) for cap in caps
    )
    for use in ann_uses:
        assert use.slice_range == TokenRange(0, len(query_tokens))
        assert use.chunk_id == 0


def test_ann_slice_cache_hit_on_repeated_query_across_capsules(
    executor: TurnExecutor, fake_clock
) -> None:
    """A slice cached for capsule A is reused on a later turn (same query, same chunk)."""
    query_text = "рецепт борща"
    query_tokens = tuple(hash_tokens(query_text))
    seed = _texts_capsule(
        executor,
        chunk_tokens=[query_tokens],
        seq=0,
        session_id="p2-session",
        summary="seed",
    )
    fake_clock.advance(1.0)
    first = executor.execute(TurnInput(query_text))
    assert first.cache_hits == 0 and first.cache_misses == 1

    # second identical query: the capsule is history or ANN hit; its chunk slice is cached
    # (rotation in between unpins but does not evict at this capacity)
    fake_clock.advance(1.0)
    second = executor.execute(TurnInput(query_text))
    uses_for_seed = [u for u in second.slice_uses if u.capsule_id == seed.capsule_id]
    assert len(uses_for_seed) == 1
    assert uses_for_seed[0].selection is SliceSelection.ANN_CHUNK
    assert uses_for_seed[0].chunk_id == 0
    assert uses_for_seed[0].cache_hit is True
    assert second.cache_hits == 1


# --- NSI version / IN_GROUP on rotation --------------------------------------------------


def test_rotation_sets_nsi_version_and_default_group(
    executor: TurnExecutor, fake_clock
) -> None:
    assert executor.settings.buffer_max_tokens == 80
    c0 = None
    for text in ("рецепт борща", "погода на завтра", "рецепт борща"):
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput(text))
        c0 = out.rotated_capsule_id or c0
    assert c0 is not None
    row = executor.repository.get_capsule(c0)
    assert row is not None and row.nsi_version == 1  # current NSI version (integer)
    assert executor.repository.capsule_group_entry_id(c0) == "misc"
    edges = executor.repository.list_edges(str(c0), kind=EdgeKind.IN_GROUP)
    assert len(edges) == 1 and edges[0].dst_id == "misc"
    resolved = executor.repository.resolve_group(c0)
    assert resolved.entry_id == "misc" and resolved.nsi_version == 1
    assert not resolved.dangling and not resolved.fallback_used and resolved.redirect_chain == ()


def test_rotation_uses_explicit_group_and_resolves_merged_group(
    executor: TurnExecutor, fake_clock, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO", json=True)
    c0 = None
    for text in ("рецепт борща", "погода на завтра", "рецепт борща"):
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput(text))
        c0 = out.rotated_capsule_id or c0
    assert c0 is not None
    assert executor.repository.capsule_group_entry_id(c0) == "misc"

    nsi = executor.repository.nsi_store
    nsi.add_entry("борщ", aliases=["borscht"], entry_id="borsch", now=fake_clock())
    assert executor.repository.nsi_current_version() == 2

    fake_clock.advance(1.0)
    out1 = executor.execute(TurnInput("расскажи про борщ", group_id="borsch"))
    c1 = out1.rotated_capsule_id
    assert c1 is not None
    row1 = executor.repository.get_capsule(c1)
    assert row1 is not None and row1.nsi_version == 2
    assert executor.repository.capsule_group_entry_id(c1) == "borsch"

    # merge the group and use the merged reference again: the executor resolves it to the
    # active target before writing IN_GROUP, and pins the new NSI version into the capsule
    nsi.merge_entries("borsch", "general", now=fake_clock())
    assert executor.repository.nsi_current_version() == 3
    capsys.readouterr()
    fake_clock.advance(1.0)
    out2 = executor.execute(TurnInput("ещё про борщ", group_id="borsch"))
    c2 = out2.rotated_capsule_id
    assert c2 is not None
    row2 = executor.repository.get_capsule(c2)
    assert row2 is not None and row2.nsi_version == 3
    assert executor.repository.capsule_group_entry_id(c2) == "general"
    # the redirect resolution is audited
    assert '"event": "nsi_redirect_resolved"' in capsys.readouterr().out

    # the earlier capsule keeps its own anchor version and resolves through redirects
    resolution = executor.repository.resolve_group(c1)
    assert resolution.entry_id == "general" and resolution.nsi_version == 2
    assert resolution.origin_entry_id == "borsch"
    assert [(hop.from_id, hop.to_id, hop.reason) for hop in resolution.redirect_chain] == [
        ("borsch", "general", "merged")
    ]
    assert not resolution.dangling


def test_group_id_without_rotation_is_logged_but_not_stored(
    make_executor: Callable[..., TurnExecutor], fake_clock, capsys
) -> None:
    configure_logging(level="INFO", json=True)
    executor = make_executor(session_id="no-rotation")
    capsys.readouterr()
    fake_clock.advance(1.0)
    out = executor.execute(TurnInput("привет", group_id="code"))
    assert out.rotated_capsule_id is None
    assert out.buffer_tokens > 0  # short turn stays under the 80-token threshold
    assert executor.repository.list_capsules() == []
    assert executor.repository.list_edges(kind=EdgeKind.IN_GROUP) == []
    log = capsys.readouterr().out
    assert '"event": "group_id_without_rotation"' in log
    assert '"group_id": "code"' in log
    assert '"resolved_entry_id": "code"' in log


def test_invalid_group_id_rejects_turn_without_side_effects(
    executor: TurnExecutor, fake_clock, capsys
) -> None:
    configure_logging(level="INFO", json=True)
    # no rotation happens for a short turn, yet the invalid group is rejected up front
    with pytest.raises(NsiEntryNotFoundError, match="ghost"):
        executor.execute(TurnInput("привет", group_id="ghost"))
    assert executor.turn_index == 0
    assert executor.buffer.total_tokens == 0
    assert executor.tracker.open_drafts() == ()

    nsi = executor.repository.nsi_store
    nsi.add_entry("цель один", entry_id="t1", now=fake_clock())
    nsi.add_entry("цель два", entry_id="t2", now=fake_clock())
    nsi.split_entry("code", ["t1", "t2"], now=fake_clock())
    with pytest.raises(NsiResolutionError, match="split"):
        executor.execute(TurnInput("привет", group_id="code"))
    assert executor.turn_index == 0
    assert executor.buffer.total_tokens == 0
    assert executor.repository.list_capsules() == []
    assert '"event": "turn_completed"' not in capsys.readouterr().out


# --- stale -> active on access, archived never routed ------------------------------------


def test_stale_capsule_reactivated_on_access(
    executor: TurnExecutor, fake_clock
) -> None:
    c0 = None
    for text in ("рецепт борща", "погода на завтра", "рецепт борща"):
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput(text))
        c0 = out.rotated_capsule_id or c0
    assert c0 is not None
    stale_at = fake_clock()
    assert executor.repository.update_content_status(c0, ContentStatus.STALE, now=stale_at)
    before = executor.repository.get_capsule(c0)
    assert before is not None and before.content_status is ContentStatus.STALE

    fake_clock.advance(5.0)
    out = executor.execute(TurnInput("следующий вопрос"))
    assert out.rotated_capsule_id is not None  # rotation happened, but we check c0 access
    # history selection picks the latest capsule of the session: the new one is created at
    # the end of this turn, so c0 was the latest capsule when the router ran.
    assert out.routed[0].capsule_id == c0 and out.routed[0].source == "history"
    assert out.reactivated == (c0,)
    after = executor.repository.get_capsule(c0)
    assert after is not None
    assert after.content_status is ContentStatus.ACTIVE
    assert after.last_accessed_at == fake_clock()
    assert after.access_count == 1

    # a second turn touching the now active capsule does not report it as reactivated
    # (the new capsule is history now; c0 is only reached via ANN/KNN if at all)
    fake_clock.advance(1.0)
    second = executor.execute(TurnInput("ещё один вопрос"))
    assert c0 not in second.reactivated


def test_archived_capsule_is_not_routed_and_stays_archived(
    executor: TurnExecutor, fake_clock
) -> None:
    c0 = None
    for text in ("рецепт борща", "погода на завтра", "рецепт борща"):
        fake_clock.advance(1.0)
        out = executor.execute(TurnInput(text))
        c0 = out.rotated_capsule_id or c0
    assert c0 is not None
    assert executor.repository.update_content_status(c0, ContentStatus.ARCHIVED, now=fake_clock())

    fake_clock.advance(1.0)
    out = executor.execute(TurnInput("рецепт борща"))
    # archived is excluded from history, capsule ANN and chunk ANN: nothing is routed
    assert c0 not in {c.capsule_id for c in out.routed}
    assert out.routed == ()
    assert out.slice_uses == ()
    assert out.reactivated == ()
    row = executor.repository.get_capsule(c0)
    assert row is not None
    assert row.content_status is ContentStatus.ARCHIVED
    assert row.access_count == 0  # no demand load happened
