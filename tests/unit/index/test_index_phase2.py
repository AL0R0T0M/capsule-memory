"""Phase 2 index tests: IN_GROUP, NSI resolution, dangling provenance, chunk ANN, GC fields,
migration of Phase 1 databases."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import embed_tokens, hash_tokens
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.ann import BruteForceIndex, ChunkAnnIndex
from capsule_memory.index.repository import (
    CapsuleNotFoundError,
    ChunkHit,
    IndexRepository,
    ProvenanceEdgeWithStatus,
    SqliteIndexRepository,
    decode_embedding,
    encode_embedding,
)
from capsule_memory.index.sqlite_store import EdgeKind, NodeType, chunk_node_id
from capsule_memory.nsi.models import (
    NsiEntryNotFoundError,
    NsiNotSeededError,
    NsiResolutionError,
    NsiStatus,
)
from capsule_memory.nsi.seed import seed_nsi

REPO_ROOT = Path(__file__).resolve().parents[3]
SEED_PATH = REPO_ROOT / "config" / "nsi_seed.yaml"
DICT_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "zstd.dict"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 1, 1, 12, 5, 0, tzinfo=UTC)
DIM = 8


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[SqliteIndexRepository]:
    repository = SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute"
    )
    try:
        yield repository
    finally:
        repository.close()


def _seeded(repository: SqliteIndexRepository) -> SqliteIndexRepository:
    seed_nsi(repository.nsi_store, SEED_PATH, now=T0)
    return repository


def _capsule_with_texts(
    capsule_factory: Callable[..., Capsule],
    *,
    texts: tuple[str, ...],
    seq: int,
    **overrides: Any,
) -> Capsule:
    chunks: list[Chunk] = []
    offset = 0
    for index, text in enumerate(texts):
        tokens = tuple(hash_tokens(text))
        chunks.append(
            Chunk(
                chunk_id=index,
                token_range=TokenRange(offset, offset + len(tokens)),
                tokens=tokens,
            )
        )
        offset += len(tokens)
    return capsule_factory(
        chunks=tuple(chunks),
        seq=seq,
        summary=texts[0] if texts else "",
        **overrides,
    )


# --- IN_GROUP / NSI ---------------------------------------------------------------------


def test_create_capsule_writes_default_misc_group_edge(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="группа по умолчанию")
    repo.create_capsule(capsule)
    assert repo.capsule_group_entry_id(capsule.capsule_id) == "misc"
    edges = repo.list_edges(str(capsule.capsule_id), kind=EdgeKind.IN_GROUP)
    assert len(edges) == 1
    assert edges[0].dst_id == "misc"
    assert edges[0].src_type is NodeType.CAPSULE and edges[0].dst_type is NodeType.NSI_ENTRY
    assert edges[0].weight is None and edges[0].metadata is None
    # IN_GROUP is not a capsule neighbor edge
    assert repo.neighbors(capsule.capsule_id, EdgeKind.IN_GROUP) == []


def test_create_capsule_with_explicit_group(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="группа code", seq=0)
    repo.create_capsule(capsule, group_id="code")
    assert repo.capsule_group_entry_id(capsule.capsule_id) == "code"
    other = capsule_factory(summary="без ребра", seq=1)
    repo.create_capsule(other)
    repo.remove_edge(str(other.capsule_id), "misc", EdgeKind.IN_GROUP)
    assert repo.capsule_group_entry_id(other.capsule_id) is None


def test_nsi_current_version_requires_seed(repo: SqliteIndexRepository) -> None:
    with pytest.raises(NsiNotSeededError, match="seed_nsi"):
        repo.nsi_current_version()
    _seeded(repo)
    assert repo.nsi_current_version() == 1
    repo.nsi_store.add_entry("борщ", entry_id="borsch", now=T0 + timedelta(seconds=1))
    assert repo.nsi_current_version() == 2


def test_resolve_group_follows_capsule_nsi_version_and_redirects(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seeded(repo)
    capsule = capsule_factory(summary="математика", seq=0)
    repo.create_capsule(capsule, group_id="math")
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None and row.nsi_version == "nsi-0.1"  # capsule meta is passed as-is

    # capsule meta nsi_version is a string here (legacy style) -> fallback misc
    fallback = repo.resolve_group(capsule.capsule_id)
    assert fallback.entry_id == "misc" and fallback.dangling and fallback.fallback_used

    # a capsule created with an integer version anchors to that snapshot
    version = repo.nsi_current_version()
    anchored = capsule_factory(summary="математика v", seq=1, nsi_version=version)
    repo.create_capsule(anchored, group_id="math")
    resolved = repo.resolve_group(anchored.capsule_id)
    assert resolved.entry_id == "math" and resolved.status is NsiStatus.ACTIVE
    assert resolved.nsi_version == version and not resolved.dangling
    assert resolved.origin_entry_id == "math" and resolved.redirect_chain == ()

    repo.nsi_store.merge_entries("math", "general", now=T0 + timedelta(seconds=5))
    merged = repo.resolve_group(anchored.capsule_id)
    assert merged.entry_id == "general" and not merged.dangling
    assert [(hop.from_id, hop.to_id, hop.reason) for hop in merged.redirect_chain] == [
        ("math", "general", "merged")
    ]


def test_resolve_group_without_in_group_edge_falls_back(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    _seeded(repo)
    version = repo.nsi_current_version()
    capsule = capsule_factory(seq=0, nsi_version=version)
    repo.create_capsule(capsule)
    repo.remove_edge(str(capsule.capsule_id), "misc", EdgeKind.IN_GROUP)
    result = repo.resolve_group(capsule.capsule_id)
    assert result.entry_id == "misc" and result.dangling and result.fallback_used
    assert result.origin_entry_id is None


def test_resolve_group_missing_capsule(repo: SqliteIndexRepository) -> None:
    _seeded(repo)
    with pytest.raises(CapsuleNotFoundError):
        repo.resolve_group(uuid7())


def test_resolve_nsi_entry_validates_group_for_assignment(repo: SqliteIndexRepository) -> None:
    _seeded(repo)
    assert repo.resolve_nsi_entry("general").entry_id == "general"
    repo.nsi_store.add_entry("борщ", entry_id="borsch", now=T0)
    repo.nsi_store.add_entry("суп", entry_id="soup", now=T0)
    repo.nsi_store.merge_entries("borsch", "soup", now=T0)
    assert repo.resolve_nsi_entry("borsch").entry_id == "soup"
    repo.nsi_store.split_entry("general", ["misc", "code"], now=T0)
    with pytest.raises(NsiResolutionError, match="split"):
        repo.resolve_nsi_entry("general")
    with pytest.raises(NsiEntryNotFoundError):
        repo.resolve_nsi_entry("ghost")


def test_nsi_store_property_shares_connection(repo: SqliteIndexRepository) -> None:
    assert repo.nsi_store.db is repo.store


# --- chunk embeddings and chunk ANN -------------------------------------------------------


def test_create_capsule_stores_chunk_embeddings(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = _capsule_with_texts(
        capsule_factory, texts=("как сварить борщ", "готовим бульон"), seq=0
    )
    repo.create_capsule(capsule)
    chunks = repo.store.list_chunks(capsule.capsule_id)
    assert len(chunks) == 2
    for row, chunk in zip(chunks, capsule.chunks, strict=True):
        assert row.embedding is not None
        assert len(row.embedding) == DIM * 4
        assert row.embedding == encode_embedding(embed_tokens(chunk.tokens, DIM))
        assert decode_embedding(row.embedding, DIM) == pytest.approx(
            embed_tokens(chunk.tokens, DIM), abs=1e-6
        )


def test_find_similar_chunks_scores_identical_tokens_highest(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    first = _capsule_with_texts(
        capsule_factory, texts=("как сварить борщ", "рецепт супа"), seq=0
    )
    second = _capsule_with_texts(
        capsule_factory, texts=("рецепт борща на четыре порции", "погода завтра"), seq=1
    )
    repo.create_capsule(first)
    repo.create_capsule(second)

    query = embed_tokens(hash_tokens("как сварить борщ"), DIM)
    hits = repo.find_similar_chunks(query, 3)
    assert len(hits) == 3  # top_k caps the result, 4 chunks exist
    best = hits[0]
    assert isinstance(best, ChunkHit)
    assert best.capsule_id == first.capsule_id and best.chunk_id == 0
    assert math.isclose(best.score, 1.0, abs_tol=1e-5)
    assert best.token_range == first.chunks[0].token_range

    # restricting to the other capsule never returns the first capsule's chunk
    only_second = repo.find_similar_chunks(query, 5, capsule_id=second.capsule_id)
    assert {hit.capsule_id for hit in only_second} == {second.capsule_id}
    assert len(only_second) == 2

    # min_score filters everything below the threshold
    strict = repo.find_similar_chunks(query, 5, min_score=0.99)
    assert [(hit.capsule_id, hit.chunk_id) for hit in strict] == [(first.capsule_id, 0)]
    none = repo.find_similar_chunks(query, 5, min_score=1.01)
    assert none == []


def test_find_similar_chunks_edge_cases(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    assert repo.find_similar_chunks([1.0] + [0.0] * (DIM - 1), 3) == []
    with pytest.raises(ValueError, match="top_k"):
        repo.find_similar_chunks([1.0] + [0.0] * (DIM - 1), 0)
    capsule = _capsule_with_texts(capsule_factory, texts=("один",), seq=0)
    repo.create_capsule(capsule)
    query = embed_tokens(hash_tokens("один"), DIM)
    with pytest.raises(ValueError, match="dimension"):
        repo.find_similar_chunks([1.0, 0.0], 1)
    assert repo.find_similar_chunks(query, 1, capsule_id=uuid7()) == []
    # top_k larger than the number of chunks
    hits = repo.find_similar_chunks(query, 50)
    assert len(hits) == 1


def test_find_similar_chunks_skips_archived_capsules(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    archived = _capsule_with_texts(capsule_factory, texts=("борщ",), seq=0)
    live = _capsule_with_texts(capsule_factory, texts=("суп",), seq=1)
    repo.create_capsule(archived)
    repo.create_capsule(live)
    repo.update_content_status(archived.capsule_id, ContentStatus.ARCHIVED)

    query = embed_tokens(hash_tokens("борщ"), DIM)
    # the best match is archived -> skipped, the search continues past it
    hits = repo.find_similar_chunks(query, 1)
    assert [(hit.capsule_id, hit.chunk_id) for hit in hits] == [(live.capsule_id, 0)]
    assert repo.find_similar_chunks(query, 1, capsule_id=archived.capsule_id) == []

    # stale capsules stay searchable
    repo.update_content_status(archived.capsule_id, ContentStatus.STALE)
    assert repo.find_similar_chunks(query, 1)[0].capsule_id == archived.capsule_id


def test_find_similar_chunks_grows_fetch_batch(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # 12 capsules, each with one chunk; the target capsule's chunk is added last and is
    # found only after the fetch window grows (capsule filter + global batching).
    target = _capsule_with_texts(capsule_factory, texts=("уникальная цель",), seq=12)
    for index in range(12):
        capsule = _capsule_with_texts(
            capsule_factory, texts=(f"посторонний текст номер {index}",), seq=index
        )
        repo.create_capsule(capsule)
    repo.create_capsule(target)

    query = embed_tokens(hash_tokens("уникальная цель"), DIM)
    assert len(repo.find_similar_chunks(query, 1)) == 1
    filtered = repo.find_similar_chunks(query, 1, capsule_id=target.capsule_id)
    assert [(hit.capsule_id, hit.chunk_id) for hit in filtered] == [(target.capsule_id, 0)]
    assert math.isclose(filtered[0].score, 1.0, abs_tol=1e-5)


def test_chunk_ann_index_adapter(tmp_path: Path) -> None:
    adapter = ChunkAnnIndex(BruteForceIndex(4))
    assert len(adapter) == 0
    assert adapter.search_chunks([1.0, 0.0, 0.0, 0.0], 3) == []
    capsule_id = uuid7()
    adapter.add_chunk(capsule_id, 7, [1.0, 0.0, 0.0, 0.0])
    adapter.add_chunk(capsule_id, 8, [0.0, 1.0, 0.0, 0.0])
    assert len(adapter) == 2
    hits = adapter.search_chunks([1.0, 0.0, 0.0, 0.0], 5)
    assert [(str(capsule), chunk_id) for capsule, chunk_id, _ in hits] == [
        (str(capsule_id), 7),
        (str(capsule_id), 8),
    ]
    assert math.isclose(hits[0][2], 1.0, abs_tol=1e-5)
    # replacing a chunk vector
    adapter.add_chunk(capsule_id, 7, [0.0, 0.0, 1.0, 0.0])
    assert len(adapter) == 2
    assert adapter.search_chunks([0.0, 0.0, 1.0, 0.0], 1)[0][1] == 7
    adapter.delete_chunk(capsule_id, 8)
    adapter.delete_chunk("missing", 1)
    assert len(adapter) == 1
    assert ChunkAnnIndex.item_id(capsule_id, 3) == f"{capsule_id}#3"
    # item ids without a chunk separator are ignored by search_chunks
    raw = BruteForceIndex(4)
    raw.add("no-separator", [1.0, 0.0, 0.0, 0.0])
    raw.add(f"{capsule_id}#not-an-int", [1.0, 0.0, 0.0, 0.0])
    raw.add(f"{capsule_id}#5", [1.0, 0.0, 0.0, 0.0])
    assert [(c, i) for c, i, _ in ChunkAnnIndex(raw).search_chunks([1.0, 0.0, 0.0, 0.0], 5)] == [
        (str(capsule_id), 5)
    ]


# --- provenance dangling -----------------------------------------------------------------


def test_dangling_provenance_is_computed_on_the_fly(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule], fake_clock
) -> None:
    source = capsule_factory(summary="источник", seq=0)
    dependent = capsule_factory(
        summary="зависимый",
        seq=1,
        provenance_edges=(
            ProvenanceEdge(source.capsule_id, TokenRange(0, 2), "rotation_carry"),
            ProvenanceEdge(source.capsule_id, TokenRange(2, 4), "ann_chunk"),
        ),
    )
    unrelated = capsule_factory(summary="независимый", seq=2)
    repo.create_capsule(source)
    repo.create_capsule(dependent)
    repo.create_capsule(unrelated)

    edges = repo.dangling_provenance(dependent.capsule_id)
    assert edges == [
        ProvenanceEdgeWithStatus(
            source_capsule_id=source.capsule_id,
            slice_range=TokenRange(0, 2),
            reason="rotation_carry",
            ordinal=0,
            dangling=False,
            source_content_status=ContentStatus.ACTIVE,
        ),
        ProvenanceEdgeWithStatus(
            source_capsule_id=source.capsule_id,
            slice_range=TokenRange(2, 4),
            reason="ann_chunk",
            ordinal=1,
            dangling=False,
            source_content_status=ContentStatus.ACTIVE,
        ),
    ]
    assert repo.capsules_with_dangling_provenance() == []

    # stale source is not dangling; archived source is
    repo.update_content_status(source.capsule_id, ContentStatus.STALE, now=fake_clock())
    stale_edges = repo.dangling_provenance(dependent.capsule_id)
    assert all(not edge.dangling for edge in stale_edges)
    assert all(edge.source_content_status is ContentStatus.STALE for edge in stale_edges)

    repo.update_content_status(source.capsule_id, ContentStatus.ARCHIVED, now=fake_clock())
    archived_edges = repo.dangling_provenance(dependent.capsule_id)
    assert [edge.dangling for edge in archived_edges] == [True, True]
    assert all(edge.source_content_status is ContentStatus.ARCHIVED for edge in archived_edges)
    assert repo.capsules_with_dangling_provenance() == [str(dependent.capsule_id)]
    # dangling is derived: the dependent capsule itself is still active and its file intact
    dependent_row = repo.get_capsule(dependent.capsule_id)
    assert dependent_row is not None and dependent_row.content_status is ContentStatus.ACTIVE
    assert repo.dangling_provenance(source.capsule_id) == []
    # nothing is persisted on the edge itself: restore makes the edges non-dangling again
    repo.update_content_status(source.capsule_id, ContentStatus.ACTIVE, now=fake_clock())
    assert all(not edge.dangling for edge in repo.dangling_provenance(dependent.capsule_id))
    assert repo.capsules_with_dangling_provenance() == []


def test_dangling_provenance_with_missing_source(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    ghost = uuid7()
    real = capsule_factory(summary="реальный источник", seq=0)
    dependent = capsule_factory(
        summary="зависимый от призрака",
        seq=1,
        provenance_edges=(
            ProvenanceEdge(ghost, TokenRange(0, 1), "fallback_tail"),
            ProvenanceEdge(real.capsule_id, TokenRange(0, 1), "fallback_tail"),
        ),
    )
    repo.create_capsule(real)
    repo.create_capsule(dependent)

    edges = repo.dangling_provenance(dependent.capsule_id)
    # edges are listed ordered by destination id, so compare as a mapping
    by_source = {
        edge.source_capsule_id: (edge.dangling, edge.source_content_status) for edge in edges
    }
    assert by_source == {
        ghost: (True, None),
        real.capsule_id: (False, ContentStatus.ACTIVE),
    }
    assert repo.capsules_with_dangling_provenance() == [str(dependent.capsule_id)]


def test_capsules_with_dangling_provenance_sorted_and_distinct(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    archived = capsule_factory(summary="архивный источник", seq=0)
    repo.create_capsule(archived)
    repo.update_content_status(archived.capsule_id, ContentStatus.ARCHIVED)
    dependents = [
        capsule_factory(
            summary=f"зависимый {index}",
            seq=index + 1,
            provenance_edges=(
                ProvenanceEdge(archived.capsule_id, TokenRange(0, 1), "rotation_carry"),
                ProvenanceEdge(archived.capsule_id, TokenRange(1, 2), "ann_chunk"),
            ),
        )
        for index in range(2)
    ]
    for capsule in dependents:
        repo.create_capsule(capsule)
    assert repo.capsules_with_dangling_provenance() == sorted(
        str(capsule.capsule_id) for capsule in dependents
    )


def test_dangling_provenance_misc(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    with pytest.raises(CapsuleNotFoundError):
        repo.dangling_provenance(uuid7())
    source = capsule_factory(summary="источник без меты", seq=0)
    dependent = capsule_factory(summary="ручное ребро", seq=1, provenance_edges=())
    repo.create_capsule(source)
    repo.create_capsule(dependent)
    # manually added PROVENANCE edge with malformed/absent metadata
    repo.add_edge(
        str(dependent.capsule_id),
        NodeType.CAPSULE,
        str(source.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
        ordinal=5,
        metadata={"slice_range": [9, 2], "reason": " "},
    )
    # PROVENANCE edge to a non-UUID target is ignored (cannot be represented as capsule id)
    repo.add_edge(
        str(dependent.capsule_id),
        NodeType.CAPSULE,
        "not-a-uuid",
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
        ordinal=6,
    )
    edges = repo.dangling_provenance(dependent.capsule_id)
    assert len(edges) == 1
    assert edges[0].ordinal == 5
    assert edges[0].slice_range == TokenRange(0, 0)
    assert edges[0].reason == "unknown"
    assert edges[0].dangling is False
    assert repo.dangling_provenance(source.capsule_id) == []


def test_chunk_of_edges_are_not_dangling_provenance(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="чанки", seq=0)
    repo.create_capsule(capsule)
    edges = repo.list_edges(str(capsule.capsule_id))
    assert {edge.kind for edge in edges} == {EdgeKind.CHUNK_OF, EdgeKind.IN_GROUP}
    assert repo.dangling_provenance(capsule.capsule_id) == []
    assert len(repo.dangling_provenance(capsule.capsule_id)) == 0
    assert chunk_node_id(capsule.capsule_id, 0) in {edge.dst_id for edge in edges}


# --- GC-related capsule fields -----------------------------------------------------------


def test_create_capsule_sets_last_accessed_at(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="время доступа", seq=0)
    repo.create_capsule(capsule)
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.last_accessed_at == capsule.timestamp == row.created_at


def test_record_access_refreshes_last_accessed_at_and_reactivates_stale(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="доступ", seq=0)
    repo.create_capsule(capsule)
    cid = capsule.capsule_id
    assert repo.update_content_status(cid, ContentStatus.STALE, now=T1)
    row = repo.get_capsule(cid)
    assert row is not None and row.content_status is ContentStatus.STALE
    assert row.last_accessed_at == T0

    assert repo.record_access(cid, now=T1 + timedelta(hours=1))
    row = repo.get_capsule(cid)
    assert row is not None
    assert row.content_status is ContentStatus.ACTIVE  # stale -> active on access
    assert row.last_accessed_at == T1 + timedelta(hours=1)
    assert row.updated_at == T1 + timedelta(hours=1)
    assert row.access_count == 1
    assert row.attention_ema == pytest.approx(0.3)

    # active stays active; second access updates stats again
    assert repo.record_access(cid, now=T1 + timedelta(hours=2))
    row = repo.get_capsule(cid)
    assert row is not None and row.content_status is ContentStatus.ACTIVE
    assert row.access_count == 2
    assert row.last_accessed_at == T1 + timedelta(hours=2)


def test_record_access_does_not_revive_archived(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="архив", seq=0)
    repo.create_capsule(capsule)
    cid = capsule.capsule_id
    assert repo.update_content_status(cid, ContentStatus.ARCHIVED, now=T1)
    moment = T1 + timedelta(hours=3)
    assert repo.record_access(cid, now=moment)
    row = repo.get_capsule(cid)
    assert row is not None
    assert row.content_status is ContentStatus.ARCHIVED  # only gc.restore revives archived
    assert row.access_count == 1
    assert row.last_accessed_at == moment


def test_update_content_status_with_last_accessed_at(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    capsule = capsule_factory(summary="восстановление", seq=0)
    repo.create_capsule(capsule)
    assert repo.update_content_status(
        capsule.capsule_id, ContentStatus.ARCHIVED, now=T1, last_accessed_at=T1
    )
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    assert row.content_status is ContentStatus.ARCHIVED
    assert row.last_accessed_at == T1 and row.updated_at == T1
    assert not repo.update_content_status(uuid7(), ContentStatus.STALE, now=T1)


def test_list_capsules_filters(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    first = capsule_factory(summary="первая", seq=0)
    second = capsule_factory(
        summary="вторая", seq=1, outcome=Outcome.CONFIRMED, timestamp=T0 + timedelta(seconds=1)
    )
    repo.create_capsule(first)
    repo.create_capsule(second)
    repo.update_content_status(first.capsule_id, ContentStatus.ARCHIVED, now=T1)
    assert [row.capsule_id for row in repo.list_capsules()] == [
        first.capsule_id,
        second.capsule_id,
    ]
    archived = repo.list_capsules(content_status=ContentStatus.ARCHIVED)
    assert [row.capsule_id for row in archived] == [first.capsule_id]
    assert [row.capsule_id for row in repo.list_capsules(outcome=Outcome.CONFIRMED)] == [
        second.capsule_id
    ]
    assert repo.list_capsules(outcome=Outcome.FAILED) == []


# --- migration of a Phase 1 database -----------------------------------------------------

_PHASE1_SCHEMA = """
CREATE TABLE capsules (
    capsule_id     TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    seq            INTEGER NOT NULL,
    timestamp      TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    tokenizer_id   TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    nsi_version    TEXT NOT NULL,
    outcome        TEXT NOT NULL CHECK (outcome IN ('confirmed', 'inferred', 'unknown',
                                                    'failed', 'draft')),
    content_status TEXT NOT NULL CHECK (content_status IN ('active', 'stale', 'archived')),
    summary        TEXT NOT NULL DEFAULT '',
    file_path      TEXT,
    token_count    INTEGER NOT NULL DEFAULT 0,
    embedding      BLOB NOT NULL,
    access_count   INTEGER NOT NULL DEFAULT 0,
    attention_ema  REAL NOT NULL DEFAULT 0.0,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    UNIQUE (session_id, seq)
);
CREATE TABLE chunks (
    capsule_id  TEXT NOT NULL REFERENCES capsules(capsule_id) ON DELETE CASCADE,
    chunk_id    INTEGER NOT NULL,
    token_start INTEGER NOT NULL,
    token_end   INTEGER NOT NULL,
    PRIMARY KEY (capsule_id, chunk_id),
    CHECK (token_end >= token_start)
);
CREATE TABLE nsi_entries (
    nsi_version TEXT NOT NULL,
    entry_id    TEXT NOT NULL,
    payload     BLOB,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (nsi_version, entry_id)
);
CREATE TABLE edges (
    src_id     TEXT NOT NULL,
    src_type   TEXT NOT NULL CHECK (src_type IN ('capsule', 'chunk', 'nsi_entry')),
    dst_id     TEXT NOT NULL,
    dst_type   TEXT NOT NULL CHECK (dst_type IN ('capsule', 'chunk', 'nsi_entry')),
    kind       TEXT NOT NULL CHECK (kind IN ('SEQ_NEXT', 'SEQ_PREV', 'SEMANTIC_KNN',
                                              'PROVENANCE', 'CHUNK_OF')),
    ordinal    INTEGER NOT NULL DEFAULT 0 CHECK (ordinal >= 0),
    weight     REAL,
    metadata   TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, kind, ordinal)
);
CREATE INDEX idx_edges_src ON edges(src_id, kind);
CREATE INDEX idx_edges_dst ON edges(dst_id, kind);
"""


def _build_phase1_database(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> tuple[Path, Capsule, Path, datetime]:
    """Create a Phase 1 style DB (old schema, no chunk embeddings) + capsule file."""
    db_path = tmp_path / "index.db"
    capsules_dir = tmp_path / "capsules"
    capsules_dir.mkdir(parents=True)
    created = T0
    updated = T0 + timedelta(days=2)
    texts = ("как сварить борщ", "рецепт борща на четыре порции")
    chunks: list[Chunk] = []
    offset = 0
    for index, text in enumerate(texts):
        tokens = tuple(hash_tokens(text))
        chunks.append(
            Chunk(
                chunk_id=index,
                token_range=TokenRange(offset, offset + len(tokens)),
                tokens=tokens,
            )
        )
        offset += len(tokens)
    capsule = capsule_factory(
        chunks=tuple(chunks), summary=texts[0], seq=0, nsi_version="nsi-0.1", timestamp=created
    )
    capsule_path = capsules_dir / f"{capsule.capsule_id}.capsule"
    CapsuleWriter.from_dict_path(DICT_PATH).write(capsule, capsule_path)
    embedding = encode_embedding([1.0 / math.sqrt(DIM)] * DIM)

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_PHASE1_SCHEMA)
        conn.execute(
            "INSERT INTO capsules (capsule_id, session_id, seq, timestamp, content_hash, "
            "tokenizer_id, model_id, nsi_version, outcome, content_status, summary, file_path, "
            "token_count, embedding, access_count, attention_ema, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(capsule.capsule_id),
                capsule.session_id,
                capsule.seq,
                capsule.timestamp.isoformat(),
                capsule.content_hash,
                capsule.tokenizer_id,
                capsule.model_id,
                '"nsi-0.1"',
                "draft",
                "active",
                capsule.summary,
                str(capsule_path),
                capsule.token_count,
                embedding,
                1,
                0.3,
                created.isoformat(),
                updated.isoformat(),
            ),
        )
        for chunk in capsule.chunks:
            conn.execute(
                "INSERT INTO chunks (capsule_id, chunk_id, token_start, token_end) "
                "VALUES (?, ?, ?, ?)",
                (
                    str(capsule.capsule_id),
                    chunk.chunk_id,
                    chunk.token_range.start,
                    chunk.token_range.end,
                ),
            )
            conn.execute(
                "INSERT INTO edges (src_id, src_type, dst_id, dst_type, kind, ordinal, weight, "
                "metadata, created_at) VALUES (?, 'capsule', ?, 'chunk', 'CHUNK_OF', 0, NULL, "
                "NULL, ?)",
                (
                    str(capsule.capsule_id),
                    chunk_node_id(capsule.capsule_id, chunk.chunk_id),
                    created.isoformat(),
                ),
            )
        conn.execute(
            "INSERT INTO nsi_entries (nsi_version, entry_id, payload, updated_at) "
            "VALUES ('nsi-0.1', 'legacy', NULL, ?)",
            (created.isoformat(),),
        )
        conn.commit()
    finally:
        conn.close()
    return db_path, capsule, capsule_path, updated


def test_phase1_database_is_migrated_in_place(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path, capsule, _capsule_path, updated = _build_phase1_database(tmp_path, capsule_factory)

    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", zstd_dict_path=DICT_PATH
    ) as repository:
        # last_accessed_at column added and backfilled from updated_at
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None
        assert row.last_accessed_at == updated
        assert row.updated_at == updated
        assert row.access_count == 1 and row.attention_ema == pytest.approx(0.3)
        assert row.nsi_version == "nsi-0.1"

        # chunk embeddings backfilled from the capsule file -> old chunks are searchable
        assert repository.store.count_chunks_without_embedding() == 0
        stored_chunks = repository.store.list_chunks(capsule.capsule_id)
        assert all(chunk.embedding is not None for chunk in stored_chunks)
        for chunk_row, original in zip(stored_chunks, capsule.chunks, strict=True):
            assert chunk_row.embedding == encode_embedding(embed_tokens(original.tokens, DIM))
        query = embed_tokens(hash_tokens("рецепт борща на четыре порции"), DIM)
        hits = repository.find_similar_chunks(query, 2)
        assert len(hits) == 2  # both legacy chunks are backfilled and searchable
        assert (hits[0].capsule_id, hits[0].chunk_id) == (capsule.capsule_id, 1)
        assert math.isclose(hits[0].score, 1.0, abs_tol=1e-5)
        assert hits[0].token_range == capsule.chunks[1].token_range
        legacy_hit = repository.find_similar_chunks(
            query, 1, capsule_id=capsule.capsule_id, min_score=0.5
        )
        assert [(hit.chunk_id, hit.token_range) for hit in legacy_hit] == [
            (1, capsule.chunks[1].token_range)
        ]

        # edges table was rebuilt: old rows kept, IN_GROUP now accepted
        old_edges = repository.list_edges(str(capsule.capsule_id), kind=EdgeKind.CHUNK_OF)
        assert len(old_edges) == 2
        assert repository.list_edges(kind=EdgeKind.IN_GROUP) == []
        seed_nsi(repository.nsi_store, SEED_PATH, now=T0)
        new_capsule = capsule_factory(summary="новая после миграции", seq=1, nsi_version=1)
        repository.create_capsule(
            new_capsule,
            file_path=tmp_path / "capsules" / f"{new_capsule.capsule_id}.capsule",
            group_id="general",
        )
        assert repository.capsule_group_entry_id(new_capsule.capsule_id) == "general"

        # legacy capsule: no IN_GROUP, string nsi_version -> misc fallback with audit
        resolved = repository.resolve_group(capsule.capsule_id)
        assert resolved.entry_id == "misc"
        assert resolved.dangling is True and resolved.fallback_used is True
        assert resolved.origin_entry_id is None and resolved.nsi_version is None
        assert repository.capsules_with_dangling_provenance() == []
        # legacy stub table is simply left unused
        tables = {
            r["name"]
            for r in repository.store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"nsi_versions", "nsi_entries_versioned", "nsi_entries"} <= tables

    # reopening the migrated database is a no-op and keeps ANN data consistent
    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", zstd_dict_path=DICT_PATH
    ) as reopened:
        assert reopened.store.count_chunks_without_embedding() == 0
        assert len(reopened.find_similar_chunks(query, 5)) >= 2
        assert reopened.resolve_group(capsule.capsule_id).entry_id == "misc"
        row = reopened.get_capsule(capsule.capsule_id)
        assert row is not None and row.last_accessed_at == updated


def test_migration_skips_chunks_whose_capsule_file_is_missing(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path, capsule, capsule_path, _updated = _build_phase1_database(tmp_path, capsule_factory)
    capsule_path.unlink()
    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", zstd_dict_path=DICT_PATH
    ) as repository:
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None and row.last_accessed_at == _updated  # column migration worked
        assert repository.store.count_chunks_without_embedding() == 2
        assert repository.find_similar_chunks(
            embed_tokens(hash_tokens("как сварить борщ"), DIM), 3
        ) == []
        # Migrated rows have NULL embedding_model: the capsule is excluded from the ANN
        # with a model-mismatch warning until an explicit rebuild fills the metadata.
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.find_similar("как сварить борщ", 1) == []
        rebuilt = repository.rebuild_embeddings(capsules=True, chunks=False, adapters=False)
        assert rebuilt.capsules_rebuilt == 1
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.find_similar("как сварить борщ", 1)[0].capsule_id == capsule.capsule_id


def test_migration_skips_backfill_without_dictionary(
    tmp_path: Path, capsule_factory: Callable[..., Capsule]
) -> None:
    db_path, _capsule, _capsule_path, _updated = _build_phase1_database(tmp_path, capsule_factory)
    with SqliteIndexRepository(
        db_path, embedding_dim=DIM, ann_backend="brute", zstd_dict_path=None
    ) as repository:
        # capsule file needs the dictionary: backfill is skipped with a warning, DB opens
        assert repository.store.count_chunks_without_embedding() == 2
        assert repository.find_similar_chunks(
            embed_tokens(hash_tokens("как сварить борщ"), DIM), 3
        ) == []


def test_repository_satisfies_protocol(repo: SqliteIndexRepository) -> None:
    assert isinstance(repo, IndexRepository)
    assert repo.nsi_store.current_version() is None
