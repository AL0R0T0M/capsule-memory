"""Phase 6 index tests: transitive PROVENANCE dependents and strict cascade semantics
(transitive active/stale check; archived reachable dependents are not blockers)."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter, make_adapter
from capsule_memory.core.capsule import Capsule, CapsulePayload, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.embedding import adapter_embedding_text, embed_tokens
from capsule_memory.core.status import ContentStatus
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import (
    EmbeddingRebuildReport,
    ProvenanceDependentsError,
    SqliteIndexRepository,
    decode_embedding,
)
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
DIM = 8
SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"


class _FakeEmbedder:
    """Deterministic text embedder with configurable dim (fastembed-like stub)."""

    def __init__(self, dim: int, *, model_name: str = "fake") -> None:
        self._dim = dim
        self._model_name = model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        raw = [0.0] * self._dim
        idx = sum(ord(ch) for ch in text) % self._dim
        raw[idx] = 1.0
        raw[(idx + 1) % self._dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[SqliteIndexRepository]:
    repository = SqliteIndexRepository(
        tmp_path / "index.db", embedding_dim=DIM, ann_backend="brute"
    )
    seed_nsi(repository.nsi_store, SEED_PATH, now=T0)
    try:
        yield repository
    finally:
        repository.close()


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for record in caplog.records:
        try:
            data = json.loads(record.getMessage())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and data.get("event") == name:
            events.append(data)
    return events


def _adapter(name: str = "code-helper", role: str = "role") -> Adapter:
    return make_adapter(
        name=name,
        role=role,
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=T0,
        nsi_version=1,
    )


def _write_capsule_file(
    settings: Settings, capsule: Capsule, *, write_file: bool = True
) -> Path:
    path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
    if write_file:
        path.parent.mkdir(parents=True, exist_ok=True)
        CapsuleWriter.from_dict_path(settings.zstd_dict_path).write(capsule, path)
    return path


def _prov(source_id: UUID) -> ProvenanceEdge:
    return ProvenanceEdge(
        source_capsule_id=source_id, slice_range=TokenRange(0, 2), reason="ann_chunk"
    )


def _add(
    repo: SqliteIndexRepository,
    capsule_factory: Callable[..., Capsule],
    name: str,
    *,
    depends_on: tuple[UUID, ...] = (),
    status: ContentStatus = ContentStatus.ACTIVE,
    capsule_id: UUID | None = None,
) -> Capsule:
    capsule = capsule_factory(
        capsule_id=capsule_id
        if capsule_id is not None
        else uuid7(timestamp_ms=int(T0.timestamp() * 1000)),
        session_id=f"session-{name}",
        seq=0,
        summary=f"capsule {name}",
        content_status=status,
        provenance_edges=tuple(_prov(source_id) for source_id in depends_on),
    )
    repo.create_capsule(capsule)
    return capsule


def _ids(rows: list[object]) -> list[str]:
    return sorted(str(row.capsule_id) for row in rows)


def test_provenance_dependents_recursive_chain_branch_and_archived(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    d = _add(repo, capsule_factory, "d", depends_on=(b.capsule_id,))
    e = _add(repo, capsule_factory, "e", depends_on=(d.capsule_id,))
    f = _add(
        repo,
        capsule_factory,
        "f",
        depends_on=(a.capsule_id,),
        status=ContentStatus.ARCHIVED,
    )

    # direct dependents (unchanged Phase 5 behavior), sorted by capsule id
    assert _ids(repo.provenance_dependents(a.capsule_id)) == sorted(
        [str(b.capsule_id), str(f.capsule_id)]
    )
    assert _ids(repo.provenance_dependents(a.capsule_id, recursive=False)) == sorted(
        [str(b.capsule_id), str(f.capsule_id)]
    )
    assert _ids(repo.provenance_dependents(b.capsule_id)) == sorted(
        [str(c.capsule_id), str(d.capsule_id)]
    )
    # transitive dependents at any depth, any status, target itself excluded
    assert _ids(repo.provenance_dependents_transitive(a.capsule_id)) == sorted(
        str(item.capsule_id) for item in (b, c, d, e, f)
    )
    assert _ids(repo.provenance_dependents(a.capsule_id, recursive=True)) == _ids(
        repo.provenance_dependents_transitive(a.capsule_id)
    )
    assert _ids(repo.provenance_dependents_transitive(b.capsule_id)) == sorted(
        str(item.capsule_id) for item in (c, d, e)
    )
    assert _ids(repo.provenance_dependents_transitive(d.capsule_id)) == [
        str(e.capsule_id)
    ]
    assert repo.provenance_dependents_transitive(e.capsule_id) == []
    assert repo.provenance_dependents(e.capsule_id, recursive=True) == []
    assert repo.provenance_dependents_transitive(UUID(int=0)) == []
    # statuses preserved in rows; target itself is never included
    statuses = {
        row.capsule_id: row.content_status
        for row in repo.provenance_dependents_transitive(a.capsule_id)
    }
    assert a.capsule_id not in statuses
    assert statuses[f.capsule_id] is ContentStatus.ARCHIVED
    assert statuses[c.capsule_id] is ContentStatus.ACTIVE


def test_provenance_dependents_transitive_handles_cycles_and_diamonds(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # cycle X <-> Y (PROVENANCE edges both ways) plus Z -> X and W -> Y -> X
    x_id, y_id = uuid7(), uuid7()
    x = _add(repo, capsule_factory, "x", depends_on=(y_id,), capsule_id=x_id)
    y = _add(repo, capsule_factory, "y", depends_on=(x_id,), capsule_id=y_id)
    z = _add(repo, capsule_factory, "z", depends_on=(x.capsule_id,))
    w = _add(repo, capsule_factory, "w", depends_on=(y.capsule_id,))
    # diamond: p <- q (q depends on both r and s, r/s depend on p)
    p = _add(repo, capsule_factory, "p")
    r = _add(repo, capsule_factory, "r", depends_on=(p.capsule_id,))
    s = _add(repo, capsule_factory, "s", depends_on=(p.capsule_id,))
    q = _add(repo, capsule_factory, "q", depends_on=(r.capsule_id, s.capsule_id))

    # cycle terminates, target X is never returned, all reachable rows once
    transitive_x = repo.provenance_dependents_transitive(x.capsule_id)
    assert _ids(transitive_x) == sorted(
        str(item.capsule_id) for item in (y, z, w)
    )
    assert uuid4() not in {row.capsule_id for row in transitive_x}
    # diamond yields each reachable capsule exactly once
    diamond_rows = repo.provenance_dependents_transitive(p.capsule_id)
    assert _ids(diamond_rows) == sorted(str(item.capsule_id) for item in (r, s, q))
    assert len(diamond_rows) == len({row.capsule_id for row in diamond_rows})
    assert q.capsule_id in {row.capsule_id for row in diamond_rows}


def test_strict_transitive_blocks_all_reachable_live_and_allows_archived(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # chain A <- B <- C, all active: strict reports B AND C (transitive), unlike dangling
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(a.capsule_id, cascade="strict")
    assert excinfo.value.capsule_id == a.capsule_id
    assert excinfo.value.cascade == "strict"
    assert excinfo.value.dependent_ids == tuple(
        sorted([str(b.capsule_id), str(c.capsule_id)])
    )
    assert repo.get_capsule(a.capsule_id) is not None
    assert repo.get_capsule(b.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]
    assert repo.get_capsule(c.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]

    # B archived, C active: only the reachable active C blocks
    repo.update_content_status(b.capsule_id, ContentStatus.ARCHIVED, now=T1)
    with pytest.raises(ProvenanceDependentsError) as exc_active_c:
        repo.delete_capsule(a.capsule_id, cascade="strict")
    assert exc_active_c.value.dependent_ids == (str(c.capsule_id),)
    assert repo.get_capsule(a.capsule_id) is not None

    # B active, C archived: only B blocks
    repo.update_content_status(b.capsule_id, ContentStatus.ACTIVE, now=T1)
    repo.update_content_status(c.capsule_id, ContentStatus.ARCHIVED, now=T1)
    with pytest.raises(ProvenanceDependentsError) as exc_active_b:
        repo.delete_capsule(a.capsule_id, cascade="strict")
    assert exc_active_b.value.dependent_ids == (str(b.capsule_id),)
    assert repo.get_capsule(a.capsule_id) is not None

    # all reachable dependents archived: strict passes (breaking change vs Phase 5)
    repo.update_content_status(b.capsule_id, ContentStatus.ARCHIVED, now=T1)
    assert repo.delete_capsule(a.capsule_id, cascade="strict") is True
    assert repo.get_capsule(a.capsule_id) is None
    assert repo.get_capsule(b.capsule_id) is not None
    assert repo.get_capsule(c.capsule_id) is not None
    dangling_b = repo.dangling_provenance(b.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_b] == [
        (a.capsule_id, True)
    ]
    dangling_c = repo.dangling_provenance(c.capsule_id)
    assert [
        (e.source_capsule_id, e.source_content_status) for e in dangling_c
    ] == [(b.capsule_id, ContentStatus.ARCHIVED)]


def test_strict_branching_reports_all_live_reachable_across_branches(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    d = _add(repo, capsule_factory, "d", depends_on=(a.capsule_id,))
    e_arch = _add(
        repo,
        capsule_factory,
        "e-arch",
        depends_on=(d.capsule_id,),
        status=ContentStatus.ARCHIVED,
    )
    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(a.capsule_id, cascade="strict")
    assert excinfo.value.dependent_ids == tuple(
        sorted([str(b.capsule_id), str(c.capsule_id), str(d.capsule_id)])
    )
    assert str(e_arch.capsule_id) not in excinfo.value.dependent_ids
    assert repo.get_capsule(a.capsule_id) is not None


def test_dangling_and_archive_remain_direct_only(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # dangling still checks only direct dependents (A <- B <- C all active)
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    with pytest.raises(ProvenanceDependentsError) as excinfo:
        repo.delete_capsule(a.capsule_id, cascade="dangling")
    assert excinfo.value.cascade == "dangling"
    assert excinfo.value.dependent_ids == (str(b.capsule_id),)  # not C
    assert repo.get_capsule(a.capsule_id) is not None

    # archive archives only DIRECT dependents; transitive C stays active
    assert repo.delete_capsule(a.capsule_id, cascade="archive", now=T1) is True
    assert repo.get_capsule(a.capsule_id) is None
    b_row = repo.get_capsule(b.capsule_id)
    c_row = repo.get_capsule(c.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == T1
    assert c_row is not None and c_row.content_status is ContentStatus.ACTIVE
    # C's provenance edge points to B which is now archived -> dangling on the fly
    dangling_c = repo.dangling_provenance(c.capsule_id)
    assert [
        (e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling_c
    ] == [(b.capsule_id, True, ContentStatus.ARCHIVED)]

    # dangling allows deleting a source whose only direct dependent is archived,
    # even when a transitive dependent is still active
    a2 = _add(repo, capsule_factory, "a2")
    b2 = _add(
        repo,
        capsule_factory,
        "b2",
        depends_on=(a2.capsule_id,),
        status=ContentStatus.ARCHIVED,
    )
    c2 = _add(repo, capsule_factory, "c2", depends_on=(b2.capsule_id,))
    assert repo.delete_capsule(a2.capsule_id, cascade="dangling") is True
    assert repo.get_capsule(c2.capsule_id).content_status is ContentStatus.ACTIVE  # type: ignore[union-attr]


# --- embedding rebuild + startup dim mismatch warnings (Phase 6) ------------------------


def test_startup_warns_capsule_dim_mismatch_without_auto_recompute(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(
        session_id="s-mismatch", seq=0, summary="alpha summary"
    )
    path = _write_capsule_file(settings, capsule)
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        old_blob = seeded.get_capsule(capsule.capsule_id).embedding  # type: ignore[union-attr]
        assert len(old_blob) == 4 * 4

    caplog.clear()
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=6)
    ) as repository:
        warnings = _events(caplog, "capsule_embeddings_dim_mismatch")
        assert len(warnings) == 1
        assert warnings[0]["count"] == 1
        assert warnings[0]["expected"] == 6
        assert "--capsules-only" in warnings[0]["hint"]
        assert "capsule-memory embedding rebuild" in warnings[0]["hint"]
        # chunks are still in the hash space (embedding_dim=8) -> no chunk warning
        assert _events(caplog, "chunk_embeddings_dim_mismatch") == []
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is False
        # no automatic recompute of capsule vectors on open
        row = repository.get_capsule(capsule.capsule_id)
        assert row is not None and row.embedding == old_blob
        # the foreign-dim capsule is skipped by the capsule ANN, chunks still work
        assert _events(caplog, "ann_vectors_skipped")[0]["capsule_vectors"] == 1
        assert repository.find_similar("alpha summary", 5) == []
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 8), 5)


def test_startup_warns_chunk_dim_mismatch_against_embedding_dim_not_embedder_dim(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # text dim (4) stays the same; chunk/hash dim (embedding_dim) changes 8 -> 12
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-chunk", seq=0, summary="alpha")
    path = _write_capsule_file(settings, capsule)
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        old_chunks = [chunk.embedding for chunk in seeded.store.list_chunks(capsule.capsule_id)]
        assert [len(blob or b"") for blob in old_chunks] == [8 * 4, 8 * 4]

    caplog.clear()
    new_settings = settings.model_copy(update={"embedding_dim": 12})
    with SqliteIndexRepository.from_settings(
        new_settings, embedder=_FakeEmbedder(dim=4)
    ) as repository:
        assert _events(caplog, "capsule_embeddings_dim_mismatch") == []
        warnings = _events(caplog, "chunk_embeddings_dim_mismatch")
        assert len(warnings) == 1
        assert warnings[0]["count"] == 2
        # expected is the chunk/hash dim (12), NOT the text embedder dim (4)
        assert warnings[0]["expected"] == 12
        assert "--chunks-only" in warnings[0]["hint"]
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is True
        assert [
            chunk.embedding for chunk in repository.store.list_chunks(capsule.capsule_id)
        ] == old_chunks
        assert repository.find_similar("alpha", 5)  # capsule text vector is still valid
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 12), 5) == []


def test_rebuild_embeddings_all_scopes_rebuilds_ann_and_is_idempotent(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-rebuild", seq=0, summary="alpha summary")
    path = _write_capsule_file(settings, capsule)
    adapter = _adapter()
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(capsule, file_path=path)
        seeded.create_adapter(adapter, file_path=Path("a.adpt"))
        old_capsule_blob = seeded.get_capsule(capsule.capsule_id).embedding  # type: ignore[union-attr]

    text6 = _FakeEmbedder(dim=6)
    new_settings = settings.model_copy(update={"embedding_dim": 12})
    caplog.clear()
    with SqliteIndexRepository.from_settings(new_settings, embedder=text6) as repository:
        # adapters are auto-recomputed on open (Phase 5), capsules/chunks are not
        assert _events(caplog, "adapter_embeddings_rebuilt")
        assert repository.get_capsule(capsule.capsule_id).embedding == old_capsule_blob  # type: ignore[union-attr]
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is True
        adapter_row = repository.get_adapter(adapter.adapter_id)
        assert adapter_row is not None and adapter_row.embedding is not None
        assert len(adapter_row.embedding) == 6 * 4
        assert repository.find_similar("alpha summary", 5) == []
        assert repository.find_similar_chunks(embed_tokens((1, 2, 3), 12), 5) == []

        caplog.clear()
        report = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report == EmbeddingRebuildReport(
            capsules_rebuilt=1, chunks_rebuilt=2, adapters_rebuilt=0
        )
        assert report.capsules_skipped == 0 and report.chunks_skipped == 0
        # adapters were already healed on open -> adapters_rebuilt is 0 (expected)
        assert _events(caplog, "embeddings_rebuilt")[0]["adapters_rebuilt"] == 0

        capsule_row = repository.get_capsule(capsule.capsule_id)
        assert capsule_row is not None
        assert len(capsule_row.embedding) == 6 * 4
        assert decode_embedding(capsule_row.embedding, 6) == pytest.approx(
            list(text6.embed("alpha summary"))
        )
        chunks = repository.store.list_chunks(capsule.capsule_id)
        assert [len(chunk.embedding or b"") for chunk in chunks] == [12 * 4, 12 * 4]
        assert decode_embedding(chunks[0].embedding or b"", 12) == pytest.approx(
            embed_tokens((1, 2, 3), 12), abs=1e-6
        )
        assert decode_embedding(chunks[1].embedding or b"", 12) == pytest.approx(
            embed_tokens((4, 5), 12), abs=1e-6
        )
        adapter_after = repository.get_adapter(adapter.adapter_id)
        assert adapter_after is not None and adapter_after.embedding is not None
        assert decode_embedding(adapter_after.embedding, 6) == pytest.approx(
            list(text6.embed(adapter_embedding_text("code-helper", "role")))
        )
        # flags cleared and all three ANN indexes rebuilt with the new vectors
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is False
        hits = repository.find_similar("alpha summary", 5)
        assert [hit.capsule_id for hit in hits] == [capsule.capsule_id]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        chunk_hits = repository.find_similar_chunks(embed_tokens((1, 2, 3), 12), 5)
        assert chunk_hits and chunk_hits[0].score == pytest.approx(1.0, abs=1e-6)
        adapter_hits = repository.find_similar_adapters(
            text6.embed(adapter_embedding_text("code-helper", "role")), 1
        )
        assert [hit.adapter_id for hit in adapter_hits] == [adapter.adapter_id]

        # second run: strict no-op (all counters 0), blobs unchanged
        caplog.clear()
        report2 = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report2 == EmbeddingRebuildReport()
        assert repository.get_capsule(capsule.capsule_id).embedding == capsule_row.embedding  # type: ignore[union-attr]
        assert [
            chunk.embedding for chunk in repository.store.list_chunks(capsule.capsule_id)
        ] == [chunk.embedding for chunk in chunks]


def test_rebuild_embeddings_scope_selectors_and_limit(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-scope", seq=0, summary="scope summary")
    path = _write_capsule_file(settings, capsule)
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(capsule, file_path=path)

    new_settings = settings.model_copy(update={"embedding_dim": 12})
    with SqliteIndexRepository.from_settings(
        new_settings, embedder=_FakeEmbedder(dim=6)
    ) as repository:
        only_capsules = repository.rebuild_embeddings(
            capsules=True, chunks=False, adapters=False
        )
        assert only_capsules == EmbeddingRebuildReport(capsules_rebuilt=1)
        assert repository.capsule_embeddings_need_rebuild is False
        assert repository.chunk_embeddings_need_rebuild is True
        assert len(repository.get_capsule(capsule.capsule_id).embedding) == 6 * 4  # type: ignore[union-attr]
        assert [
            len(chunk.embedding or b"")
            for chunk in repository.store.list_chunks(capsule.capsule_id)
        ] == [8 * 4, 8 * 4]

        only_chunks = repository.rebuild_embeddings(
            capsules=False, chunks=True, adapters=False
        )
        assert only_chunks == EmbeddingRebuildReport(chunks_rebuilt=2)
        assert repository.chunk_embeddings_need_rebuild is False

        only_adapters = repository.rebuild_embeddings(
            capsules=False, chunks=False, adapters=True
        )
        assert only_adapters == EmbeddingRebuildReport()  # nothing corrupt to repair
        empty = repository.rebuild_embeddings(capsules=False, chunks=False, adapters=False)
        assert empty == EmbeddingRebuildReport()


def test_rebuild_embeddings_adapters_scope_repairs_corrupt_blob_in_open_repository(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    adapter = _adapter("code-helper", "role")
    text6 = _FakeEmbedder(dim=6)
    with SqliteIndexRepository.from_settings(settings, embedder=text6) as repository:
        repository.create_adapter(adapter, file_path=Path("a.adpt"))
        # corrupt the blob directly in SQLite while the repository stays open
        repository.store._conn.execute(
            "UPDATE adapters SET embedding = ? WHERE adapter_id = ?",
            (b"short", str(adapter.adapter_id)),
        )
        report = repository.rebuild_embeddings(capsules=False, chunks=False, adapters=True)
        assert report == EmbeddingRebuildReport(adapters_rebuilt=1)
        row = repository.get_adapter(adapter.adapter_id)
        assert row is not None and row.embedding is not None
        assert len(row.embedding) == 6 * 4
        expected = text6.embed(adapter_embedding_text("code-helper", "role"))
        assert decode_embedding(row.embedding, 6) == pytest.approx(list(expected))
        hits = repository.find_similar_adapters(expected, 1)
        assert [hit.adapter_id for hit in hits] == [adapter.adapter_id]
        # repeated adapters-only rebuild is a no-op
        assert repository.rebuild_embeddings(
            capsules=False, chunks=False, adapters=True
        ) == EmbeddingRebuildReport()


def test_rebuild_embeddings_empty_summary_falls_back_to_query_and_skips_missing(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    with_query = capsule_factory(
        session_id="s-query",
        seq=0,
        summary="",
        payload=CapsulePayload(query="query fallback text", trace=(), answer="—"),
    )
    with_query_path = _write_capsule_file(settings, with_query)
    missing_file = capsule_factory(
        session_id="s-missing", seq=0, summary="summary kept", chunks=()
    )
    no_text = capsule_factory(
        session_id="s-notext",
        seq=0,
        summary="",
        payload=CapsulePayload(query="", trace=(), answer="—"),
        chunks=(),
    )
    no_text_path = _write_capsule_file(settings, no_text)
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(with_query, file_path=with_query_path)
        seeded.create_capsule(missing_file, file_path=None)
        seeded.create_capsule(no_text, file_path=no_text_path)

    text6 = _FakeEmbedder(dim=6)
    new_settings = settings.model_copy(update={"embedding_dim": 12})
    with SqliteIndexRepository.from_settings(
        new_settings, embedder=text6
    ) as repository:
        caplog.clear()
        report = repository.rebuild_embeddings(capsules=True, chunks=True, adapters=True)
        assert report.capsules_rebuilt == 2  # with_query + missing_file (summary kept)
        assert report.capsules_skipped == 1  # no_text: no summary and no query/file
        assert report.chunks_rebuilt == 2  # chunks of with_query read from the file
        assert report.chunks_skipped == 0
        skipped = _events(caplog, "capsule_embedding_rebuild_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_id"] == str(no_text.capsule_id)
        assert skipped[0]["reason"] == "empty_summary_and_query"

        query_row = repository.get_capsule(with_query.capsule_id)
        assert query_row is not None and len(query_row.embedding) == 6 * 4
        assert decode_embedding(query_row.embedding, 6) == pytest.approx(
            list(text6.embed("query fallback text"))
        )
        missing_row = repository.get_capsule(missing_file.capsule_id)
        assert missing_row is not None and len(missing_row.embedding) == 6 * 4
        assert decode_embedding(missing_row.embedding, 6) == pytest.approx(
            list(text6.embed("summary kept"))
        )
        # the skipped capsule keeps its old foreign-dim blob; flag stays true
        no_text_row = repository.get_capsule(no_text.capsule_id)
        assert no_text_row is not None and len(no_text_row.embedding) == 4 * 4
        assert repository.capsule_embeddings_need_rebuild is True
        assert repository.chunk_embeddings_need_rebuild is False


def test_rebuild_embeddings_chunks_skipped_when_capsule_file_missing(
    make_settings: Callable[..., Settings],
    capsule_factory: Callable[..., Capsule],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = make_settings(embedding_dim=8, ann_backend="brute")
    capsule = capsule_factory(session_id="s-nofile", seq=0, summary="with chunks")
    with SqliteIndexRepository.from_settings(
        settings, embedder=_FakeEmbedder(dim=4)
    ) as seeded:
        seeded.create_capsule(capsule, file_path=None)

    new_settings = settings.model_copy(update={"embedding_dim": 12})
    with SqliteIndexRepository.from_settings(
        new_settings, embedder=_FakeEmbedder(dim=6)
    ) as repository:
        caplog.clear()
        report = repository.rebuild_embeddings(capsules=False, chunks=True, adapters=False)
        assert report == EmbeddingRebuildReport(chunks_rebuilt=0, chunks_skipped=2)
        skipped = _events(caplog, "chunk_embedding_rebuild_skipped")
        assert len(skipped) == 1
        assert skipped[0]["capsule_id"] == str(capsule.capsule_id)
        assert skipped[0]["reason"] == "capsule_file_missing"
        assert skipped[0]["chunks"] == 2
        assert repository.chunk_embeddings_need_rebuild is True
