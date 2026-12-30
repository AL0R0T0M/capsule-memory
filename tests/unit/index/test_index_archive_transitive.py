"""0.9.0 tests: opt-in transitive archive cascade (``cascade="archive_transitive"``).

Covers: all-active chain, archived nodes on the path (left untouched but traversed
through), branching with stale dependents, cycles, no dependents, missing target, unknown
cascade, ``keep_provenance_sources`` interaction and transaction rollback.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from capsule_memory.core.capsule import Capsule, ProvenanceEdge, uuid7
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus
from capsule_memory.index.repository import (
    CASCADE_MODES,
    ProvenanceDependentsError,
    SqliteIndexRepository,
)
from capsule_memory.index.sqlite_store import EdgeKind, NodeType
from capsule_memory.nsi.seed import seed_nsi

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
T2 = T0 + timedelta(hours=2)
DIM = 8
SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"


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
        capsule_id=capsule_id if capsule_id is not None else uuid7(),
        session_id=f"at-{name}",
        seq=0,
        summary=f"capsule {name}",
        content_status=status,
        provenance_edges=tuple(_prov(source_id) for source_id in depends_on),
    )
    repo.create_capsule(capsule)
    return capsule


def _set_status(
    repo: SqliteIndexRepository, capsule: Capsule, status: ContentStatus, now: datetime
) -> None:
    assert repo.update_content_status(capsule.capsule_id, status, now=now) is True


def _status(repo: SqliteIndexRepository, capsule: Capsule) -> ContentStatus:
    row = repo.get_capsule(capsule.capsule_id)
    assert row is not None
    return row.content_status


def test_cascade_modes_include_archive_transitive() -> None:
    assert {
        "dangling",
        "archive",
        "archive_transitive",
        "strict",
    } == CASCADE_MODES


def test_archive_transitive_chain_archives_all_active_dependents(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))

    assert repo.delete_capsule(a.capsule_id, cascade="archive_transitive", now=T2) is True

    assert repo.get_capsule(a.capsule_id) is None
    b_row = repo.get_capsule(b.capsule_id)
    c_row = repo.get_capsule(c.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert c_row is not None and c_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == T2
    assert c_row.updated_at == T2
    # B -> A stays as a dangling audit edge (B archived by the cascade keeps its edge);
    # C -> B stays and points to an archived capsule (dangling on the fly).
    dangling_b = repo.dangling_provenance(b.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_b] == [
        (a.capsule_id, True)
    ]
    dangling_c = repo.dangling_provenance(c.capsule_id)
    assert [
        (e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling_c
    ] == [(b.capsule_id, True, ContentStatus.ARCHIVED)]
    assert repo.list_edges(src_id=str(a.capsule_id)) == []


def test_archive_transitive_traverses_archived_node_without_modifying_it(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # A <- B(archived) <- C(active): B is on the path but must stay untouched.
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    _set_status(repo, b, ContentStatus.ARCHIVED, T1)
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    before_b = repo.get_capsule(b.capsule_id)
    assert before_b is not None and before_b.updated_at == T1

    assert repo.delete_capsule(a.capsule_id, cascade="archive_transitive", now=T2) is True

    assert repo.get_capsule(a.capsule_id) is None
    after_b = repo.get_capsule(b.capsule_id)
    assert after_b == before_b  # status, updated_at, last_accessed_at all untouched
    assert after_b.content_status is ContentStatus.ARCHIVED
    assert after_b.updated_at == T1
    c_row = repo.get_capsule(c.capsule_id)
    assert c_row is not None and c_row.content_status is ContentStatus.ARCHIVED
    assert c_row.updated_at == T2
    # B's edge to the deleted A stays as a dangling audit record.
    dangling_b = repo.dangling_provenance(b.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_b] == [
        (a.capsule_id, True)
    ]


def test_archive_transitive_archives_active_above_archived_dependent(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # A <- B(active) <- C(archived): B is archived, C stays untouched.
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))
    _set_status(repo, c, ContentStatus.ARCHIVED, T1)
    before_c = repo.get_capsule(c.capsule_id)
    assert before_c is not None and before_c.updated_at == T1

    assert repo.delete_capsule(a.capsule_id, cascade="archive_transitive", now=T2) is True

    assert repo.get_capsule(a.capsule_id) is None
    b_row = repo.get_capsule(b.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == T2
    after_c = repo.get_capsule(c.capsule_id)
    assert after_c == before_c
    assert after_c.content_status is ContentStatus.ARCHIVED
    assert after_c.updated_at == T1
    dangling_c = repo.dangling_provenance(c.capsule_id)
    assert [
        (e.source_capsule_id, e.dangling, e.source_content_status) for e in dangling_c
    ] == [(b.capsule_id, True, ContentStatus.ARCHIVED)]


def test_archive_transitive_branching_and_stale_dependent(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # A <- B, A <- C(stale), B <- D: B, C, D are all archived.
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(a.capsule_id,))
    _set_status(repo, c, ContentStatus.STALE, T1)
    assert _status(repo, c) is ContentStatus.STALE
    d = _add(repo, capsule_factory, "d", depends_on=(b.capsule_id,))

    assert repo.delete_capsule(a.capsule_id, cascade="archive_transitive", now=T2) is True

    assert repo.get_capsule(a.capsule_id) is None
    for dep in (b, c, d):
        row = repo.get_capsule(dep.capsule_id)
        assert row is not None
        assert row.content_status is ContentStatus.ARCHIVED
        assert row.updated_at == T2
    # D's provenance edge points to B, which still exists (archived).
    edges_d = repo.list_edges(src_id=str(d.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.dst_id for edge in edges_d] == [str(b.capsule_id)]


def test_archive_transitive_cycle_terminates_and_archives_reachable_node(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    x_id, y_id = uuid7(), uuid7()
    x = _add(repo, capsule_factory, "x", depends_on=(y_id,), capsule_id=x_id)
    y = _add(repo, capsule_factory, "y", depends_on=(x_id,), capsule_id=y_id)

    assert repo.delete_capsule(x.capsule_id, cascade="archive_transitive", now=T2) is True

    assert repo.get_capsule(x.capsule_id) is None
    y_row = repo.get_capsule(y.capsule_id)
    assert y_row is not None and y_row.content_status is ContentStatus.ARCHIVED
    assert y_row.updated_at == T2
    # Y's edge to deleted X is kept as a dangling audit record.
    dangling_y = repo.dangling_provenance(y.capsule_id)
    assert [(e.source_capsule_id, e.dangling) for e in dangling_y] == [
        (x.capsule_id, True)
    ]
    assert repo.list_edges(src_id=str(x.capsule_id)) == []


def test_archive_transitive_without_dependents_matches_archive_and_missing_target(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    solo = _add(repo, capsule_factory, "solo")
    archive_solo = _add(repo, capsule_factory, "archive-solo")
    archived_other = _add(repo, capsule_factory, "other")
    _set_status(repo, archived_other, ContentStatus.ARCHIVED, T1)

    assert repo.delete_capsule(solo.capsule_id, cascade="archive_transitive", now=T2) is True
    assert repo.delete_capsule(archive_solo.capsule_id, cascade="archive", now=T2) is True
    assert repo.get_capsule(solo.capsule_id) is None
    assert repo.get_capsule(archive_solo.capsule_id) is None
    # unrelated archived capsule stays untouched
    other_row = repo.get_capsule(archived_other.capsule_id)
    assert other_row is not None and other_row.updated_at == T1

    # missing target: False; unknown cascade: ValueError mentioning all modes
    assert repo.delete_capsule(uuid4(), cascade="archive_transitive") is False
    with pytest.raises(ValueError, match="unknown cascade") as excinfo:
        repo.delete_capsule(solo.capsule_id, cascade="explode")  # type: ignore[arg-type]
    assert "archive_transitive" in str(excinfo.value)


def test_archive_transitive_keep_provenance_sources_preserves_edges_not_archiving(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # An explicit keep id from a missing row keeps its incoming PROVENANCE edge.
    kept_id = "0195b7a0-0000-7000-8000-0000000000aa"
    plain = _add(repo, capsule_factory, "plain")
    repo.add_edge(
        kept_id,
        NodeType.CAPSULE,
        str(plain.capsule_id),
        NodeType.CAPSULE,
        EdgeKind.PROVENANCE,
    )
    assert (
        repo.delete_capsule(
            plain.capsule_id,
            cascade="archive_transitive",
            keep_provenance_sources=[kept_id],
            now=T2,
        )
        is True
    )
    remaining = repo.list_edges(dst_id=str(plain.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.src_id for edge in remaining] == [kept_id]

    # A reachable active dependent listed in keep_provenance_sources is still archived;
    # the explicit list only keeps its dangling edge.
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    assert (
        repo.delete_capsule(
            a.capsule_id,
            cascade="archive_transitive",
            keep_provenance_sources=[str(b.capsule_id)],
            now=T2,
        )
        is True
    )
    b_row = repo.get_capsule(b.capsule_id)
    assert b_row is not None and b_row.content_status is ContentStatus.ARCHIVED
    assert b_row.updated_at == T2
    remaining_a = repo.list_edges(dst_id=str(a.capsule_id), kind=EdgeKind.PROVENANCE)
    assert [edge.src_id for edge in remaining_a] == [str(b.capsule_id)]


def test_archive_transitive_is_opt_in_and_other_modes_unchanged(
    repo: SqliteIndexRepository, capsule_factory: Callable[..., Capsule]
) -> None:
    # dangling: direct active B blocks; transitive C is not in the error.
    a1 = _add(repo, capsule_factory, "a1")
    b1 = _add(repo, capsule_factory, "b1", depends_on=(a1.capsule_id,))
    c1 = _add(repo, capsule_factory, "c1", depends_on=(b1.capsule_id,))
    with pytest.raises(ProvenanceDependentsError) as dangling_exc:
        repo.delete_capsule(a1.capsule_id, cascade="dangling")
    assert dangling_exc.value.cascade == "dangling"
    assert dangling_exc.value.dependent_ids == (str(b1.capsule_id),)
    assert str(c1.capsule_id) not in dangling_exc.value.dependent_ids
    assert repo.get_capsule(a1.capsule_id) is not None

    # archive: direct B only; transitive C stays active.
    a2 = _add(repo, capsule_factory, "a2")
    b2 = _add(repo, capsule_factory, "b2", depends_on=(a2.capsule_id,))
    c2 = _add(repo, capsule_factory, "c2", depends_on=(b2.capsule_id,))
    assert repo.delete_capsule(a2.capsule_id, cascade="archive", now=T2) is True
    assert _status(repo, b2) is ContentStatus.ARCHIVED
    assert _status(repo, c2) is ContentStatus.ACTIVE

    # strict: blocks on both reachable live dependents, archives nothing.
    a3 = _add(repo, capsule_factory, "a3")
    b3 = _add(repo, capsule_factory, "b3", depends_on=(a3.capsule_id,))
    c3 = _add(repo, capsule_factory, "c3", depends_on=(b3.capsule_id,))
    with pytest.raises(ProvenanceDependentsError) as strict_exc:
        repo.delete_capsule(a3.capsule_id, cascade="strict")
    assert strict_exc.value.cascade == "strict"
    assert strict_exc.value.dependent_ids == tuple(
        sorted([str(b3.capsule_id), str(c3.capsule_id)])
    )
    assert repo.get_capsule(a3.capsule_id) is not None
    assert _status(repo, b3) is ContentStatus.ACTIVE
    assert _status(repo, c3) is ContentStatus.ACTIVE


def test_archive_transitive_rolls_back_archives_if_delete_fails(
    repo: SqliteIndexRepository,
    capsule_factory: Callable[..., Capsule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _add(repo, capsule_factory, "a")
    b = _add(repo, capsule_factory, "b", depends_on=(a.capsule_id,))
    c = _add(repo, capsule_factory, "c", depends_on=(b.capsule_id,))

    def _boom(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("delete failed")

    monkeypatch.setattr(repo.store, "delete_capsule", _boom)
    with pytest.raises(RuntimeError, match="delete failed"):
        repo.delete_capsule(a.capsule_id, cascade="archive_transitive", now=T2)

    # archived updates and delete were in one transaction: everything rolled back.
    assert repo.get_capsule(a.capsule_id) is not None
    assert _status(repo, b) is ContentStatus.ACTIVE
    assert _status(repo, c) is ContentStatus.ACTIVE
