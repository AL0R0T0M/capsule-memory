"""Tests for ANN backends and hash embeddings."""

from __future__ import annotations

import importlib.util
import math

import pytest

from capsule_memory.index.ann import (
    AnnIndex,
    BruteForceIndex,
    FaissIndex,
    HnswIndex,
    create_ann_index,
    embed_text,
)

HAS_HNSWLIB = importlib.util.find_spec("hnswlib") is not None
HAS_FAISS = importlib.util.find_spec("faiss") is not None
BACKENDS = ["brute"] + (["faiss"] if HAS_FAISS else []) + (["hnswlib"] if HAS_HNSWLIB else [])

DIM = 4


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_embed_text_is_deterministic_and_normalized() -> None:
    vec = embed_text("капсульная память", 32)
    assert len(vec) == 32
    assert embed_text("капсульная память", 32) == vec
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)
    assert embed_text("другой текст", 32) != vec
    with pytest.raises(ValueError, match="positive"):
        embed_text("x", 0)


@pytest.fixture(params=BACKENDS)
def index(request: pytest.FixtureRequest) -> AnnIndex:
    # max_elements=8 is intentionally smaller than some tests' 20 items (growth path).
    return create_ann_index(
        request.param, DIM, max_elements=8, ef_construction=50, m=4, ef_search=16
    )


def test_backend_selection_and_fallback() -> None:
    assert isinstance(create_ann_index("brute", DIM), BruteForceIndex)
    with pytest.raises(ValueError, match="unknown ann backend"):
        create_ann_index("nope", DIM)
    # "hnswlib" must produce a working index even when hnswlib is not installed:
    # the factory falls back faiss -> brute force.
    fallback = create_ann_index("hnswlib", DIM)
    assert isinstance(fallback, AnnIndex)
    assert len(fallback) == 0
    if HAS_HNSWLIB:
        assert isinstance(fallback, HnswIndex)
    elif HAS_FAISS:
        assert isinstance(fallback, FaissIndex)
    else:  # pragma: no cover
        assert isinstance(fallback, BruteForceIndex)


@pytest.mark.skipif(not HAS_HNSWLIB, reason="hnswlib extra is not installed")
def test_hnswlib_direct_construction() -> None:  # pragma: no cover - optional dependency
    index = HnswIndex(DIM, max_elements=2, m=4, ef_construction=20)
    for i in range(5):
        index.add(f"id-{i}", embed_text(f"text {i}", DIM))
    assert len(index) == 5
    hits = index.search(embed_text("text 3", DIM), 1)
    assert hits[0][0] == "id-3"


def test_add_search_orders_by_cosine_similarity(index: AnnIndex) -> None:
    index.add("e1", [10.0, 0.0, 0.0, 0.0])  # non-unit input is normalized
    index.add("e2", [0.0, 1.0, 0.0, 0.0])
    index.add("diag", [0.7, 0.7, 0.0, 0.0])
    index.add("opposite", [-1.0, 0.0, 0.0, 0.0])
    assert len(index) == 4

    hits = index.search([1.0, 0.0, 0.0, 0.0], 2)
    assert [item for item, _ in hits] == ["e1", "diag"]
    assert math.isclose(hits[0][1], 1.0, abs_tol=1e-5)
    assert math.isclose(hits[1][1], 0.7 / math.sqrt(0.98), abs_tol=1e-5)
    scores = [score for _, score in index.search([0.1, 0.9, 0.0, 0.0], 4)]
    assert scores == sorted(scores, reverse=True)


def test_search_edge_cases(index: AnnIndex) -> None:
    assert index.search([1.0, 0.0, 0.0, 0.0], 3) == []  # empty index
    index.add("a", [1.0, 0.0, 0.0, 0.0])
    index.add("b", [0.0, 1.0, 0.0, 0.0])
    assert len(index.search([1.0, 0.0, 0.0, 0.0], 10)) == 2
    with pytest.raises(ValueError, match="k must be positive"):
        index.search([1.0, 0.0, 0.0, 0.0], 0)
    with pytest.raises(ValueError, match="dimension"):
        index.search([1.0, 0.0], 1)
    with pytest.raises(ValueError, match="dimension"):
        index.add("c", [1.0, 0.0])
    with pytest.raises(ValueError, match="zero vector"):
        index.add("c", [0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        index.add("c", [float("nan"), 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        index.add("c", [float("inf"), 1.0, 0.0, 0.0])


def test_add_replaces_existing_item(index: AnnIndex) -> None:
    index.add("a", [1.0, 0.0, 0.0, 0.0])
    index.add("b", [0.0, 1.0, 0.0, 0.0])
    index.add("c", [0.7, 0.7, 0.0, 0.0])
    assert index.search([1.0, 0.0, 0.0, 0.0], 1)[0][0] == "a"

    index.add("a", [-1.0, 0.0, 0.0, 0.0])  # replace: "a" now points opposite to e1
    assert len(index) == 3
    hits = index.search([1.0, 0.0, 0.0, 0.0], 3)
    assert [item for item, _ in hits] == ["c", "b", "a"]
    assert math.isclose(hits[0][1], 0.7 / math.sqrt(0.98), abs_tol=1e-5)
    assert math.isclose(hits[1][1], 0.0, abs_tol=1e-5)
    assert math.isclose(hits[2][1], -1.0, abs_tol=1e-5)


def test_delete_removes_item(index: AnnIndex) -> None:
    index.add("a", [1.0, 0.0, 0.0, 0.0])
    index.add("b", [0.0, 1.0, 0.0, 0.0])
    index.delete("a")
    index.delete("does-not-exist")  # no-op
    assert len(index) == 1
    assert [item for item, _ in index.search([1.0, 0.0, 0.0, 0.0], 5)] == ["b"]


def test_twenty_items_are_all_found(index: AnnIndex) -> None:
    vectors = {f"item-{i}": embed_text(f"документ номер {i}", DIM) for i in range(20)}
    for item_id, vector in vectors.items():
        index.add(item_id, vector)
    assert len(index) == 20
    for item_id, vector in vectors.items():
        hits = index.search(vector, 1)
        assert hits[0][0] == item_id
        assert math.isclose(hits[0][1], 1.0, abs_tol=1e-4)
    assert len(index.search(vectors["item-0"], 100)) == 20


def test_backend_constructor_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        BruteForceIndex(0)
    if HAS_FAISS:
        with pytest.raises(ValueError, match="positive"):
            FaissIndex(0)
    if HAS_HNSWLIB:  # pragma: no cover - optional dependency
        with pytest.raises(ValueError, match="positive"):
            HnswIndex(0)
        with pytest.raises(ValueError, match="max_elements"):
            HnswIndex(DIM, max_elements=0)


def test_cosine_helper_sanity() -> None:
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_missing_optional_backends_fall_back_and_report_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import capsule_memory.index.ann as ann_module

    monkeypatch.setattr(ann_module, "_faiss", None)
    # explicit "faiss" falls back to pure-Python brute force
    fallback = ann_module.create_ann_index("faiss", DIM)
    assert isinstance(fallback, BruteForceIndex)
    fallback.add("a", [1.0, 0.0, 0.0, 0.0])
    assert fallback.search([1.0, 0.0, 0.0, 0.0], 1)[0][0] == "a"
    with pytest.raises(RuntimeError, match="faiss is not installed"):
        FaissIndex(DIM)

    monkeypatch.setattr(ann_module, "_hnswlib", None)
    # "hnswlib" -> faiss (missing) -> brute force, without raising
    double_fallback = ann_module.create_ann_index("hnswlib", DIM)
    assert isinstance(double_fallback, BruteForceIndex)
    with pytest.raises(RuntimeError, match="hnswlib is not installed"):
        HnswIndex(DIM)


class _FakeHnswlibIndex:
    """In-memory stand-in for ``hnswlib.Index`` (cosine space) used to test the wrapper."""

    def __init__(self, space: str, dim: int) -> None:
        assert space == "cosine"
        self.dim = dim
        self.capacity = 0
        self.ef = 0
        self.init_kwargs: dict[str, object] = {}
        self.vectors: dict[int, list[float]] = {}
        self.deleted: set[int] = set()
        self.resized_to: list[int] = []

    def init_index(self, **kwargs: object) -> None:
        self.init_kwargs = dict(kwargs)
        self.capacity = int(kwargs["max_elements"])  # type: ignore[arg-type]

    def set_ef(self, ef: int) -> None:
        self.ef = ef

    def resize_index(self, new_size: int) -> None:
        self.capacity = new_size
        self.resized_to.append(new_size)

    def add_items(self, data: object, ids: object) -> None:
        rows = data.tolist() if hasattr(data, "tolist") else list(data)  # type: ignore[union-attr]
        labels = ids.tolist() if hasattr(ids, "tolist") else list(ids)  # type: ignore[union-attr]
        for row, label in zip(rows, labels, strict=True):
            assert label < self.capacity
            self.vectors[int(label)] = [float(v) for v in row]

    def mark_deleted(self, label: int) -> None:
        self.deleted.add(label)

    def knn_query(self, query: object, k: int) -> tuple[object, object]:
        import numpy as np

        q = query.tolist()[0]  # type: ignore[union-attr]
        scored = []
        for label, vector in self.vectors.items():
            if label in self.deleted:
                continue
            distance = 1.0 - sum(a * b for a, b in zip(q, vector, strict=True))
            scored.append((distance, label))
        scored.sort()
        scored = (scored + [(1.0, -1)] * k)[:k]
        distances = np.asarray([[item[0] for item in scored]], dtype=np.float32)
        labels = np.asarray([[item[1] for item in scored]], dtype=np.int64)
        # hnswlib returns (labels, distances)
        return labels, distances


class _FakeHnswlibModule:
    Index = _FakeHnswlibIndex


def test_hnsw_wrapper_behaviour_with_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import capsule_memory.index.ann as ann_module

    monkeypatch.setattr(ann_module, "_hnswlib", _FakeHnswlibModule)
    with pytest.raises(ValueError, match="positive"):
        HnswIndex(0)
    with pytest.raises(ValueError, match="max_elements"):
        HnswIndex(DIM, max_elements=0)

    index = HnswIndex(DIM, max_elements=2, m=4, ef_construction=20, ef_search=8)
    assert isinstance(index, AnnIndex)
    assert index.search([1.0, 0.0, 0.0, 0.0], 3) == []  # empty
    assert len(index) == 0

    index.add("a", [1.0, 0.0, 0.0, 0.0])
    index.add("b", [0.0, 1.0, 0.0, 0.0])
    hits = index.search([1.0, 0.0, 0.0, 0.0], 5)
    assert [item for item, _ in hits] == ["a", "b"]
    assert math.isclose(hits[0][1], 1.0, abs_tol=1e-5)
    assert math.isclose(hits[1][1], 0.0, abs_tol=1e-5)
    with pytest.raises(ValueError, match="k must be positive"):
        index.search([1.0, 0.0, 0.0, 0.0], 0)

    # third distinct item grows the index (max_elements 2 -> 4)
    index.add("c", [0.7, 0.7, 0.0, 0.0])
    assert len(index) == 3
    # re-adding "a" tombstones the old label and points it in a new direction
    index.add("a", [-1.0, 0.0, 0.0, 0.0])
    assert len(index) == 3
    hits = index.search([1.0, 0.0, 0.0, 0.0], 3)
    assert [item for item, _ in hits] == ["c", "b", "a"]
    assert math.isclose(hits[2][1], -1.0, abs_tol=1e-5)

    index.delete("a")
    index.delete("does-not-exist")
    assert len(index) == 2
    assert [item for item, _ in index.search([1.0, 0.0, 0.0, 0.0], 5)] == ["c", "b"]

    # factory uses the installed backend when available
    built = ann_module.create_ann_index("hnswlib", DIM, max_elements=3, ef_search=5)
    assert isinstance(built, HnswIndex)
    with pytest.raises(ValueError, match="dimension"):
        built.add("x", [1.0])
