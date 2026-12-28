"""ANN index wrappers with a common protocol.

Backends:
* ``HnswIndex``      — hnswlib (primary target; optional extra, needs a C++ toolchain
  where no wheel exists);
* ``FaissIndex``     — faiss-cpu ``IndexFlatIP`` over L2-normalized vectors (the agreed
  fallback installed by default);
* ``BruteForceIndex`` — pure-Python cosine search, always available.

All backends keep vectors L2-normalized internally and report cosine similarity scores.
In production the ANN backend is hnswlib or faiss; brute force is only a safety net.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from capsule_memory.core.embedding import (
    DEFAULT_VOCAB_SIZE,
    embed_tokens,
    hash_tokens,
)
from capsule_memory.core.embedding import embed_text as _embed_text
from capsule_memory.logging import get_logger

_hnswlib: Any = None
try:  # optional extra: `uv sync --extra hnswlib`
    import hnswlib as _hnswlib_module

    _hnswlib = _hnswlib_module
except ImportError:  # pragma: no cover - depends on the environment
    pass

_faiss: Any = None
try:  # installed by default (agreed fallback)
    import faiss as _faiss_module

    _faiss = _faiss_module
except ImportError:  # pragma: no cover - depends on the environment
    pass

_log = get_logger(__name__)


@runtime_checkable
class AnnIndex(Protocol):
    """Common interface of all ANN backends."""

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector under ``item_id``."""
        ...

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` items as ``(item_id, cosine_similarity)``, best first."""
        ...

    def delete(self, item_id: str) -> None:
        """Remove an item (no-op if it does not exist)."""
        ...

    def __len__(self) -> int:
        """Number of live items."""
        ...


def embed_text(text: str, dim: int, *, vocab_size: int = DEFAULT_VOCAB_SIZE) -> list[float]:
    """Deterministic hash embedding of text (feature hashing over mock token ids).

    Delegates to :mod:`capsule_memory.core.embedding`: text is tokenized by the mock
    tokenizer and the bag of token ids is feature-hashed into ``dim`` buckets. Kept for
    backward compatibility (hash space); the text-space embedder is
    :class:`capsule_memory.core.embedding.Embedder`.
    TODO(Post-prototype): real LLM tokenizer instead of the mock token-bag placeholder.
    """
    return _embed_text(text, dim, vocab_size=vocab_size)


__all__ = [
    "AdapterAnnIndex",
    "AnnIndex",
    "BruteForceIndex",
    "ChunkAnnIndex",
    "FaissIndex",
    "HnswIndex",
    "create_ann_index",
    "embed_text",
    "embed_tokens",
    "hash_tokens",
]


def _normalize(vector: Sequence[float], dim: int) -> list[float]:
    if len(vector) != dim:
        raise ValueError(f"expected a vector of dimension {dim}, got {len(vector)}")
    values = [float(value) for value in vector]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("vector contains non-finite values")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        raise ValueError("cannot index a zero vector")
    return [value / norm for value in values]


def _numpy() -> Any:
    """Import numpy lazily so that BruteForceIndex works without it."""
    import numpy

    return numpy


class BruteForceIndex:
    """Exact cosine search in pure Python. Always available."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError(f"embedding dimension must be positive, got {dim}")
        self._dim = dim
        self._vectors: dict[str, list[float]] = {}

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector."""
        self._vectors[item_id] = _normalize(vector, self._dim)

    def delete(self, item_id: str) -> None:
        """Remove an item (no-op if absent)."""
        self._vectors.pop(item_id, None)

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Exact top-k by cosine similarity."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        query = _normalize(vector, self._dim)
        scored = [
            (item_id, sum(a * b for a, b in zip(query, stored, strict=True)))
            for item_id, stored in self._vectors.items()
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def __len__(self) -> int:
        return len(self._vectors)


class FaissIndex:
    """faiss-cpu ``IndexFlatIP`` over normalized vectors (exact inner-product search)."""

    def __init__(self, dim: int, *, max_elements: int = 10_000) -> None:
        if _faiss is None:
            raise RuntimeError("faiss is not installed")
        if dim <= 0:
            raise ValueError(f"embedding dimension must be positive, got {dim}")
        self._dim = dim
        self._index: Any = _faiss.IndexFlatIP(dim)
        self._labels: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self._next_label = 0
        self._max_elements = max_elements  # faiss grows automatically; kept for API parity

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector. Replaced rows are tombstoned and filtered in search."""
        prepared = _normalize(vector, self._dim)
        old = self._labels.pop(item_id, None)
        if old is not None:
            self._rev.pop(old, None)
        np = _numpy()
        self._index.add(np.asarray([prepared], dtype=np.float32))
        label = self._next_label
        self._next_label += 1
        self._labels[item_id] = label
        self._rev[label] = item_id

    def delete(self, item_id: str) -> None:
        """Tombstone an item (IndexFlatIP has no stable-id deletion without compaction)."""
        label = self._labels.pop(item_id, None)
        if label is not None:
            self._rev.pop(label, None)

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Exact top-k by cosine similarity, stale rows skipped."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        live = len(self._labels)
        if live == 0:
            return []
        prepared = _normalize(vector, self._dim)
        stale = self._next_label - live
        fetch = min(self._next_label, k + stale)
        np = _numpy()
        distances, ids = self._index.search(np.asarray([prepared], dtype=np.float32), fetch)
        results: list[tuple[str, float]] = []
        for distance, idx in zip(distances[0].tolist(), ids[0].tolist(), strict=True):
            if idx < 0:
                continue
            item_id = self._rev.get(int(idx))
            if item_id is not None:
                results.append((item_id, float(distance)))
        results.sort(key=lambda pair: (-pair[1], pair[0]))
        return results[:k]

    def __len__(self) -> int:
        return len(self._labels)


class HnswIndex:
    """hnswlib wrapper (cosine space). Deletions are tombstones via ``mark_deleted``."""

    def __init__(
        self,
        dim: int,
        *,
        max_elements: int = 10_000,
        ef_construction: int = 200,
        m: int = 16,
        ef_search: int = 50,
    ) -> None:
        if _hnswlib is None:
            raise RuntimeError("hnswlib is not installed (install the 'hnswlib' extra)")
        if dim <= 0:
            raise ValueError(f"embedding dimension must be positive, got {dim}")
        if max_elements <= 0:
            raise ValueError(f"max_elements must be positive, got {max_elements}")
        self._dim = dim
        self._ef_search = ef_search
        self._max_elements = max_elements
        self._index: Any = _hnswlib.Index(space="cosine", dim=dim)
        self._index.init_index(
            max_elements=max_elements,
            ef_construction=ef_construction,
            M=m,
            allow_replace_deleted=False,
        )
        self._index.set_ef(max(ef_search, 1))
        self._labels: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self._next_label = 0

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector."""
        prepared = _normalize(vector, self._dim)
        np = _numpy()
        old = self._labels.pop(item_id, None)
        if old is not None:
            self._rev.pop(old, None)
            self._index.mark_deleted(old)
        if self._next_label >= self._max_elements:
            self._max_elements *= 2
            self._index.resize_index(self._max_elements)
        label = self._next_label
        self._next_label += 1
        self._index.add_items(
            np.asarray([prepared], dtype=np.float32),
            np.asarray([label], dtype=np.int64),
        )
        self._labels[item_id] = label
        self._rev[label] = item_id

    def delete(self, item_id: str) -> None:
        """Tombstone an item with ``mark_deleted`` (no-op if absent)."""
        label = self._labels.pop(item_id, None)
        if label is None:
            return
        self._rev.pop(label, None)
        self._index.mark_deleted(label)

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Approximate top-k by cosine similarity."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        live = len(self._labels)
        if live == 0:
            return []
        k_eff = min(k, live)
        self._index.set_ef(max(self._ef_search, k_eff))
        np = _numpy()
        query = np.asarray([_normalize(vector, self._dim)], dtype=np.float32)
        labels, distances = self._index.knn_query(query, k=k_eff)
        results: list[tuple[str, float]] = []
        for label, distance in zip(labels[0].tolist(), distances[0].tolist(), strict=True):
            item_id = self._rev.get(int(label))
            if item_id is not None:
                results.append((item_id, 1.0 - float(distance)))
        results.sort(key=lambda pair: (-pair[1], pair[0]))
        return results[:k]

    def __len__(self) -> int:
        return len(self._labels)


class ChunkAnnIndex:
    """ANN index over chunks (a thin adapter on top of any :class:`AnnIndex`).

    Item ids are ``"<capsule_id>#<chunk_id>"``; ``search_chunks`` parses them back.
    """

    def __init__(self, index: AnnIndex) -> None:
        self._index = index

    @staticmethod
    def item_id(capsule_id: UUID | str, chunk_id: int) -> str:
        """Item id of a chunk in the underlying ANN index."""
        return f"{capsule_id}#{chunk_id}"

    def add_chunk(self, capsule_id: UUID | str, chunk_id: int, vector: Sequence[float]) -> None:
        """Insert or replace a chunk vector."""
        self._index.add(self.item_id(capsule_id, chunk_id), vector)

    def delete_chunk(self, capsule_id: UUID | str, chunk_id: int) -> None:
        """Remove a chunk vector (no-op if absent)."""
        self._index.delete(self.item_id(capsule_id, chunk_id))

    def search_chunks(
        self, vector: Sequence[float], k: int
    ) -> list[tuple[str, int, float]]:
        """Return up to ``k`` hits as ``(capsule_id_str, chunk_id, cosine_similarity)``."""
        results: list[tuple[str, int, float]] = []
        for item_id, score in self._index.search(vector, k):
            capsule_part, separator, chunk_part = item_id.rpartition("#")
            if not separator:
                continue
            try:
                chunk_id = int(chunk_part)
            except ValueError:  # pragma: no cover - ids are written by add_chunk only
                continue
            results.append((capsule_part, chunk_id, score))
        return results

    def __len__(self) -> int:
        return len(self._index)


class AdapterAnnIndex:
    """ANN index over adapters (a thin adapter on top of any :class:`AnnIndex`).

    Item ids are ``str(adapter_id)``; :meth:`search_adapters` returns them as strings.
    The index lives in the text embedding space (``embedder.dim``), same as capsule
    embeddings and semantic routing queries.
    """

    def __init__(self, index: AnnIndex) -> None:
        self._index = index

    @staticmethod
    def item_id(adapter_id: UUID | str) -> str:
        """Item id of an adapter in the underlying ANN index."""
        return str(adapter_id)

    def add_adapter(self, adapter_id: UUID | str, vector: Sequence[float]) -> None:
        """Insert or replace an adapter vector."""
        self._index.add(self.item_id(adapter_id), vector)

    def delete_adapter(self, adapter_id: UUID | str) -> None:
        """Remove an adapter vector (no-op if absent)."""
        self._index.delete(self.item_id(adapter_id))

    def search_adapters(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` hits as ``(adapter_id_str, cosine_similarity)``, best first."""
        return list(self._index.search(vector, k))

    def __len__(self) -> int:
        return len(self._index)


def create_ann_index(
    backend: str,
    dim: int,
    *,
    max_elements: int = 10_000,
    ef_construction: int = 200,
    m: int = 16,
    ef_search: int = 50,
) -> AnnIndex:
    """Create an ANN backend by name, falling back hnswlib -> faiss -> brute force."""
    requested = backend
    if requested == "brute":
        return BruteForceIndex(dim)
    if requested == "hnswlib":
        if _hnswlib is not None:
            return HnswIndex(
                dim,
                max_elements=max_elements,
                ef_construction=ef_construction,
                m=m,
                ef_search=ef_search,
            )
        _log.warning(
            "ann_backend_fallback", requested=requested, fallback="faiss", reason="not installed"
        )
        requested = "faiss"
    if requested == "faiss":
        if _faiss is not None:
            return FaissIndex(dim, max_elements=max_elements)
        _log.warning(
            "ann_backend_fallback", requested=requested, fallback="brute", reason="not installed"
        )
        return BruteForceIndex(dim)
    raise ValueError(f"unknown ann backend: {backend!r}")
