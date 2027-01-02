"""NaiveRAG baseline: chunked hybrid retrieval (BM25 + dense embeddings, RRF fusion)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from capsule_memory.config import Settings
from capsule_memory.core.embedding import Embedder, create_embedder

from .base import AdapterUnavailableError, IngestSession, RetrievedContext

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_RRF_K = 60


def _chunk_text(text: str, *, size: int, overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(text.casefold()))


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(slots=True)
class _Doc:
    doc_id: str
    session_id: str
    message_id: str | None
    text: str
    embedding: tuple[float, ...]
    tokens: tuple[str, ...]


class NaiveRAGAdapter:
    """Chunked persistent-style RAG baseline with BM25 + dense embeddings and RRF."""

    name = "naiverag"

    def __init__(
        self,
        *,
        embed_backend: str = "hash",
        fastembed_model: str | None = None,
        chunk_chars: int = 800,
        chunk_overlap: int = 150,
        top_k_max: int = 50,
    ) -> None:
        if chunk_chars < 50:
            raise ValueError("chunk_chars must be >= 50")
        if not 0 <= chunk_overlap < chunk_chars:
            raise ValueError("chunk_overlap must be in [0, chunk_chars)")
        if top_k_max < 1:
            raise ValueError("top_k_max must be >= 1")
        settings_kwargs: dict[str, Any] = {"embed_backend": embed_backend}
        if fastembed_model is not None:
            settings_kwargs["fastembed_model"] = fastembed_model
        try:
            settings = Settings(_env_file=None, **settings_kwargs)  # type: ignore[call-arg]
            self._embedder: Embedder = create_embedder(settings)
        except Exception as exc:  # pragma: no cover - depends on optional extra
            raise AdapterUnavailableError(
                f"naiverag embedder {embed_backend!r} is unavailable: {exc}"
            ) from exc
        self._chunk_chars = chunk_chars
        self._chunk_overlap = chunk_overlap
        self._top_k_max = top_k_max
        self._docs: list[_Doc] = []
        self._df: Counter[str] = Counter()
        self._total_tokens = 0
        self._dirty = True

    def reset(self) -> None:
        self._docs.clear()
        self._df.clear()
        self._total_tokens = 0
        self._dirty = True

    def ingest(self, session: IngestSession) -> None:
        for message_index, message in enumerate(session.messages):
            content = message.content.strip()
            if not content:
                continue
            message_id = message.message_id or f"{session.session_id}:m{message_index}"
            for chunk_index, piece in enumerate(
                _chunk_text(content, size=self._chunk_chars, overlap=self._chunk_overlap)
            ):
                embedding = tuple(
                    float(value) for value in self._embedder.embed(piece)
                )
                doc = _Doc(
                    doc_id=f"{message_id}#c{chunk_index}",
                    session_id=session.session_id,
                    message_id=message_id,
                    text=piece,
                    embedding=embedding,
                    tokens=_tokenize(piece),
                )
                self._docs.append(doc)
                self._dirty = True
        self._rebuild_bm25_if_needed()

    def _rebuild_bm25_if_needed(self) -> None:
        if not self._dirty:
            return
        self._df = Counter()
        self._total_tokens = 0
        for doc in self._docs:
            self._total_tokens += len(doc.tokens)
            self._df.update(set(doc.tokens))
        self._dirty = False

    def _bm25_scores(self, query_tokens: tuple[str, ...]) -> dict[str, float]:
        self._rebuild_bm25_if_needed()
        if not self._docs or not query_tokens:
            return {}
        n_docs = len(self._docs)
        avgdl = self._total_tokens / n_docs if n_docs else 1.0
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        for doc in self._docs:
            tf = Counter(doc.tokens)
            score = 0.0
            for term in query_tokens:
                if term not in tf or self._df[term] == 0:
                    continue
                idf = math.log(1.0 + (n_docs - self._df[term] + 0.5) / (self._df[term] + 0.5))
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * len(doc.tokens) / avgdl)
                score += idf * (freq * (k1 + 1.0)) / denom
            if score > 0.0:
                scores[doc.doc_id] = score
        return scores

    def query(self, question: str, *, top_k: int = 5) -> RetrievedContext:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self._docs:
            return RetrievedContext(texts=(), source_ids=(), metadata={"strategy": "naiverag"})
        limit = min(max(top_k, 1), self._top_k_max, len(self._docs))
        query_tokens = _tokenize(question)
        query_vec = tuple(float(value) for value in self._embedder.embed(question))
        dense_scores = {
            doc.doc_id: _cosine(query_vec, doc.embedding) for doc in self._docs
        }
        sparse_scores = self._bm25_scores(query_tokens)
        dense_ranked = sorted(
            dense_scores, key=lambda doc_id: (-dense_scores[doc_id], doc_id)
        )
        sparse_ranked = sorted(
            sparse_scores, key=lambda doc_id: (-sparse_scores[doc_id], doc_id)
        )
        fused: dict[str, float] = {}
        for rank, doc_id in enumerate(dense_ranked):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
        for rank, doc_id in enumerate(sparse_ranked):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
        ordered = sorted(fused, key=lambda doc_id: (-fused[doc_id], doc_id))[:limit]
        by_id = {doc.doc_id: doc for doc in self._docs}
        texts: list[str] = []
        source_ids: list[str] = []
        for doc_id in ordered:
            doc = by_id[doc_id]
            texts.append(doc.text)
            source_ids.append(doc.session_id)
            if doc.message_id is not None:
                source_ids.append(doc.message_id)
        return RetrievedContext(
            texts=tuple(texts),
            source_ids=tuple(dict.fromkeys(source_ids)),
            metadata={
                "strategy": "naiverag",
                "fusion": "rrf",
                "docs": len(self._docs),
                "chunk_chars": self._chunk_chars,
                "chunk_overlap": self._chunk_overlap,
                "embed_backend": getattr(self._embedder, "model_name", "unknown"),
            },
        )

    def admin(self, operation: str, **params: Any) -> bool:
        del operation, params
        return False

    def stats(self) -> dict[str, Any]:
        dim = len(self._docs[0].embedding) if self._docs else 0
        text_bytes = sum(len(doc.text.encode("utf-8")) for doc in self._docs)
        vector_bytes = len(self._docs) * dim * 4
        return {
            "items": len(self._docs),
            "memory_bytes": text_bytes + vector_bytes,
            "chunks": len(self._docs),
            "embedding_dim": dim,
            "embedder_model": getattr(self._embedder, "model_name", None),
            "embedder_dim": getattr(self._embedder, "dim", None),
            "chunk_chars": self._chunk_chars,
            "chunk_overlap": self._chunk_overlap,
        }

    def close(self) -> None:
        pass
