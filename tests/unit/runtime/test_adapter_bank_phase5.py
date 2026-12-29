"""Phase 5 AdapterBank tests: text embedding of ``name + role`` via the repository's
embedder (computed once, stored in adapters.embedding and indexed in the adapter ANN)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from capsule_memory.config import Settings
from capsule_memory.core.embedding import adapter_embedding_text, embed_text
from capsule_memory.index.repository import (
    SqliteIndexRepository,
    decode_embedding,
    encode_embedding,
)
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.runtime.adapter_bank import AdapterBank

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
DIM = 8


@dataclass
class _RecordingEmbedder:
    """Deterministic embedder that records every embedded text (and can be made to fail)."""

    dim: int = 4
    fail: bool = False
    calls: list[str] = field(default_factory=list)
    model_name: str = "fake"

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("embedder unavailable")
        idx = sum(ord(ch) for ch in text) % self.dim
        raw = [0.0] * self.dim
        raw[idx] = 1.0
        raw[(idx + 1) % self.dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    bank: AdapterBank
    embedder: _RecordingEmbedder


@pytest.fixture
def make_env(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> Iterator[Callable[..., _Env]]:
    created: list[SqliteIndexRepository] = []

    def _factory(*, embedder: _RecordingEmbedder | None = None, seed: bool = True) -> _Env:
        settings = make_settings(
            data_dir=tmp_path / f"env-{len(created)}",
            ann_backend="brute",
            embedding_dim=DIM,
            adapter_rank=2,
            adapter_alpha=4.0,
            adapter_d_model=3,
        )
        emb = embedder if embedder is not None else _RecordingEmbedder()
        repository = SqliteIndexRepository.from_settings(settings, embedder=emb)
        created.append(repository)
        if seed:
            seed_nsi(repository.nsi_store, SEED_PATH, now=T0)
        bank = AdapterBank.from_settings(repository, settings, clock=lambda: T0)
        return _Env(settings=settings, repository=repository, bank=bank, embedder=emb)

    try:
        yield _factory
    finally:
        for repository in created:
            repository.close()


def test_bank_embed_adapter_text_uses_repository_embedder(make_env) -> None:
    env = make_env()
    vector = env.bank.embed_adapter_text("code-helper", "code-assistant")
    assert isinstance(vector, tuple)
    assert env.embedder.calls == [adapter_embedding_text("code-helper", "code-assistant")]
    assert vector == env.embedder.embed("code-helper code-assistant")


def test_bank_embed_adapter_text_hash_backend(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    settings = make_settings(
        data_dir=tmp_path / "hash",
        ann_backend="brute",
        embedding_dim=DIM,
        adapter_rank=2,
        adapter_alpha=4.0,
        adapter_d_model=3,
    )
    with SqliteIndexRepository.from_settings(settings) as repository:
        bank = AdapterBank.from_settings(repository, settings)
        vector = bank.embed_adapter_text("code-helper", "role")
        assert vector == tuple(embed_text("code-helper role", DIM))


def test_bank_create_embeds_once_and_indexes_adapter(make_env) -> None:
    env = make_env()
    adapter = env.bank.create(name="code-helper", role="code-assistant", agent_ids=("code-agent",))

    # embedding computed by the bank from the canonical "name role" text, exactly once
    assert env.embedder.calls == ["code-helper code-assistant"]
    expected = env.bank.embed_adapter_text("code-helper", "code-assistant")
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None
    assert row.embedding == encode_embedding(expected)
    assert row.embedding is not None
    assert decode_embedding(row.embedding, env.embedder.dim) == pytest.approx(list(expected))

    # immediately searchable through the semantic adapter ANN with cosine 1.0
    hits = env.repository.find_similar_adapters(expected, 3)
    assert [(hit.adapter_id, hit.name, hit.role) for hit in hits] == [
        (adapter.adapter_id, "code-helper", "code-assistant")
    ]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    # deleting the adapter through the bank removes it from the ANN as well
    assert env.bank.delete(adapter.adapter_id) is True
    assert env.repository.find_similar_adapters(expected, 3) == []


def test_bank_create_embedder_failure_leaves_no_artifact_or_row(make_env) -> None:
    embedder = _RecordingEmbedder(fail=True)
    env = make_env(embedder=embedder)
    with pytest.raises(RuntimeError, match="embedder unavailable"):
        env.bank.create(name="broken-helper", role="role")
    assert embedder.calls == ["broken-helper role"]
    assert env.repository.list_adapters() == []
    adapters_dir = env.settings.adapters_dir
    assert not adapters_dir.exists() or list(adapters_dir.glob("*.adpt")) == []


def test_bank_embedder_dim_may_differ_from_chunk_dim(make_env) -> None:
    # text space dim 5, chunk/hash space dim 8: adapter embeddings follow the text embedder
    embedder = _RecordingEmbedder(dim=5)
    env = make_env(embedder=embedder)
    adapter = env.bank.create(name="wide-helper", role="role")
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.embedding is not None
    assert len(row.embedding) == 5 * 4
    query = env.bank.embed_adapter_text("wide-helper", "role")
    hits = env.repository.find_similar_adapters(query, 1)
    assert [hit.adapter_id for hit in hits] == [adapter.adapter_id]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
