"""Phase 5 AdapterRouter tests: semantic routing (adapter ANN + thresholds), priority
explicit > agent > semantic > none, scores, archived-skip / stale participation, no-hit
warnings and disabled semantics without an embedder."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from capsule_memory.cache.adapter_cache import AdapterCache
from capsule_memory.config import Settings
from capsule_memory.core.adapter import Adapter
from capsule_memory.core.embedding import Embedder, HashEmbedder
from capsule_memory.core.status import ContentStatus
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.models import NsiEntryKind
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.runtime.adapter_bank import AdapterBank
from capsule_memory.runtime.executor import TurnInput
from capsule_memory.runtime.router import (
    AdapterArchivedError,
    AdapterRequest,
    AdapterRouter,
    AdapterRouting,
    AgentNotFoundError,
)

SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
T1 = T0 + timedelta(hours=1)
DIM = 8


class _FakeEmbedder:
    """Deterministic embedder with explicit vectors for the texts a test cares about."""

    def __init__(
        self,
        dim: int = 2,
        vectors: dict[str, tuple[float, ...]] | None = None,
        *,
        model_name: str = "fake",
    ) -> None:
        self._dim = dim
        self._vectors = dict(vectors) if vectors is not None else {}
        self._model_name = model_name
        self.calls: list[str] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        if text in self._vectors:
            return self._vectors[text]
        idx = sum(ord(ch) for ch in text) % self._dim
        raw = [0.0] * self._dim
        raw[idx] = 1.0
        raw[(idx + 1) % self._dim] = 0.25
        norm = math.sqrt(sum(value * value for value in raw))
        return tuple(value / norm for value in raw)


class _RecordingHashEmbedder:
    """HashEmbedder spy (records every embedded text)."""

    def __init__(self, dim: int = DIM) -> None:
        self._inner = HashEmbedder(dim=dim)
        self.calls: list[str] = []

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return self._inner.embed(text)


@dataclass
class _Env:
    settings: Settings
    repository: SqliteIndexRepository
    cache: AdapterCache
    bank: AdapterBank
    router: AdapterRouter
    embedder: Embedder


@pytest.fixture(autouse=True)
def _json_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    configure_logging(level="INFO", json=True)
    caplog.set_level(logging.INFO)
    yield
    caplog.clear()


@pytest.fixture
def make_env(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> Iterator[Callable[..., _Env]]:
    created: list[SqliteIndexRepository] = []

    def _factory(
        *,
        embedder: Embedder | None = None,
        with_router_embedder: bool = True,
        seed: bool = True,
        top_k: int = 2,
        min_score: float = 0.5,
        **overrides: Any,
    ) -> _Env:
        params: dict[str, Any] = {
            "data_dir": tmp_path / f"env-{len(created)}",
            "ann_backend": "brute",
            "embedding_dim": DIM,
            "adapter_rank": 2,
            "adapter_alpha": 4.0,
            "adapter_d_model": 3,
            "adapter_cache_max_adapters": 8,
        }
        params.update(overrides)
        settings = make_settings(**params)
        repository = SqliteIndexRepository.from_settings(settings, embedder=embedder)
        created.append(repository)
        if seed:
            seed_nsi(repository.nsi_store, SEED_PATH, now=T0)
        cache = AdapterCache(settings.adapter_cache_max_adapters)
        bank = AdapterBank.from_settings(repository, settings, cache=cache, clock=lambda: T0)
        router_embedder = repository.embedder if with_router_embedder else None
        router = AdapterRouter(
            repository,
            bank,
            embedder=router_embedder,
            top_k=top_k,
            min_score=min_score,
        )
        return _Env(
            settings=settings,
            repository=repository,
            cache=cache,
            bank=bank,
            router=router,
            embedder=repository.embedder,
        )

    try:
        yield _factory
    finally:
        for repository in created:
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


def _create(
    env: _Env, name: str, role: str = "role", agents: tuple[str, ...] = ()
) -> Adapter:
    return env.bank.create(name=name, role=role, agent_ids=agents)


# --- hash backend: mechanism and no random hits ------------------------------------------


def test_semantic_routing_with_hash_exact_match(
    make_env, caplog: pytest.LogCaptureFixture
) -> None:
    env = make_env()
    assert isinstance(env.embedder, HashEmbedder)
    adapter = _create(env, "code-reviewer", "code-review")
    assert isinstance(env.router, AdapterRouter)
    caplog.clear()

    query = "code-reviewer code-review"
    decision = env.router.route_decision(TurnInput(query))
    assert isinstance(decision, AdapterRouting)
    assert decision.source == "semantic"
    assert decision.agent_id is None
    assert [item.adapter_id for item in decision.adapters] == [adapter.adapter_id]
    assert decision.scores == (pytest.approx(1.0, abs=1e-5),)
    assert len(decision.scores) == len(decision.adapters)

    routing = _events(caplog, "adapter_routing")
    assert len(routing) == 1
    assert routing[0]["source"] == "semantic"
    assert routing[0]["agent_id"] is None
    assert routing[0]["adapters"] == [str(adapter.adapter_id)]
    assert routing[0]["scores"] == [pytest.approx(1.0, abs=1e-5)]
    assert routing[0]["query"] == query

    # route() is the convenience wrapper returning only adapters
    assert [item.adapter_id for item in env.router.route(TurnInput(query))] == [
        adapter.adapter_id
    ]
    # routing loads into the cache only; it does not change access stats
    row = env.repository.get_adapter(adapter.adapter_id)
    assert row is not None and row.access_count == 0
    assert adapter.adapter_id in env.cache


def test_semantic_routing_with_hash_unrelated_query_has_no_hits(
    make_env, caplog: pytest.LogCaptureFixture
) -> None:
    embedder = _RecordingHashEmbedder(dim=DIM)
    env = make_env(embedder=embedder)
    _create(env, "code-reviewer", "code-review")
    embedder.calls.clear()
    caplog.clear()

    query = "совершенно посторонний запрос про борщ, погоду и рецепты"
    decision = env.router.route_decision(TurnInput(query))
    assert decision.source == "none"
    assert decision.adapters == ()
    assert decision.scores == ()
    assert decision.agent_id is None
    # the query was embedded once; hash noise stays far below min_score=0.5
    assert embedder.calls == [query]
    assert _events(caplog, "adapter_routing")[0]["source"] == "none"
    warnings = _events(caplog, "semantic_routing_no_hits")
    assert len(warnings) == 1
    assert warnings[0]["query"] == query
    assert warnings[0]["reason"] == "no_hits_above_threshold"
    assert warnings[0]["min_score"] == 0.5
    assert warnings[0]["top_k"] == 2

    # empty / whitespace queries are not embedded at all
    embedder.calls.clear()
    caplog.clear()
    for empty in ("", "   \n\t"):
        empty_decision = env.router.route_decision(TurnInput(empty))
        assert empty_decision.source == "none"
        assert empty_decision.adapters == () and empty_decision.scores == ()
    assert embedder.calls == []
    empty_warnings = _events(caplog, "semantic_routing_no_hits")
    assert [item["reason"] for item in empty_warnings] == ["empty_query", "empty_query"]
    assert [item["query"] for item in empty_warnings] == ["", "   \n\t"]


def test_semantic_routing_truncates_long_query_in_warning(
    make_env, caplog: pytest.LogCaptureFixture
) -> None:
    long_query = "очень длинный запрос " * 10
    embedder = _FakeEmbedder(
        dim=2, vectors={"match role": (1.0, 0.0), long_query: (0.0, 1.0)}
    )
    env = make_env(embedder=embedder)
    _create(env, "match", "role")
    caplog.clear()

    decision = env.router.route_decision(TurnInput(long_query))
    assert decision.source == "none"
    warnings = _events(caplog, "semantic_routing_no_hits")
    assert len(warnings) == 1
    logged_query = warnings[0]["query"]
    assert logged_query == long_query[:77] + "..."
    assert len(logged_query) == 80
    assert long_query.startswith(logged_query[:-3])
    assert warnings[0]["reason"] == "no_hits_above_threshold"


# --- priority + validation ---------------------------------------------------------------


def test_priority_explicit_over_agent_over_semantic_over_none(
    make_env, caplog: pytest.LogCaptureFixture
) -> None:
    embedder = _FakeEmbedder(
        dim=2,
        vectors={
            "semantic-hit role": (1.0, 0.0),
            "query text": (1.0, 0.0),
        },
    )
    env = make_env(embedder=embedder)
    hit = _create(env, "semantic-hit", "role", agents=("code-agent",))
    explicit = _create(env, "explicit-one", "role")
    env.repository.nsi_store.add_entry(
        "empty-agent", entry_id="empty-agent", entry_kind=NsiEntryKind.AGENT, now=T0
    )
    embedder.calls.clear()
    caplog.clear()

    # 1. explicit adapters win; semantic is never consulted (no query embedding)
    explicit_decision = env.router.route_decision(
        TurnInput("query text", adapter_ids=(str(explicit.adapter_id),), agent_id="code-agent")
    )
    assert explicit_decision.source == "explicit"
    assert explicit_decision.agent_id == "code-agent"
    assert [item.adapter_id for item in explicit_decision.adapters] == [explicit.adapter_id]
    assert explicit_decision.scores == ()
    assert embedder.calls == []

    # 2. agent wins over semantic even when the query text would match an adapter
    agent_decision = env.router.route_decision(
        TurnInput("query text", agent_id="code-agent")
    )
    assert agent_decision.source == "agent"
    assert agent_decision.agent_id == "code-agent"
    assert [item.adapter_id for item in agent_decision.adapters] == [hit.adapter_id]
    assert agent_decision.scores == ()
    assert embedder.calls == []

    # agent with no adapters stays "agent" (no semantic fallback)
    empty_agent_decision = env.router.route_decision(
        TurnInput("query text", agent_id="empty-agent")
    )
    assert empty_agent_decision.source == "agent"
    assert empty_agent_decision.agent_id == "empty-agent"
    assert empty_agent_decision.adapters == ()
    assert empty_agent_decision.scores == ()
    assert embedder.calls == []

    # 3. without adapter_ids/agent_id semantic routing runs
    semantic_decision = env.router.route_decision(TurnInput("query text"))
    assert semantic_decision.source == "semantic"
    assert semantic_decision.agent_id is None
    assert [item.adapter_id for item in semantic_decision.adapters] == [hit.adapter_id]
    assert semantic_decision.scores == (pytest.approx(1.0, abs=1e-5),)
    assert embedder.calls == ["query text"]
    caplog.clear()

    # 4. semantic query with no matches -> none
    embedder.calls.clear()
    embedder._vectors["unmatched query"] = (-1.0, 0.0)
    none_decision = env.router.route_decision(TurnInput("unmatched query"))
    assert none_decision.source == "none"
    assert none_decision.adapters == () and none_decision.scores == ()
    assert _events(caplog, "semantic_routing_no_hits")

    # agent_id is validated before semantic routing
    embedder.calls.clear()
    with pytest.raises(AgentNotFoundError):
        env.router.route(TurnInput("query text", agent_id="ghost-agent"))
    assert embedder.calls == []
    # explicit archived adapter is still a hard error (before agent/semantic)
    env.repository.update_adapter_content_status(
        explicit.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    with pytest.raises(AdapterArchivedError):
        env.router.route(
            TurnInput(
                "query text",
                adapter_ids=(str(explicit.adapter_id),),
                agent_id="code-agent",
            )
        )


def test_adapter_request_protocol_requires_text() -> None:
    turn = TurnInput("привет")
    assert isinstance(turn, AdapterRequest)
    assert turn.text == "привет"
    # a duck-typed request without ``text`` no longer satisfies the protocol
    assert not isinstance(SimpleNamespace(adapter_ids=(), agent_id=None), AdapterRequest)
    assert isinstance(
        SimpleNamespace(adapter_ids=(), agent_id=None, text="x"), AdapterRequest
    )


# --- thresholds, scores, archived skip, stale participation ------------------------------


def test_semantic_top_k_min_score_and_scores_alignment(make_env) -> None:
    vectors = {
        "high role": (1.0, 0.0),
        "mid role": (1.0, 0.75),
        "low role": (1.0, 4.0),
        "query": (1.0, 0.0),
    }
    high_score = 1.0 / math.sqrt(1.0 + 0.0)
    mid_score = 1.0 / math.sqrt(1.0 + 0.75**2)
    low_score = 1.0 / math.sqrt(1.0 + 16.0)

    env = make_env(embedder=_FakeEmbedder(dim=2, vectors=vectors), top_k=2, min_score=0.5)
    high = _create(env, "high", "role")
    mid = _create(env, "mid", "role")
    _create(env, "low", "role")
    decision = env.router.route_decision(TurnInput("query"))
    assert decision.source == "semantic"
    assert [item.adapter_id for item in decision.adapters] == [high.adapter_id, mid.adapter_id]
    assert decision.scores == (
        pytest.approx(high_score, abs=1e-4),
        pytest.approx(mid_score, abs=1e-4),
    )

    # top_k limits the number of hits (best first)
    env_top1 = make_env(
        data_dir=env.settings.data_dir / "top1",
        embedder=_FakeEmbedder(dim=2, vectors=vectors),
        top_k=1,
        min_score=0.5,
    )
    high1 = _create(env_top1, "high", "role")
    _create(env_top1, "mid", "role")
    decision1 = env_top1.router.route_decision(TurnInput("query"))
    assert [item.adapter_id for item in decision1.adapters] == [high1.adapter_id]
    assert decision1.scores == (pytest.approx(high_score, abs=1e-4),)

    # min_score filters weaker hits
    env_strict = make_env(
        data_dir=env.settings.data_dir / "strict",
        embedder=_FakeEmbedder(dim=2, vectors=vectors),
        top_k=3,
        min_score=0.9,
    )
    high_s = _create(env_strict, "high", "role")
    _create(env_strict, "mid", "role")
    decision_strict = env_strict.router.route_decision(TurnInput("query"))
    assert [item.adapter_id for item in decision_strict.adapters] == [high_s.adapter_id]
    assert decision_strict.scores == (pytest.approx(high_score, abs=1e-4),)

    # low threshold includes the weak hit too; scores stay aligned with adapters
    env_loose = make_env(
        data_dir=env.settings.data_dir / "loose",
        embedder=_FakeEmbedder(dim=2, vectors=vectors),
        top_k=3,
        min_score=0.2,
    )
    high_l = _create(env_loose, "high", "role")
    mid_l = _create(env_loose, "mid", "role")
    low_l = _create(env_loose, "low", "role")
    decision_loose = env_loose.router.route_decision(TurnInput("query"))
    assert [item.adapter_id for item in decision_loose.adapters] == [
        high_l.adapter_id,
        mid_l.adapter_id,
        low_l.adapter_id,
    ]
    assert decision_loose.scores == (
        pytest.approx(high_score, abs=1e-4),
        pytest.approx(mid_score, abs=1e-4),
        pytest.approx(low_score, abs=1e-4),
    )

    # exact boundary: score == min_score passes ("< min_score" is filtered)
    env_exact = make_env(
        data_dir=env.settings.data_dir / "exact",
        embedder=_FakeEmbedder(dim=2, vectors=vectors),
        top_k=3,
        min_score=1.0,
    )
    high_e = _create(env_exact, "high", "role")
    _create(env_exact, "mid", "role")
    _create(env_exact, "low", "role")
    decision_exact = env_exact.router.route_decision(TurnInput("query"))
    assert [item.adapter_id for item in decision_exact.adapters] == [high_e.adapter_id]
    assert decision_exact.scores == (pytest.approx(1.0, abs=1e-5),)


def test_semantic_skips_archived_and_uses_stale(
    make_env, caplog: pytest.LogCaptureFixture
) -> None:
    vectors = {
        "archived-one role": (1.0, 0.0),
        "stale-one role": (0.98, 0.2),
        "active-one role": (0.95, 0.3),
        "query": (1.0, 0.0),
    }
    embedder = _FakeEmbedder(dim=2, vectors=vectors)
    env = make_env(embedder=embedder, top_k=2, min_score=0.5)
    archived = _create(env, "archived-one", "role")
    stale = _create(env, "stale-one", "role")
    active = _create(env, "active-one", "role")
    env.repository.update_adapter_content_status(
        archived.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    env.repository.update_adapter_content_status(stale.adapter_id, ContentStatus.STALE, now=T1)
    caplog.clear()

    decision = env.router.route_decision(TurnInput("query"))
    assert decision.source == "semantic"
    assert [item.adapter_id for item in decision.adapters] == [
        stale.adapter_id,
        active.adapter_id,
    ]
    assert archived.adapter_id not in env.cache  # archived adapter was never loaded
    stale_score = 0.98 / math.sqrt(0.98**2 + 0.2**2)
    active_score = 0.95 / math.sqrt(0.95**2 + 0.3**2)
    assert decision.scores == (
        pytest.approx(stale_score, abs=1e-4),
        pytest.approx(active_score, abs=1e-4),
    )
    skipped = _events(caplog, "adapter_archived_skipped")
    assert len(skipped) == 1
    assert skipped[0]["source"] == "semantic"
    assert skipped[0]["adapter_ids"] == [str(archived.adapter_id)]
    routing = _events(caplog, "adapter_routing")
    assert routing[-1]["source"] == "semantic"
    assert routing[-1]["adapters"] == [str(stale.adapter_id), str(active.adapter_id)]
    # routing does not record access: the stale adapter stays stale until the executor runs
    stale_row = env.repository.get_adapter(stale.adapter_id)
    assert stale_row is not None
    assert stale_row.content_status is ContentStatus.STALE
    assert stale_row.access_count == 0

    # all adapters archived -> no hits (archived skip logged + semantic_routing_no_hits)
    env.repository.update_adapter_content_status(
        stale.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    env.repository.update_adapter_content_status(
        active.adapter_id, ContentStatus.ARCHIVED, now=T1
    )
    caplog.clear()
    decision_none = env.router.route_decision(TurnInput("query"))
    assert decision_none.source == "none"
    assert decision_none.adapters == () and decision_none.scores == ()
    assert _events(caplog, "adapter_archived_skipped")
    assert all(
        event["source"] == "semantic" for event in _events(caplog, "adapter_archived_skipped")
    )
    assert _events(caplog, "semantic_routing_no_hits")


# --- disabled semantics + constructor validation -----------------------------------------


def test_semantic_disabled_without_embedder(make_env) -> None:
    embedder = _FakeEmbedder(dim=2, vectors={"same role": (1.0, 0.0)})
    # exact-text query: with an embedder it routes semantically ...
    with_env = make_env(embedder=embedder)
    adapter = _create(with_env, "same", "role")
    decision = with_env.router.route_decision(TurnInput("same role"))
    assert decision.source == "semantic"
    assert [item.adapter_id for item in decision.adapters] == [adapter.adapter_id]

    # ... but AdapterRouter(..., embedder=None) (and the 2-positional form) disables it
    no_embedder_env = make_env(with_router_embedder=False)
    adapter2 = _create(no_embedder_env, "same", "role")
    two_positional = AdapterRouter(no_embedder_env.repository, no_embedder_env.bank)
    for router in (no_embedder_env.router, two_positional):
        decision_none = router.route_decision(TurnInput("same role"))
        assert decision_none == AdapterRouting(adapters=(), source="none", agent_id=None)
        assert decision_none.scores == ()
        assert adapter2.adapter_id not in no_embedder_env.cache


def test_adapter_router_constructor_validation(make_env) -> None:
    env = make_env()
    repository, bank = env.repository, env.bank
    embedder = env.embedder
    with pytest.raises(ValueError, match="top_k"):
        AdapterRouter(repository, bank, embedder=embedder, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        AdapterRouter(repository, bank, embedder=embedder, top_k=-1)
    with pytest.raises(ValueError, match="top_k"):
        AdapterRouter(repository, bank, embedder=embedder, top_k=True)
    with pytest.raises(ValueError, match="top_k"):
        AdapterRouter(repository, bank, embedder=embedder, top_k="2")  # type: ignore[arg-type]
    for bad_score in (1.5, -1.5, float("nan"), float("inf"), "x", None):
        with pytest.raises(ValueError, match="min_score"):
            AdapterRouter(
                repository, bank, embedder=embedder, min_score=bad_score  # type: ignore[arg-type]
            )
    # embedder of a different text dimension than the repository's adapter ANN
    mismatch = _FakeEmbedder(dim=3)
    with pytest.raises(ValueError, match="dim"):
        AdapterRouter(repository, bank, embedder=mismatch)
    # boundary scores and a disabled embedder are accepted
    AdapterRouter(repository, bank, embedder=embedder, min_score=-1.0, top_k=1)
    AdapterRouter(repository, bank, embedder=embedder, min_score=1.0)
    AdapterRouter(repository, bank)
