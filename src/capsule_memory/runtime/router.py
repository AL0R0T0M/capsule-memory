"""AdapterRouter: pick the LoRA adapters for a turn (Phase 5: semantic routing added).

Priority: ``explicit > agent > semantic > none``:
1. ``turn_input.adapter_ids`` is non-empty -> exactly these adapters, in the given order
   (duplicates are dropped keeping the first occurrence); every id is checked against the
   index, a missing one raises :class:`AdapterNotFoundError`.
2. otherwise ``turn_input.agent_id`` is set -> all adapters of that agent via ``AGENT_USES``
   edges, sorted by adapter ``name`` (then id) for determinism; an agent without adapters
   logs a warning and yields an empty stack.
3. otherwise, when a text embedder is configured (``embedder`` is not ``None``) -> semantic
   routing: the turn text (``turn_input.text``) is embedded and the adapter ANN is
   searched (``find_similar_adapters(query_embedding, top_k, min_score=min_score)``).
   Hits are loaded best-first; their cosine scores are returned in
   :attr:`AdapterRouting.scores` aligned with ``adapters``. Archived adapters are skipped
   inside the repository search (``adapter_archived_skipped`` with ``source="semantic"``),
   stale adapters participate. An empty query or no hit above ``min_score`` yields
   ``source="none"``, empty adapters/scores and a ``semantic_routing_no_hits`` warning
   (the query is truncated in the log message). With ``embedder=None`` (the default)
   semantic routing is disabled: Phase 3/4 behavior, straight to ``none``.
4. otherwise -> an empty stack.

Phase 4 archive policy: an adapter whose ``content_status`` is ``archived`` is skipped in
agent routing with a warning (``adapter_archived_skipped``) and is an error when requested
explicitly (:class:`AdapterArchivedError`, because the caller asked for it by id). Stale
adapters stay usable and are revived to ``active`` by the access recorded in the executor.

``agent_id`` is an attribute of the turn ("on behalf of whom"), orthogonal to the adapter
choice: whenever it is set it is validated (must resolve to an active NSI agent) and
returned in :class:`AdapterRouting` even if explicit ``adapter_ids`` won the routing. It is
validated after ``adapter_ids`` (validation order: adapters first, then agent) and before
any state change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from uuid import UUID

from capsule_memory.core.adapter import Adapter
from capsule_memory.core.embedding import Embedder
from capsule_memory.core.status import ContentStatus
from capsule_memory.index.repository import IndexRepository
from capsule_memory.index.sqlite_store import AdapterRow
from capsule_memory.logging import get_logger
from capsule_memory.nsi.models import (
    NsiEntryKind,
    NsiEntryNotFoundError,
    NsiKindMismatchError,
    NsiResolutionError,
)

_log = get_logger(__name__)

#: Max length of the query text included in routing log messages.
_QUERY_LOG_LIMIT = 80


def _short_query(text: str) -> str:
    """Truncate a query for log messages (keeps logs bounded for long turn texts)."""
    if len(text) <= _QUERY_LOG_LIMIT:
        return text
    return text[: _QUERY_LOG_LIMIT - 3] + "..."


class AdapterRouterError(Exception):
    """Base class for adapter routing errors."""


class AdapterNotFoundError(AdapterRouterError):
    """An explicitly requested adapter does not exist (or its artifact is missing)."""


class AdapterArchivedError(AdapterRouterError):
    """An explicitly requested adapter is archived (explicit request -> hard error)."""


class AgentNotFoundError(AdapterRouterError):
    """``agent_id`` does not resolve to an active NSI agent entry."""


@runtime_checkable
class AdapterRequest(Protocol):
    """The part of a turn input the router looks at (structurally satisfied by TurnInput)."""

    @property
    def adapter_ids(self) -> tuple[str, ...]: ...

    @property
    def agent_id(self) -> str | None: ...

    @property
    def text(self) -> str: ...


@runtime_checkable
class AdapterLoader(Protocol):
    """Loads an adapter (from the cache or from its .adpt artifact)."""

    def load(self, adapter_id: UUID) -> Adapter: ...


@dataclass(frozen=True, slots=True)
class AdapterRouting:
    """Result of routing one turn."""

    adapters: tuple[Adapter, ...]
    source: str  # "explicit" | "agent" | "semantic" | "none"
    agent_id: str | None  # resolved active agent entry id when turn.agent_id was given
    # Phase 5: cosine scores aligned with ``adapters`` for semantic routing; () otherwise.
    scores: tuple[float, ...] = ()


class AdapterRouter:
    """Stateless adapter router over :class:`IndexRepository` and an adapter loader.

    ``embedder`` (keyword-only, default ``None``) enables semantic routing between the
    agent branch and ``none``; ``top_k`` and ``min_score`` configure the adapter ANN query
    and match the ``adapter_router_*`` settings. When an embedder is given it must live in
    the same text space as the repository's embedder (equal ``dim``).
    """

    def __init__(
        self,
        repository: IndexRepository,
        loader: AdapterLoader,
        *,
        embedder: Embedder | None = None,
        top_k: int = 2,
        min_score: float = 0.5,
    ) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        try:
            score = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"min_score must be a number, got {min_score!r}") from exc
        if not -1.0 <= score <= 1.0:
            raise ValueError(f"min_score must be in [-1, 1], got {min_score!r}")
        if embedder is not None and embedder.dim != repository.embedder.dim:
            raise ValueError(
                f"embedder dim {embedder.dim} does not match repository embedder dim "
                f"{repository.embedder.dim}"
            )
        self._repository = repository
        self._loader = loader
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = score

    def route(self, turn_input: AdapterRequest) -> tuple[Adapter, ...]:
        """Return the adapters to apply, in application order."""
        return self.route_decision(turn_input).adapters

    def route_decision(self, turn_input: AdapterRequest) -> AdapterRouting:
        """Validate the request and return adapters + routing context.

        Validation order: explicit ``adapter_ids`` first, then ``agent_id``. Nothing is
        mutated by routing except loading adapters into the cache. All validation happens
        before semantic routing (a request with explicit adapters or an agent never
        reaches the semantic branch).
        """
        explicit: list[UUID] = []
        seen: set[str] = set()
        for raw_id in turn_input.adapter_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise AdapterNotFoundError(f"invalid adapter id: {raw_id!r}")
            if raw_id in seen:
                continue  # duplicates are dropped keeping the first occurrence
            seen.add(raw_id)
            try:
                adapter_uuid = UUID(raw_id)
            except ValueError as exc:
                raise AdapterNotFoundError(f"adapter not found: {raw_id!r}") from exc
            # always check the index (a deleted adapter must not be served from the cache)
            row = self._repository.get_adapter(adapter_uuid)
            if row is None:
                raise AdapterNotFoundError(f"adapter not found: {raw_id!r}")
            if row.content_status is ContentStatus.ARCHIVED:
                # explicit request for an archived adapter is an error, not a silent skip
                raise AdapterArchivedError(
                    f"adapter {raw_id!r} ({row.name}) is archived"
                )
            explicit.append(adapter_uuid)

        resolved_agent: str | None = None
        if turn_input.agent_id is not None:
            resolved_agent = self._resolve_agent(turn_input.agent_id)

        if explicit:
            adapters = tuple(self._loader.load(adapter_uuid) for adapter_uuid in explicit)
            _log.info(
                "adapter_routing",
                source="explicit",
                agent_id=resolved_agent,
                adapters=[str(adapter.adapter_id) for adapter in adapters],
            )
            return AdapterRouting(adapters=adapters, source="explicit", agent_id=resolved_agent)

        if resolved_agent is not None:
            rows = self._repository.adapters_of_agent(resolved_agent)
            usable: list[AdapterRow] = []
            for row in rows:
                if row.content_status is ContentStatus.ARCHIVED:
                    # agent routing is soft: archived adapters are skipped with a warning
                    _log.warning(
                        "adapter_archived_skipped",
                        agent_id=resolved_agent,
                        adapter_id=str(row.adapter_id),
                        name=row.name,
                    )
                    continue
                usable.append(row)
            if not usable:
                _log.warning("agent_has_no_adapters", agent_id=resolved_agent)
                return AdapterRouting(adapters=(), source="agent", agent_id=resolved_agent)
            ordered = sorted(usable, key=lambda row: (row.name, str(row.adapter_id)))
            adapters = tuple(self._loader.load(row.adapter_id) for row in ordered)
            _log.info(
                "adapter_routing",
                source="agent",
                agent_id=resolved_agent,
                adapters=[f"{adapter.name}({adapter.adapter_id})" for adapter in adapters],
            )
            return AdapterRouting(adapters=adapters, source="agent", agent_id=resolved_agent)

        if self._embedder is not None:
            return self._semantic_routing(turn_input.text)

        _log.info("adapter_routing", source="none", agent_id=None, adapters=[])
        return AdapterRouting(adapters=(), source="none", agent_id=None)

    def _semantic_routing(self, text: str) -> AdapterRouting:
        """Embed the turn text and route to the closest non-archived adapters."""
        assert self._embedder is not None  # called only when an embedder is configured
        if not text.strip():
            _log.warning(
                "semantic_routing_no_hits",
                query=_short_query(text),
                reason="empty_query",
                top_k=self._top_k,
                min_score=self._min_score,
            )
            _log.info(
                "adapter_routing",
                source="none",
                agent_id=None,
                adapters=[],
                scores=[],
                query=_short_query(text),
            )
            return AdapterRouting(adapters=(), source="none", agent_id=None)
        query_embedding = self._embedder.embed(text)
        hits = self._repository.find_similar_adapters(
            query_embedding, self._top_k, min_score=self._min_score
        )
        if not hits:
            _log.warning(
                "semantic_routing_no_hits",
                query=_short_query(text),
                reason="no_hits_above_threshold",
                top_k=self._top_k,
                min_score=self._min_score,
            )
            _log.info(
                "adapter_routing",
                source="none",
                agent_id=None,
                adapters=[],
                scores=[],
                query=_short_query(text),
            )
            return AdapterRouting(adapters=(), source="none", agent_id=None)
        adapters = tuple(self._loader.load(hit.adapter_id) for hit in hits)
        scores = tuple(hit.score for hit in hits)
        _log.info(
            "adapter_routing",
            source="semantic",
            agent_id=None,
            adapters=[str(adapter.adapter_id) for adapter in adapters],
            scores=list(scores),
            query=_short_query(text),
            top_k=self._top_k,
            min_score=self._min_score,
        )
        return AdapterRouting(
            adapters=adapters, source="semantic", agent_id=None, scores=scores
        )

    def _resolve_agent(self, agent_id: str) -> str:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise AgentNotFoundError("agent_id must be a non-empty string")
        try:
            entry = self._repository.resolve_nsi_entry(
                agent_id, expected_kind=NsiEntryKind.AGENT
            )
        except NsiEntryNotFoundError as exc:
            raise AgentNotFoundError(f"agent not found: {agent_id}") from exc
        except NsiKindMismatchError as exc:
            raise AgentNotFoundError(f"not an agent: {agent_id}") from exc
        except NsiResolutionError as exc:
            raise AgentNotFoundError(f"agent {agent_id} cannot be resolved: {exc}") from exc
        return entry.entry_id
