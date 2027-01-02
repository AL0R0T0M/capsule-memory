"""TurnExecutor: the 9-step turn pipeline over a deterministic mock model (Phases 1-5).

Two vector spaces are kept strictly apart (Phase 5):

* **text space** (``Embedder`` owned by the repository, exposed through
  ``FakeEncoder.embed``): capsules (``embedding_text``), capsule ANN routing queries and
  adapters (``name + role``) plus semantic adapter routing queries;
* **chunk/hash space** (``FakeEncoder.embed_tokens`` = feature hashing over token ids,
  dimension ``embedding_dim``): chunk embeddings and the slice-selection query
  ``embed_tokens(encode(text), embedding_dim)``. Slice selection never uses the text
  embedder, so it keeps working under ``embed_backend="fastembed"``. Token ids come from
  the configured tokenizer (hash default; opt-in real tokenizer, issue #16), but chunk
  vectors always remain feature-hashed.

Pipeline of one turn:
0. Validation before any state change: ``group_id`` (active NSI group) and adapter routing
   (priority ``explicit > agent > semantic > none``; errors reject the whole turn).
   Phase 3 adapters are fake-applied: order/access/logs/trace/capsule meta only.
1. Router: session history + ANN hits (capsule text space) + SEMANTIC_KNN expansion
   (drafts are visible).
2. Demand load: PrefetchCache -> KV checkpoint (index + pread) -> fake prefill + create;
   slice = top-k chunks by chunk-ANN similarity (hash space) to the slice query
   (``ann_chunk``), or the trailing window ``fallback_tail`` when no chunk reaches
   ``slice_min_score``. Chunks are read partially (pread per chunk).
3. Provenance: each slice segment carries provenance (reason ``ann_chunk``/``fallback_tail``).
4. Cache: slices are served from / stored in the slice cache and pinned while active.
5. Prefetch (after the turn): SEQ_NEXT (1) + SEMANTIC_KNN top-k; target capsules whose
   current outcome is in ``prefetch_skip_outcomes`` are skipped (anchors are not filtered).
6. Inference step (FakeEncoder mock).
7. Rotation: when the sliding buffer reaches its threshold it becomes a draft capsule with
   ``nsi_version = current NSI version``, an ``IN_GROUP`` edge (explicit group or misc) and
   ``adapter_ids`` / ``agent_id`` meta of the turn.
8. Outcome: the observation window is advanced; expired windows are finalized.
9. Index update: access_count / attention_ema / last_accessed_at, ``stale -> active`` on
   access, edges written on rotation.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID

from capsule_memory.buffer.sliding import (
    RetentionMode,
    Segment,
    SegmentKind,
    SegmentProvenance,
    SlidingBuffer,
)
from capsule_memory.cache.adapter_cache import AdapterCache
from capsule_memory.cache.eviction import EvictionPolicy, SliceKey
from capsule_memory.cache.prefetch_cache import PrefetchCache, PrefetchedEntry
from capsule_memory.cache.slice_cache import SliceCache, SlicePayload
from capsule_memory.config import Settings
from capsule_memory.core.attention import (
    MAX_ATTENTION_TOKENS,
    AttentionProvider,
    AttentionResult,
    AttentionUnavailableError,
    attention_mass,
    create_attention_provider,
    validate_attention_value,
)
from capsule_memory.core.capsule import (
    Capsule,
    CapsulePayload,
    ProvenanceEdge,
    TraceEvent,
    uuid7,
)
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import (
    Embedder,
    HashEmbedder,
    embed_tokens,
)
from capsule_memory.core.kv_checkpoint import KvCheckpoint, KvCheckpointState
from capsule_memory.core.llm import LLMBackend, LLMUnavailableError, fake_generate
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.core.tokenizer import (
    FakeTokenizer,
    TokenizerBackend,
    create_tokenizer_backend,
)
from capsule_memory.format.header import CorruptDataError, FormatError
from capsule_memory.format.reader import CapsuleReader, ChunkEntry
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.index.repository import IndexRepository, SqliteIndexRepository
from capsule_memory.index.sqlite_store import CapsuleRow, EdgeKind, NodeType
from capsule_memory.logging import get_logger
from capsule_memory.nsi.models import NsiError, NsiNotSeededError, NsiStatus
from capsule_memory.runtime.adapter_bank import AdapterBank
from capsule_memory.runtime.kv_checkpoint_bank import (
    KvCheckpointBank,
    KvCheckpointBankError,
    KVCheckpointIncompatibleError,
    KvCheckpointLoader,
    RealKvCheckpointLoader,
    RealKvPrefixProvider,
)
from capsule_memory.runtime.llm import create_llm_backend
from capsule_memory.runtime.outcome import OutcomeTracker, OutcomeTransition
from capsule_memory.runtime.outcome_detector import (
    OutcomeAnchors,
    OutcomeDetector,
    load_outcome_anchors,
)
from capsule_memory.runtime.prefetch import Prefetcher
from capsule_memory.runtime.router import AdapterRouter, AdapterRouting

Clock = Callable[[], datetime]

SLICE_REASON_ANN = "ann_chunk"
SLICE_REASON_FALLBACK = "fallback_tail"


class SliceSelection(StrEnum):
    """How a slice was chosen during demand load."""

    ANN_CHUNK = "ann_chunk"  # chunk-ANN hit(s) above slice_min_score
    FALLBACK_TAIL = "fallback_tail"  # trailing window when no chunk passes the threshold


def utc_now() -> datetime:
    """Default wall clock (timezone-aware UTC)."""
    return datetime.now(UTC)


class FakeEncoder:
    """Deterministic mock encoder + mock model. No real inference happens here.

    Phase 5: :meth:`embed` delegates to a text :class:`Embedder` (default:
    :class:`HashEmbedder` with ``embedding_dim``/``vocab_size`` — the Phase 1-4
    behavior). :meth:`embed_tokens` always stays in the chunk/hash space
    (``embedding_dim``). ``embedding_dim`` is the chunk/hash dimension; the text space
    dimension is ``embedder.dim`` (equal to ``embedding_dim`` for the hash backend).

    Post-prototype (#16): :meth:`encode`/:meth:`decode` delegate to a
    :class:`TokenizerBackend` (hash :class:`FakeTokenizer` by default; a real tokenizer
    may be passed for chunk/answer token ids). :meth:`embed_tokens` is never changed by
    the tokenizer choice.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 32_000,
        embedding_dim: int = 64,
        embedder: Embedder | None = None,
        tokenizer: TokenizerBackend | None = None,
    ) -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        self._tokenizer: TokenizerBackend = (
            tokenizer if tokenizer is not None else FakeTokenizer(vocab_size=vocab_size)
        )
        self._embedding_dim = embedding_dim
        self._embedder: Embedder = (
            embedder
            if embedder is not None
            else HashEmbedder(dim=embedding_dim, vocab_size=vocab_size)
        )

    @property
    def tokenizer(self) -> TokenizerBackend:
        """Tokenizer backend supplying ``encode``/``decode`` token ids."""
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        """Token vocabulary size of the configured tokenizer."""
        return self._tokenizer.vocab_size

    @property
    def embedding_dim(self) -> int:
        """Chunk/hash embedding dimension (``embed_tokens``, slice selection)."""
        return self._embedding_dim

    @property
    def embedder(self) -> Embedder:
        """Text embedder used by :meth:`embed` (capsules, queries, adapters)."""
        return self._embedder

    def encode(self, text: str) -> list[int]:
        """Encode text with the configured tokenizer (hash by default; real opt-in)."""
        return self._tokenizer.encode(text)

    def decode(self, tokens: Sequence[int]) -> str:
        """Decode token ids with the configured tokenizer."""
        return self._tokenizer.decode(tokens)

    def embed(self, text: str) -> list[float]:
        """Text-space embedding via the configured text embedder (capsules/adapters)."""
        return list(self._embedder.embed(text))

    def embed_tokens(self, tokens: Sequence[int]) -> list[float]:
        """Hash-space embedding of a token sequence (chunks and slice selection).

        Always feature hashing over token ids with ``embedding_dim``; it is *not* the
        text embedder and is never compared with capsule/adapter vectors. For the default
        hash backend it still equals ``embed(decode(tokens))``.
        """
        return embed_tokens(tokens, self._embedding_dim)

    def generate(self, query: str, context: Sequence[int]) -> str:
        """Deterministic mock answer that depends on the query and the context tokens.

        Delegates to :func:`capsule_memory.core.llm.fake_generate` (shared with
        :class:`FakeLLMBackend`, the default generation backend).
        """
        return fake_generate(query, context)


@dataclass(frozen=True, slots=True)
class TurnInput:
    """One user turn.

    ``group_id`` optionally names the NSI group of a capsule created by this turn's
    rotation (``None`` -> the default group ``misc``). ``adapter_ids`` is an explicit LoRA
    stack (applied in this order); ``agent_id`` is the NSI agent the answer is produced
    for (routes the agent's adapters when no explicit stack is given).
    """

    text: str
    group_id: str | None = None
    adapter_ids: tuple[str, ...] = ()
    agent_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.group_id is not None and not isinstance(self.group_id, str):
            raise ValueError("group_id must be None or a string")
        if not isinstance(self.adapter_ids, tuple | list):
            raise ValueError("adapter_ids must be a tuple or list of strings")
        ids = tuple(self.adapter_ids)
        for item in ids:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("adapter_ids items must be non-empty strings")
        object.__setattr__(self, "adapter_ids", ids)
        if self.agent_id is not None and not isinstance(self.agent_id, str):
            raise ValueError("agent_id must be None or a string")


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    """Capsule selected by the router with its score and source."""

    capsule_id: UUID
    score: float
    source: str  # "history" | "ann" | "semantic_knn"


@dataclass(frozen=True, slots=True)
class SliceUse:
    """One slice attached to the buffer during a turn."""

    capsule_id: UUID
    slice_range: TokenRange
    cache_hit: bool
    similarity: float  # router score of the capsule
    selection: SliceSelection
    score: float | None = None  # chunk-ANN cosine similarity (ANN slices only)
    chunk_id: int | None = None  # source chunk id (ANN slices only)


@dataclass(frozen=True, slots=True)
class TurnOutput:
    """Everything observable about a completed turn."""

    turn_index: int
    session_id: str
    answer: str
    answer_tokens: tuple[int, ...]
    routed: tuple[RouteCandidate, ...]
    slice_uses: tuple[SliceUse, ...]
    cache_hits: int
    cache_misses: int
    evicted_keys: tuple[SliceKey, ...]
    rotated_capsule_id: UUID | None
    rotation_tokens: int
    rotation_retention: RetentionMode | None
    finalized: tuple[OutcomeTransition, ...]
    prefetched: tuple[UUID, ...]
    buffer_tokens: int
    reactivated: tuple[UUID, ...] = ()  # capsules that went stale -> active on access
    applied_adapters: tuple[str, ...] = ()  # adapter ids in application order (fake stack)
    # Phase 4: KV checkpoints and prefetch observability
    kv_checkpoint_used: bool = False  # >=1 demanded chunk came from an existing checkpoint
    kv_checkpoint_created: bool = False  # >=1 checkpoint was created by fake prefill
    prefetch_hit: bool = False  # >=1 routed capsule consumed from the PrefetchCache
    # Phase 5: adapter routing source ("explicit" | "agent" | "semantic" | "none")
    routing_source: str = "none"
    # 0.11.0: answer-generation backend ("fake" by default; "ollama" opt-in) and model.
    llm_backend: str = "fake"
    llm_model: str | None = None
    # Post-prototype (#14): attention source for attention_ema ("proxy" default).
    attention_source: str = "proxy"
    attention_fallbacks: int = 0


@dataclass(frozen=True, slots=True)
class _RotationInfo:
    capsule_id: UUID
    tokens: int
    retention: RetentionMode
    group_entry_id: str
    nsi_version: int


@dataclass(frozen=True, slots=True)
class _SlicePlan:
    """Slice to attach for one capsule: either one ANN-picked chunk or the fallback tail."""

    token_range: TokenRange
    selection: SliceSelection
    reason: str
    score: float | None = None
    chunk_id: int | None = None


@dataclass(slots=True)
class _TurnTelemetry:
    routed: list[RouteCandidate] = field(default_factory=list)
    slice_uses: list[SliceUse] = field(default_factory=list)
    evicted: list[SliceKey] = field(default_factory=list)
    prefetched: list[UUID] = field(default_factory=list)
    touched: list[CapsuleRow] = field(default_factory=list)
    reactivated: list[UUID] = field(default_factory=list)
    kv_checkpoint_used: bool = False
    kv_checkpoint_created: bool = False
    prefetch_hit: bool = False
    attention_fallbacks: int = 0


class TurnExecutor:
    """Stateful per-session executor. Owns its components; call :meth:`close` when done."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Clock = utc_now,
        session_id: str | None = None,
        prefetcher: Prefetcher | None = None,
        prefetch_cache: PrefetchCache | None = None,
        kv_checkpoint_bank: KvCheckpointLoader | None = None,
        llm_backend: LLMBackend | None = None,
        attention_provider: AttentionProvider | None = None,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._session_id = (
            session_id if session_id is not None else f"session-{uuid7().hex[:12]}"
        )
        self._logger = get_logger("capsule_memory.executor")
        # Fail fast on a missing dictionary before touching the database.
        self._writer = CapsuleWriter.from_dict_path(
            settings.zstd_dict_path, level=settings.zstd_level
        )
        self._reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
        self._repository: IndexRepository = SqliteIndexRepository.from_settings(settings)
        try:
            # NSI must be seeded: capsules are created with the current NSI version and an
            # IN_GROUP edge, so an empty dictionary is a hard configuration error.
            self._repository.nsi_current_version()
        except NsiNotSeededError:
            self._repository.close()
            raise
        self._cache = SliceCache(
            settings.cache_capacity_bytes,
            high_watermark=settings.cache_high_watermark,
            low_watermark=settings.cache_low_watermark,
            policy=EvictionPolicy(
                w_recency=settings.eviction_w_recency,
                w_access=settings.eviction_w_access,
                w_attn=settings.eviction_w_attn,
                tau_seconds=settings.eviction_tau_seconds,
                attention_alpha=settings.attention_ema_alpha,
            ),
            # Cache recency uses the executor clock (epoch seconds): deterministic for a
            # virtual/fake clock and consistent with the GC TTL wall-clock anchor.
            clock=lambda: self._clock().timestamp(),
        )
        self._buffer = SlidingBuffer(settings.buffer_max_tokens)
        try:
            self._outcome_detector = self._build_outcome_detector(settings)
        except BaseException:
            self._repository.close()
            raise
        self._tracker = OutcomeTracker(
            window_turns=settings.outcome_window_turns,
            window_seconds=settings.outcome_window_seconds,
            positive_keywords=settings.outcome_positive_keywords,
            negative_keywords=settings.outcome_negative_keywords,
            clock=clock,
            outcome_detector=self._outcome_detector,
        )
        # The repository owns the single text Embedder: FakeEncoder.embed, AdapterBank
        # and AdapterRouter share it (one fastembed instance per executor/process).
        # Real tokenizers are fail-fast (no silent fallback to hash); close the repository
        # if tokenizer creation fails.
        try:
            tokenizer = create_tokenizer_backend(settings)
        except BaseException:
            self._repository.close()
            raise
        self._encoder = FakeEncoder(
            vocab_size=settings.vocab_size,
            embedding_dim=settings.embedding_dim,
            embedder=self._repository.embedder,
            tokenizer=tokenizer,
        )
        self._warn_tokenizer_id_mismatch()
        # Post-prototype (#14): real attention is opt-in and fail-fast (no silent proxy
        # fallback at construction); runtime provider errors fall back per call instead.
        try:
            if attention_provider is None:
                attention = create_attention_provider(settings)
            else:
                attention = attention_provider
                if attention.backend_name != "proxy":
                    attention.check_available()
        except BaseException:
            self._repository.close()
            raise
        self._attention_provider: AttentionProvider = attention
        self._attention_enabled = attention.backend_name != "proxy"
        try:
            self._llm_backend: LLMBackend = (
                llm_backend
                if llm_backend is not None
                else create_llm_backend(settings)
            )
            # Fail fast for real backends (Ollama): no silent fallback to fake; the
            # repository is closed if availability/config validation fails.
            if self._llm_backend.backend_name != "fake":
                self._llm_backend.check_available()
        except BaseException:
            self._repository.close()
            raise
        self._adapter_cache = AdapterCache(settings.adapter_cache_max_adapters)
        self._adapter_bank = AdapterBank.from_settings(
            self._repository, settings, cache=self._adapter_cache, clock=clock
        )
        self._adapter_router = AdapterRouter(
            self._repository,
            self._adapter_bank,
            embedder=self._repository.embedder,
            top_k=settings.adapter_router_top_k,
            min_score=settings.adapter_router_min_score,
        )
        self._prefetch_cache = (
            prefetch_cache
            if prefetch_cache is not None
            else PrefetchCache(
                settings.prefetch_cache_max_bytes,
                clock=lambda: self._clock().timestamp(),
            )
        )
        self._owns_prefetcher = prefetcher is None
        if prefetcher is not None:
            self._prefetcher: Prefetcher | None = prefetcher
        elif settings.prefetch_enabled:
            self._prefetcher = Prefetcher.from_settings(
                self._repository, self._prefetch_cache, settings
            )
        else:
            self._prefetcher = None
        if kv_checkpoint_bank is not None:
            self._kv_checkpoint_bank: KvCheckpointLoader | None = kv_checkpoint_bank
        elif settings.kv_checkpoints_enabled:
            self._kv_checkpoint_bank = KvCheckpointBank.from_settings(
                self._repository, settings, clock=clock
            )
        else:
            self._kv_checkpoint_bank = None
        # post-prototype (2.0.0.dev0): opt-in real KV state (KVPT v2) only with llama_cpp.
        self._real_kv_enabled = bool(
            settings.kv_real_state
            and self._llm_backend.backend_name == "llama_cpp"
            and isinstance(self._llm_backend, RealKvPrefixProvider)
            and isinstance(self._kv_checkpoint_bank, RealKvCheckpointLoader)
        )
        if settings.kv_real_state and not self._real_kv_enabled:
            self._logger.warning(
                "kv_real_state_ignored",
                backend=self._llm_backend.backend_name,
                kv_checkpoint_bank=self._kv_checkpoint_bank is not None,
            )
        settings.capsules_dir.mkdir(parents=True, exist_ok=True)
        self._turn_index = 0
        self._pending_trace: list[TraceEvent] = []
        self._closed = False

    # --- public properties -----------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        """Executor settings."""
        return self._settings

    @property
    def session_id(self) -> str:
        """Session this executor writes capsules for."""
        return self._session_id

    @property
    def cache(self) -> SliceCache:
        """Slice cache."""
        return self._cache

    @property
    def buffer(self) -> SlidingBuffer:
        """Sliding context buffer."""
        return self._buffer

    @property
    def tracker(self) -> OutcomeTracker:
        """Outcome observation tracker."""
        return self._tracker

    @property
    def outcome_detector(self) -> OutcomeDetector:
        """Outcome detector (heuristic first, anchor-based semantic fallback)."""
        return self._outcome_detector

    @property
    def repository(self) -> IndexRepository:
        """Index repository."""
        return self._repository

    @property
    def prefetcher(self) -> Prefetcher | None:
        """Background prefetcher (None when disabled in settings)."""
        return self._prefetcher

    @property
    def encoder(self) -> FakeEncoder:
        """Token encoder/embedder and default mock model."""
        return self._encoder

    @property
    def tokenizer(self) -> TokenizerBackend:
        """Configured tokenizer backend (hash by default; real tokenizer opt-in)."""
        return self._encoder.tokenizer

    @property
    def attention_provider(self) -> AttentionProvider:
        """Configured attention provider for ``attention_ema`` (proxy default)."""
        return self._attention_provider

    @property
    def attention_source(self) -> str:
        """Backend name written to ``TurnOutput.attention_source``/logs."""
        return self._attention_provider.backend_name

    def _meta_tokenizer_id(self) -> str:
        """Tokenizer identity written to capsule META (legacy id preserved for hash)."""
        tokenizer = self._encoder.tokenizer
        if tokenizer.backend_name == "hash":
            return self._settings.tokenizer_id
        return tokenizer.model_name

    def _meta_tokenizer_backend(self) -> str | None:
        """Optional META ``tokenizer_backend``: only non-hash values are persisted."""
        backend = self._encoder.tokenizer.backend_name
        return None if backend == "hash" else backend

    def _warn_tokenizer_id_mismatch(self) -> None:
        """Warn when existing capsules were indexed with a different tokenizer identity."""
        expected = self._meta_tokenizer_id()
        rows = self._repository.list_capsules()
        existing: dict[str, int] = {}
        mismatched = 0
        for row in rows:
            if row.tokenizer_id != expected:
                mismatched += 1
                existing[row.tokenizer_id] = existing.get(row.tokenizer_id, 0) + 1
        if mismatched:
            self._logger.warning(
                "tokenizer_id_mismatch",
                expected=expected,
                count=mismatched,
                existing=existing,
                hint=(
                    "do not mix hash and real tokenizer spaces in one index; use a fresh "
                    "data_dir or re-ingest capsules (chunk ANN stays hash-space)"
                ),
            )

    def _attention_sequence(
        self, slice_tokens: Sequence[int], query_tokens: Sequence[int]
    ) -> tuple[list[int], int] | None:
        """Bounded ``slice_tokens + query_tokens`` input; returns ``(tokens, slice_len)``."""
        slice_ids = list(slice_tokens)
        query_ids = list(query_tokens)
        if not slice_ids or not query_ids or len(query_ids) >= MAX_ATTENTION_TOKENS:
            return None
        budget = MAX_ATTENTION_TOKENS - len(query_ids)
        if len(slice_ids) > budget:
            slice_ids = slice_ids[-budget:]
        return slice_ids + query_ids, len(slice_ids)

    def _slice_attention(
        self,
        slice_tokens: Sequence[int],
        query_tokens: Sequence[int],
        telemetry: _TurnTelemetry,
    ) -> float | None:
        """Attention mass on the slice prefix (``None`` means proxy fallback)."""
        if not self._attention_enabled:
            return None
        prepared = self._attention_sequence(slice_tokens, query_tokens)
        if prepared is None:
            return None
        token_ids, slice_len = prepared
        try:
            result = self._attention_provider.get_attention(token_ids)
            if not isinstance(result, AttentionResult):
                raise AttentionUnavailableError("attention provider returned no AttentionResult")
            if result.token_count != len(token_ids):
                raise AttentionUnavailableError(
                    f"attention token_count={result.token_count}, expected {len(token_ids)}"
                )
            mass = attention_mass(result, token_count=slice_len)
            if mass is None:
                raise AttentionUnavailableError("attention result has no weights")
            return mass
        except Exception as exc:
            telemetry.attention_fallbacks += 1
            self._logger.warning(
                "attention_provider_fallback",
                backend=self._attention_provider.backend_name,
                model=self._attention_provider.model_name,
                error=str(exc),
                using="proxy",
            )
            return None

    @property
    def llm_backend(self) -> LLMBackend:
        """Answer-generation backend (FakeLLMBackend by default; Ollama opt-in)."""
        return self._llm_backend

    @property
    def turn_index(self) -> int:
        """Number of turns executed so far."""
        return self._turn_index

    @property
    def adapter_cache(self) -> AdapterCache:
        """LRU cache of loaded adapters."""
        return self._adapter_cache

    @property
    def adapter_bank(self) -> AdapterBank:
        """Adapter lifecycle service (create/load/delete)."""
        return self._adapter_bank

    @property
    def adapter_router(self) -> AdapterRouter:
        """Adapter router (explicit adapter_ids, agent adapters, then semantic ANN)."""
        return self._adapter_router

    @property
    def prefetch_cache(self) -> PrefetchCache:
        """LRU of prefetched (unpacked) capsules / KV checkpoints (separate from slices)."""
        return self._prefetch_cache

    @property
    def kv_checkpoint_bank(self) -> KvCheckpointLoader | None:
        """KV checkpoint bank (None when checkpoints are disabled)."""
        return self._kv_checkpoint_bank

    # --- lifecycle -------------------------------------------------------------------------

    def close(self) -> None:
        """Stop the owned prefetcher and close the repository. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._prefetcher is not None and self._owns_prefetcher:
            self._prefetcher.close()
        self._repository.close()

    def __enter__(self) -> TurnExecutor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _build_outcome_detector(self, settings: Settings) -> OutcomeDetector:
        """Load outcome anchors and build the outcome detector (Phase 6).

        Missing anchors file -> warning ``outcome_anchors_unavailable`` and semantic path
        disabled (empty anchors; heuristic fallback still works, min_score comes from
        ``Settings``). Malformed YAML raises ``ValueError`` (fail fast; caller closes the
        repository). The repository's embedder is shared with the detector.
        """
        anchors = load_outcome_anchors(
            settings.outcome_anchors_path,
            default_min_score=settings.outcome_semantic_min_score,
            default_min_margin=settings.outcome_semantic_min_margin,
        )
        if anchors is None:
            self._logger.warning(
                "outcome_anchors_unavailable",
                path=str(settings.outcome_anchors_path),
                min_score=settings.outcome_semantic_min_score,
                min_margin=settings.outcome_semantic_min_margin,
                fallback="heuristic",
            )
            anchors = OutcomeAnchors(
                positive=[],
                negative=[],
                min_score=settings.outcome_semantic_min_score,
                min_margin=settings.outcome_semantic_min_margin,
            )
        return OutcomeDetector(
            self._repository.embedder,
            anchors,
            fallback_to_heuristic=True,
            positive_keywords=settings.outcome_positive_keywords,
            negative_keywords=settings.outcome_negative_keywords,
        )

    # --- public API ------------------------------------------------------------------------

    def tick(self, *, now: datetime | None = None) -> list[OutcomeTransition]:
        """Close observation windows expired by time and persist their outcomes."""
        moment = now if now is not None else self._clock()
        return self._apply_transitions(self._tracker.tick(now=moment))

    def execute(self, turn: TurnInput) -> TurnOutput:
        """Run the full pipeline for one user turn."""
        if self._closed:
            raise RuntimeError("executor is closed")
        now = self._clock()
        text = turn.text
        real_llm = self._llm_backend.backend_name != "fake"
        llm_model_for_meta = self._llm_backend.model_name if real_llm else None

        # An explicit group must resolve to an active NSI group entry before any changes.
        group_entry_id: str | None = None
        if turn.group_id is not None:
            group_entry_id = self._repository.resolve_nsi_entry(turn.group_id).entry_id
        # Adapter routing also happens before the first state change: explicit adapter_ids
        # are validated first, then agent_id; errors reject the whole turn.
        routing: AdapterRouting = self._adapter_router.route_decision(turn)

        self._turn_index += 1
        telemetry = _TurnTelemetry()
        applied_ids = tuple(str(adapter.adapter_id) for adapter in routing.adapters)
        adapter_events = self._apply_adapters(routing, now=now)

        # --- Outcome (observation part): expire old windows, observe this user turn ------
        finalized = self._apply_transitions(self._tracker.observe(text, now=now))

        # Human-readable history for real LLM backends (user/assistant text); fake ignores it.
        llm_context: list[str] = [
            segment.text.strip()
            for segment in self._buffer.segments
            if segment.kind is not SegmentKind.SLICE and segment.text.strip()
        ]
        llm_warnings: list[str] = []
        # The user input becomes an original buffer segment.
        user_tokens = tuple(self._encoder.encode(text))
        user_event = TraceEvent(kind="user", content=text)
        self._buffer.append(Segment(kind=SegmentKind.USER, tokens=user_tokens, text=text))

        # --- 1. Router --------------------------------------------------------------------
        telemetry.routed = self._route(text)
        # Slice selection lives in the chunk/hash space (embedding_dim), never in the text
        # embedder space used for capsules/adapters. Token ids come from the configured
        # tokenizer (hash by default; real opt-in), vectors stay feature-hashed.
        slice_query_embedding = self._encoder.embed_tokens(self._encoder.encode(text))

        # --- 2-4. Demand load -> provenance -> slice cache --------------------------------
        for candidate in telemetry.routed:
            record = self._repository.get_capsule(candidate.capsule_id)
            if record is None:
                continue
            plans = self._plan_slices(record, slice_query_embedding)
            if not plans:
                continue
            # Phase 4: consume a prefetched entry for this capsule (if any) so it is not
            # kept twice (PrefetchCache + SliceCache / checkpoint bank).
            prefetched = self._consume_prefetched(record.capsule_id, telemetry)
            prefetched_capsule = prefetched.capsule if prefetched is not None else None
            prefetched_kv: dict[int, KvCheckpoint] = (
                {checkpoint.chunk_id: checkpoint for checkpoint in prefetched.kv_checkpoints}
                if prefetched is not None
                else {}
            )
            llm_prefix_text = ""
            if real_llm:
                capsule_payload = (
                    prefetched_capsule.payload
                    if prefetched_capsule is not None
                    else None
                )
                if capsule_payload is None and record.file_path is not None:
                    try:
                        capsule_payload = self._reader.read_payload(record.file_path)
                    except (FormatError, OSError):
                        capsule_payload = None
                snippet = ""
                if capsule_payload is not None:
                    snippet = (capsule_payload.answer or capsule_payload.query).strip()
                if not snippet:
                    snippet = record.summary.strip()
                llm_prefix_text = snippet
                if snippet and snippet not in llm_context:
                    llm_context.append(snippet)
                if self._settings.include_provenance_in_context:
                    self._collect_context_warnings(record, llm_warnings)
            # Phase 4: KV checkpoints for every chunk whose tokens are actually read:
            # prefetched RAM -> index + pread -> fake prefill + create. The capsule file's
            # chunk table is read once per demand load and shared with _load_slice.
            # post-prototype: with kv_real_state=True + llama_cpp the bank uses KVPT v2
            # same-prefix real state (fallback: existing fake KV path below).
            table: tuple[ChunkEntry, ...] | None = None
            if prefetched_capsule is None:
                table = self._read_chunk_table(record)
            self._demand_load_kv(
                record,
                plans,
                prefetched_capsule,
                prefetched_kv,
                telemetry,
                now=now,
                table=table,
                real_prefix_text=llm_prefix_text or None,
            )
            slice_attention_values: list[float] = []
            for plan in plans:
                key: SliceKey = (
                    record.capsule_id,
                    (plan.token_range.start, plan.token_range.end),
                )
                attention_value: float | None = None
                if self._attention_enabled:
                    existing = self._cache.peek(key)
                    if existing is not None:
                        attention_value = self._slice_attention(
                            existing.tokens, user_tokens, telemetry
                        )
                        payload = self._cache.get(key, attention_value=attention_value)
                    else:
                        # Records the cache miss exactly like the proxy path.
                        payload = self._cache.get(key)
                else:
                    payload = self._cache.get(key)
                cache_hit = payload is not None
                if payload is None:
                    payload = self._load_slice(
                        record,
                        plan,
                        candidate.score,
                        prefetched_capsule=prefetched_capsule,
                        table=table,
                    )
                    if self._attention_enabled:
                        attention_value = self._slice_attention(
                            payload.tokens, user_tokens, telemetry
                        )
                        if attention_value is not None:
                            # First real access: initialize the EMA from attention mass.
                            payload.attention_ema = attention_value
                    telemetry.evicted.extend(self._cache.put(key, payload))
                if attention_value is not None:
                    slice_attention_values.append(attention_value)
                # Pin before anything else can trigger eviction; active slices are pinned.
                self._cache.pin(key)
                provenance = SegmentProvenance(record.capsule_id, plan.token_range, plan.reason)
                self._buffer.append(
                    Segment(
                        kind=SegmentKind.SLICE,
                        tokens=payload.tokens,
                        provenance=provenance,
                        text=(
                            f"[slice {record.capsule_id}:{plan.token_range.start}-"
                            f"{plan.token_range.end}]"
                        ),
                    )
                )
                telemetry.slice_uses.append(
                    SliceUse(
                        capsule_id=record.capsule_id,
                        slice_range=plan.token_range,
                        cache_hit=cache_hit,
                        similarity=candidate.score,
                        selection=plan.selection,
                        score=plan.score,
                        chunk_id=plan.chunk_id,
                    )
                )
                self._sync_pins()
            # --- 9 (part). Index update: access stats, TTL anchor, stale -> active ---------
            was_stale = record.content_status is ContentStatus.STALE
            capsule_attention_value: float | None = None
            if self._attention_enabled and slice_attention_values:
                capsule_attention_value = validate_attention_value(
                    sum(slice_attention_values) / len(slice_attention_values),
                    name="capsule_attention_value",
                )
            self._repository.record_access(
                record.capsule_id,
                attention_alpha=self._settings.attention_ema_alpha,
                attention_value=capsule_attention_value,
                now=now,
            )
            if was_stale:
                telemetry.reactivated.append(record.capsule_id)
                self._logger.info(
                    "capsule_reactivated",
                    capsule_id=str(record.capsule_id),
                    reason="access",
                )
            telemetry.touched.append(record)

        # --- 6. Inference step (FakeLLMBackend by default; Ollama opt-in) -----------------
        context_tokens = [token for segment in self._buffer.segments for token in segment.tokens]
        if (
            real_llm
            and self._settings.include_provenance_in_context
            and llm_warnings
        ):
            answer = self._llm_backend.generate(
                text,
                context=tuple(llm_context),
                context_tokens=context_tokens,
                warnings=tuple(llm_warnings),
            )
        else:
            answer = self._llm_backend.generate(
                text, context=tuple(llm_context), context_tokens=context_tokens
            )
        # Answer/chunk tokens come from the configured tokenizer (hash default; real
        # opt-in). Chunk embeddings still stay feature-hashed in embed_tokens.
        answer_tokens = tuple(self._encoder.encode(answer))
        self._buffer.append(Segment(kind=SegmentKind.ANSWER, tokens=answer_tokens, text=answer))

        turn_events: list[TraceEvent] = [user_event, *adapter_events]
        if telemetry.slice_uses:
            tool_payload = {
                "routed": [str(candidate.capsule_id) for candidate in telemetry.routed],
                "slices": [
                    {
                        "capsule_id": str(use.capsule_id),
                        "slice_range": [use.slice_range.start, use.slice_range.end],
                        "cache_hit": use.cache_hit,
                        "selection": use.selection.value,
                    }
                    for use in telemetry.slice_uses
                ],
            }
            turn_events.append(
                TraceEvent(
                    kind="tool_call",
                    tool_name="memory.demand_load",
                    content=json.dumps(tool_payload, ensure_ascii=False, separators=(",", ":")),
                )
            )
        if real_llm:
            turn_events.append(
                TraceEvent(
                    kind="llm_generated",
                    content=json.dumps(
                        {
                            "backend": self._llm_backend.backend_name,
                            "model": self._llm_backend.model_name,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                )
            )
        turn_events.append(TraceEvent(kind="assistant", content=answer))
        self._pending_trace.extend(turn_events)

        # --- 7. Buffer rotation -> new draft capsule --------------------------------------
        rotated: _RotationInfo | None = None
        if self._buffer.should_rotate():
            rotated = self._rotate(
                now,
                group_entry_id,
                adapter_ids=applied_ids,
                agent_id=routing.agent_id,
                llm_model=llm_model_for_meta,
            )
            if rotated is not None:
                if rotated.retention is RetentionMode.LAST_TURN:
                    self._pending_trace = list(turn_events)
                elif rotated.retention is RetentionMode.LAST_USER_ONLY:
                    self._pending_trace = [user_event]
                else:
                    self._pending_trace = []
        if turn.group_id is not None and rotated is None:
            # The group is a capsule property: a turn without rotation stores nothing.
            self._logger.info(
                "group_id_without_rotation",
                turn=self._turn_index,
                group_id=turn.group_id,
                resolved_entry_id=group_entry_id,
            )

        # Active slices are exactly the slices still referenced by the buffer. After a
        # rotation some slices get unpinned, so run one more watermark check.
        self._sync_pins()
        telemetry.evicted.extend(self._cache.evict_if_needed())

        # --- after the turn: triggered prefetch for the next turn -------------------------
        self._schedule_prefetch(telemetry)

        cache_hits = sum(1 for use in telemetry.slice_uses if use.cache_hit)
        output = TurnOutput(
            turn_index=self._turn_index,
            session_id=self._session_id,
            answer=answer,
            answer_tokens=answer_tokens,
            routed=tuple(telemetry.routed),
            slice_uses=tuple(telemetry.slice_uses),
            cache_hits=cache_hits,
            cache_misses=len(telemetry.slice_uses) - cache_hits,
            evicted_keys=tuple(telemetry.evicted),
            rotated_capsule_id=rotated.capsule_id if rotated is not None else None,
            rotation_tokens=rotated.tokens if rotated is not None else 0,
            rotation_retention=rotated.retention if rotated is not None else None,
            finalized=tuple(finalized),
            prefetched=tuple(telemetry.prefetched),
            buffer_tokens=self._buffer.total_tokens,
            reactivated=tuple(telemetry.reactivated),
            applied_adapters=applied_ids,
            kv_checkpoint_used=telemetry.kv_checkpoint_used,
            kv_checkpoint_created=telemetry.kv_checkpoint_created,
            prefetch_hit=telemetry.prefetch_hit,
            routing_source=routing.source,
            llm_backend=self._llm_backend.backend_name,
            llm_model=llm_model_for_meta,
            attention_source=self._attention_provider.backend_name,
            attention_fallbacks=telemetry.attention_fallbacks,
        )
        self._logger.info(
            "turn_completed",
            turn=output.turn_index,
            session_id=self._session_id,
            routed=len(output.routed),
            cache_hits=output.cache_hits,
            cache_misses=output.cache_misses,
            evicted=len(output.evicted_keys),
            rotated=str(output.rotated_capsule_id) if output.rotated_capsule_id else None,
            finalized=[
                {"capsule_id": str(t.capsule_id), "outcome": t.outcome.value}
                for t in output.finalized
            ],
            buffer_tokens=output.buffer_tokens,
            adapters=list(output.applied_adapters),
            adapter_source=routing.source,
            routing_source=routing.source,
            agent_id=routing.agent_id,
            outcome_signal_source=self._tracker.last_signal_source,
            kv_checkpoint_used=output.kv_checkpoint_used,
            kv_checkpoint_created=output.kv_checkpoint_created,
            prefetch_hit=output.prefetch_hit,
            llm_backend=output.llm_backend,
            llm_model=output.llm_model,
            attention_source=output.attention_source,
            attention_fallbacks=output.attention_fallbacks,
        )
        return output

    # --- router ----------------------------------------------------------------------------

    def _route(self, query: str) -> list[RouteCandidate]:
        """Pick capsules: session history + ANN hits + SEMANTIC_KNN expansion.

        Draft capsules are visible to the router (fresh context); archived ones never are.
        With ``outcome_aware_routing=True`` (issue #28), ``failed`` capsules are excluded on
        every path and ``confirmed``/``inferred`` win score ties over ``draft``/``unknown``.
        Default ``False`` keeps the historical routing unchanged.
        """
        top_k = self._settings.router_top_k
        outcome_aware = self._settings.outcome_aware_routing
        candidates: dict[UUID, RouteCandidate] = {}
        priorities: dict[UUID, int] = {}

        def consider(capsule_id: UUID, score: float, source: str, priority: int = 0) -> None:
            existing = candidates.get(capsule_id)
            if existing is None or score > existing.score:
                candidates[capsule_id] = RouteCandidate(
                    capsule_id=capsule_id, score=score, source=source
                )
                priorities[capsule_id] = priority

        def outcome_priority(record: CapsuleRow) -> int:
            # Tie-break only (after score): confirmed/inferred ahead of draft/unknown.
            if record.outcome in (Outcome.CONFIRMED, Outcome.INFERRED):
                return 0
            return 1

        def excluded_outcome(record: CapsuleRow) -> bool:
            return outcome_aware and record.outcome is Outcome.FAILED

        latest = self._repository.latest_in_session(self._session_id)
        if (
            latest is not None
            and latest.content_status is not ContentStatus.ARCHIVED
            and not excluded_outcome(latest)
        ):
            consider(
                latest.capsule_id,
                1.0,
                "history",
                outcome_priority(latest) if outcome_aware else 0,
            )

        # With outcome filtering enabled, fetch a wider ANN window so excluded failed hits
        # do not starve the top-k; with the default flag the historical top_k query is kept.
        ann_fetch = max(top_k * 4, 16) if outcome_aware else top_k
        ann_hits = [
            hit
            for hit in self._repository.find_similar(query, ann_fetch)
            if not excluded_outcome(hit.record)
        ]
        for hit in ann_hits:
            consider(
                hit.capsule_id,
                max(0.0, hit.score),
                "ann",
                outcome_priority(hit.record) if outcome_aware else 0,
            )

        for hit in ann_hits:
            neighbors = self._repository.neighbors(
                hit.capsule_id, EdgeKind.SEMANTIC_KNN, limit=self._settings.semantic_knn_k
            )
            for neighbor_id in neighbors:
                if neighbor_id in candidates:
                    continue
                record = self._repository.get_capsule(neighbor_id)
                if (
                    record is None
                    or record.content_status is ContentStatus.ARCHIVED
                    or excluded_outcome(record)
                ):
                    continue
                consider(
                    neighbor_id,
                    0.5 * max(0.0, hit.score),
                    "semantic_knn",
                    outcome_priority(record) if outcome_aware else 0,
                )

        if outcome_aware:
            ranked = sorted(
                candidates.values(),
                key=lambda item: (
                    -item.score,
                    priorities.get(item.capsule_id, 1),
                    str(item.capsule_id),
                ),
            )
        else:
            ranked = sorted(
                candidates.values(),
                key=lambda item: (-item.score, str(item.capsule_id)),
            )
        return ranked[:top_k]

    # --- context warnings (issue #29) ------------------------------------------------------

    def _collect_context_warnings(
        self, record: CapsuleRow, warnings: list[str]
    ) -> None:
        """Append provenance/NSI/status/outcome warnings for one routed capsule.

        Only called for real backends with ``include_provenance_in_context=True``; the
        fake backend never sees warnings and the default flag keeps the prompt unchanged.
        """
        capsule_id = record.capsule_id
        if record.content_status in (ContentStatus.STALE, ContentStatus.ARCHIVED):
            warnings.append(
                f"capsule {capsule_id}: content_status={record.content_status.value}"
            )
        if record.outcome is Outcome.FAILED:
            warnings.append(f"capsule {capsule_id}: outcome=failed")
        for edge in self._repository.dangling_provenance(capsule_id):
            if not edge.dangling:
                continue
            source_status = (
                edge.source_content_status.value
                if edge.source_content_status is not None
                else "missing"
            )
            warnings.append(
                f"capsule {capsule_id}: dangling provenance from {source_status} capsule "
                f"{edge.source_capsule_id} (tokens {edge.slice_range.start}-"
                f"{edge.slice_range.end}, reason={edge.reason})"
            )
        try:
            resolved = self._repository.resolve_group(capsule_id)
        except NsiError as exc:
            warnings.append(f"capsule {capsule_id}: NSI group resolution failed: {exc}")
            return
        if resolved.fallback_used or resolved.dangling:
            origin = resolved.origin_entry_id or "none"
            warnings.append(
                f"capsule {capsule_id}: NSI group {origin} fallback -> "
                f"{resolved.canonical_name} ({resolved.entry_id}) [dangling]"
            )
            return
        if resolved.status is NsiStatus.SPLIT:
            targets = ", ".join(resolved.split_into_ids)
            warnings.append(
                f"capsule {capsule_id}: NSI group {resolved.canonical_name} "
                f"({resolved.entry_id}) was split into {targets}"
            )
            return
        if resolved.status is NsiStatus.DEPRECATED:
            warnings.append(
                f"capsule {capsule_id}: NSI group {resolved.canonical_name} "
                f"({resolved.entry_id}) is deprecated"
            )
            return
        if resolved.redirect_chain:
            origin = resolved.origin_entry_id or resolved.entry_id
            reasons = ",".join(hop.reason for hop in resolved.redirect_chain)
            warnings.append(
                f"capsule {capsule_id}: NSI group {origin} resolved to "
                f"{resolved.entry_id} ({resolved.canonical_name}) via {reasons}"
            )
            return
        # Same entry id and no redirect: detect a rename since the capsule's NSI version.
        origin = resolved.origin_entry_id or resolved.entry_id
        version = resolved.nsi_version
        if isinstance(version, int) and not isinstance(version, bool):
            old = self._repository.nsi_store.get_entry_at_version(origin, version)
            if old is not None and old.canonical_name != resolved.canonical_name:
                warnings.append(
                    f"capsule {capsule_id}: NSI group {origin} renamed from "
                    f"{old.canonical_name!r} to {resolved.canonical_name!r}"
                )

    # --- slices ----------------------------------------------------------------------------

    def _fallback_range(self, token_count: int) -> TokenRange | None:
        """Fallback slice: trailing window of at most ``slice_fallback_tokens`` tokens."""
        if token_count <= 0:
            return None
        start = max(0, token_count - self._settings.slice_fallback_tokens)
        return TokenRange(start, token_count)

    def _plan_slices(
        self, record: CapsuleRow, query_embedding: Sequence[float]
    ) -> list[_SlicePlan]:
        """Pick slices of one capsule for the current query.

        ``query_embedding`` is a feature-hashed chunk vector (``embedding_dim``), built as
        ``embed_tokens(tokenizer.encode(text))``; it is never the text embedder vector (the
        two spaces are never compared). Works unchanged under ``embed_backend="fastembed"``
        and under an opt-in real tokenizer (chunk ANN stays hash-space).

        1. Chunk ANN restricted to this capsule: top-k chunks with score >= ``slice_min_score``
           (each selected chunk becomes its own slice, best match first).
        2. If no chunk passes the threshold: trailing window fallback.

        TODO(Post-prototype): query-aware chunk granularity (the chunk is the coarsest unit here).
        """
        if record.token_count <= 0:
            return []
        hits = self._repository.find_similar_chunks(
            query_embedding,
            self._settings.slice_top_k,
            capsule_id=record.capsule_id,
            min_score=self._settings.slice_min_score,
        )
        if hits:
            return [
                _SlicePlan(
                    token_range=hit.token_range,
                    selection=SliceSelection.ANN_CHUNK,
                    reason=SLICE_REASON_ANN,
                    score=hit.score,
                    chunk_id=hit.chunk_id,
                )
                for hit in hits
            ]
        fallback_range = self._fallback_range(record.token_count)
        if fallback_range is None:
            return []
        return [
            _SlicePlan(
                token_range=fallback_range,
                selection=SliceSelection.FALLBACK_TAIL,
                reason=SLICE_REASON_FALLBACK,
            )
        ]

    def _load_slice(
        self,
        record: CapsuleRow,
        plan: _SlicePlan,
        router_score: float,
        *,
        prefetched_capsule: Capsule | None = None,
        table: tuple[ChunkEntry, ...] | None = None,
    ) -> SlicePayload:
        """Cache miss path: pread of only the slice chunks (or RAM on a prefetch hit).

        Without a prefetched capsule the demand paging is emulated: the (fake) prefill is
        logged and only the chunks overlapping the slice are read (``pread``). With a
        prefetched capsule the tokens come from the unpacked capsule already in RAM.
        TODO(Post-prototype): replace the mock prefill with real KV prefill and slice extraction.
        """
        slice_range = plan.token_range
        collected: list[int] = []
        if prefetched_capsule is not None:
            for chunk in prefetched_capsule.chunks:
                overlap = chunk.token_range.intersection(slice_range)
                if overlap is None:
                    continue
                lo = overlap.start - chunk.token_range.start
                hi = overlap.end - chunk.token_range.start
                collected.extend(chunk.tokens[lo:hi])
            self._logger.info(
                "slice_from_prefetch",
                capsule_id=str(record.capsule_id),
                token_count=record.token_count,
                slice_range=[slice_range.start, slice_range.end],
                selection=plan.selection.value,
            )
        else:
            path = record.file_path
            if path is None:
                raise FileNotFoundError(
                    f"capsule {record.capsule_id} has no file_path in the index"
                )
            # "Demand paging": in a real system the whole capsule is prefilled here. In
            # Phase 1+ prefill is emulated: we only log it and read the chunks overlapping
            # the slice.
            self._logger.info(
                "mock_prefill",
                capsule_id=str(record.capsule_id),
                token_count=record.token_count,
                slice_range=[slice_range.start, slice_range.end],
                selection=plan.selection.value,
                path=path.name,
            )
            entries = table if table is not None else self._reader.read_chunk_table(path)
            for entry in entries:
                overlap = entry.token_range.intersection(slice_range)
                if overlap is None:
                    continue
                tokens = self._reader.read_chunk_tokens(path, entry.chunk_id)
                lo = overlap.start - entry.token_range.start
                hi = overlap.end - entry.token_range.start
                collected.extend(tokens[lo:hi])
        if len(collected) != slice_range.length:
            raise CorruptDataError(
                f"capsule {record.capsule_id}: index token_count {record.token_count} does "
                f"not match the capsule file (got {len(collected)} slice tokens)"
            )
        return SlicePayload(
            tokens=tuple(collected),
            source_capsule_id=record.capsule_id,
            slice_range=(slice_range.start, slice_range.end),
            reason=plan.reason,
            attention_ema=plan.score if plan.score is not None else router_score,
            metadata={"selection": plan.selection.value, "chunk_id": plan.chunk_id},
        )

    # --- KV checkpoints + prefetch cache (Phase 4) -------------------------------------

    def _consume_prefetched(
        self, capsule_id: UUID, telemetry: _TurnTelemetry
    ) -> PrefetchedEntry | None:
        """Take a prefetched entry out of the PrefetchCache (a hit is consumed once)."""
        entry = self._prefetch_cache.get(capsule_id)
        if entry is None:
            return None
        self._prefetch_cache.invalidate(capsule_id)
        telemetry.prefetch_hit = True
        self._logger.info(
            "prefetch_consumed",
            capsule_id=str(capsule_id),
            capsule=entry.capsule is not None,
            kv_chunks=[checkpoint.chunk_id for checkpoint in entry.kv_checkpoints],
            size_bytes=entry.size_bytes,
            prefetch_entries=len(self._prefetch_cache),
        )
        return entry

    def _real_kv_provider(self) -> RealKvPrefixProvider | None:
        """The llama_cpp backend when real KV state is enabled and the bank supports v2."""
        if not self._real_kv_enabled:
            return None
        backend = self._llm_backend
        if isinstance(backend, RealKvPrefixProvider) and isinstance(
            self._kv_checkpoint_bank, RealKvCheckpointLoader
        ):
            return backend
        return None

    def _demand_load_kv(
        self,
        record: CapsuleRow,
        plans: Sequence[_SlicePlan],
        prefetched_capsule: Capsule | None,
        prefetched_kv: dict[int, KvCheckpoint],
        telemetry: _TurnTelemetry,
        *,
        now: datetime,
        table: tuple[ChunkEntry, ...] | None = None,
        real_prefix_text: str | None = None,
    ) -> None:
        """Acquire KV checkpoints for every chunk whose tokens the slices will read.

        Per overlapping chunk (in chunk order):
        1. the prefetched entry carries the unpacked checkpoint -> use it (no pread);
        2. index link exists -> KvCheckpointBank.load (pread of the .kvpt artifact); a
           lost/corrupt artifact raises a bank/format error -> warning + step 3;
        3. fake prefill -> KvCheckpointBank.create (writes .kvpt + updates the index).

        post-prototype (``2.0.0.dev0``): when ``kv_real_state=True`` with
        ``llm_backend="llama_cpp"``, steps 2-3 use KVPT v2 real-state checkpoints
        instead: a compatible same-prefix artifact is loaded into the backend; an absent
        or incompatible artifact triggers a real prefill (capture prefix state -> v2
        create). Any incompatibility or failure logs a warning and falls back to the
        fake path below, so the default (``kv_real_state=False``) is unchanged.
        No-op when the bank is disabled (kv_checkpoints_enabled=False / None).
        """
        bank = self._kv_checkpoint_bank
        if bank is None:
            return
        overlapping = self._overlapping_chunks(record, plans, prefetched_capsule, table)
        provider = self._real_kv_provider()
        real_bank = (
            bank
            if provider is not None
            and real_prefix_text
            and isinstance(bank, RealKvCheckpointLoader)
            else None
        )
        real_prefix_tokens: tuple[int, ...] | None = None
        if real_bank is not None and provider is not None and real_prefix_text:
            try:
                real_prefix_tokens = provider.tokenize_text(real_prefix_text)
            except (LLMUnavailableError, ValueError, OSError) as exc:
                self._logger.warning(
                    "kv_real_state_tokenize_failed",
                    capsule_id=str(record.capsule_id),
                    error=str(exc),
                )
        for chunk_id, token_range in overlapping:
            if (
                real_bank is not None
                and provider is not None
                and real_prefix_text
                and real_prefix_tokens is not None
            ):
                if real_bank.exists(record.capsule_id, chunk_id):
                    try:
                        state_checkpoint: KvCheckpointState = real_bank.load_real_state(
                            record.capsule_id,
                            chunk_id,
                            provider=provider,
                            prefix_tokens=real_prefix_tokens,
                        )
                        provider.load_state(state_checkpoint.state)
                    except (
                        KVCheckpointIncompatibleError,
                        KvCheckpointBankError,
                        FormatError,
                        OSError,
                        LLMUnavailableError,
                        ValueError,
                    ) as exc:
                        self._logger.warning(
                            "kv_real_state_load_failed",
                            capsule_id=str(record.capsule_id),
                            chunk_id=chunk_id,
                            error=str(exc),
                        )
                    else:
                        telemetry.kv_checkpoint_used = True
                        self._logger.info(
                            "kv_real_state_loaded",
                            capsule_id=str(record.capsule_id),
                            chunk_id=chunk_id,
                            checkpoint_id=str(state_checkpoint.checkpoint_id),
                            prefix_token_count=state_checkpoint.meta.prefix_token_count,
                        )
                        continue
                try:
                    state_bytes, prefix_tokens = provider.capture_prefix_state(
                        real_prefix_text
                    )
                    created_state = real_bank.create_real_state(
                        record.capsule_id,
                        chunk_id,
                        token_range,
                        provider=provider,
                        state=state_bytes,
                        prefix_tokens=prefix_tokens,
                        now=now,
                    )
                except (
                    KVCheckpointIncompatibleError,
                    KvCheckpointBankError,
                    FormatError,
                    OSError,
                    LLMUnavailableError,
                    ValueError,
                ) as exc:
                    self._logger.warning(
                        "kv_real_prefill_failed",
                        capsule_id=str(record.capsule_id),
                        chunk_id=chunk_id,
                        error=str(exc),
                    )
                else:
                    telemetry.kv_checkpoint_created = True
                    self._logger.info(
                        "kv_real_state_created",
                        capsule_id=str(record.capsule_id),
                        chunk_id=chunk_id,
                        checkpoint_id=str(created_state.checkpoint_id),
                        prefix_token_count=created_state.meta.prefix_token_count,
                    )
                    continue
            if chunk_id in prefetched_kv:
                telemetry.kv_checkpoint_used = True
                self._logger.info(
                    "kv_checkpoint_from_prefetch",
                    capsule_id=str(record.capsule_id),
                    chunk_id=chunk_id,
                    tokens=token_range.length,
                )
                continue
            if bank.exists(record.capsule_id, chunk_id):
                try:
                    bank.load(record.capsule_id, chunk_id)
                except (KvCheckpointBankError, FormatError, OSError) as exc:
                    self._logger.warning(
                        "kv_checkpoint_load_failed",
                        capsule_id=str(record.capsule_id),
                        chunk_id=chunk_id,
                        error=str(exc),
                    )
                else:
                    telemetry.kv_checkpoint_used = True
                    continue
            self._logger.info(
                "kv_prefill",
                capsule_id=str(record.capsule_id),
                chunk_id=chunk_id,
                tokens=token_range.length,
                token_range=[token_range.start, token_range.end],
            )
            try:
                bank.create(record.capsule_id, chunk_id, token_range, now=now)
            except (KvCheckpointBankError, FormatError, OSError) as exc:
                self._logger.warning(
                    "kv_checkpoint_create_failed",
                    capsule_id=str(record.capsule_id),
                    chunk_id=chunk_id,
                    error=str(exc),
                )
                continue
            telemetry.kv_checkpoint_created = True

    def _read_chunk_table(self, record: CapsuleRow) -> tuple[ChunkEntry, ...] | None:
        """Chunk table of the capsule file; None if unavailable (non-fatal for KV)."""
        path = record.file_path
        if path is None:
            return None
        try:
            return self._reader.read_chunk_table(path)
        except OSError as exc:
            self._logger.warning(
                "kv_chunk_table_unavailable",
                capsule_id=str(record.capsule_id),
                error=str(exc),
            )
            return None

    def _overlapping_chunks(
        self,
        record: CapsuleRow,
        plans: Sequence[_SlicePlan],
        prefetched_capsule: Capsule | None,
        table: tuple[ChunkEntry, ...] | None = None,
    ) -> list[tuple[int, TokenRange]]:
        """Chunks of the capsule whose tokens are actually read by the planned slices."""
        if prefetched_capsule is not None:
            chunk_ranges = [
                (chunk.chunk_id, chunk.token_range) for chunk in prefetched_capsule.chunks
            ]
        elif table is not None:
            chunk_ranges = [(entry.chunk_id, entry.token_range) for entry in table]
        else:
            return []
        slice_ranges = [plan.token_range for plan in plans]
        overlapping: list[tuple[int, TokenRange]] = []
        for chunk_id, token_range in chunk_ranges:
            if any(
                token_range.intersection(slice_range) is not None
                for slice_range in slice_ranges
            ):
                overlapping.append((chunk_id, token_range))
        return overlapping

    # --- cache pinning ---------------------------------------------------------------------

    def _sync_pins(self) -> None:
        """Pin slices referenced by buffer segments; unpin everything else."""
        active: set[SliceKey] = set()
        for segment in self._buffer.segments:
            provenance = segment.provenance
            if segment.kind is SegmentKind.SLICE and provenance is not None:
                active.add(
                    (
                        provenance.source_capsule_id,
                        (provenance.slice_range.start, provenance.slice_range.end),
                    )
                )
        for key in self._cache:
            entry = self._cache.peek(key)
            if entry is None:  # pragma: no cover - key came from the cache itself
                continue
            if key in active:
                if not entry.pinned:
                    self._cache.pin(key)
            elif entry.pinned:
                self._cache.unpin(key)

    # --- prefetch --------------------------------------------------------------------------

    def _prefetch_candidates(
        self, telemetry: _TurnTelemetry
    ) -> tuple[list[UUID], int]:
        """Candidates for the next turn: SEQ_NEXT (1) first, then SEMANTIC_KNN top-k.

        Anchors are the capsules touched (demand-loaded) this turn; anchors are never
        filtered by outcome (a failed capsule can still anchor prefetch for its
        neighbours). Empty ``prefetch_skip_outcomes`` (default) keeps every non-archived,
        existing target (Phase 4 behavior: fresh draft capsules are useful targets).
        Phase 5: candidate *targets* whose current outcome is listed in
        ``prefetch_skip_outcomes`` are skipped after the archived/missing check and before
        the KNN ``top_k`` count is filled (so fewer than top-k usable hits are not
        wasted). SEMANTIC_KNN uses the existing edges' cosine weight
        (>= prefetch_min_score); no fresh ANN search when there are no edges.

        Returns ``(candidates, skipped_by_outcome)`` where ``skipped_by_outcome`` is the
        number of distinct targets skipped by the outcome filter.
        """
        min_score = self._settings.prefetch_min_score
        knn_top = self._settings.prefetch_semantic_top_k
        skip_outcomes = frozenset(self._settings.prefetch_skip_outcomes)
        seq_candidates: dict[UUID, None] = {}
        knn_candidates: dict[UUID, None] = {}
        skipped_by_outcome: set[UUID] = set()
        seen_anchors: set[UUID] = set()
        for record in telemetry.touched:
            anchor = record.capsule_id
            if anchor in seen_anchors:
                continue
            seen_anchors.add(anchor)
            for neighbor in self._repository.neighbors(anchor, EdgeKind.SEQ_NEXT, limit=1):
                target = self._repository.get_capsule(neighbor)
                if target is None or target.content_status is ContentStatus.ARCHIVED:
                    continue
                if target.outcome.value in skip_outcomes:
                    skipped_by_outcome.add(neighbor)
                    continue
                seq_candidates.setdefault(neighbor, None)
            knn_edges = [
                edge
                for edge in self._repository.list_edges(
                    src_id=str(anchor), kind=EdgeKind.SEMANTIC_KNN
                )
                if edge.dst_type is NodeType.CAPSULE
                and edge.weight is not None
                and edge.weight >= min_score
            ]
            knn_edges.sort(
                key=lambda item: (-(item.weight or 0.0), item.dst_id, item.ordinal)
            )
            added = 0
            for edge in knn_edges:
                if added >= knn_top:
                    break
                try:
                    neighbor = UUID(edge.dst_id)
                except ValueError:  # pragma: no cover - capsule node ids are UUIDs
                    continue
                target = self._repository.get_capsule(neighbor)
                if target is None or target.content_status is ContentStatus.ARCHIVED:
                    continue
                if target.outcome.value in skip_outcomes:
                    skipped_by_outcome.add(neighbor)
                    continue
                knn_candidates.setdefault(neighbor, None)
                added += 1
        ordered = list(seq_candidates)
        for neighbor in knn_candidates:
            if neighbor not in seq_candidates:
                ordered.append(neighbor)
        return ordered, len(skipped_by_outcome)

    def _schedule_prefetch(self, telemetry: _TurnTelemetry) -> None:
        """Schedule background prefetch after the turn (no-op without a prefetcher)."""
        prefetcher = self._prefetcher
        if prefetcher is None:
            return
        candidates, skipped_by_outcome = self._prefetch_candidates(telemetry)
        if not candidates:
            if skipped_by_outcome:
                self._logger.info(
                    "prefetch_requested",
                    candidates=0,
                    scheduled=[],
                    skipped_by_outcome=skipped_by_outcome,
                )
            return
        scheduled = prefetcher.schedule(candidates)
        for capsule_id in scheduled:
            if capsule_id not in telemetry.prefetched:
                telemetry.prefetched.append(capsule_id)
        self._logger.info(
            "prefetch_requested",
            candidates=len(candidates),
            scheduled=[str(item) for item in scheduled],
            skipped_by_outcome=skipped_by_outcome,
        )

    # --- rotation --------------------------------------------------------------------------

    def _rotate(
        self,
        now: datetime,
        group_entry_id: str | None,
        *,
        adapter_ids: tuple[str, ...] = (),
        agent_id: str | None = None,
        llm_model: str | None = None,
    ) -> _RotationInfo | None:
        """Turn the buffer content into a new draft capsule and persist it atomically.

        The capsule gets ``nsi_version = current NSI version`` and an ``IN_GROUP`` edge to
        ``group_entry_id`` (already resolved to an active entry) or to the default ``misc``.

        TODO(Post-prototype): capsule boundary detector. For now the only boundary rule is the
        plain token threshold of :class:`SlidingBuffer` (rotate when the buffer reaches
        ``buffer_max_tokens``); the last turn is kept as the seed of the next buffer.
        """
        if not self._buffer.snapshot():
            return None
        capsule_id = uuid7(timestamp_ms=int(now.timestamp() * 1000))
        result = self._buffer.rotate(capsule_id)
        if not result.rotated:
            return None

        chunks = tuple(
            Chunk(chunk_id=index, token_range=rng, tokens=segment.tokens)
            for index, (segment, rng) in enumerate(
                zip(result.rotated, result.rotated_ranges, strict=True)
            )
        )
        provenance_edges: list[ProvenanceEdge] = []
        seen: set[tuple[UUID, int, int, str]] = set()
        for segment in result.rotated:
            provenance = segment.provenance
            if provenance is None:
                continue
            marker = (
                provenance.source_capsule_id,
                provenance.slice_range.start,
                provenance.slice_range.end,
                provenance.reason,
            )
            if marker in seen:
                continue
            seen.add(marker)
            provenance_edges.append(
                ProvenanceEdge(
                    source_capsule_id=provenance.source_capsule_id,
                    slice_range=provenance.slice_range,
                    reason=provenance.reason,
                )
            )

        query = next(
            (s.text for s in reversed(result.rotated) if s.kind is SegmentKind.USER), ""
        )
        answer = next(
            (s.text for s in reversed(result.rotated) if s.kind is SegmentKind.ANSWER), ""
        )
        payload = CapsulePayload(query=query, trace=tuple(self._pending_trace), answer=answer)
        seq = self._repository.next_seq(self._session_id)
        nsi_version = self._repository.nsi_current_version()
        capsule = Capsule(
            capsule_id=capsule_id,
            timestamp=now,
            session_id=self._session_id,
            seq=seq,
            tokenizer_id=self._meta_tokenizer_id(),
            model_id=self._settings.model_id,
            nsi_version=nsi_version,
            payload=payload,
            chunks=chunks,
            outcome=Outcome.DRAFT,
            content_status=ContentStatus.ACTIVE,
            summary=query,
            provenance_edges=tuple(provenance_edges),
            adapter_ids=adapter_ids,
            agent_id=agent_id,
            llm_model=llm_model,
            tokenizer_backend=self._meta_tokenizer_backend(),
        )
        path = self._settings.capsules_dir / f"{capsule_id}.capsule"
        self._writer.write(capsule, path)
        try:
            self._repository.create_capsule(capsule, file_path=path, group_id=group_entry_id)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        group_entry_id = self._repository.capsule_group_entry_id(capsule_id) or ""
        self._tracker.register_draft(capsule_id, created_at=now)
        self._logger.info(
            "capsule_created",
            capsule_id=str(capsule_id),
            seq=seq,
            tokens=capsule.token_count,
            outcome=Outcome.DRAFT.value,
            retention=result.retention.value,
            provenance_edges=len(provenance_edges),
            nsi_version=nsi_version,
            group_entry_id=group_entry_id,
            adapter_ids=list(adapter_ids),
            agent_id=agent_id,
            llm_backend=self._llm_backend.backend_name,
            llm_model=llm_model,
            path=path.name,
        )
        return _RotationInfo(
            capsule_id=capsule_id,
            tokens=result.rotated_tokens,
            retention=result.retention,
            group_entry_id=group_entry_id,
            nsi_version=nsi_version,
        )

    # --- adapters (fake application in Phase 3) ---------------------------------------------

    def _apply_adapters(self, routing: AdapterRouting, *, now: datetime) -> list[TraceEvent]:
        """Fake-apply the routed LoRA stack: log the order and record access.

        TODO(Post-prototype): real composition ``W + sum_i (alpha_i / rank_i) * B_i A_i`` on the
        model weights; in Phase 3-5 the answer is produced by FakeEncoder independently of
        the adapters and only the fact/order of application is observable (logs, trace,
        ``TurnOutput.applied_adapters``, capsule meta).
        """
        events: list[TraceEvent] = []
        for order, adapter in enumerate(routing.adapters):
            self._repository.record_adapter_access(adapter.adapter_id, now=now)
            self._logger.info(
                "adapter_applied",
                adapter_id=str(adapter.adapter_id),
                name=adapter.name,
                order=order,
                source=routing.source,
                agent_id=routing.agent_id,
                rank=adapter.rank,
                alpha=adapter.alpha,
                scaling=adapter.scaling,
                target_modules=list(adapter.target_modules),
                composition="fake",
            )
            events.append(
                TraceEvent(
                    kind="adapter_applied",
                    content=json.dumps(
                        {
                            "adapter_id": str(adapter.adapter_id),
                            "name": adapter.name,
                            "order": order,
                            "source": routing.source,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                )
            )
        return events

    # --- outcome persistence ---------------------------------------------------------------

    def _apply_transitions(
        self, transitions: Sequence[OutcomeTransition]
    ) -> list[OutcomeTransition]:
        applied: list[OutcomeTransition] = []
        for transition in transitions:
            persisted = self._repository.update_outcome(transition.capsule_id, transition.outcome)
            self._logger.info(
                "outcome_finalized",
                capsule_id=str(transition.capsule_id),
                outcome=transition.outcome.value,
                reason=transition.reason,
                persisted=persisted,
            )
            applied.append(transition)
        return applied
