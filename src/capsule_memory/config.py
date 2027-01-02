"""Application settings, loaded from environment (prefix ``CAPSULE_MEMORY_``) or ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from capsule_memory.core.adapter import AdapterDtype
from capsule_memory.core.kv_checkpoint import KvCheckpointDtype
from capsule_memory.core.llm import OPENCODE_GO_BASE_URL
from capsule_memory.core.status import Outcome

# Allowed values of Settings.prefetch_skip_outcomes (Phase 5).
SKIPPABLE_OUTCOMES: frozenset[str] = frozenset(outcome.value for outcome in Outcome)

# Heuristic keyword defaults (fast first path and fallback of the Phase 6 outcome detector;
# anchor-based semantic fallback lives in runtime/outcome_detector.py).
# TODO(Post-prototype): richer LLM judgment beyond keyword/anchor phrase matching.
DEFAULT_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "да",
    "верно",
    "правильно",
    "спасибо",
    "точно",
    "согласен",
    "yes",
    "correct",
    "thanks",
)
DEFAULT_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "нет",
    "неверно",
    "неправильно",
    "переделай",
    "исправь",
    "не то",
    "ошибка",
    "wrong",
    "redo",
    "fix",
)

# 0.8.0: semantic outcome requires the winning side to lead by at least this cosine margin.
DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN: float = 0.05


class Settings(BaseSettings):
    """Flat settings object for the whole prototype."""

    model_config = SettingsConfigDict(env_prefix="CAPSULE_MEMORY_", env_file=".env", extra="ignore")

    # --- storage -------------------------------------------------------------------------
    data_dir: Path = Path("data")
    # ``None`` means "no trained dictionary": capsules are written with comp_id=0x02.
    # A configured but missing path is a hard error (no silent degradation).
    zstd_dict_path: Path | None = Path("tests/fixtures/zstd.dict")
    zstd_level: int = Field(default=3, ge=1, le=22)

    # --- mock model / encoder ------------------------------------------------------------
    model_id: str = "fake-llm-v1"
    tokenizer_id: str = "fake-tokenizer-v1"
    # Post-prototype (#16): opt-in real tokenizer for encode/decode/answer_tokens and
    # capsule META (tokenizer_id/tokenizer_backend). Default "hash" keeps the old
    # deterministic behavior; chunk embeddings/ANN always stay feature-hashed.
    tokenizer_backend: Literal["hash", "llama_cpp", "transformers"] = "hash"
    tokenizer_model: str | None = None
    # Post-prototype (#14): opt-in real attention provider for attention_ema. Default
    # "proxy" keeps the deterministic access proxy; real local attention requires
    # tokenizer_backend="transformers" with the same model id in tokenizer_model.
    attention_backend: Literal["proxy", "transformers", "llama_cpp"] = "proxy"
    attention_model: str | None = None
    nsi_version: str = "nsi-0.1"
    vocab_size: int = Field(default=32_000, gt=0)
    embedding_dim: int = Field(default=64, gt=0)
    # Phase 5: text embedder (capsules, queries, adapters). "hash" = feature hashing
    # (embedding_dim); "fastembed" = real model via the optional fastembed extra (dim is
    # taken from the model). Chunk/slice embeddings always stay on hash (embedding_dim).
    embed_backend: Literal["hash", "fastembed"] = "hash"
    fastembed_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)

    # --- 0.11.0: opt-in real local LLM for answer generation -----------------------------
    # Default remains "fake" (FakeLLMBackend = deterministic Phase 1-6 behavior). Ollama and
    # the opt-in OpenCode Go OpenAI-compatible gateway are zero-dependency HTTP backends;
    # llama_cpp is an optional in-process GGUF backend; hash tokens for chunks/ANN are never
    # changed. OPENCODE_API_KEY is read from env only.
    llm_backend: Literal["fake", "ollama", "llama_cpp", "opencode_go"] = "fake"
    llm_model_path: Path | None = None
    llm_n_gpu_layers: int = Field(default=0, ge=-1)
    llm_model: str = Field(default="qwen2.5:1.5b-instruct", min_length=1)
    llm_base_url: str = Field(default="http://localhost:11434", min_length=1)
    # Separate from llm_base_url so the existing Ollama default stays backward compatible.
    llm_opencode_base_url: str = Field(default=OPENCODE_GO_BASE_URL, min_length=1)
    llm_n_ctx: int = Field(default=4096, ge=1)
    llm_max_tokens: int = Field(default=512, ge=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # --- router / ANN index --------------------------------------------------------------
    ann_backend: Literal["hnswlib", "faiss", "brute"] = "faiss"
    ann_max_elements: int = Field(default=10_000, gt=0)
    ann_ef_construction: int = Field(default=200, gt=0)
    ann_m: int = Field(default=16, gt=0)
    ann_ef_search: int = Field(default=50, gt=0)
    router_top_k: int = Field(default=3, ge=1)
    semantic_knn_k: int = Field(default=6, ge=1, le=6)
    # 1.1.0: opt-in outcome-aware routing (issue #28). Default False preserves the historical
    # routing: failed capsules can be routed; confirmed/inferred get no tie-break priority.
    outcome_aware_routing: bool = False
    # 1.1.0: opt-in provenance/NSI/dangling status warnings in real-LLM context (issue #29).
    # Default False keeps the historical prompt byte-for-byte identical (fake is unchanged).
    include_provenance_in_context: bool = False

    # --- slices / sliding buffer ---------------------------------------------------------
    # Semantic slice selection: chunk-ANN top-k with a minimum cosine score, falling back
    # to the capsule's trailing window when no chunk passes the threshold.
    slice_top_k: int = Field(default=3, ge=1)
    slice_min_score: float = Field(default=0.5, ge=-1.0, le=1.0)
    slice_fallback_tokens: int = Field(default=512, ge=1)
    buffer_max_tokens: int = Field(default=256, ge=1)

    # --- GC / NSI ------------------------------------------------------------------------
    stale_after_days: float = Field(default=30.0, gt=0.0)
    nsi_seed_path: Path = Path("config/nsi_seed.yaml")

    # --- LoRA adapter bank (Phase 3) -----------------------------------------------------
    # Defaults for new adapters; every field can be overridden per adapter (CLI/seed).
    adapter_rank: int = Field(default=8, ge=1)
    adapter_alpha: float = Field(default=8.0, gt=0.0)
    adapter_d_model: int = Field(default=64, ge=1)
    adapter_target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    adapter_dtype: AdapterDtype = AdapterDtype.FLOAT32
    adapter_cache_max_adapters: int = Field(default=32, ge=1)
    adapter_seed_path: Path = Path("config/adapter_seed.yaml")
    # Phase 4: GC TTL for adapters is independent of capsules (defaults match).
    adapter_stale_after_days: float = Field(default=30.0, gt=0.0)
    # Phase 5: semantic adapter routing (used when neither adapter_ids nor agent_id is set).
    adapter_router_top_k: int = Field(default=2, ge=1)
    adapter_router_min_score: float = Field(default=0.5, ge=-1.0, le=1.0)

    # --- KV checkpoints (Phase 4) --------------------------------------------------------
    # Fake layer values; the shape (layers × tokens × d_kv) is stored in the .kvpt meta.
    kv_checkpoints_enabled: bool = True
    kv_d_kv: int = Field(default=64, ge=1)
    kv_n_layers: int = Field(default=2, ge=1)
    kv_n_heads: int = Field(default=4, ge=1)
    kv_dtype: KvCheckpointDtype = KvCheckpointDtype.FLOAT32
    # post-prototype (2.0.0.dev0): opt-in real KV state checkpoints (KVPT v2, same-prefix)
    # for the local llama_cpp backend; default False keeps fake KV and demo numbers intact.
    kv_real_state: bool = False

    # --- slice cache / watermarks --------------------------------------------------------
    cache_capacity_bytes: int = Field(default=1_000_000, gt=0)
    cache_high_watermark: float = Field(default=0.9, gt=0.0, le=1.0)
    cache_low_watermark: float = Field(default=0.7, gt=0.0, le=1.0)
    eviction_w_recency: float = Field(default=0.4, ge=0.0)
    eviction_w_access: float = Field(default=0.3, ge=0.0)
    eviction_w_attn: float = Field(default=0.3, ge=0.0)
    eviction_tau_seconds: float = Field(default=3600.0, gt=0.0)
    attention_ema_alpha: float = Field(default=0.3, gt=0.0, le=1.0)

    # --- outcome observation window ------------------------------------------------------
    outcome_window_turns: int = Field(default=3, ge=1)
    outcome_window_seconds: float = Field(default=300.0, gt=0.0)
    outcome_positive_keywords: tuple[str, ...] = DEFAULT_POSITIVE_KEYWORDS
    outcome_negative_keywords: tuple[str, ...] = DEFAULT_NEGATIVE_KEYWORDS
    # Phase 6: semantic outcome detector anchors (YAML; missing file -> heuristic only)
    # and the default min_score / min_margin used when the YAML does not specify them.
    outcome_anchors_path: Path = Path("config/outcome_anchors.yaml")
    outcome_semantic_min_score: float = Field(default=0.55, ge=-1.0, le=1.0)
    outcome_semantic_min_margin: float = Field(
        default=DEFAULT_OUTCOME_SEMANTIC_MIN_MARGIN, ge=0.0
    )

    # --- prefetch + prefetch cache (Phase 4: real background pread/decompression) --------
    prefetch_enabled: bool = True
    prefetch_queue_size: int = Field(default=128, ge=1)
    # SEMANTIC_KNN neighbours with edge weight >= this threshold are prefetch candidates.
    prefetch_min_score: float = Field(default=0.5, ge=-1.0, le=1.0)
    prefetch_semantic_top_k: int = Field(default=2, ge=1)
    # Separate from SliceCache: LRU of unpacked capsules / KV checkpoints in RAM (256 MiB).
    prefetch_cache_max_bytes: int = Field(default=256 * 1024 * 1024, ge=1)
    # Phase 5: prefetch candidates whose current outcome is listed here are skipped.
    # Empty (default) = no outcome filter (Phase 4 behavior: every non-archived candidate).
    # E.g. ("failed", "unknown") restores the Phase 1 spirit while drafts are still prefetched.
    prefetch_skip_outcomes: tuple[str, ...] = ()

    # --- logging -------------------------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("zstd_dict_path", mode="before")
    @classmethod
    def _empty_dict_path_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("tokenizer_model")
    @classmethod
    def _valid_tokenizer_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("tokenizer_model must be a non-empty string or null")
        return stripped

    @field_validator("attention_model")
    @classmethod
    def _valid_attention_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("attention_model must be a non-empty string or null")
        return stripped

    @field_validator("llm_model")
    @classmethod
    def _non_blank_llm_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("llm_model must not be blank")
        return stripped

    @field_validator("llm_base_url")
    @classmethod
    def _valid_llm_base_url(cls, value: str) -> str:
        stripped = value.strip()
        parsed = urlparse(stripped)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("llm_base_url must be an http(s) URL")
        return stripped

    @field_validator("llm_opencode_base_url")
    @classmethod
    def _valid_llm_opencode_base_url(cls, value: str) -> str:
        stripped = value.strip().rstrip("/")
        parsed = urlparse(stripped)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("llm_opencode_base_url must be an http(s) URL")
        return stripped

    @field_validator("outcome_positive_keywords", "outcome_negative_keywords")
    @classmethod
    def _no_empty_keywords(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(keyword for keyword in value if keyword.strip())
        if not cleaned:
            raise ValueError("keyword list must contain at least one non-empty keyword")
        return cleaned

    @field_validator("adapter_target_modules")
    @classmethod
    def _valid_target_modules(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not item.strip() for item in value):
            raise ValueError("adapter_target_modules must contain non-empty module names")
        if len(set(value)) != len(value):
            raise ValueError("adapter_target_modules must not contain duplicates")
        return value

    @field_validator("prefetch_skip_outcomes")
    @classmethod
    def _valid_prefetch_skip_outcomes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [item for item in value if item not in SKIPPABLE_OUTCOMES]
        if unknown:
            raise ValueError(
                f"prefetch_skip_outcomes contains unknown outcome(s) {unknown}; "
                f"allowed values: {sorted(SKIPPABLE_OUTCOMES)}"
            )
        return tuple(dict.fromkeys(value))  # dedupe, keep the order

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if not self.cache_low_watermark < self.cache_high_watermark:
            raise ValueError("cache_low_watermark must be strictly less than cache_high_watermark")
        if self.eviction_w_recency + self.eviction_w_access + self.eviction_w_attn <= 0:
            raise ValueError("at least one eviction weight must be positive")
        return self

    @property
    def capsules_dir(self) -> Path:
        """Directory with capsule files."""
        return self.data_dir / "capsules"

    @property
    def index_db_path(self) -> Path:
        """Path to the SQLite index."""
        return self.data_dir / "index.db"

    @property
    def adapters_dir(self) -> Path:
        """Directory with adapter artifacts (``<adapter_id>.adpt``)."""
        return self.data_dir / "adapters"

    @property
    def kv_dir(self) -> Path:
        """Directory with KV checkpoint files (``<capsule_id>.<chunk_id>.kvpt``)."""
        return self.data_dir / "kv"
