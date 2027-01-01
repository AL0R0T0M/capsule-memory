"""Tests for Settings and logging configuration."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from capsule_memory.config import DEFAULT_NEGATIVE_KEYWORDS, DEFAULT_POSITIVE_KEYWORDS, Settings
from capsule_memory.core.adapter import AdapterDtype
from capsule_memory.core.kv_checkpoint import KvCheckpointDtype
from capsule_memory.logging import configure_logging, get_logger


def test_defaults_match_agreed_values(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert settings.zstd_dict_path == Path("tests/fixtures/zstd.dict")
    assert settings.cache_high_watermark == 0.9
    assert settings.cache_low_watermark == 0.7
    assert (settings.eviction_w_recency, settings.eviction_w_access, settings.eviction_w_attn) == (
        0.4,
        0.3,
        0.3,
    )
    assert settings.eviction_tau_seconds == 3600.0
    assert settings.attention_ema_alpha == 0.3
    assert settings.outcome_window_turns == 3
    assert settings.outcome_window_seconds == 300.0
    assert settings.semantic_knn_k == 6
    assert settings.vocab_size == 32_000
    # Phase 2 settings
    assert settings.slice_top_k == 3
    assert settings.slice_min_score == 0.5
    assert settings.slice_fallback_tokens == 512
    assert settings.stale_after_days == 30.0
    assert settings.nsi_seed_path == Path("config/nsi_seed.yaml")
    assert not hasattr(settings, "slice_max_tokens")
    # Phase 3 settings: LoRA adapter bank
    assert settings.adapter_rank == 8
    assert settings.adapter_alpha == 8.0
    assert settings.adapter_d_model == 64
    assert settings.adapter_target_modules == ("q_proj", "v_proj")
    assert settings.adapter_dtype is AdapterDtype.FLOAT32
    assert settings.adapter_cache_max_adapters == 32
    assert settings.adapter_seed_path == Path("config/adapter_seed.yaml")
    assert settings.adapters_dir == tmp_path / "adapters"
    # Phase 4 settings: KV checkpoints, prefetch, adapter GC TTL
    assert settings.kv_checkpoints_enabled is True
    assert settings.kv_d_kv == 64
    assert settings.kv_n_layers == 2
    assert settings.kv_n_heads == 4
    assert settings.kv_dtype is KvCheckpointDtype.FLOAT32
    assert settings.kv_real_state is False
    assert settings.kv_dir == tmp_path / "kv"
    assert settings.prefetch_enabled is True
    assert settings.prefetch_queue_size == 128
    assert settings.prefetch_min_score == 0.5
    assert settings.prefetch_semantic_top_k == 2
    assert settings.prefetch_cache_max_bytes == 256 * 1024 * 1024
    assert settings.adapter_stale_after_days == 30.0
    # Phase 5 settings: text embedder, semantic adapter routing, prefetch outcome filter
    assert settings.embed_backend == "hash"
    assert settings.fastembed_model == "BAAI/bge-small-en-v1.5"
    # 0.11.0: opt-in real local LLM (default fake keeps deterministic behavior)
    assert settings.llm_backend == "fake"
    assert settings.llm_model == "qwen2.5:1.5b-instruct"
    assert settings.llm_model_path is None
    assert settings.llm_n_gpu_layers == 0
    assert settings.llm_base_url == "http://localhost:11434"
    assert settings.llm_opencode_base_url == "https://opencode.ai/inference/go"
    assert settings.llm_n_ctx == 4096
    assert settings.llm_max_tokens == 512
    assert settings.llm_temperature == 0.0
    assert settings.llm_timeout_seconds == 60.0
    assert settings.adapter_router_top_k == 2
    assert settings.adapter_router_min_score == 0.5
    assert settings.prefetch_skip_outcomes == ()
    assert settings.outcome_aware_routing is False
    assert settings.include_provenance_in_context is False
    assert settings.outcome_positive_keywords == DEFAULT_POSITIVE_KEYWORDS
    assert settings.outcome_negative_keywords == DEFAULT_NEGATIVE_KEYWORDS
    assert settings.capsules_dir == tmp_path / "capsules"
    assert settings.index_db_path == tmp_path / "index.db"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cache_low_watermark": 0.9, "cache_high_watermark": 0.9}, "strictly less"),
        ({"cache_low_watermark": 0.95}, "strictly less"),
        ({"eviction_w_recency": 0.0, "eviction_w_access": 0.0, "eviction_w_attn": 0.0}, "weight"),
        ({"semantic_knn_k": 7}, "less than or equal to 6"),
        ({"outcome_window_turns": 0}, "greater than or equal to 1"),
        ({"cache_capacity_bytes": 0}, "greater than 0"),
        ({"outcome_positive_keywords": ("", "  ")}, "at least one non-empty keyword"),
        ({"zstd_level": 23}, "less than or equal to 22"),
        ({"slice_top_k": 0}, "greater than or equal to 1"),
        ({"slice_min_score": 1.5}, "less than or equal to 1"),
        ({"slice_fallback_tokens": 0}, "greater than or equal to 1"),
        ({"stale_after_days": 0.0}, "greater than 0"),
        ({"adapter_rank": 0}, "greater than or equal to 1"),
        ({"adapter_alpha": 0.0}, "greater than 0"),
        ({"adapter_d_model": 0}, "greater than or equal to 1"),
        ({"adapter_cache_max_adapters": 0}, "greater than or equal to 1"),
        ({"adapter_target_modules": ()}, "adapter_target_modules"),
        ({"adapter_target_modules": ("q_proj", "q_proj")}, "duplicates"),
        ({"adapter_target_modules": (" ",)}, "adapter_target_modules"),
        ({"adapter_dtype": "float64"}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"adapter_dtype": "int8"}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"adapter_dtype": ""}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"kv_d_kv": 0}, "greater than or equal to 1"),
        ({"kv_n_layers": 0}, "greater than or equal to 1"),
        ({"kv_n_heads": 0}, "greater than or equal to 1"),
        ({"kv_dtype": "float64"}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"kv_dtype": "int8"}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"kv_dtype": ""}, "Input should be 'float32', 'float16' or 'bfloat16'"),
        ({"prefetch_queue_size": 0}, "greater than or equal to 1"),
        ({"prefetch_min_score": 1.5}, "less than or equal to 1"),
        ({"prefetch_min_score": -1.5}, "greater than or equal to -1"),
        ({"prefetch_semantic_top_k": 0}, "greater than or equal to 1"),
        ({"prefetch_cache_max_bytes": 0}, "greater than or equal to 1"),
        ({"adapter_stale_after_days": 0.0}, "greater than 0"),
        ({"embed_backend": "openai"}, "Input should be 'hash' or 'fastembed'"),
        ({"fastembed_model": ""}, "at least 1 character"),
        (
            {"llm_backend": "openai"},
            "Input should be 'fake', 'ollama', 'llama_cpp' or 'opencode_go'",
        ),
        ({"llm_model": ""}, "at least 1 character"),
        ({"llm_model": "   "}, "must not be blank"),
        ({"llm_base_url": ""}, "at least 1 character"),
        ({"llm_base_url": "not-a-url"}, "must be an http\\(s\\) URL"),
        ({"llm_base_url": "ftp://localhost:11434"}, "must be an http\\(s\\) URL"),
        ({"llm_opencode_base_url": ""}, "at least 1 character"),
        ({"llm_opencode_base_url": "not-a-url"}, "must be an http\\(s\\) URL"),
        ({"llm_opencode_base_url": "ftp://opencode.ai/inference/go"}, "must be an http\\(s\\) URL"),
        ({"llm_n_ctx": 0}, "greater than or equal to 1"),
        ({"llm_n_gpu_layers": -2}, "greater than or equal to -1"),
        ({"llm_max_tokens": 0}, "greater than or equal to 1"),
        ({"llm_temperature": -0.1}, "greater than or equal to 0"),
        ({"llm_temperature": 2.1}, "less than or equal to 2"),
        ({"llm_timeout_seconds": 0.0}, "greater than 0"),
        ({"adapter_router_top_k": 0}, "greater than or equal to 1"),
        ({"adapter_router_min_score": 1.5}, "less than or equal to 1"),
        ({"adapter_router_min_score": -1.5}, "greater than or equal to -1"),
        ({"prefetch_skip_outcomes": ("failed", "bogus")}, "unknown outcome"),
        ({"prefetch_skip_outcomes": ("ok",)}, "unknown outcome"),
    ],
)
def test_validation_rejects_bad_settings(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, data_dir=tmp_path, **overrides)


def test_dtype_settings_accept_float16_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        adapter_dtype="float16",
        kv_dtype="float16",
    )
    assert settings.adapter_dtype is AdapterDtype.FLOAT16
    assert settings.kv_dtype is KvCheckpointDtype.FLOAT16
    defaults = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert defaults.adapter_dtype is AdapterDtype.FLOAT32
    assert defaults.kv_dtype is KvCheckpointDtype.FLOAT32
    monkeypatch.setenv("CAPSULE_MEMORY_ADAPTER_DTYPE", "float16")
    monkeypatch.setenv("CAPSULE_MEMORY_KV_DTYPE", "float32")
    env_settings = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env_settings.adapter_dtype is AdapterDtype.FLOAT16
    assert env_settings.kv_dtype is KvCheckpointDtype.FLOAT32


def test_llm_settings_accept_values_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        llm_backend="ollama",
        llm_model="qwen2.5:7b-instruct",
        llm_base_url="http://127.0.0.1:11434",
        llm_n_ctx=2048,
        llm_max_tokens=256,
        llm_temperature=0.7,
        llm_timeout_seconds=30.0,
    )
    assert direct.llm_backend == "ollama"
    assert direct.llm_model == "qwen2.5:7b-instruct"
    assert direct.llm_base_url == "http://127.0.0.1:11434"
    assert (direct.llm_n_ctx, direct.llm_max_tokens) == (2048, 256)
    assert (direct.llm_temperature, direct.llm_timeout_seconds) == (0.7, 30.0)

    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BACKEND", "ollama")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MODEL", "llama3.2:3b-instruct")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BASE_URL", "http://localhost:11435")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_N_CTX", "8192")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MAX_TOKENS", "128")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_TIMEOUT_SECONDS", "15")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.llm_backend == "ollama"
    assert env.llm_model == "llama3.2:3b-instruct"
    assert env.llm_base_url == "http://localhost:11435"
    assert (env.llm_n_ctx, env.llm_max_tokens) == (8192, 128)
    assert (env.llm_temperature, env.llm_timeout_seconds) == (0.5, 15.0)


def test_llama_cpp_settings_accept_values_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct_model = tmp_path / "direct.gguf"
    direct = Settings(  # type: ignore[call-arg]
        _env_file=None,
        data_dir=tmp_path,
        llm_backend="llama_cpp",
        llm_model_path=direct_model,
        llm_n_gpu_layers=-1,
    )
    assert direct.llm_backend == "llama_cpp"
    assert direct.llm_model_path == direct_model
    assert direct.llm_n_gpu_layers == -1
    assert direct.llm_model == "qwen2.5:1.5b-instruct"
    assert direct.llm_base_url == "http://localhost:11434"

    env_model = tmp_path / "env.gguf"
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BACKEND", "llama_cpp")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MODEL_PATH", str(env_model))
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_N_GPU_LAYERS", "12")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.llm_backend == "llama_cpp"
    assert env.llm_model_path == env_model
    assert env.llm_n_gpu_layers == 12


def test_opencode_llm_settings_accept_values_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        llm_backend="opencode_go",
        llm_model="deepseek-v4.1-flash",
        llm_opencode_base_url="https://opencode.ai/inference/go/",
        llm_max_tokens=256,
        llm_temperature=0.3,
        llm_timeout_seconds=45.0,
    )
    assert direct.llm_backend == "opencode_go"
    assert direct.llm_model == "deepseek-v4.1-flash"
    assert direct.llm_opencode_base_url == "https://opencode.ai/inference/go"
    assert direct.llm_base_url == "http://localhost:11434"
    assert (direct.llm_max_tokens, direct.llm_temperature, direct.llm_timeout_seconds) == (
        256,
        0.3,
        45.0,
    )

    monkeypatch.setenv("CAPSULE_MEMORY_LLM_BACKEND", "opencode_go")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setenv(
        "CAPSULE_MEMORY_LLM_OPENCODE_BASE_URL", "https://opencode.ai/inference/go"
    )
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_MAX_TOKENS", "128")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("CAPSULE_MEMORY_LLM_TIMEOUT_SECONDS", "20")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.llm_backend == "opencode_go"
    assert env.llm_model == "deepseek-v4.1-flash"
    assert env.llm_opencode_base_url == "https://opencode.ai/inference/go"
    assert (env.llm_max_tokens, env.llm_temperature, env.llm_timeout_seconds) == (
        128,
        0.5,
        20.0,
    )


def test_outcome_aware_routing_accepts_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert defaults.outcome_aware_routing is False
    monkeypatch.setenv("CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING", "true")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.outcome_aware_routing is True


def test_include_provenance_in_context_accepts_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert defaults.include_provenance_in_context is False
    monkeypatch.setenv("CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT", "true")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.include_provenance_in_context is True


def test_kv_real_state_accepts_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert defaults.kv_real_state is False
    monkeypatch.setenv("CAPSULE_MEMORY_KV_REAL_STATE", "true")
    env = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert env.kv_real_state is True


def test_prefetch_skip_outcomes_dedupes_and_keeps_order(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        prefetch_skip_outcomes=("failed", "unknown", "failed", "draft"),
    )
    assert settings.prefetch_skip_outcomes == ("failed", "unknown", "draft")
    all_outcomes = Settings(
        _env_file=None,
        data_dir=tmp_path,
        prefetch_skip_outcomes=("confirmed", "inferred", "unknown", "failed", "draft"),
    )
    assert all_outcomes.prefetch_skip_outcomes == (
        "confirmed",
        "inferred",
        "unknown",
        "failed",
        "draft",
    )


def test_empty_zstd_dict_path_becomes_none(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, zstd_dict_path="  ")
    assert settings.zstd_dict_path is None


def test_env_prefix_and_none_dict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_DATA_DIR", str(tmp_path / "envdata"))
    monkeypatch.setenv("CAPSULE_MEMORY_ZSTD_DICT_PATH", "")
    monkeypatch.setenv("CAPSULE_MEMORY_BUFFER_MAX_TOKENS", "77")
    settings = Settings(_env_file=None)
    assert settings.data_dir == tmp_path / "envdata"
    assert settings.zstd_dict_path is None
    assert settings.buffer_max_tokens == 77


def test_logging_console_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="DEBUG", json=False)
    get_logger("test").info("hello_console", answer=42)
    out = capsys.readouterr().out
    assert "hello_console" in out
    assert "answer=42" in out

    configure_logging(level="INFO", json=True)
    get_logger("test").warning("hello_json", value="x")
    out = capsys.readouterr().out
    assert '"event": "hello_json"' in out
    assert '"value": "x"' in out

    configure_logging(level="NOT-A-LEVEL")
    get_logger("test").debug("hidden")
    get_logger("test").info("visible")
    out = capsys.readouterr().out
    assert "visible" in out
    assert "hidden" not in out
