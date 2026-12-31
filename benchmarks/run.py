"""A (truncation) / B (RAG) / C (Capsule Memory) benchmark harness (issue #22).

The harness is intentionally self-contained in ``benchmarks/`` and reuses the public
Capsule Memory runtime for config C without changing ``src/``. All three configs call the
same ``LLMBackend`` with the same model and temperature; A and B call it directly, C calls it
through :class:`~capsule_memory.runtime.executor.TurnExecutor`.

Run::

    uv run python benchmarks/run.py --config A --out benchmarks/results/A.json
    uv run python benchmarks/run.py --config B --out benchmarks/results/B.json
    uv run python benchmarks/run.py --config C --out benchmarks/results/C.json

Token consumption is a *word-count estimate* of the exact prompt returned by
``build_llm_prompt(query, context)`` for all configs (the model tokenizer is not used). The
estimate is comparable across configs but is not an exact BPE token count. No retrieval
labels are present, so Recall@K / context precision are reported as ``not measured``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from capsule_memory.config import Settings
from capsule_memory.core.capsule import Capsule, CapsulePayload, uuid7
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    Embedder,
    FastEmbedder,
    HashEmbedder,
)
from capsule_memory.core.llm import LLMBackend, build_llm_prompt
from capsule_memory.core.status import Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import TurnExecutor, TurnInput
from capsule_memory.runtime.llm_ollama import OllamaBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_FILE = REPO_ROOT / "benchmarks" / "tasks" / "tasks.yaml"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_SEED = 0
DEFAULT_TRUNCATION_WORDS = 220
DEFAULT_RAG_CHUNK_CHARS = 400
DEFAULT_RAG_OVERLAP_CHARS = 80
DEFAULT_RAG_TOP_K = 3
DEFAULT_LLM_N_CTX = 4096
DEFAULT_LLM_MAX_TOKENS = 256
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
TASK_CATEGORIES = {"coding", "qa", "multi-step", "human"}
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_CODE_FENCE_RE = re.compile(r"^```(?:[A-Za-z0-9_+.-]+)?\s*\n?(.*?)\n?```$", re.DOTALL)


# ---------------------------------------------------------------------------
# Task loading and validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuccessCriterion:
    """How one task answer is graded."""

    type: str
    values: tuple[str, ...] = ()
    mode: str = "any"
    value: str = ""
    test_command: tuple[str, ...] = ()
    solution_file: str = "solution.py"
    case_sensitive: bool = False
    timeout_seconds: float = 10.0
    rubric: str = ""


@dataclass(frozen=True)
class Task:
    """One self-contained benchmark task."""

    id: str
    category: str
    prompt: str
    setup: tuple[str, ...]
    success: SuccessCriterion


@dataclass(frozen=True)
class TaskSet:
    """Validated tasks plus shared benchmark parameters."""

    tasks: tuple[Task, ...]
    truncation_max_words: int
    rag_chunk_chars: int
    rag_chunk_overlap: int
    rag_top_k: int


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _parse_success(raw: object, task_id: str) -> SuccessCriterion:
    if not isinstance(raw, dict):
        raise ValueError(f"task {task_id}: success must be a mapping")
    kind = raw.get("type")
    if kind not in {"contains", "exact", "test_command", "human"}:
        raise ValueError(f"task {task_id}: unknown success type {kind!r}")
    if kind == "contains":
        values_raw = raw.get("values")
        if not isinstance(values_raw, list) or not values_raw:
            raise ValueError(f"task {task_id}: contains needs a non-empty values list")
        values: list[str] = []
        for item in values_raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"task {task_id}: contains values must be non-empty strings")
            values.append(item)
        mode = raw.get("mode", "any")
        if mode not in {"any", "all"}:
            raise ValueError(f"task {task_id}: contains mode must be 'any' or 'all'")
        case_sensitive = raw.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(f"task {task_id}: case_sensitive must be a bool")
        return SuccessCriterion(
            type=kind,
            values=tuple(values),
            mode=mode,
            case_sensitive=case_sensitive,
        )
    if kind == "exact":
        value = raw.get("value")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"task {task_id}: exact needs a non-empty value")
        case_sensitive = raw.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(f"task {task_id}: case_sensitive must be a bool")
        return SuccessCriterion(type=kind, value=value, case_sensitive=case_sensitive)
    if kind == "test_command":
        command_raw = raw.get("test_command")
        if (
            not isinstance(command_raw, list)
            or not command_raw
            or not all(isinstance(part, str) and part for part in command_raw)
        ):
            raise ValueError(
                f"task {task_id}: test_command must be a non-empty list of strings"
            )
        solution_file = raw.get("solution_file", "solution.py")
        if (
            not isinstance(solution_file, str)
            or not solution_file
            or Path(solution_file).name != solution_file
        ):
            raise ValueError(f"task {task_id}: solution_file must be a plain file name")
        timeout = raw.get("timeout_seconds", 10.0)
        if isinstance(timeout, bool) or not isinstance(timeout, int | float):
            raise ValueError(f"task {task_id}: timeout_seconds must be numeric")
        timeout_float = float(timeout)
        if not 0.1 <= timeout_float <= 60.0:
            raise ValueError(f"task {task_id}: timeout_seconds must be in [0.1, 60]")
        return SuccessCriterion(
            type=kind,
            test_command=tuple(command_raw),
            solution_file=solution_file,
            timeout_seconds=timeout_float,
        )
    rubric = raw.get("rubric")
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError(f"task {task_id}: human task needs a non-empty rubric")
    return SuccessCriterion(type=kind, rubric=rubric)


def load_tasks(path: str | Path) -> TaskSet:
    """Load and validate ``tasks.yaml`` (trusted input only)."""
    tasks_path = Path(path)
    try:
        raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read tasks file {tasks_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {tasks_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("tasks file must be a mapping")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("tasks file must contain a non-empty 'tasks' list")
    truncation_words = _positive_int(
        raw.get("truncation_max_words", DEFAULT_TRUNCATION_WORDS),
        "truncation_max_words",
    )
    chunk_chars = _positive_int(
        raw.get("rag_chunk_chars", DEFAULT_RAG_CHUNK_CHARS), "rag_chunk_chars"
    )
    overlap = raw.get("rag_chunk_overlap", DEFAULT_RAG_OVERLAP_CHARS)
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("rag_chunk_overlap must be an integer >= 0")
    if overlap >= chunk_chars:
        raise ValueError("rag_chunk_overlap must be smaller than rag_chunk_chars")
    top_k = _positive_int(raw.get("rag_top_k", DEFAULT_RAG_TOP_K), "rag_top_k")

    tasks: list[Task] = []
    seen: set[str] = set()
    for index, item in enumerate(tasks_raw):
        if not isinstance(item, dict):
            raise ValueError(f"task #{index}: expected a mapping")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"task #{index}: id must match {TASK_ID_RE.pattern}")
        if task_id in seen:
            raise ValueError(f"duplicate task id: {task_id}")
        seen.add(task_id)
        category = item.get("category")
        if category not in TASK_CATEGORIES:
            raise ValueError(f"task {task_id}: unknown category {category!r}")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {task_id}: prompt must be a non-empty string")
        setup_raw = item.get("setup", [])
        if not isinstance(setup_raw, list) or not all(
            isinstance(text, str) and text.strip() for text in setup_raw
        ):
            raise ValueError(f"task {task_id}: setup must be a list of non-empty strings")
        success = _parse_success(item.get("success"), task_id)
        if category == "human" and success.type != "human":
            raise ValueError(f"task {task_id}: human category needs type: human")
        if success.type == "human" and category != "human":
            raise ValueError(f"task {task_id}: human success needs category: human")
        tasks.append(
            Task(
                id=task_id,
                category=category,
                prompt=prompt.strip(),
                setup=tuple(text.strip() for text in setup_raw),
                success=success,
            )
        )
    return TaskSet(
        tasks=tuple(tasks),
        truncation_max_words=truncation_words,
        rag_chunk_chars=chunk_chars,
        rag_chunk_overlap=overlap,
        rag_top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Backend wrapper (records exact prompt words and generation latency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationCall:
    """One recorded ``LLMBackend.generate`` call."""

    query: str
    context: tuple[str, ...]
    answer: str
    prompt_words: int
    latency_seconds: float


class RecordingBackend:
    """Wrap an ``LLMBackend`` and record prompt-word estimate + generation latency."""

    def __init__(self, inner: LLMBackend) -> None:
        self.inner = inner
        self.calls: list[GenerationCall] = []

    @property
    def backend_name(self) -> str:
        return self.inner.backend_name

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    def is_available(self) -> bool:
        return self.inner.is_available()

    def check_available(self) -> None:
        self.inner.check_available()

    def generate(
        self,
        query: str,
        *,
        context: Sequence[str] = (),
        context_tokens: Sequence[int] = (),
    ) -> str:
        prompt = build_llm_prompt(query, tuple(context))
        prompt_words = len(prompt.split())
        started = time.perf_counter()
        answer = self.inner.generate(
            query, context=tuple(context), context_tokens=tuple(context_tokens)
        )
        elapsed = time.perf_counter() - started
        self.calls.append(
            GenerationCall(
                query=query,
                context=tuple(context),
                answer=answer,
                prompt_words=prompt_words,
                latency_seconds=elapsed,
            )
        )
        return answer


# ---------------------------------------------------------------------------
# Text helpers, retrieval, and grading
# ---------------------------------------------------------------------------


def truncate_words(text: str, max_words: int) -> str:
    """Keep the last ``max_words`` whitespace-separated words."""
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[-max_words:])


def chunk_text(text: str, *, size: int = DEFAULT_RAG_CHUNK_CHARS, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks (~``size`` chars, ``overlap`` chars)."""
    if size < 1:
        raise ValueError("size must be >= 1")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    step = size - overlap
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


@dataclass(frozen=True)
class RagChunk:
    """A chunk of setup text with its id and embedding."""

    chunk_id: str
    text: str
    embedding: tuple[float, ...]


def document_chunks(
    setup: Sequence[str], *, size: int, overlap: int
) -> list[tuple[str, str]]:
    """Return ``(chunk_id, text)`` for every setup document."""
    result: list[tuple[str, str]] = []
    for doc_index, doc in enumerate(setup):
        for chunk_index, text in enumerate(chunk_text(doc, size=size, overlap=overlap)):
            result.append((f"doc{doc_index}:chunk{chunk_index}", text))
    return result


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("vectors must have the same non-zero dimension")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def strip_code_fences(answer: str) -> str:
    text = answer.strip()
    match = _CODE_FENCE_RE.fullmatch(text)
    return match.group(1).strip() if match else text


def _normalize_exact(answer: str, *, case_sensitive: bool) -> str:
    cleaned = strip_code_fences(answer).strip().strip("`\"'").strip().rstrip(".!").strip()
    return cleaned if case_sensitive else cleaned.casefold()


def _minimal_test_env(temp_dir: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": str(temp_dir),
        "TMP": str(temp_dir),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        # The test command is trusted, but make accidental HTTP calls fail fast anyway.
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "",
    }
    if os.name == "nt":
        env["COMSPEC"] = os.environ.get("COMSPEC", "")
        env["PATHEXT"] = os.environ.get("PATHEXT", "")
    return env


def evaluate_answer(task: Task, answer: str) -> tuple[bool, str]:
    """Grade one answer against ``task.success`` (test commands run in a temp dir)."""
    criterion = task.success
    if criterion.type == "contains":
        haystack = answer if criterion.case_sensitive else answer.casefold()
        needles = [
            value if criterion.case_sensitive else value.casefold()
            for value in criterion.values
        ]
        if criterion.mode == "all":
            missing = [value for value in needles if value not in haystack]
            ok = not missing
            detail = "matched all" if ok else f"missing: {missing}"
        else:
            matched = next((value for value in needles if value in haystack), None)
            ok = matched is not None
            detail = f"matched {matched!r}" if ok else "none of the expected strings matched"
        return ok, detail
    if criterion.type == "exact":
        expected = _normalize_exact(criterion.value, case_sensitive=criterion.case_sensitive)
        actual = _normalize_exact(answer, case_sensitive=criterion.case_sensitive)
        return actual == expected, f"expected {expected!r}, got {actual!r}"
    if criterion.type == "test_command":
        command = list(criterion.test_command)
        if Path(command[0]).name.lower() in {"python", "python3"}:
            command[0] = sys.executable
        code = strip_code_fences(answer)
        with tempfile.TemporaryDirectory(prefix="capsule-bench-test-") as raw_dir:
            temp_dir = Path(raw_dir)
            (temp_dir / criterion.solution_file).write_text(
                code + "\n", encoding="utf-8", newline="\n"
            )
            try:
                completed = subprocess.run(
                    command,
                    cwd=temp_dir,
                    env=_minimal_test_env(temp_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=criterion.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"test_command timed out after {criterion.timeout_seconds}s"
            stdout = completed.stdout.replace(str(temp_dir), "<tmp>")
            stderr = completed.stderr.replace(str(temp_dir), "<tmp>")
            detail = (
                f"exit={completed.returncode}; "
                f"stdout={stdout.strip()[-300:]!r}; "
                f"stderr={stderr.strip()[-300:]!r}"
            )
            return completed.returncode == 0, detail
    return False, "human task is not graded automatically"


# ---------------------------------------------------------------------------
# Config runners
# ---------------------------------------------------------------------------


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _display_path(path: Path) -> str:
    """Repository-relative POSIX path when possible, never a machine-specific absolute path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _embedder_for(embed_backend: str, injected: Embedder | None) -> Embedder:
    if injected is not None:
        return injected
    if embed_backend == "hash":
        return HashEmbedder(dim=64)
    if embed_backend == "fastembed":
        return FastEmbedder(model_name=MULTILINGUAL_FASTEMBED_MODEL)
    raise ValueError(f"unknown embed_backend: {embed_backend!r}")


def _rag_for_task(
    task: Task,
    *,
    embedder: Embedder,
    task_set: TaskSet,
    task_file: Path,
) -> tuple[list[str], list[str]]:
    """Return selected RAG chunk texts and their ids, persisting the index JSON."""
    raw_chunks = document_chunks(
        task.setup,
        size=task_set.rag_chunk_chars,
        overlap=task_set.rag_chunk_overlap,
    )
    chunks = [
        RagChunk(
            chunk_id=chunk_id,
            text=text,
            embedding=tuple(float(value) for value in embedder.embed(text)),
        )
        for chunk_id, text in raw_chunks
    ]
    query_embedding = tuple(float(value) for value in embedder.embed(task.prompt))
    ranked = sorted(
        chunks,
        key=lambda chunk: (-cosine_similarity(query_embedding, chunk.embedding), chunk.chunk_id),
    )
    selected = ranked[: task_set.rag_top_k]
    index_payload = {
        "task_id": task.id,
        "chunk_chars": task_set.rag_chunk_chars,
        "overlap_chars": task_set.rag_chunk_overlap,
        "top_k": task_set.rag_top_k,
        "query_embedding": list(query_embedding),
        "selected_chunk_ids": [chunk.chunk_id for chunk in selected],
        "chunks": [
            {
                "id": chunk.chunk_id,
                "text": chunk.text,
                "embedding": list(chunk.embedding),
            }
            for chunk in chunks
        ],
    }
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_text(
        json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return [chunk.chunk_id for chunk in selected], [chunk.text for chunk in selected]


def _capsule_settings(
    *,
    data_dir: Path,
    model: str,
    embed_backend: str,
    llm_backend: str,
) -> Settings:
    zstd_dict = REPO_ROOT / "tests" / "fixtures" / "zstd.dict"
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=data_dir,
        ann_backend="brute",
        zstd_dict_path=zstd_dict if zstd_dict.is_file() else None,
        zstd_level=3,
        embedding_dim=64,
        vocab_size=32_000,
        embed_backend=embed_backend,
        fastembed_model=MULTILINGUAL_FASTEMBED_MODEL,
        llm_backend=llm_backend,
        llm_model=model,
        llm_n_ctx=DEFAULT_LLM_N_CTX,
        llm_max_tokens=DEFAULT_LLM_MAX_TOKENS,
        llm_temperature=0.0,
        llm_timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        router_top_k=DEFAULT_RAG_TOP_K,
        prefetch_enabled=False,
        kv_checkpoints_enabled=True,
        nsi_seed_path=REPO_ROOT / "config" / "nsi_seed.yaml",
        adapter_seed_path=REPO_ROOT / "config" / "adapter_seed.yaml",
        outcome_anchors_path=REPO_ROOT / "config" / "outcome_anchors.yaml",
    )


def _seed_capsules(
    executor: TurnExecutor,
    writer: CapsuleWriter,
    settings: Settings,
    task: Task,
) -> None:
    """Seed one confirmed capsule per setup document (summary + answer = document)."""
    nsi_version = executor.repository.nsi_current_version()
    session_id = f"bench-memory-{task.id}"
    for seq, doc in enumerate(task.setup):
        tokens = tuple(executor.encoder.encode(doc))
        chunks: tuple[Chunk, ...] = ()
        if tokens:
            chunks = (
                Chunk(
                    chunk_id=0,
                    token_range=TokenRange(0, len(tokens)),
                    tokens=tokens,
                ),
            )
        capsule = Capsule(
            capsule_id=uuid7(),
            timestamp=T0 + timedelta(seconds=seq),
            session_id=session_id,
            seq=seq,
            tokenizer_id=settings.tokenizer_id,
            model_id=settings.model_id,
            nsi_version=nsi_version,
            payload=CapsulePayload(query=doc, answer=doc),
            chunks=chunks,
            outcome=Outcome.CONFIRMED,
            summary=doc,
        )
        capsule_path = settings.capsules_dir / f"{capsule.capsule_id}.capsule"
        writer.write(capsule, capsule_path)
        executor.repository.create_capsule(capsule, file_path=capsule_path)


def _run_capsule_task(
    task: Task,
    *,
    recording: RecordingBackend,
    task_dir: Path,
    model: str,
    embed_backend: str,
) -> tuple[str, GenerationCall]:
    settings = _capsule_settings(
        data_dir=task_dir,
        model=model,
        embed_backend=embed_backend,
        llm_backend="ollama" if recording.backend_name == "ollama" else "fake",
    )
    task_dir.mkdir(parents=True, exist_ok=True)
    with NsiStore.open(settings.index_db_path) as store:
        seed_nsi(store, settings.nsi_seed_path, now=T0)
    writer = CapsuleWriter.from_dict_path(settings.zstd_dict_path, level=settings.zstd_level)
    before = len(recording.calls)
    with TurnExecutor(
        settings,
        llm_backend=recording,
        session_id=f"bench-run-{task.id}",
    ) as executor:
        _seed_capsules(executor, writer, settings, task)
        output = executor.execute(TurnInput(task.prompt))
    new_calls = recording.calls[before:]
    if len(new_calls) != 1:
        raise RuntimeError(
            f"task {task.id}: expected exactly one LLM call in Capsule Memory, "
            f"got {len(new_calls)}"
        )
    return output.answer, new_calls[0]


def _summarize(tasks: list[dict[str, Any]], memory_growth_bytes: int) -> dict[str, Any]:
    total = len(tasks)
    passed = sum(1 for item in tasks if item["success"])
    latencies = [float(item["latency_seconds"]) for item in tasks]
    token_total = sum(int(item["token_consumption"]) for item in tasks)
    by_category: dict[str, dict[str, Any]] = {}
    for category in ("coding", "qa", "multi-step"):
        subset = [item for item in tasks if item["category"] == category]
        if subset:
            ok = sum(1 for item in subset if item["success"])
            by_category[category] = {
                "passed": ok,
                "total": len(subset),
                "task_success": ok / len(subset),
            }
    return {
        "tasks_total": total,
        "tasks_passed": passed,
        "task_success": passed / total if total else None,
        "token_consumption": token_total / total if total else None,
        "token_consumption_total": token_total,
        "latency_seconds_mean": sum(latencies) / total if total else None,
        "latency_seconds_median": sorted(latencies)[len(latencies) // 2] if latencies else None,
        "memory_growth_bytes": memory_growth_bytes,
        "cost_per_successful_task": token_total / passed if passed else None,
        "cost_unit": "prompt_words_per_successful_task (conditional unit, not money)",
        "task_success_by_category": by_category,
        "recall_at_k": "not measured",
        "context_precision": "not measured",
    }


def run_benchmark(
    *,
    config: str,
    tasks_file: str | Path = DEFAULT_TASKS_FILE,
    model: str = DEFAULT_MODEL,
    seed: int = DEFAULT_SEED,
    backend: LLMBackend | None = None,
    embedder: Embedder | None = None,
    embed_backend: str = "fastembed",
    workdir: Path | None = None,
    base_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Run one config A/B/C and return a JSON-serializable report.

    ``backend`` and ``embedder`` are injectable for mock-backend tests in CI. The CLI uses
    real Ollama + fastembed; tests pass a deterministic mock backend and ``hash`` embeddings.
    """
    cfg = config.upper()
    if cfg not in {"A", "B", "C"}:
        raise ValueError(f"config must be A, B or C, got {config!r}")
    if embed_backend not in {"fastembed", "hash"}:
        raise ValueError(f"unknown embed_backend: {embed_backend!r}")
    random.seed(seed)
    task_set = load_tasks(tasks_file)
    automated = [task for task in task_set.tasks if task.success.type != "human"]
    human_tasks = [task for task in task_set.tasks if task.success.type == "human"]
    if not automated:
        raise ValueError("tasks file has no automated tasks")

    if backend is None:
        backend = OllamaBackend(
            base_url=base_url,
            model=model,
            n_ctx=DEFAULT_LLM_N_CTX,
            max_tokens=DEFAULT_LLM_MAX_TOKENS,
            temperature=0.0,
            timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
        )
    backend.check_available()
    recording = RecordingBackend(backend)
    rag_embedder: Embedder | None = None
    if cfg == "B":
        rag_embedder = _embedder_for(embed_backend, embedder)

    temp_context: tempfile.TemporaryDirectory[str] | None = None
    if workdir is None:
        temp_context = tempfile.TemporaryDirectory(prefix="capsule-bench-")
        root = Path(temp_context.name)
    else:
        root = Path(workdir)
        root.mkdir(parents=True, exist_ok=True)
    config_dir = root / cfg
    if config_dir.exists():
        shutil.rmtree(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Warmup is excluded from all metrics and is identical for every config.
        warmup_started = time.perf_counter()
        recording.generate("Warmup. Reply with OK.", context=())
        warmup_seconds = time.perf_counter() - warmup_started
        recording.calls.clear()

        task_results: list[dict[str, Any]] = []
        for task in automated:
            if cfg == "A":
                joined = "\n\n".join(task.setup)
                context_text = truncate_words(joined, task_set.truncation_max_words)
                context = [context_text] if context_text else []
                answer = recording.generate(task.prompt, context=context)
                call = recording.calls[-1]
                retrieval: dict[str, Any] = {
                    "strategy": "last_words_truncation",
                    "max_words": task_set.truncation_max_words,
                    "selected_words": len(context_text.split()),
                }
            elif cfg == "B":
                assert rag_embedder is not None
                chunk_ids, selected = _rag_for_task(
                    task,
                    embedder=rag_embedder,
                    task_set=task_set,
                    task_file=config_dir / "tasks" / f"{task.id}.json",
                )
                answer = recording.generate(task.prompt, context=selected)
                call = recording.calls[-1]
                retrieval = {
                    "strategy": "fastembed_chunk_top_k" if embed_backend == "fastembed"
                    else "hash_chunk_top_k",
                    "chunk_chars": task_set.rag_chunk_chars,
                    "overlap_chars": task_set.rag_chunk_overlap,
                    "top_k": task_set.rag_top_k,
                    "selected_chunk_ids": chunk_ids,
                }
            else:
                answer, call = _run_capsule_task(
                    task,
                    recording=recording,
                    task_dir=config_dir / "tasks" / task.id,
                    model=model,
                    embed_backend=embed_backend,
                )
                retrieval = {
                    "strategy": "capsule_memory_text_embedding",
                    "top_k": DEFAULT_RAG_TOP_K,
                    "chunk_token_space": "hash",
                }
            ok, detail = evaluate_answer(task, answer)
            task_results.append(
                {
                    "id": task.id,
                    "category": task.category,
                    "success": ok,
                    "success_detail": detail,
                    "latency_seconds": call.latency_seconds,
                    "token_consumption": call.prompt_words,
                    "memory_growth_bytes": _dir_size(config_dir),
                    "answer": answer,
                    "selected_context": list(call.context),
                    "retrieval": retrieval,
                }
            )

        memory_growth_bytes = _dir_size(config_dir)
        summary = _summarize(task_results, memory_growth_bytes)
        report: dict[str, Any] = {
            "metadata": {
                "config": cfg,
                "model": model,
                "temperature": 0.0,
                "seed": seed,
                "tasks_file": _display_path(Path(tasks_file)),
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "warmup_excluded": True,
                "warmup_seconds": warmup_seconds,
                "tasks_automated": len(automated),
                "human_tasks_skipped": [task.id for task in human_tasks],
                "token_consumption_method": (
                    "word count of the full prompt returned by build_llm_prompt "
                    "(prompt only; not a model tokenizer)"
                ),
                "latency_method": "time.perf_counter around LLMBackend.generate",
                "memory_growth_method": (
                    "bytes under the per-config work directory after all tasks; "
                    "A stores nothing, B stores per-task chunk+embedding JSON, "
                    "C stores per-task .capsule/SQLite/KVPT files"
                ),
                "llm_backend": recording.backend_name,
                "embed_backend": embed_backend if cfg in {"B", "C"} else "none",
                "config_params": {
                    "A": {"max_context_words": task_set.truncation_max_words},
                    "B": {
                        "chunk_chars": task_set.rag_chunk_chars,
                        "overlap_chars": task_set.rag_chunk_overlap,
                        "top_k": task_set.rag_top_k,
                    },
                    "C": {
                        "embed_backend": embed_backend,
                        "llm_backend": "ollama" if recording.backend_name == "ollama"
                        else "injected",
                        "router_top_k": DEFAULT_RAG_TOP_K,
                        "prefetch_enabled": False,
                        "ann_backend": "brute",
                        "chunk_token_space": "hash",
                    },
                }[cfg],
            },
            "summary": summary,
            "tasks": task_results,
        }
        return report
    finally:
        if temp_context is not None:
            temp_context.cleanup()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capsule Memory A/B/C benchmark: A=truncation, B=RAG, C=Capsule Memory"
    )
    parser.add_argument("--config", required=True, type=str.upper, choices=["A", "B", "C"])
    parser.add_argument("--tasks-file", default=str(DEFAULT_TASKS_FILE))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=None, help="results JSON path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--base-url", default="http://localhost:11434")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(level="WARNING", json=False)
    config = str(args.config).upper()
    out_path = (
        Path(args.out)
        if args.out
        else DEFAULT_RESULTS_DIR / f"{config.lower()}.json"
    )
    try:
        report = run_benchmark(
            config=config,
            tasks_file=args.tasks_file,
            model=args.model,
            seed=args.seed,
            base_url=args.base_url,
        )
    except Exception as exc:  # CLI boundary: clear error, exit 1
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary = report["summary"]
    task_success = summary["task_success"]
    mean_tokens = summary["token_consumption"]
    mean_latency = summary["latency_seconds_mean"]
    print(f"config: {config}")
    print(f"model: {report['metadata']['model']}")
    print(f"task_success: {task_success:.3f}" if task_success is not None else "task_success: n/a")
    print(
        f"token_consumption_mean: {mean_tokens:.1f}"
        if mean_tokens is not None
        else "tokens: n/a"
    )
    print(
        f"latency_seconds_mean: {mean_latency:.3f}"
        if mean_latency is not None
        else "latency: n/a"
    )
    print(f"memory_growth_bytes: {summary['memory_growth_bytes']}")
    print(f"cost_per_successful_task: {summary['cost_per_successful_task']}")
    print(f"results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
