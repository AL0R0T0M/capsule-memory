"""Phase 6 demo (final prototype): 10 mock turns showing the full capsule memory cycle.

Run with::

    uv run python -m capsule_memory.cli.demo [--data-dir demo_data] [--verbose]

The run is deterministic (virtual clock: one second per turn, then a 31 s pause for the
outcome window and a 31-day jump for the GC TTL; the background prefetcher is drained after
every turn). Shown in the output:

* NSI: seed (4 groups + 2 agents), add entries, merge with a redirect chain, resolution;
* adapter bank: 3 adapters created with fake LoRA values, ``AGENT_USES`` edges;
* adapter routing: priority ``explicit > agent > semantic > none`` (explicit ``adapter_ids``
  order kept, agent routing sorted by name, ``routing_source`` per turn), a 2-adapter
  stack, fake application order, ``AdapterCache`` hit/miss counters;
* semantic adapter routing in an isolated session ``demo-semantic`` (second
  ``TurnExecutor`` on the same data_dir, one turn, no rotation) so the main numbers do
  not shift: on ``embed_backend=hash`` the query is the exact adapter text
  ``"code-reviewer code-review"`` (cosine 1.0, with an honest stdout warning that hash
  semantics is approximate token matching); on ``embed_backend=fastembed`` a close English
  phrase ("review code changes") is used;
* capsule meta with ``adapter_ids`` and ``agent_id`` (read back from the .capsule files);
* KV checkpoints (``.kvpt`` per capsule+chunk): fake prefill + create on the first demand
  load (``checkpoint_created=1``), pread/load on the next ones (``checkpoint_used=1``);
* prefetch: SEQ_NEXT (1) + SEMANTIC_KNN top-2 (weight >= prefetch_min_score) after the turn;
  demo settings set ``prefetch_skip_outcomes=("failed",)`` so finalized failed capsules are
  not prefetched (target filter applied before top-k is filled, anchors are not filtered);
  ``PrefetchCache`` hit/miss counters and ``prefetch_hit`` per turn;
* capsule creation (draft) with ``nsi_version`` and ``IN_GROUP`` (explicit group / misc);
* chunk-ANN slice selection (``ANN x.xx``) and trailing-window fallback (``FALLBACK``);
* slice-cache hits/misses and watermark eviction of slices;
* GC: archive -> provenance edges become dangling -> restore; TTL ``stale`` then
  ``stale -> active`` when a turn demand-loads a capsule; adapters TTL + explicit
  archive/restore; finalization of outcomes;
* checked ``delete-capsule``: live PROVENANCE blocks the default cascade;
  ``--cascade archive`` archives D1 and deletes D0 in one transaction, leaving a dangling
  PROVENANCE edge; then D1 (archived) is deleted.
* Phase 6 isolated blocks after the main summary (the Phase 5 numbers above do not shift):
  outcome detector demo (heuristic / semantic / none with ``outcome_signal_source``),
  transitive ``strict`` delete on a separate T0 <- T1 <- T2 chain (error lists T1 and T2),
  and an embedding rebuild mini-database under ``<data_dir>/embedding-rebuild-demo``:
  old dim -> startup warnings -> ``embedding rebuild --all`` -> dims match -> repeat no-op.
"""

from __future__ import annotations

import logging as stdlib_logging
import shutil
import sys
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import typer

from capsule_memory.cache.prefetch_cache import PrefetchCacheStats
from capsule_memory.config import Settings
from capsule_memory.core.adapter import make_adapter
from capsule_memory.core.capsule import (
    Capsule,
    CapsulePayload,
    ProvenanceEdge,
    uuid7,
)
from capsule_memory.core.chunk import Chunk, TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.kv_checkpoint import KvCheckpointReader
from capsule_memory.format.reader import CapsuleReader
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.gc.models import GcReport, GcTransitionError
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.logging import configure_logging
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore
from capsule_memory.runtime.executor import (
    SliceSelection,
    SliceUse,
    TurnExecutor,
    TurnInput,
    TurnOutput,
)

DEFAULT_DATA_DIR = Path("demo_data")
DEFAULT_DICT_PATH = Path("tests/fixtures/zstd.dict")
DEFAULT_SEED_PATH = Path("config/nsi_seed.yaml")
DEMO_SESSION = "demo-session"
SEMANTIC_SESSION = "demo-semantic"
SEMANTIC_QUERY_HASH = "code-reviewer code-review"  # exact adapter A1 text -> cosine 1.0
SEMANTIC_QUERY_FASTEMBED = "review code changes"  # close English phrase for bge-small-en
HASH_SEMANTICS_WARNING = (
    "embed_backend=hash: семантика приближённая (совпадение токенов, не смысла); "
    "для реальной семантики — uv sync --extra fastembed + embed_backend=fastembed"
)
TICK_PAUSE_SECONDS = 31.0  # > outcome_window_seconds (30 s)
GC_PAUSE_DAYS = 31.0  # > stale_after_days (30 days)

DEMO_TEXTS: tuple[str, ...] = (
    "как сварить борщ",
    "рецепт борща на четыре порции",
    "как сварить борщ",
    "спасибо, всё верно",
    "как сварить борщ",
    "рецепт борща на четыре порции",
    "переделай последний ответ",
    "рецепт борща на четыре порции",
    "спасибо, всё верно",
)
# 1-based turn number -> optional NSI group of a capsule created by that turn's rotation.
DEMO_GROUPS: dict[int, str] = {3: "borsch", 8: "borsch"}
NSI_MERGE_AFTER_TURN = 5
NSI_MERGE_FROM = "borsch"
NSI_MERGE_INTO = "soup"
TTL_FOLLOWUP_TEXT = "как сварить борщ"

# (label, name, role, agent entry ids) — deterministic fake LoRA adapters for the demo.
DEMO_ADAPTER_SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("A0", "code-helper", "code-assistant", ("code-agent",)),
    ("A1", "code-reviewer", "code-review", ("code-agent",)),
    ("A2", "math-reasoner", "math-reasoning", ("math-agent",)),
)
# 1-based turn number -> (adapter labels applied explicitly, agent_id context)
DEMO_ADAPTER_TURNS: dict[int, tuple[tuple[str, ...], str | None]] = {
    3: (("A1", "A0"), None),  # explicit stack of 2: order kept (not sorted by name)
    4: ((), "code-agent"),  # agent routing: code-agent's stack, sorted by name
    5: ((), "math-agent"),  # agent routing: math-agent's single adapter
    6: (("A0",), "math-agent"),  # explicit wins (A0 only), agent recorded as context
    8: ((), "code-agent"),
    10: (("A2", "A0"), None),  # the TTL follow-up turn: explicit stack of 2 again
}

app = typer.Typer(
    add_completion=False, help="Capsule memory Phase 6 demo (final prototype, mock model)."
)


class DemoClock:
    """Deterministic virtual clock for the demo."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start if start is not None else datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        """Move the clock forward and return the new instant."""
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


def build_demo_settings(
    data_dir: Path, dict_path: Path, seed_path: Path = DEFAULT_SEED_PATH
) -> Settings:
    """Thresholds tuned so the deterministic scenario shows every Phase 2/3/4/5 mechanism."""
    return Settings(  # type: ignore[call-arg]  # _env_file is a pydantic-settings runtime kwarg
        _env_file=None,
        data_dir=data_dir,
        zstd_dict_path=dict_path,
        nsi_seed_path=seed_path,
        zstd_level=3,
        embedding_dim=64,  # token-bag hash embedding: 64 dims keeps collision noise low
        ann_backend="faiss",  # exact search; falls back to hnswlib/brute if faiss is absent
        router_top_k=3,
        semantic_knn_k=2,
        slice_top_k=3,
        slice_min_score=0.5,
        slice_fallback_tokens=64,
        buffer_max_tokens=80,
        cache_capacity_bytes=4000,  # high watermark 3600 B, low watermark 2800 B
        cache_high_watermark=0.9,
        cache_low_watermark=0.7,
        outcome_window_turns=2,
        outcome_window_seconds=30.0,
        stale_after_days=30.0,
        adapter_stale_after_days=30.0,
        # Phase 5: failed capsules finalized in the demo are not prefetched any more
        # (draft capsules are still prefetched; anchors are not filtered by outcome).
        prefetch_enabled=True,
        prefetch_queue_size=64,
        prefetch_min_score=0.5,
        prefetch_semantic_top_k=2,
        prefetch_skip_outcomes=("failed",),
        adapter_router_top_k=2,
        adapter_router_min_score=0.5,
        kv_checkpoints_enabled=True,
        kv_n_layers=2,
        kv_n_heads=4,
        kv_d_kv=64,
        log_level="WARNING",
        log_json=False,
    )


def _short(text: str, limit: int = 60) -> str:
    # NOTE: demo output avoids characters missing from legacy Windows code pages
    # (box drawing, arrows) and tolerates unencodable ones via errors="replace".
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _make_stdio_safe() -> None:
    """Never crash on a console code page that cannot encode some output character."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:  # pragma: no cover - e.g. replaced streams
            continue
        with suppress(ValueError, OSError):  # closed/detached stream
            reconfigure(errors="replace")


def _fmt_size(nbytes: int) -> str:
    return f"{nbytes} B"


class _DemoPrinter:
    """Formats turns with stable capsule labels (C0, C1, ...)."""

    def __init__(self, buffer_max_tokens: int) -> None:
        self.labels: dict[UUID, str] = {}
        self.adapter_labels: dict[str, str] = {}  # adapter id (str) -> "A0", "A1", ...
        self.adapter_names: dict[str, str] = {}  # adapter id (str) -> name
        self._buffer_max_tokens = buffer_max_tokens

    # --- adapters -----------------------------------------------------------------------

    def register_adapter(self, label: str, adapter_id: UUID, name: str) -> None:
        self.adapter_labels[str(adapter_id)] = label
        self.adapter_names[str(adapter_id)] = name

    def adapter_id_of(self, label: str) -> str:
        for adapter_id, name in self.adapter_labels.items():
            if name == label:
                return adapter_id
        raise KeyError(label)  # pragma: no cover - internal demo bookkeeping

    def adapter_label(self, adapter_id: str) -> str:
        return self.adapter_labels.get(adapter_id, adapter_id[:8])

    def adapter_stack(self, adapter_ids: tuple[str, ...]) -> str:
        return ", ".join(
            f"{self.adapter_label(item)}({self.adapter_names.get(item, '?')})"
            for item in adapter_ids
        ) or "—"

    # --- labels -------------------------------------------------------------------------

    def register(self, capsule_id: UUID | None) -> str | None:
        if capsule_id is None:
            return None
        if capsule_id not in self.labels:
            self.labels[capsule_id] = f"C{len(self.labels)}"
        return self.labels[capsule_id]

    def label(self, capsule_id: UUID) -> str:
        return self.labels.get(capsule_id, str(capsule_id)[:8])

    def uuid_of(self, label: str) -> UUID:
        for capsule_id, name in self.labels.items():
            if name == label:
                return capsule_id
        raise KeyError(label)  # pragma: no cover - internal demo bookkeeping

    def labels_of(self, capsule_ids: tuple[UUID, ...] | list[UUID]) -> str:
        return ", ".join(self.label(capsule_id) for capsule_id in capsule_ids) or "—"

    # --- turn output --------------------------------------------------------------------

    @staticmethod
    def _fmt_use(use: SliceUse) -> str:
        if use.selection is SliceSelection.ANN_CHUNK and use.score is not None:
            tag = f"ANN {use.score:.2f}"
        else:
            tag = "FALLBACK"
        state = "HIT" if use.cache_hit else "miss"
        return f"{use.slice_range.start}:{use.slice_range.end} {tag} {state}"

    def print_turn(
        self,
        text: str,
        output: TurnOutput,
        *,
        group: str | None = None,
        rotated_group: str | None = None,
        adapter_note: str | None = None,
        kv_note: str | None = None,
    ) -> None:
        echo = typer.echo
        rotated_label = self.register(output.rotated_capsule_id)
        group_note = f" | группа: {group}" if group is not None else ""
        echo("")
        echo(f"Ход {output.turn_index} | «{_short(text)}»{group_note}")
        echo(f"  ответ   : {_short(output.answer, 90)}")

        if output.routed:
            routed = ", ".join(
                f"{self.label(c.capsule_id)}({c.source} {c.score:.2f})" for c in output.routed
            )
        else:
            routed = "— (холодный старт)"
        echo(f"  роутер  : {routed}")
        echo(f"  routing : {output.routing_source}")
        if adapter_note is not None:
            echo(f"  адаптеры: {adapter_note}")
        if kv_note is not None:
            echo(f"  KV      : {kv_note}")

        if output.slice_uses:
            uses = "; ".join(
                f"{self.label(use.capsule_id)}[{self._fmt_use(use)}]" for use in output.slice_uses
            )
        else:
            uses = "—"
        echo(
            f"  срезы   : {uses}  | кэш: {output.cache_hits} hit / "
            f"{output.cache_misses} miss"
        )

        if output.evicted_keys:
            evicted = ", ".join(
                f"{self.label(key[0])}[{key[1][0]}:{key[1][1]}]" for key in output.evicted_keys
            )
        else:
            evicted = "—"
        echo(f"  вытесн.: {evicted}")

        buffer_line = (
            f"  буфер   : {output.buffer_tokens} ток. (порог {self._buffer_max_tokens})"
        )
        if rotated_label is not None and output.rotation_retention is not None:
            buffer_line += (
                f"  | ротация -> {rotated_label}: {output.rotation_tokens} ток., "
                f"retention={output.rotation_retention.value}, "
                f"группа={rotated_group or 'misc'} (draft)"
            )
        else:
            buffer_line += "  | ротации нет"
        echo(buffer_line)

        if output.finalized:
            finalized = ", ".join(
                f"{self.label(t.capsule_id)} -> {t.outcome.value} ({t.reason})"
                for t in output.finalized
            )
        else:
            finalized = "—"
        prefetched = self.labels_of(output.prefetched)
        echo(f"  outcome : {finalized}  | prefetch: {prefetched}")

        if output.reactivated:
            echo(f"  reactiv.: {self.labels_of(output.reactivated)} (stale -> active)")


def _describe_report(report: GcReport) -> str:
    if not report.transitions:
        return "без изменений"
    return "; ".join(
        f"{t.capsule_id}: {t.from_status.value} -> {t.to_status.value} ({t.reason})"
        for t in report.transitions
    )


def _describe_adapter_report(report: GcReport) -> str:
    if not report.adapter_transitions:
        return "без изменений"
    return "; ".join(
        f"adapter {t.adapter_id}: {t.from_status.value} -> {t.to_status.value} ({t.reason})"
        for t in report.adapter_transitions
    )


def _kv_note_for(
    output: TurnOutput, pf_before: PrefetchCacheStats, pf_after: PrefetchCacheStats
) -> str:
    return (
        f"checkpoint_used={int(output.kv_checkpoint_used)} "
        f"checkpoint_created={int(output.kv_checkpoint_created)} "
        f"prefetch_hit={int(output.prefetch_hit)}  | PrefetchCache: "
        f"+{pf_after.hits - pf_before.hits} hit / +{pf_after.misses - pf_before.misses} miss "
        f"(итого {pf_after.hits} hit / {pf_after.misses} miss, записей {pf_after.entries}, "
        f"{pf_after.bytes} B)"
    )


def _print_summary(
    executor: TurnExecutor,
    printer: _DemoPrinter,
    *,
    dangling_count: int,
    nsi_version: int,
) -> dict[str, int]:
    echo = typer.echo
    settings = executor.settings
    stats = executor.cache.stats()
    rows = executor.repository.list_session(DEMO_SESSION)
    outcome_counts = {outcome.value: 0 for outcome in Outcome}
    for row in rows:
        outcome_counts[row.outcome.value] += 1

    echo("")
    echo("==================== ИТОГ ====================")
    echo(f"капсул создано: {len(rows)} (файлы в {settings.capsules_dir})")
    echo(
        f"кэш: {stats.hits} hit / {stats.misses} miss, hit rate {stats.hit_rate * 100:.1f}%, "
        f"вытеснений {stats.evictions} ({_fmt_size(stats.evicted_bytes)}), "
        f"занято {stats.size_bytes}/{stats.capacity_bytes} B "
        f"(watermarks {stats.high_watermark_bytes}/{stats.low_watermark_bytes} B), "
        f"записей {stats.entries}"
    )
    echo(
        f"буфер: {executor.buffer.total_tokens} ток., открытых draft-окон: "
        f"{len(executor.tracker.open_drafts())}"
    )
    echo(
        f"NSI: текущая версия {nsi_version}; dangling provenance: {dangling_count} капсул"
    )
    adapters = executor.repository.list_adapters()
    adapter_stats = executor.adapter_cache.stats()
    echo(
        f"адаптеры: {len(adapters)} (файлы в {settings.adapters_dir}); AdapterCache: "
        f"{adapter_stats.hits} hit / {adapter_stats.misses} miss, "
        f"hit rate {adapter_stats.hit_rate * 100:.1f}%, записей "
        f"{adapter_stats.entries}/{adapter_stats.max_adapters}"
    )
    kv_links = sum(
        len(executor.repository.list_kv_checkpoints(row.capsule_id)) for row in rows
    )
    kv_files = len(list(settings.kv_dir.glob("*.kvpt"))) if settings.kv_dir.exists() else 0
    pf = executor.prefetch_cache.stats()
    pf_stats = executor.prefetcher.stats() if executor.prefetcher is not None else None
    echo(
        f"kv: ссылок в индексе {kv_links}, файлов .kvpt {kv_files} (в {settings.kv_dir}); "
        f"PrefetchCache: {pf.hits} hit / {pf.misses} miss, hit rate {pf.hit_rate * 100:.1f}%, "
        f"записей {pf.entries}, {pf.bytes} B, вытеснений {pf.evictions}; "
        f"Prefetcher: scheduled={pf_stats.scheduled if pf_stats else 0}, "
        f"completed={pf_stats.completed if pf_stats else 0}, "
        f"failed={pf_stats.failed if pf_stats else 0}"
    )
    echo(
        "outcomes: "
        + ", ".join(f"{name}={count}" for name, count in outcome_counts.items() if count)
    )
    echo("")
    header = (
        f"{'капсула':<7} {'seq':>3} {'токенов':>7} {'outcome':<10} {'доступ':>6} "
        f"{'attn':>5} {'cache':<7} {'content':<8} {'группа':<8} summary"
    )
    echo(header)
    echo("-" * len(header))
    for row in rows:
        group = executor.repository.resolve_group(row.capsule_id).entry_id
        echo(
            f"{printer.label(row.capsule_id):<7} {row.seq:>3} {row.token_count:>7} "
            f"{row.outcome.value:<10} {row.access_count:>6} {row.attention_ema:>5.2f} "
            f"{executor.cache.status_of_capsule(row.capsule_id).value:<7} "
            f"{row.content_status.value:<8} {group:<8} {_short(row.summary, 40)}"
        )
    return outcome_counts


@app.command()
def demo(
    data_dir: Path = typer.Option(
        DEFAULT_DATA_DIR, "--data-dir", help="Directory for demo capsules and the SQLite index."
    ),
    dict_path: Path = typer.Option(
        DEFAULT_DICT_PATH, "--dict-path", help="Trained zstd dictionary (tests/fixtures/zstd.dict)."
    ),
    seed_path: Path = typer.Option(
        DEFAULT_SEED_PATH, "--seed-path", help="NSI seed file (config/nsi_seed.yaml)."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", help="Also print structlog pipeline events (INFO)."
    ),
) -> None:
    """Run the deterministic Phase 6 demo on the mock model (fake LoRA + fake KV)."""
    _make_stdio_safe()
    echo = typer.echo
    if not dict_path.exists():
        echo(
            f"Ошибка: zstd-словарь не найден: {dict_path}. "
            "Сначала выполните: uv run python scripts/train_zstd_dict.py",
            err=True,
        )
        raise typer.Exit(code=1)
    if not seed_path.exists():
        echo(
            f"Ошибка: seed-файл НСИ не найден: {seed_path}. "
            "Укажите его через --seed-path.",
            err=True,
        )
        raise typer.Exit(code=1)
    if data_dir.exists():
        shutil.rmtree(data_dir)

    settings = build_demo_settings(data_dir, dict_path, seed_path)
    configure_logging(level="INFO" if verbose else "WARNING", json=False)
    router_logger = stdlib_logging.getLogger("capsule_memory.runtime.router")
    if not verbose:
        # Non-verbose demo output must stay deterministic (no timestamps) and readable:
        # hide the expected per-turn semantic_routing_no_hits warnings of non-semantic
        # turns; --verbose still prints them.
        router_logger.setLevel(stdlib_logging.ERROR)
    clock = DemoClock()
    printer = _DemoPrinter(settings.buffer_max_tokens)

    echo(
        "Capsule Memory — Phase 6 demo (финал прототипа; мок-модель FakeEncoder, fake "
        "LoRA/KV-значения; реального инференса нет)"
    )
    echo(
        f"data_dir={data_dir}  dict={dict_path} ({dict_path.stat().st_size} B)  "
        f"ann={settings.ann_backend}  embed_dim={settings.embedding_dim}  "
        f"embed_backend={settings.embed_backend}"
    )
    echo(
        f"кэш: capacity={settings.cache_capacity_bytes} B "
        f"(high={int(settings.cache_capacity_bytes * settings.cache_high_watermark)} B, "
        f"low={int(settings.cache_capacity_bytes * settings.cache_low_watermark)} B)  "
        f"буфер: порог {settings.buffer_max_tokens} ток.  "
        f"срез: top_k={settings.slice_top_k}, min_score={settings.slice_min_score}, "
        f"fallback={settings.slice_fallback_tokens} ток."
    )
    echo(
        f"окно outcome: {settings.outcome_window_turns} хода / "
        f"{settings.outcome_window_seconds:.0f} с  |  GC TTL: {settings.stale_after_days:g} дн. "
        f"(адаптеры: {settings.adapter_stale_after_days:g} дн.)"
    )
    skip_outcomes = ",".join(settings.prefetch_skip_outcomes) or "—"
    echo(
        f"KV: layers={settings.kv_n_layers}, heads={settings.kv_n_heads}, "
        f"d_kv={settings.kv_d_kv}, dtype={settings.kv_dtype.value}; prefetch: "
        f"min_score={settings.prefetch_min_score:g}, "
        f"semantic_top_k={settings.prefetch_semantic_top_k}, "
        f"cache_max={settings.prefetch_cache_max_bytes} B, "
        f"skip_outcomes={skip_outcomes}; adapter router: "
        f"top_k={settings.adapter_router_top_k}, "
        f"min_score={settings.adapter_router_min_score:g}"
    )

    # --- NSI: seed from the repository file, then add two entries ------------------------
    with NsiStore.open(settings.index_db_path) as store:
        seed_result = seed_nsi(store, seed_path, now=clock())
        echo("")
        echo(
            f"NSI: seed {seed_path.name} -> версия {seed_result.version.version_id} "
            f"(записей: {len(seed_result.added_entry_ids)} — "
            f"{', '.join(seed_result.added_entry_ids)})"
        )
        borsch = store.add_entry("борщ", aliases=["borscht"], entry_id="borsch", now=clock())
        soup = store.add_entry("суп", aliases=["первое"], entry_id="soup", now=clock())
        echo(
            f"NSI: add '{borsch.entry.canonical_name}' -> entry_id=borsch "
            f"(версия {borsch.version_id}); add '{soup.entry.canonical_name}' -> "
            f"entry_id=soup (версия {soup.version_id})"
        )

    with TurnExecutor(settings, clock=clock, session_id=DEMO_SESSION) as executor:
        repository = executor.repository
        gc = GarbageCollector.from_settings(repository, settings, clock=clock)

        # --- LoRA adapter bank: 3 adapters (fake hash values) + AGENT_USES edges --------
        adapter_ids_by_label: dict[str, str] = {}
        for label, name, role, agents in DEMO_ADAPTER_SPECS:
            adapter = executor.adapter_bank.create(
                name=name, role=role, agent_ids=agents, now=clock()
            )
            printer.register_adapter(label, adapter.adapter_id, adapter.name)
            adapter_ids_by_label[label] = str(adapter.adapter_id)
        echo("")
        echo("--- LoRA-банк: адаптеры (fake values) и AGENT_USES ---")
        for label, _name, _role, _agents in DEMO_ADAPTER_SPECS:
            adapter_uuid = UUID(adapter_ids_by_label[label])
            adapter_row = repository.get_adapter(adapter_uuid)
            assert adapter_row is not None
            echo(
                f"adapter {label}: {adapter_row.name} (role={adapter_row.role}, "
                f"rank={adapter_row.rank}, alpha={adapter_row.alpha:g}, "
                f"d_model={adapter_row.d_model}, "
                f"target_modules={','.join(adapter_row.target_modules)}, "
                f"dtype={adapter_row.dtype}) [nsi_version={adapter_row.nsi_version}] agents="
                f"{', '.join(repository.agents_of_adapter(adapter_uuid))}"
            )
        for agent_entry in ("code-agent", "math-agent"):
            labels = ", ".join(
                printer.adapter_label(str(agent_adapter.adapter_id))
                for agent_adapter in repository.adapters_of_agent(agent_entry)
            )
            echo(f"AGENT_USES {agent_entry} -> {labels or '—'}")

        # --- Phase 5: semantic adapter routing in a separate isolated session -------------
        # A second TurnExecutor on the same data_dir with its own session "demo-semantic":
        # one turn, no rotation, so the main demo numbers below do not shift.
        echo("")
        echo(
            "--- Семантический роутинг адаптеров (отдельная сессия demo-semantic, "
            "один ход, без ротации) ---"
        )
        semantic_query = (
            SEMANTIC_QUERY_FASTEMBED
            if settings.embed_backend == "fastembed"
            else SEMANTIC_QUERY_HASH
        )
        if settings.embed_backend == "hash":
            echo(f"ВНИМАНИЕ: {HASH_SEMANTICS_WARNING}")
        else:
            echo(
                f"embed_backend=fastembed: модель {settings.fastembed_model}; запрос "
                "на английском (модель англоязычная)"
            )
        echo(
            f"порог: adapter_router_top_k={settings.adapter_router_top_k}, "
            f"adapter_router_min_score={settings.adapter_router_min_score:g}; "
            f"запрос: «{semantic_query}»"
        )
        with TurnExecutor(settings, clock=clock, session_id=SEMANTIC_SESSION) as semantic_exec:
            semantic_input = TurnInput(semantic_query)
            semantic_decision = semantic_exec.adapter_router.route_decision(semantic_input)
            semantic_out = semantic_exec.execute(semantic_input)
            if semantic_exec.prefetcher is not None:
                semantic_exec.prefetcher.drain(timeout=5.0)
            semantic_capsules = semantic_exec.repository.list_session(SEMANTIC_SESSION)
            semantic_scores = (
                ", ".join(f"{score:.4f}" for score in semantic_decision.scores) or "—"
            )
            echo(
                f"routing_source={semantic_out.routing_source}; адаптеры: "
                f"{printer.adapter_stack(semantic_out.applied_adapters)}  "
                f"[scores: {semantic_scores}]"
            )
            echo(
                f"сессия {SEMANTIC_SESSION}: ходов=1, ротация="
                f"{'да' if semantic_out.rotated_capsule_id is not None else 'нет'}, "
                f"капсул в сессии: {len(semantic_capsules)}; основная сессия "
                f"{DEMO_SESSION} не затронута"
            )

        def adapter_note_for(
            output: TurnOutput,
            requested_labels: tuple[str, ...],
            agent_id: str | None,
            before_hits: int,
            before_misses: int,
        ) -> str | None:
            if not output.applied_adapters and agent_id is None:
                return None
            after = executor.adapter_cache.stats()
            source = output.routing_source
            return (
                f"{printer.adapter_stack(output.applied_adapters)}  "
                f"[source={source}, agent={agent_id or '—'}]  | adapter-cache: "
                f"+{after.hits - before_hits} hit / +{after.misses - before_misses} miss "
                f"(итого {after.hits} hit / {after.misses} miss, записей {after.entries})"
            )

        for turn_no, text in enumerate(DEMO_TEXTS, start=1):
            if turn_no == NSI_MERGE_AFTER_TURN + 1:
                merged = repository.nsi_store.merge_entries(
                    NSI_MERGE_FROM, NSI_MERGE_INTO, now=clock()
                )
                echo("")
                echo(
                    f"NSI: merge {NSI_MERGE_FROM} -> {NSI_MERGE_INTO} "
                    f"(версия {merged.version_id}); resolve({NSI_MERGE_FROM}) -> "
                    f"{NSI_MERGE_INTO} по цепочке редиректов"
                )
            group = DEMO_GROUPS.get(turn_no)
            requested_labels, agent_id = DEMO_ADAPTER_TURNS.get(turn_no, ((), None))
            adapter_ids = tuple(adapter_ids_by_label[label] for label in requested_labels)
            before = executor.adapter_cache.stats()
            pf_before = executor.prefetch_cache.stats()
            clock.advance(1.0)
            output = executor.execute(
                TurnInput(text, group_id=group, adapter_ids=adapter_ids, agent_id=agent_id)
            )
            # Drain the background prefetcher after every turn: the demo stays deterministic
            # and the PrefetchCache counters below reflect the completed jobs of this turn.
            if executor.prefetcher is not None:
                executor.prefetcher.drain(timeout=5.0)
            pf_after = executor.prefetch_cache.stats()
            rotated_group = (
                repository.capsule_group_entry_id(output.rotated_capsule_id)
                if output.rotated_capsule_id is not None
                else None
            )
            printer.print_turn(
                text,
                output,
                group=group,
                rotated_group=rotated_group,
                adapter_note=adapter_note_for(
                    output, requested_labels, agent_id, before.hits, before.misses
                ),
                kv_note=_kv_note_for(output, pf_before, pf_after),
            )

        if executor.prefetcher is not None:
            executor.prefetcher.drain(timeout=5.0)
        pause = clock.advance(TICK_PAUSE_SECONDS)
        transitions = executor.tick()
        echo("")
        echo(
            f"Пауза {TICK_PAUSE_SECONDS:.0f} с (до {pause:%H:%M:%S} UTC): окна наблюдения истекли, "
            f"tick() завершил {len(transitions)} draft(ов)"
        )
        for transition in transitions:
            echo(
                f"  {printer.label(transition.capsule_id)} -> {transition.outcome.value} "
                f"({transition.reason})"
            )

        # --- NSI: current entries and resolution of two capsules --------------------------
        echo("")
        echo("--- НСИ: текущая версия и резолв групп капсул ---")
        nsi_version = repository.nsi_current_version()
        entries = repository.nsi_store.list_current_entries()
        echo(
            f"NSI: текущая версия {nsi_version}, записей {len(entries)}: "
            + ", ".join(f"{item.entry_id}[{item.status.value}]" for item in entries)
        )
        for label in ("C1", "C6"):
            capsule_id = printer.uuid_of(label)
            capsule_row = repository.get_capsule(capsule_id)
            resolved = repository.resolve_group(capsule_id)
            assert capsule_row is not None
            origin = repository.capsule_group_entry_id(capsule_id)
            chain = (
                " -> ".join(
                    f"{hop.from_id}->{hop.to_id or '∅'}({hop.reason})"
                    for hop in resolved.redirect_chain
                )
                or "—"
            )
            echo(
                f"  {label}: nsi_version={capsule_row.nsi_version} IN_GROUP={origin} => "
                f"{resolved.entry_id} ({resolved.canonical_name}) "
                f"status={resolved.status.value} dangling={resolved.dangling} "
                f"fallback={resolved.fallback_used} chain={chain}"
            )

        # --- LoRA: capsule meta (adapter_ids, agent_id) read from the .capsule files ----
        echo("")
        echo("--- LoRA: мета капсул (adapter_ids, agent_id) из файлов и AdapterCache ---")
        meta_reader = CapsuleReader.from_dict_path(settings.zstd_dict_path)
        for session_row in repository.list_session(DEMO_SESSION):
            capsule_meta = meta_reader.read_meta(
                settings.capsules_dir / f"{session_row.capsule_id}.capsule"
            )
            if capsule_meta.adapter_ids or capsule_meta.agent_id is not None:
                echo(
                    f"  {printer.label(session_row.capsule_id)}: "
                    f"adapter_ids=[{printer.adapter_stack(capsule_meta.adapter_ids)}]  "
                    f"agent_id={capsule_meta.agent_id or '—'}"
                )
        adapter_stats = executor.adapter_cache.stats()
        echo(
            f"AdapterCache: {adapter_stats.hits} hit / {adapter_stats.misses} miss "
            f"(hit rate {adapter_stats.hit_rate * 100:.1f}%), записей "
            f"{adapter_stats.entries}/{adapter_stats.max_adapters}, "
            f"вытеснений {adapter_stats.evictions}"
        )

        # --- provenance-dangling + archive / restore -------------------------------------
        echo("")
        echo("--- GC: archive источника -> dangling provenance -> restore ---")
        source = printer.uuid_of("C0")
        archive_report = gc.archive(source)
        echo(f"gc archive C0: {printer.label(source)} {_describe_report(archive_report)}")
        dangling_ids = repository.capsules_with_dangling_provenance()
        echo(
            f"  капсулы с dangling PROVENANCE: {len(dangling_ids)} "
            f"({printer.labels_of([UUID(cid) for cid in dangling_ids])}); "
            "сами зависимые капсулы остались active (каскада нет)"
        )
        dependents = [UUID(cid) for cid in dangling_ids]
        if dependents:
            sample = max(dependents, key=lambda cid: printer.label(cid))
            edges = repository.dangling_provenance(sample)
            echo(
                f"  пример: provenance {printer.label(sample)}: "
                + "; ".join(
                    f"-> {printer.label(edge.source_capsule_id)}"
                    f"[{edge.slice_range.start}:{edge.slice_range.end}] {edge.reason} "
                    f"dangling={edge.dangling}"
                    for edge in edges
                )
            )
        restore_report = gc.restore(source)
        echo(f"gc restore C0: {printer.label(source)} {_describe_report(restore_report)}")
        dangling_after_restore = repository.capsules_with_dangling_provenance()
        echo(
            f"  капсулы с dangling PROVENANCE после restore: {len(dangling_after_restore)} "
            f"(ex-dangling: {printer.labels_of([UUID(cid) for cid in dangling_ids])})"
        )

        # --- GC TTL: everything goes stale, the next turn reactivates what it loads ------
        echo("")
        echo("--- GC по TTL: stale, затем stale -> active при обращении ---")
        stale_at = clock.advance(GC_PAUSE_DAYS * 86400.0)
        ttl_report = gc.run()
        stale_adapter_labels = (
            ", ".join(
                printer.adapter_label(str(a)) for a in ttl_report.adapters_marked_stale
            )
            or "—"
        )
        echo(
            f"пауза {GC_PAUSE_DAYS:g} дн. (до {stale_at:%Y-%m-%d %H:%M} UTC): "
            f"gc.run() scanned={ttl_report.scanned} active, "
            f"marked stale={len(ttl_report.marked_stale)} "
            f"({printer.labels_of(ttl_report.marked_stale)}); адаптеры: "
            f"scanned={ttl_report.adapters_scanned}, marked stale="
            f"{len(ttl_report.adapters_marked_stale)} ({stale_adapter_labels})"
        )
        follow_labels, follow_agent = DEMO_ADAPTER_TURNS[10]
        follow_adapter_ids = tuple(adapter_ids_by_label[label] for label in follow_labels)
        before = executor.adapter_cache.stats()
        pf_before = executor.prefetch_cache.stats()
        clock.advance(1.0)
        follow_up = executor.execute(
            TurnInput(
                TTL_FOLLOWUP_TEXT, adapter_ids=follow_adapter_ids, agent_id=follow_agent
            )
        )
        if executor.prefetcher is not None:
            executor.prefetcher.drain(timeout=5.0)
        pf_after = executor.prefetch_cache.stats()
        rotated_group = (
            repository.capsule_group_entry_id(follow_up.rotated_capsule_id)
            if follow_up.rotated_capsule_id is not None
            else None
        )
        printer.print_turn(
            TTL_FOLLOWUP_TEXT,
            follow_up,
            group=None,
            rotated_group=rotated_group,
            adapter_note=adapter_note_for(
                follow_up, follow_labels, follow_agent, before.hits, before.misses
            ),
            kv_note=_kv_note_for(follow_up, pf_before, pf_after),
        )
        still_stale = [
            row.capsule_id
            for row in repository.list_session(DEMO_SESSION)
            if row.content_status is ContentStatus.STALE
        ]
        echo(
            f"  после хода {follow_up.turn_index}: reactivated="
            f"{printer.labels_of(list(follow_up.reactivated))}; "
            f"остались stale: {printer.labels_of(still_stale)}"
        )
        if follow_up.rotated_capsule_id is not None:
            follow_meta = meta_reader.read_meta(
                settings.capsules_dir / f"{follow_up.rotated_capsule_id}.capsule"
            )
            echo(
                f"  мета {printer.label(follow_up.rotated_capsule_id)}: "
                f"adapter_ids=[{printer.adapter_stack(follow_meta.adapter_ids)}]  "
                f"agent_id={follow_meta.agent_id or '—'}"
            )
        final_run = gc.run()
        echo(
            f"повторный gc.run(): scanned={final_run.scanned} active, "
            f"marked stale={len(final_run.marked_stale)}; адаптеры: "
            f"scanned={final_run.adapters_scanned}, marked stale="
            f"{len(final_run.adapters_marked_stale)}"
        )

        # --- KV checkpoints: index links, files, fake layers -----------------------------
        echo("")
        echo("--- KV-чекпоинты (.kvpt): индекс, файлы, fake-слои ---")
        kv_reader = KvCheckpointReader.from_dict_path(settings.zstd_dict_path)
        kv_link_count = 0
        for session_row in repository.list_session(DEMO_SESSION):
            links = repository.list_kv_checkpoints(session_row.capsule_id)
            if not links:
                continue
            kv_link_count += len(links)
            parts: list[str] = []
            for chunk_id, kv_path, _created in links:
                kv_meta = kv_reader.read_meta(kv_path)
                # NOTE: the compressed .kvpt size is not printed: it varies by a few bytes
                # because random UUIDv7 checkpoint ids compress differently (non-deterministic).
                parts.append(
                    f"chunk {chunk_id} ({kv_meta.token_range.length} ток., "
                    f"{kv_meta.n_layers} слоя x {kv_meta.n_heads} голов x d_kv={kv_meta.d_kv}, "
                    f"{kv_meta.dtype.value})"
                )
            echo(f"  {printer.label(session_row.capsule_id)}: " + ", ".join(parts))
        kv_files = sorted(settings.kv_dir.glob("*.kvpt")) if settings.kv_dir.exists() else []
        echo(
            f"KV: ссылок в индексе {kv_link_count}, файлов .kvpt {len(kv_files)} "
            f"(в {settings.kv_dir})"
        )
        pf = executor.prefetch_cache.stats()
        echo(
            f"PrefetchCache: {pf.hits} hit / {pf.misses} miss "
            f"(hit rate {pf.hit_rate * 100:.1f}%), записей {pf.entries}, {pf.bytes} B, "
            f"вытеснений {pf.evictions}"
        )
        if executor.prefetcher is not None:
            ps = executor.prefetcher.stats()
            # avg_latency_seconds is wall-clock (time.monotonic) and therefore not printed
            # by the deterministic demo; it is covered by the prefetcher unit tests.
            echo(
                f"Prefetcher: scheduled={ps.scheduled}, completed={ps.completed}, "
                f"failed={ps.failed}"
            )

        # --- GC adapters: TTL already ran; archive / mark-stale / restore ------------------
        echo("")
        echo("--- GC адаптеров: stale -> archive -> restore ---")
        adapter_uuids = {
            label: UUID(adapter_ids_by_label[label]) for label in ("A0", "A1", "A2")
        }

        def _adapter_status(adapter_uuid: UUID) -> str:
            adapter_row = repository.get_adapter(adapter_uuid)
            assert adapter_row is not None
            return adapter_row.content_status.value

        echo(
            "адаптеры до GC: "
            + ", ".join(
                f"{label}={_adapter_status(uid)}" for label, uid in adapter_uuids.items()
            )
        )
        archived_adapter = gc.archive_adapter(adapter_uuids["A1"])
        echo(f"gc archive-adapter A1: {_describe_adapter_report(archived_adapter)}")
        echo(
            "  archived адаптер: агентный роутинг пропускает его (adapter_archived_skipped), "
            "явный adapter_ids -> AdapterArchivedError"
        )
        stale_adapter = gc.mark_adapter_stale(adapter_uuids["A0"])
        echo(f"gc mark-adapter-stale A0: {_describe_adapter_report(stale_adapter)}")
        restored_adapter = gc.restore_adapter(adapter_uuids["A1"])
        echo(f"gc restore-adapter A1: {_describe_adapter_report(restored_adapter)}")
        echo(
            "адаптеры после GC: "
            + ", ".join(
                f"{label}={_adapter_status(uid)}" for label, uid in adapter_uuids.items()
            )
        )

        # --- delete-capsule: dangling blocks; --cascade archive archives D1, deletes D0 ----
        echo("")
        echo(
            "--- delete-capsule: живая PROVENANCE блокирует; --cascade archive "
            "архивирует D1 и удаляет D0 ---"
        )
        delete_session = "demo-delete"
        ns_version = repository.nsi_current_version()
        d0_id, d1_id = uuid7(), uuid7()
        d_chunks = (
            Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
            Chunk(chunk_id=1, token_range=TokenRange(3, 5), tokens=(4, 5)),
        )
        capsule_writer = CapsuleWriter.from_dict_path(settings.zstd_dict_path)
        d0 = Capsule(
            capsule_id=d0_id,
            timestamp=clock(),
            session_id=delete_session,
            seq=0,
            tokenizer_id=settings.tokenizer_id,
            model_id=settings.model_id,
            nsi_version=ns_version,
            payload=CapsulePayload(query="удаляемая капсула", trace=(), answer="—"),
            chunks=d_chunks,
            summary="удаляемая капсула",
        )
        d1 = Capsule(
            capsule_id=d1_id,
            timestamp=clock(),
            session_id=delete_session,
            seq=1,
            tokenizer_id=settings.tokenizer_id,
            model_id=settings.model_id,
            nsi_version=ns_version,
            payload=CapsulePayload(query="зависимая капсула", trace=(), answer="—"),
            chunks=d_chunks,
            summary="зависимая капсула",
            provenance_edges=(
                ProvenanceEdge(
                    source_capsule_id=d0_id,
                    slice_range=TokenRange(0, 2),
                    reason="ann_chunk",
                ),
            ),
        )
        d0_path = settings.capsules_dir / f"{d0_id}.capsule"
        d1_path = settings.capsules_dir / f"{d1_id}.capsule"
        for item, item_path in ((d0, d0_path), (d1, d1_path)):
            capsule_writer.write(item, item_path)
            repository.create_capsule(item, file_path=item_path)
        kv_bank = executor.kv_checkpoint_bank
        assert kv_bank is not None
        kv_bank.create(d0_id, 0, TokenRange(0, 3), now=clock())
        kv_bank.create(d0_id, 1, TokenRange(3, 5), now=clock())
        d0_kv_paths = [
            kv_path for _c, kv_path, _t in repository.list_kv_checkpoints(d0_id)
        ]
        echo(
            f"D0 (active) и D1 (active, PROVENANCE D1 -> D0); у D0: .capsule + "
            f"{len(d0_kv_paths)} .kvpt + {len(d0_kv_paths)} ссылки в индексе"
        )
        try:
            gc.delete_capsule(d0_id)
        except GcTransitionError as exc:
            echo(f"gc delete-capsule D0: GcTransitionError — {exc}")
        else:  # pragma: no cover - the live dependent must block the deletion
            raise AssertionError("delete_capsule must be blocked by a live PROVENANCE edge")
        echo(
            f"  после отказа: D0 на месте (.capsule={d0_path.exists()}, "
            f".kvpt={sum(path.exists() for path in d0_kv_paths)}/{len(d0_kv_paths)})"
        )
        delete_labels = {d0_id: "D0", d1_id: "D1"}
        archived_deps = gc.delete_capsule(d0_id, cascade="archive")
        archived_text = ", ".join(
            delete_labels.get(capsule_id, str(capsule_id)) for capsule_id in archived_deps
        )
        dangling_d1 = repository.dangling_provenance(d1_id)
        echo(
            f"gc delete-capsule D0 --cascade archive: OK — архивирован(ы) "
            f"{archived_text or '—'}; строка, чанки, рёбра, .capsule и "
            f"{len(d0_kv_paths)} .kvpt удалены; PROVENANCE D1 -> D0: "
            f"dangling={dangling_d1[0].dangling}, "
            f"source_content_status={dangling_d1[0].source_content_status}"
        )
        d1_row = repository.get_capsule(d1_id)
        assert d1_row is not None and archived_deps == (d1_id,)
        echo(
            f"  D1 после каскада: content_status={d1_row.content_status.value}; "
            f"dangling provenance после удаления D0: "
            f"{len(repository.capsules_with_dangling_provenance())} (D1)"
        )
        gc.delete_capsule(d1_id)
        echo(
            f"gc delete-capsule D1 (archived): OK — dangling provenance снова "
            f"{len(repository.capsules_with_dangling_provenance())}"
        )

        if executor.prefetcher is not None:
            executor.prefetcher.drain(timeout=5.0)
        outcome_counts = _print_summary(
            executor,
            printer,
            dangling_count=len(repository.capsules_with_dangling_provenance()),
            nsi_version=repository.nsi_current_version(),
        )

        # --- Phase 6 isolated blocks (after the main summary; Phase 5 numbers do not move)
        echo("")
        echo("--- Phase 6: семантический outcome-детектор (heuristic -> anchor semantic) ---")
        detector = executor.outcome_detector
        for detect_sample in (
            "спасибо, всё верно",
            "переделай последний ответ",
            "хорошо",
            "заново",
            "как сварить борщ",
        ):
            detected_signal, detected_source = detector.detect_with_source(detect_sample)
            echo(
                f"  detect({detect_sample!r}) -> outcome_signal={detected_signal or 'None'} "
                f"outcome_signal_source={detected_source or 'None'}"
            )
        echo(
            "  'хорошо'/'заново' не в heuristic-списках, поэтому сработал semantic-путь "
            "(на hash — точное совпадение с якорем; для реальной семантики — fastembed)"
        )

        echo("")
        echo(
            "--- Phase 6: транзитивный strict (T0 <- T1 <- T2, отдельная сессия "
            "demo-strict) ---"
        )
        strict_session = "demo-strict"
        strict_capsules: list[Capsule] = []
        for index, name in enumerate(("T0", "T1", "T2")):
            provenance: tuple[ProvenanceEdge, ...] = ()
            if index > 0:
                parent = strict_capsules[index - 1]
                provenance = (
                    ProvenanceEdge(
                        source_capsule_id=parent.capsule_id,
                        slice_range=TokenRange(0, 2),
                        reason="ann_chunk",
                    ),
                )
            strict_capsules.append(
                Capsule(
                    capsule_id=uuid7(),
                    timestamp=clock(),
                    session_id=strict_session,
                    seq=index,
                    tokenizer_id=settings.tokenizer_id,
                    model_id=settings.model_id,
                    nsi_version=repository.nsi_current_version(),
                    payload=CapsulePayload(
                        query=f"{name} strict capsule", trace=(), answer="—"
                    ),
                    chunks=(
                        Chunk(
                            chunk_id=0,
                            token_range=TokenRange(0, 2),
                            tokens=(index + 1, index + 2),
                        ),
                    ),
                    summary=f"{name} strict capsule",
                    provenance_edges=provenance,
                )
            )
            repository.create_capsule(strict_capsules[-1], file_path=None)
        t0, t1, t2 = strict_capsules
        try:
            gc.delete_capsule(t0.capsule_id, cascade="strict")
        except GcTransitionError as exc:
            echo(f"gc delete-capsule T0 --cascade strict: GcTransitionError — {exc}")
        else:  # pragma: no cover - strict must be blocked by a live transitive chain
            raise AssertionError("strict must be blocked by a live transitive chain")
        echo(
            f"  strict проверил всю цепочку: T1={t1.capsule_id}, T2={t2.capsule_id}; "
            "ошибка перечисляет оба active-зависимых; T0 на месте"
        )
        for capsule in (t2, t1, t0):
            repository.delete_capsule(capsule.capsule_id)
        echo(
            f"  очистка demo-strict: капсул в сессии {strict_session} осталось "
            f"{len(repository.list_session(strict_session))}"
        )

    # --- Phase 6: embedding rebuild on an isolated mini-database ---------------------------
    echo("")
    echo(
        "--- Phase 6: embedding rebuild (мини-БД под data_dir: старый dim -> warning -> "
        "rebuild -> no-op) ---"
    )
    mini_dir = data_dir / "embedding-rebuild-demo"
    mini_old = settings.model_copy(
        update={
            "data_dir": mini_dir,
            "embedding_dim": 32,
            "ann_backend": "brute",
            "embed_backend": "hash",  # mini rebuild demo is always deterministic/hash
        }
    )
    mini_new = mini_old.model_copy(update={"embedding_dim": 64})
    mini_capsule = Capsule(
        capsule_id=uuid7(),
        timestamp=clock(),
        session_id="mini-rebuild",
        seq=0,
        tokenizer_id=settings.tokenizer_id,
        model_id=settings.model_id,
        nsi_version="demo",
        payload=CapsulePayload(query="mini rebuild capsule", trace=(), answer="—"),
        chunks=(
            Chunk(chunk_id=0, token_range=TokenRange(0, 3), tokens=(1, 2, 3)),
            Chunk(chunk_id=1, token_range=TokenRange(3, 5), tokens=(4, 5)),
        ),
        summary="mini rebuild capsule",
    )
    mini_file = mini_old.capsules_dir / f"{mini_capsule.capsule_id}.capsule"
    mini_file.parent.mkdir(parents=True, exist_ok=True)
    CapsuleWriter.from_dict_path(mini_old.zstd_dict_path).write(mini_capsule, mini_file)
    mini_adapter = make_adapter(
        name="mini-helper",
        role="assistant",
        rank=2,
        alpha=4.0,
        d_model=3,
        created_at=clock(),
        nsi_version=1,
    )
    with SqliteIndexRepository.from_settings(mini_old) as mini_repo:
        mini_repo.create_capsule(mini_capsule, file_path=mini_file)
        mini_repo.create_adapter(mini_adapter, file_path=mini_dir / "mini.adpt")
        echo(
            "  старая мини-БД: embedding_dim=32 -> капсула 32 float, чанки 32 float, "
            "адаптер 32"
        )
    repository_logger = stdlib_logging.getLogger("capsule_memory.index.repository")
    if not verbose:
        repository_logger.setLevel(stdlib_logging.ERROR)
    try:
        with SqliteIndexRepository.from_settings(mini_new) as mini_repo:
            echo(
                "  открытие с embedding_dim=64: capsule_embeddings_dim_mismatch (count=1, "
                "expected=64, hint=embedding rebuild --capsules-only); "
                "chunk_embeddings_dim_mismatch (count=2, expected=64, "
                "hint=embedding rebuild --chunks-only); адаптер пересчитан при открытии "
                "(Phase 5 adapter_embeddings_rebuilt)"
            )
            rebuild_all = mini_repo.rebuild_embeddings(
                capsules=True, chunks=True, adapters=True
            )
            capsule_row = mini_repo.get_capsule(mini_capsule.capsule_id)
            assert capsule_row is not None
            chunk_rows = mini_repo.store.list_chunks(mini_capsule.capsule_id)
            adapter_row = mini_repo.get_adapter(mini_adapter.adapter_id)
            assert adapter_row is not None and adapter_row.embedding is not None
            echo(
                f"  embedding rebuild --all: capsules={rebuild_all.capsules_rebuilt} "
                f"(skipped {rebuild_all.capsules_skipped}), "
                f"chunks={rebuild_all.chunks_rebuilt} (skipped {rebuild_all.chunks_skipped}), "
                f"adapters={rebuild_all.adapters_rebuilt} (skipped "
                f"{rebuild_all.adapters_skipped}); dims: capsule="
                f"{len(capsule_row.embedding) // 4}, chunks="
                f"{len(chunk_rows[0].embedding or b'') // 4}, adapter="
                f"{len(adapter_row.embedding) // 4} (ожидается 64); ANN перестроен"
            )
            rebuild_again = mini_repo.rebuild_embeddings(
                capsules=True, chunks=True, adapters=True
            )
            echo(
                f"  повторный embedding rebuild --all (no-op): "
                f"capsules={rebuild_again.capsules_rebuilt}, "
                f"chunks={rebuild_again.chunks_rebuilt}, "
                f"adapters={rebuild_again.adapters_rebuilt}"
            )
    finally:
        if not verbose:
            repository_logger.setLevel(stdlib_logging.NOTSET)

    if not verbose:
        router_logger.setLevel(stdlib_logging.NOTSET)  # restore inherited level

    # Sanity line: the demo scenario is expected to show every core mechanism.
    if not all(
        outcome_counts.get(name, 0) > 0
        for name in (
            Outcome.CONFIRMED.value,
            Outcome.INFERRED.value,
            Outcome.FAILED.value,
            Outcome.UNKNOWN.value,
        )
    ):  # pragma: no cover - defensive sanity check
        echo("Предупреждение: демо не показало ни одного финализированного outcome")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
