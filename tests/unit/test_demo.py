"""Tests for the Phase 5 CLI demo (Typer CliRunner, deterministic scenario)."""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from capsule_memory.cli.app import app as root_app
from capsule_memory.cli.demo import DEMO_TEXTS, app

DICT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "zstd.dict"
SEED_PATH = Path(__file__).resolve().parents[2] / "config" / "nsi_seed.yaml"
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
runner = CliRunner()


def _invoke(*extra: str, data_dir: Path) -> object:
    return runner.invoke(
        app,
        [
            "--data-dir",
            str(data_dir),
            "--dict-path",
            str(DICT_PATH),
            "--seed-path",
            str(SEED_PATH),
            *extra,
        ],
    )


def _out(result: object) -> str:
    output = getattr(result, "output", "")
    stderr = getattr(result, "stderr", "")
    return str(output) + (str(stderr) if stderr else "")


def test_demo_runs_full_phase4_cycle_and_prints_summary(tmp_path: Path) -> None:
    data_dir = tmp_path / "demo_data"
    result = _invoke(data_dir=data_dir)
    assert result.exit_code == 0, _out(result)
    out = _out(result)

    assert len(DEMO_TEXTS) == 9
    assert "Capsule Memory — Phase 6 demo" in out
    assert "финал прототипа" in out
    assert "fake LoRA/KV-значения" in out
    assert "ann=faiss  embed_dim=64  embed_backend=hash" in out
    assert (
        "KV: layers=2, heads=4, d_kv=64, dtype=float32; prefetch: min_score=0.5, "
        "semantic_top_k=2, cache_max=268435456 B, skip_outcomes=failed; adapter router: "
        "top_k=2, min_score=0.5"
    ) in out
    assert "GC TTL: 30 дн. (адаптеры: 30 дн.)" in out

    # NSI: seed (4 groups + 2 agents) -> add entries -> merge -> resolve with chain
    assert (
        "NSI: seed nsi_seed.yaml -> версия 1 "
        "(записей: 6 — misc, general, code, math, code-agent, math-agent)"
    ) in out
    assert (
        "NSI: add 'борщ' -> entry_id=borsch (версия 2); "
        "add 'суп' -> entry_id=soup (версия 3)"
    ) in out
    assert "NSI: merge borsch -> soup (версия 4)" in out
    assert (
        "NSI: текущая версия 4, записей 8: borsch[merged], code[active], "
        "code-agent[active], general[active], math[active], math-agent[active], "
        "misc[active], soup[active]"
    ) in out
    assert "C1: nsi_version=3 IN_GROUP=borsch => soup (суп) status=active dangling=False" in out
    assert "chain=borsch->soup(merged)" in out
    assert "C6: nsi_version=4 IN_GROUP=soup => soup (суп) status=active dangling=False" in out
    assert "Ход 3 | «как сварить борщ» | группа: borsch" in out
    assert "ротация -> C1: 102 ток., retention=last_turn, группа=borsch (draft)" in out
    assert "ротация -> C6: 185 ток., retention=last_user_only, группа=soup (draft)" in out

    # LoRA adapter bank: 3 adapters with fake values + AGENT_USES edges
    assert "--- LoRA-банк: адаптеры (fake values) и AGENT_USES ---" in out
    assert (
        "adapter A0: code-helper (role=code-assistant, rank=8, alpha=8, d_model=64, "
        "target_modules=q_proj,v_proj, dtype=float32) [nsi_version=3] agents=code-agent"
    ) in out
    assert "adapter A1: code-reviewer (role=code-review, rank=8" in out
    assert "adapter A2: math-reasoner (role=math-reasoning, rank=8" in out
    assert "AGENT_USES code-agent -> A0, A1" in out
    assert "AGENT_USES math-agent -> A2" in out
    assert len(list((data_dir / "adapters").glob("*.adpt"))) == 3

    # Phase 5: semantic routing demo in an isolated second executor/session (one turn,
    # no rotation), hash backend exact match + honest warning about approximate semantics
    assert (
        "--- Семантический роутинг адаптеров (отдельная сессия demo-semantic, "
        "один ход, без ротации) ---"
    ) in out
    assert (
        "ВНИМАНИЕ: embed_backend=hash: семантика приближённая (совпадение токенов, "
        "не смысла); для реальной семантики — uv sync --extra fastembed + "
        "embed_backend=fastembed"
    ) in out
    assert (
        "порог: adapter_router_top_k=2, adapter_router_min_score=0.5; "
        "запрос: «code-reviewer code-review»"
    ) in out
    assert "routing_source=semantic; адаптеры: A1(code-reviewer)  [scores: 1.0000]" in out
    assert (
        "сессия demo-semantic: ходов=1, ротация=нет, капсул в сессии: 0; "
        "основная сессия demo-session не затронута"
    ) in out
    # routing_source per turn: 3 explicit (3,6,10), 3 agent (4,5,8), 4 none (1,2,7,9)
    assert out.count("  routing : explicit") == 3
    assert out.count("  routing : agent") == 3
    assert out.count("  routing : none") == 4

    # adapter routing: explicit stack (order kept), agent stack (sorted by name), cache hits
    assert (
        "адаптеры: A1(code-reviewer), A0(code-helper)  [source=explicit, agent=—]  "
        "| adapter-cache: +0 hit / +2 miss (итого 0 hit / 2 miss, записей 2)"
    ) in out
    assert (
        "адаптеры: A0(code-helper), A1(code-reviewer)  [source=agent, agent=code-agent]  "
        "| adapter-cache: +2 hit / +0 miss (итого 2 hit / 2 miss, записей 2)"
    ) in out
    assert (
        "адаптеры: A2(math-reasoner)  [source=agent, agent=math-agent]  "
        "| adapter-cache: +0 hit / +1 miss (итого 2 hit / 3 miss, записей 3)"
    ) in out
    # explicit adapter wins, agent is recorded as context only
    assert (
        "адаптеры: A0(code-helper)  [source=explicit, agent=math-agent]  "
        "| adapter-cache: +1 hit / +0 miss (итого 3 hit / 3 miss, записей 3)"
    ) in out
    assert (
        "адаптеры: A2(math-reasoner), A0(code-helper)  [source=explicit, agent=—]  "
        "| adapter-cache: +2 hit / +0 miss (итого 7 hit / 3 miss, записей 3)"
    ) in out

    # Phase 4: KV checkpoints on demand load + prefetch (PrefetchCache hit/miss, prefetch_hit).
    # Turn 3: first demand load of C0 -> fake prefill + checkpoint create; DRAFT C1 prefetched
    # (no outcome filter), so the PrefetchCache sees its first miss.
    assert (
        "KV      : checkpoint_used=0 checkpoint_created=1 prefetch_hit=0  | PrefetchCache: "
        "+0 hit / +1 miss (итого 0 hit / 1 miss, записей 1, 2001 B)"
    ) in out
    # Turn 4: prefetched capsule C1 is consumed (prefetch_hit=1), its KV checkpoints are
    # created on this first demand load.
    assert (
        "KV      : checkpoint_used=0 checkpoint_created=1 prefetch_hit=1  | PrefetchCache: "
        "+1 hit / +1 miss (итого 1 hit / 2 miss, записей 2, 49544 B)"
    ) in out
    # Turn 5: C0's checkpoints are loaded from .kvpt (used=1), a new capsule adds checkpoints.
    assert (
        "KV      : checkpoint_used=1 checkpoint_created=1 prefetch_hit=1  | PrefetchCache: "
        "+2 hit / +1 miss (итого 3 hit / 3 miss, записей 3, 91250 B)"
    ) in out
    # Turn 10 (TTL follow-up): checkpoints reused, prefetched KV checkpoints consumed.
    # Phase 5: prefetch_skip_outcomes=("failed",) excludes failed targets from prefetch
    # (scheduled 23 -> 20), so the PrefetchCache totals changed (15/6, 5 entries, 185714 B).
    assert (
        "KV      : checkpoint_used=1 checkpoint_created=1 prefetch_hit=1  | PrefetchCache: "
        "+1 hit / +2 miss (итого 15 hit / 6 miss, записей 5, 185714 B)"
    ) in out
    assert out.count("checkpoint_created=1") == 8  # turns 3..10
    assert out.count("checkpoint_used=1") == 6  # turns 5..10

    # KV section: index links, .kvpt files, fake layer shapes
    assert "--- KV-чекпоинты (.kvpt): индекс, файлы, fake-слои ---" in out
    assert "  C0: chunk 0 (8 ток., 2 слоя x 4 голов x d_kv=64, float32)" in out
    assert "  C7: chunk 4 (64 ток., 2 слоя x 4 голов x d_kv=64, float32)" in out
    assert (
        f"KV: ссылок в индексе 30, файлов .kvpt 30 (в {data_dir / 'kv'})"
    ) in out
    assert (
        "PrefetchCache: 15 hit / 6 miss (hit rate 71.4%), записей 5, 185714 B, вытеснений 0"
    ) in out
    assert "Prefetcher: scheduled=20, completed=20, failed=0" in out
    assert len(list((data_dir / "kv").glob("*.kvpt"))) == 30

    # capsule meta (read back from the .capsule files) with adapter_ids and agent_id
    assert "--- LoRA: мета капсул (adapter_ids, agent_id) из файлов и AdapterCache ---" in out
    assert "  C1: adapter_ids=[A1(code-reviewer), A0(code-helper)]  agent_id=—" in out
    assert (
        "  C2: adapter_ids=[A0(code-helper), A1(code-reviewer)]  agent_id=code-agent" in out
    )
    assert "  C3: adapter_ids=[A2(math-reasoner)]  agent_id=math-agent" in out
    assert "  C4: adapter_ids=[A0(code-helper)]  agent_id=math-agent" in out
    assert (
        "  C6: adapter_ids=[A0(code-helper), A1(code-reviewer)]  agent_id=code-agent" in out
    )
    assert "AdapterCache: 5 hit / 3 miss (hit rate 62.5%), записей 3/32, вытеснений 0" in out

    # slice semantics: chunk-ANN selections and trailing-window fallbacks
    assert "C0[0:8 ANN 1.00 miss]" in out
    assert "C1[38:102 FALLBACK miss]" in out
    assert "C0[0:8 ANN 1.00 HIT]" in out
    assert "C1[38:102 FALLBACK HIT]" in out
    assert "срез: top_k=3, min_score=0.5, fallback=64 ток." in out

    # cold start, rotations with both retention modes, cache hits and watermark evictions
    assert "— (холодный старт)" in out
    assert "retention=last_turn" in out and "retention=last_user_only" in out
    assert "кэш: 5 hit / 24 miss, hit rate 17.2%" in out
    assert "вытеснений 12 (3920 B)" in out
    assert "занято 3384/4000 B (watermarks 3600/2800 B), записей 12" in out
    assert "вытесн.: C2[122:186], C1[53:61]" in out

    # outcome finalization: turn-based, time-based via tick
    assert "C0 -> confirmed (window_turns)" in out
    assert "C2 -> inferred (window_turns)" in out
    assert "C3 -> failed (window_turns)" in out
    assert "C6 -> confirmed (window_seconds)" in out
    assert "C7 -> unknown (window_seconds)" in out
    assert "outcomes: confirmed=4, inferred=1, unknown=1, failed=2, draft=1" in out

    # provenance-dangling: archive source -> dependents dangling -> restore -> cleared
    assert "--- GC: archive источника -> dangling provenance -> restore ---" in out
    assert "gc archive C0: C0 " in out and "active -> archived (archive)" in out
    assert "капсулы с dangling PROVENANCE: 5 (C1, C2, C3, C4, C6)" in out
    assert "сами зависимые капсулы остались active (каскада нет)" in out
    assert "ann_chunk dangling=True" in out
    assert "gc restore C0: C0 " in out and "archived -> active (restore)" in out
    assert "капсулы с dangling PROVENANCE после restore: 0 (ex-dangling: C1, C2, C3, C4, C6)" in out

    # GC TTL: run marks capsules AND adapters stale, the follow-up turn reactivates what it loads
    assert "--- GC по TTL: stale, затем stale -> active при обращении ---" in out
    assert (
        "gc.run() scanned=8 active, marked stale=8 (C0, C1, C2, C3, C4, C5, C6, C7); "
        "адаптеры: scanned=3, marked stale=3 (A0, A1, A2)"
    ) in out
    assert "Ход 10 | «как сварить борщ»" in out
    assert "reactiv.: C7, C1, C3 (stale -> active)" in out
    assert "после хода 10: reactivated=C7, C1, C3; остались stale: C0, C2, C4, C5, C6" in out
    assert (
        "повторный gc.run(): scanned=4 active, marked stale=0; адаптеры: scanned=2, "
        "marked stale=0"
    ) in out
    assert (
        "мета C8: adapter_ids=[A2(math-reasoner), A0(code-helper)]  agent_id=—" in out
    )

    # GC adapters: TTL run left A1 stale (A0/A2 were revived by turn 10); archive -> restore
    assert "--- GC адаптеров: stale -> archive -> restore ---" in out
    assert "адаптеры до GC: A0=active, A1=stale, A2=active" in out
    assert re.search(
        rf"gc archive-adapter A1: adapter {UUID_RE}: stale -> archived \(archive\)", out
    )
    assert re.search(
        rf"gc mark-adapter-stale A0: adapter {UUID_RE}: active -> stale \(manual\)", out
    )
    assert re.search(
        rf"gc restore-adapter A1: adapter {UUID_RE}: archived -> active \(restore\)", out
    )
    assert "адаптеры после GC: A0=stale, A1=active, A2=active" in out

    # delete-capsule: dangling blocks; --cascade archive archives D1 and deletes D0
    assert (
        "--- delete-capsule: живая PROVENANCE блокирует; --cascade archive "
        "архивирует D1 и удаляет D0 ---"
    ) in out
    assert (
        "D0 (active) и D1 (active, PROVENANCE D1 -> D0); у D0: .capsule + 2 .kvpt + "
        "2 ссылки в индексе"
    ) in out
    assert re.search(
        rf"gc delete-capsule D0: GcTransitionError — cannot delete capsule {UUID_RE}: "
        rf"still referenced by live PROVENANCE from capsule\(s\): {UUID_RE} "
        r"\(archive them first\)",
        out,
    )
    assert "  после отказа: D0 на месте (.capsule=True, .kvpt=2/2)" in out
    assert "gc archive D1:" not in out  # no manual archive step any more
    assert re.search(
        r"gc delete-capsule D0 --cascade archive: OK — архивирован\(ы\) D1; "
        r"строка, чанки, рёбра, \.capsule и 2 \.kvpt удалены; "
        r"PROVENANCE D1 -> D0: dangling=True, source_content_status=None",
        out,
    )
    assert (
        "  D1 после каскада: content_status=archived; dangling provenance после "
        "удаления D0: 1 (D1)"
    ) in out
    assert "gc delete-capsule D1 (archived): OK — dangling provenance снова 0" in out

    # Phase 6 isolated blocks after the main summary: the Phase 5 numbers above are intact
    assert "--- Phase 6: семантический outcome-детектор (heuristic -> anchor semantic) ---" in out
    assert (
        "detect('спасибо, всё верно') -> outcome_signal=confirmed "
        "outcome_signal_source=heuristic"
    ) in out
    assert (
        "detect('переделай последний ответ') -> outcome_signal=failed "
        "outcome_signal_source=heuristic"
    ) in out
    assert (
        "detect('хорошо') -> outcome_signal=confirmed outcome_signal_source=semantic"
    ) in out
    assert (
        "detect('заново') -> outcome_signal=failed outcome_signal_source=semantic"
    ) in out
    assert "detect('как сварить борщ') -> outcome_signal=None outcome_signal_source=None" in out

    assert (
        "--- Phase 6: транзитивный strict (T0 <- T1 <- T2, отдельная сессия "
        "demo-strict) ---"
    ) in out
    strict_match = re.search(
        rf"gc delete-capsule T0 --cascade strict: GcTransitionError — cannot delete "
        rf"capsule {UUID_RE} with cascade='strict': still referenced by PROVENANCE from "
        rf"capsule\(s\): ({UUID_RE}), ({UUID_RE})",
        out,
    )
    assert strict_match is not None
    assert strict_match.group(1) != strict_match.group(2)
    assert "strict проверил всю цепочку:" in out
    assert "ошибка перечисляет оба active-зависимых; T0 на месте" in out
    assert "очистка demo-strict: капсул в сессии demo-strict осталось 0" in out

    assert (
        "--- Phase 6: embedding rebuild (мини-БД под data_dir: старый dim -> warning -> "
        "rebuild -> no-op) ---"
    ) in out
    assert (
        "старая мини-БД: embedding_dim=32 -> капсула 32 float, чанки 32 float, адаптер 32"
    ) in out
    assert "capsule_embeddings_dim_mismatch (count=1, expected=64" in out
    assert "chunk_embeddings_dim_mismatch (count=2, expected=64" in out
    assert (
        "embedding rebuild --all: capsules=1 (skipped 0), chunks=2 (skipped 0), "
        "adapters=0 (skipped 0); dims: capsule=64, chunks=64, adapter=64 (ожидается 64); "
        "ANN перестроен"
    ) in out
    assert (
        "повторный embedding rebuild --all (no-op): capsules=0, chunks=0, adapters=0"
    ) in out
    assert (data_dir / "embedding-rebuild-demo" / "index.db").exists()

    # summary
    assert "капсул создано: 9" in out
    assert "NSI: текущая версия 4; dangling provenance: 0 капсул" in out
    assert (
        f"адаптеры: 3 (файлы в {data_dir / 'adapters'}); AdapterCache: 7 hit / 3 miss, "
        "hit rate 70.0%, записей 3/32"
    ) in out
    assert (
        f"kv: ссылок в индексе 30, файлов .kvpt 30 (в {data_dir / 'kv'}); PrefetchCache: "
        "15 hit / 6 miss, hit rate 71.4%, записей 5, 185714 B, вытеснений 0; Prefetcher: "
        "scheduled=20, completed=20, failed=0"
    ) in out
    assert "буфер: 8 ток., открытых draft-окон: 1" in out
    assert "cache   content  группа" in out
    assert "C1        1     102 confirmed       5  0.83 warm    active   soup" in out
    assert "C0        0      94 confirmed       5  0.83 warm    stale    misc" in out

    # capsule, adapter and KV files plus the index exist on disk (D0/D1 removed in the demo)
    assert (data_dir / "index.db").exists()
    assert len(list((data_dir / "capsules").glob("*.capsule"))) == 9
    assert len(list((data_dir / "kv").glob("*.kvpt"))) == 30


def test_demo_is_reproducible(tmp_path: Path) -> None:
    uuid_pattern = re.compile(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    )

    def summary(data_dir: Path) -> list[str]:
        result = _invoke(data_dir=data_dir)
        assert result.exit_code == 0, _out(result)
        lines: list[str] = []
        for line in _out(result).splitlines():
            if line.startswith(("data_dir=", "капсула seq", "----")):
                continue
            normalized = uuid_pattern.sub("<uuid>", line).replace(str(data_dir), "<data>")
            lines.append(normalized)
        return lines

    first = summary(tmp_path / "run1")
    second = summary(tmp_path / "run2")
    assert len(first) > 110
    assert first == second
    # the normalized output still contains the deterministic scenario markers
    joined = "\n".join(first)
    assert "кэш: 5 hit / 24 miss, hit rate 17.2%" in joined
    assert "AdapterCache: 7 hit / 3 miss, hit rate 70.0%" in joined
    assert "PrefetchCache: 15 hit / 6 miss, hit rate 71.4%, записей 5, 185714 B" in joined
    assert "Prefetcher: scheduled=20, completed=20, failed=0" in joined
    assert "kv: ссылок в индексе 30, файлов .kvpt 30" in joined
    assert "gc delete-capsule D1 (archived): OK — dangling provenance снова 0" in joined
    assert "routing_source=semantic; адаптеры: A1(code-reviewer)  [scores: 1.0000]" in joined
    assert "ВНИМАНИЕ: embed_backend=hash: семантика приближённая" in joined
    # Phase 6 markers are deterministic too (no timestamps / random data in non-verbose)
    assert "detect('хорошо') -> outcome_signal=confirmed outcome_signal_source=semantic" in joined
    assert "strict проверил всю цепочку:" in joined
    assert "embedding rebuild --all: capsules=1 (skipped 0), chunks=2 (skipped 0)" in joined
    assert "повторный embedding rebuild --all (no-op): capsules=0, chunks=0, adapters=0" in joined
    assert "NSI: текущая версия 4, записей 8" in joined
    assert "reactiv.: C7, C1, C3 (stale -> active)" in joined


def test_demo_fails_clearly_without_dictionary(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "--data-dir",
            str(tmp_path / "demo"),
            "--dict-path",
            str(tmp_path / "missing.dict"),
            "--seed-path",
            str(SEED_PATH),
        ],
    )
    assert result.exit_code == 1
    combined = _out(result)
    assert "zstd-словарь не найден" in combined
    assert "train_zstd_dict.py" in combined
    assert not (tmp_path / "demo").exists()


def test_demo_fails_clearly_without_seed(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "--data-dir",
            str(tmp_path / "demo"),
            "--dict-path",
            str(DICT_PATH),
            "--seed-path",
            str(tmp_path / "missing_seed.yaml"),
        ],
    )
    assert result.exit_code == 1
    assert "seed-файл НСИ не найден" in _out(result)
    assert not (tmp_path / "demo").exists()


def test_demo_verbose_prints_structlog_events(tmp_path: Path) -> None:
    result = _invoke("--verbose", data_dir=tmp_path / "demo")
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    for event in (
        "capsule_created",
        "outcome_finalized",
        "turn_completed",
        "gc_capsule_archived",
        "gc_marked_stale",
        "gc_capsule_restored",
        "capsule_reactivated",
        "nsi_redirect_resolved",
        "adapter_created",
        "adapter_loaded",
        "adapter_routing",
        "adapter_applied",
        "kv_prefill",
        "kv_checkpoint_created",
        "kv_checkpoint_loaded",
        "kv_checkpoint_from_prefetch",
        "prefetch_scheduled",
        "prefetch_completed",
        "prefetch_consumed",
        "prefetch_requested",
        "slice_from_prefetch",
        "gc_adapter_marked_stale",
        "gc_adapter_archived",
        "gc_adapter_restored",
        "gc_capsule_deleted",
        "gc_cascade_archive",
        "semantic_routing_no_hits",
        "gc_delete_strict_blocked",
        "capsule_embeddings_dim_mismatch",
        "chunk_embeddings_dim_mismatch",
        "adapter_embeddings_rebuilt",
        "embeddings_rebuilt",
    ):
        assert event in out, event


def test_demo_runs_through_root_cli(tmp_path: Path) -> None:
    result = runner.invoke(
        root_app,
        [
            "demo",
            "--data-dir",
            str(tmp_path / "root_demo"),
            "--dict-path",
            str(DICT_PATH),
            "--seed-path",
            str(SEED_PATH),
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert "Capsule Memory — Phase 6 demo" in _out(result)
    assert (tmp_path / "root_demo" / "index.db").exists()
    assert len(list((tmp_path / "root_demo" / "adapters").glob("*.adpt"))) == 3
    assert len(list((tmp_path / "root_demo" / "kv").glob("*.kvpt"))) == 30


def test_demo_fastembed_branch_uses_english_query_and_skips_hash_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capsule_memory.runtime.outcome_detector import load_outcome_anchors

    anchors_path = Path(__file__).resolve().parents[2] / "config" / "outcome_anchors.yaml"
    loaded_anchors = load_outcome_anchors(anchors_path)
    assert loaded_anchors is not None
    positive_anchors = set(loaded_anchors.positive)
    negative_anchors = set(loaded_anchors.negative)

    class _FakeEmbedding:
        def __init__(self, *, model_name: str, **kwargs: Any) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str]) -> Iterator[list[float]]:
            for text in texts:
                if (
                    "code-reviewer" in text
                    or "review code" in text
                    or text in positive_anchors
                ):
                    yield [1.0, 0.0, 0.0, 0.0]
                elif text in negative_anchors:
                    yield [0.0, 1.0, 0.0, 0.0]
                elif "math-reasoner" in text:
                    yield [0.0, 0.0, 1.0, 0.0]
                else:
                    # neutral demo texts (capsules, queries, code-helper) share an
                    # embedding orthogonal to the outcome anchors
                    yield [0.0, 0.0, 0.0, 1.0]

    module = types.ModuleType("fastembed")
    module.TextEmbedding = _FakeEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    monkeypatch.setenv("CAPSULE_MEMORY_EMBED_BACKEND", "fastembed")
    result = _invoke(data_dir=tmp_path / "demo_fastembed")
    assert result.exit_code == 0, _out(result)
    out = _out(result)
    assert "embed_backend=fastembed" in out
    assert "embed_backend=fastembed: модель BAAI/bge-small-en-v1.5" in out
    assert "запрос: «review code changes»" in out
    assert "ВНИМАНИЕ: embed_backend=hash" not in out
    assert "routing_source=semantic; адаптеры: A1(code-reviewer)  [scores: 1.0000]" in out
    assert "сессия demo-semantic: ходов=1, ротация=нет, капсул в сессии: 0" in out


@pytest.mark.parametrize("flag", ["--help"])
def test_demo_help(flag: str) -> None:
    result = runner.invoke(app, [flag])
    assert result.exit_code == 0
    output = _out(result)
    assert "--data-dir" in output
    assert "--seed-path" in output
