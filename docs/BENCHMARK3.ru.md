# Benchmark 3: публичные L1-датасеты, L2-дифференциаторы, L3-операционные метрики

[English](BENCHMARK3.md) · [Benchmark 2](BENCHMARK2.ru.md) · [План пост-прототипа](POST_PROTOTYPE.md)

> **Статус (PR harness):** в `post-prototype` (`2.0.0.dev0`) реализованы harness
> `benchmarks3/`, адаптеры, загрузчики датасетов, judge и офлайн mock-тесты. Реальные
> API-прогоны, таблицы результатов и JSON — в следующем PR результатов; неизмеренные
> числа помечаются `not measured (...)`.

## Цель

Benchmark 1 и Benchmark 2 использовали локальные модели 1.5B/7B и синтетические задачи.
Benchmark 3 — сравнение на API-моделях: **публичные датасеты (L1)**, **дифференциаторы
Capsule Memory (L2)** и **операционные латентность/память/стоимость (L3)**. Все системы
получают одинаковые сессии, одну answer-модель и промпт, одинаковый бюджет контекста и
одинакового judge. Ни датасеты, ни промпты не подгоняются под Capsule Memory; отрицательные
результаты фиксируются.

## Слои

- **L1 — публичные датасеты:** **LongMemEval** (cleaned S: 500 вопросов, ~115k-токенные
  haystack'и, 6 типов вопросов, 30 abstention `_abs`) и **LoCoMo** (10 диалогов, 1986 QA +
  446 adversarial вопросов категории 5; evidence `D1:3`). **BEAM** (10M-токенный бенчмарк)
  опционален и по умолчанию `not measured (budget)`. Диалоги LoCoMo были публично видны
  при разработке — это *stability*, а не проверка обобщения.
- **L2 — дифференциаторы (синтетика; не сравнимо с публичными лидербордами):**
  provenance/dangling, GC/lifecycle, NSI-редиректы, outcome reuse и trust boundary
  (prompt injection в памяти). Сценарии — `benchmarks3/tasks/l2_differentiators.yaml`.
  Admin-операции (archive/restore/delete/outcome/NSI) — опциональные возможности адаптера;
  системы без операции получают `not supported`, а не засчитываются как неверный ответ.
- **L3 — операционные:** латентность (p50/p95), потребление токенов/слов, рост памяти на
  диске и число API-вызовов на запрос; агрегируется по всем завершённым L1/L2 trial'ам.

## Датасеты и сэмплирование

Датасеты скачиваются в gitignored-кэш `benchmarks3/datasets/cache/`; данные не коммитятся.
Проверенные схемы и URL — в `benchmarks3/datasets/sources.py`.

- LongMemEval: `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`, 277 МБ).
  Abstention помечается суффиксом `_abs` в `question_id` (30/500).
- LoCoMo: `snap-research/locomo` `data/locomo10.json` (2.8 МБ); категория 5 — 446
  adversarial (444 без золотого ответа, 2 с ответом и ловушкой).

**Reduced-режим по умолчанию** (`mode: "reduced"`, явный `sampling` в отчёте):

- LongMemEval: 60 answerable вопросов, стратифицированно по 5 типам (по 12) + все 30
  abstention = 90;
- LoCoMo: все 10 диалогов, по 10 обычных (стратифицированно по категориям 1–4) + по 5
  adversarial = 150 (50 adversarial);
- 4 системы (Capsule Memory, FullContext, NaiveRAG, truncation) × 2 повтора ×
  (answer + judge); L2: 20 задач × доступные системы × 2 повтора.

Full L1 (500 + 2432 вопросов, ~47 тыс. вызовов) по умолчанию **не запускается** —
`not measured (budget)`. BEAM — `not measured (budget)`. Сэмплирование детерминировано
(`--seed`); `--lme-file`/`--locomo-file` позволяют офлайн-прогоны.

## Системы и baselines

| Система | Реализация | Примечания |
|---|---|---|
| `capsule_memory` | `benchmarks3/adapters/capsule_memory.py` (публичные API репозитория) | L1: капсула на сессию, ANN по эмбеддингу summary (`find_similar`); L2 по умолчанию `C_full` (outcome-aware routing + provenance/NSI warnings), ablations `C_no_outcome`, `C_no_provenance`, `C_default` |
| `fullcontext` | `fullcontext.py` | все сессии по порядку; общий лимит контекста, truncation фиксируется |
| `naiverag` | `naiverag.py` | сообщения режутся на чанки, BM25 (stdlib) + dense, RRF, top-k |
| `truncation` | `truncation.py` | последние N слов (по умолчанию 2000) хронологического потока |
| `mem0`, `zep`, `letta`, `cognee` | `competitors.py` | опциональные lazy-SDK адаптеры; нужны ключи/SDK, иначе `not measured (no key/SDK)`; обязательных зависимостей нет |

Цифры вендоров (Mem0 92.5% LoCoMo / 94.4% LongMemEval; Zep 71.2% LongMemEval; Letta
Recall@5 0.783 на AgentMemBench) — **as reported by vendor; not independently reproduced**
и никогда не подменяют собственные прогоны. Managed-сервисы используют проприетарные
оптимизации и напрямую не сравнимы с OSS; harness предпочитает OSS.

## Answer-модель, judge и честность

- **Одна answer-модель/промпт для всех систем:** `deepseek-v4.1-flash` через
  OpenAI-совместимый шлюз OpenCode Go (`OPENCODE_API_KEY` только из env; не логируется,
  не хранится и не пишется в JSON). В промпт входит retrieved-контекст (и warnings
  Capsule Memory, если адаптер их вернул); бюджет контекста `--max-context-chars` общий.
- **Judge:** детерминированные проверки (нормализованный exact, token F1, containment,
  abstention-детектор, adversarial-ловушка) считаются всегда. LLM-judge(и) отвечают YES/NO
  по фиксированной рубрике; при двух моделях берётся среднее. Автовыбор по умолчанию:
  одна дополнительная chat-модель из `GET /v1/models`, если есть (два judge: answer-модель
  + дополнительная), иначе single judge (answer-модель) с пометкой `single_judge_note`.
  `--no-judge` — только детерминированные проверки.
- **Ingestion:** одинаковые сессии/сообщения для всех систем; повторы используют ту же
  загруженную память эпизода.
- **Retrieval-метрики:** Recall@k и MRR по evidence-id при наличии gold: LongMemEval
  `answer_session_ids`; LoCoMo `D1:3` → уровень диалоговой сессии (`D1`). Без gold —
  `not measured (no gold evidence)`.
- **Повторы:** 2 на задачу/систему по умолчанию; paired cluster bootstrap CI по задачам
  (10 000 ресемплов, seed 0; тот же алгоритм, что в Benchmark 2, в `benchmarks3/stats.py`).
- **Секреты:** только env (`OPENCODE_API_KEY`; ключи конкурентов — только если их
  опциональные SDK подключены). Пути в отчётах санитизируются до имён файлов.

## Метрики

- **L1:** success rate (judge, либо deterministic fallback без judge), стратифицированно
  по типам/категориям; abstention accuracy (LongMemEval `_abs`); adversarial accuracy
  (LoCoMo категория 5); Recall@1/3/5 и MRR (при gold evidence); bootstrap CI.
- **L2:** success = детерминированные проверки (`expected_contains` / `expected_absent` /
  `expected_abstain`) и judge, если голоса judge есть; `not supported` считается отдельно;
  разбивка по категориям.
- **L3:** латентность p50/p95 (retrieval, answer, judge, total), слова/символы
  answer/контекста, API-токены при наличии `usage` (prompt/completion/total), память на
  диске, API-вызовы на запрос. Стоимость в USD — `not measured (subscription; no price
  table provided)`; выдуманных цен нет.

## Результаты

**Ожидают PR результатов (PR2).** Reduced-прогон заполнит:

- таблицы L1 по датасетам × системам (success rate + CI, abstention, adversarial,
  Recall@k/MRR, латентность p50/p95, токены, память, вызовы/запрос);
- таблицу L2 по системам × категориям (`synthetic; not comparable to public
  leaderboards`), включая `not supported` для систем без lifecycle/NSI API;
- честные выводы, включая отрицательные результаты и `not measured` (BEAM, full L1,
  конкуренты без ключей/SDK);
- санитизированный сырой отчёт `docs/BENCHMARK3_RESULTS.json`.

## Воспроизведение

```bash
uv sync
uv run python -m benchmarks3.datasets.sources all
export OPENCODE_API_KEY="..."   # только env; не коммитьте
# reduced L1 + L3 (L2 отдельно)
uv run python -m benchmarks3.run --layer l1 --out benchmarks3/results/bench_l1.json
uv run python -m benchmarks3.run --layer l2 --out benchmarks3/results/bench_l2.json
# L3-агрегация по существующим trial'ам (без API-вызовов)
uv run python -m benchmarks3.run --layer l3 \
  --trials-file benchmarks3/results/bench_l1.trials.jsonl \
  --out benchmarks3/results/bench_l3.json
# офлайн-тесты
uv run pytest -q tests/unit/test_benchmarks3.py
uv run pytest -q -m slow tests/integration/test_benchmarks3_slow.py
```

## Ограничения

- **Reduced-прогон:** PR результатов даёт reduced-выборку, а не полные LongMemEval/LoCoMo
  (full — `not measured (budget)` до отдельного решения); BEAM — `not measured (budget)`.
- **Только API-модели:** answer/judge удалённые (OpenCode Go); лимит контекста модели
  ограничен `--max-context-chars`, поэтому FullContext может усекаться
  (`context_truncated` фиксируется), и сравнение идёт в рамках общего бюджета.
- **Видимость LoCoMo:** диалоги были доступны при разработке; это stability, не
  generalization.
- **Конкуренты:** Mem0/Zep/Letta/Cognee — `not measured (no key/SDK)` в этом окружении;
  адаптеры проверяют доступность, SDK-wiring не проверен; цифры вендоров не выдаются за
  наши.
- **L2 синтетичен:** 20 авторских сценариев, не сравнимы с лидербордами; admin-операции
  есть только у Capsule Memory, поэтому baselines/конкуренты на этих строках —
  `not supported`.
- **L1-адаптер Capsule Memory** извлекает summary капсул через embedding ANN; полный
  turn-pipeline `TurnExecutor` в L1 не используется (его opt-in механизмы проверяются в
  L2). Chunk ANN остаётся hash-пространством; эмбеддинги — `fastembed` (или `hash` в
  офлайн-тестах), это записывается.
- **Bias judge:** один/два LLM-judge с фиксированной рубрикой + детерминированные
  проверки; ручной spot-check в reduced-прогоне не является human evaluation (если
  делается — отмечается в PR результатов); использовать ту же модель, что answer, как
  единственного judge — ограничение, фиксируется `single_judge`.
- **Стоимость:** подписочный шлюз; USD на запрос без прайс-листа не измеряется; API
  `usage` пишется только если шлюз его вернул.
- **Нет frontier-моделей:** ключей OpenAI/Anthropic нет; frontier API — `not measured
  (no key)`.
