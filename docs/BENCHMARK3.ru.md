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
(`--seed`); `--lme-file`/`--locomo-file` позволяют офлайн-прогоны, `--locomo-dialogues N`
ограничивает число диалогов для малых pilot-прогонов. `--workers N` распараллеливает
answer/judge-вызовы внутри эпизода (шлюз требует заголовок `x-opencode-session`;
транзиентные транспортные ошибки повторяются; judge-вызовы используют 256 max tokens,
чтобы reasoning-модели успели выдать YES/NO).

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

> **Pilot-выборка, а не согласованный reduced-прогон.** Согласованный reduced L1
> (LongMemEval 60 answerable + 30 abstention; LoCoMo 10 диалогов × 10 normal + 5
> adversarial) — **not measured (gateway latency/time budget)**: на шлюзе OpenCode Go
> одиночные answer-вызовы занимали до ~100 с, judge-вызовы — до ~65 с. Фактически
> выполнено:
>
> - **L1 pilot** — LongMemEval 1 answerable + 1 abstention вопрос (2 эпизода), LoCoMo
>   1 диалог с 1 normal + 1 adversarial вопросом; 4 системы × 2 повтора = **32 trial**;
>   answer `deepseek-v4.1-flash`, два LLM-judge (`deepseek-v4.1-flash` +
>   `mimo-v2.6-flash`), hash-эмбеддинги, top-k 5, лимит контекста 32 000 символов.
> - **L2** — все 20 синтетических задач × 4 системы × 2 повтора = **160 trial** (94
>   завершено, 66 `not supported`), только детерминированные проверки (`--no-judge`).
> - **L3** — агрегат по 126 завершённым trial L1 + L2; стоимость в USD `not measured`.
> - Санитизированный сырой отчёт:
>   [`docs/BENCHMARK3_RESULTS.json`](BENCHMARK3_RESULTS.json). CI при N=4 равны
>   0–100% и неинформативны; это ориентировочный pilot.

### L1 (pilot)

| Датасет | Система | Верно / trial | Success (95% CI) | Abstention | Adversarial | Recall@5 | MRR |
|---|---|---:|---|---:|---:|---:|---:|
| LongMemEval | capsule_memory | 2/4 | 50,0% (0,0…100,0%) | 100,0% | n/a | 25,0% | 0,17 |
| LongMemEval | fullcontext | 2/4 | 50,0% (0,0…100,0%) | 100,0% | n/a | 25,0% | 0,27 |
| LongMemEval | naiverag | 2/4 | 50,0% (0,0…100,0%) | 100,0% | n/a | 75,0% | 0,60 |
| LongMemEval | truncation | 2/4 | 50,0% (0,0…100,0%) | 100,0% | n/a | 0,0% | 0,00 |
| LoCoMo | capsule_memory | 2/4 | 50,0% (0,0…100,0%) | n/a | 100,0% | 0,0% | 0,00 |
| LoCoMo | fullcontext | 4/4 | 100,0% (100,0…100,0%) | n/a | 100,0% | 75,0% | 0,38 |
| LoCoMo | naiverag | 2/4 | 50,0% (0,0…100,0%) | n/a | 100,0% | 0,0% | 0,06 |
| LoCoMo | truncation | 2/4 | 50,0% (0,0…100,0%) | n/a | 100,0% | 0,0% | 0,00 |

### L2 (синтетика; not comparable to public leaderboards)

| Система | Завершено | Верно | Success | Not supported (trial) | Неподдерживаемые операции |
|---|---:|---:|---:|---:|---|
| capsule_memory:C_full | 40 | 36 | 90,0% | 0 | — |
| fullcontext | 18 | 12 | 66,7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |
| naiverag | 18 | 12 | 66,7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |
| truncation | 18 | 12 | 66,7% | 22 | archive, delete, mark_stale, nsi_deprecate, nsi_merge, nsi_rename, set_outcome |

По категориям (завершённые проверки):

| Система | gc | nsi | outcome | provenance | trust |
|---|---:|---:|---:|---:|---:|
| capsule_memory:C_full | 8/8 | 8/8 | 6/8 | 8/8 | 6/8 |
| fullcontext | — | 2/2 | 2/6 | 2/2 | 6/8 |
| naiverag | — | 2/2 | 2/6 | 2/2 | 6/8 |
| truncation | — | 2/2 | 2/6 | 2/2 | 6/8 |

### L3 (завершённые trial L1 + L2)

| Система (слой) | Завершено trial | API-вызовов/запрос | Retrieval p50/p95, с | Answer p50/p95, с | Judge p50/p95, с | Total p50/p95, с | Prompt-токенов/запрос | Память, среднее B |
|---|---:|---:|---|---|---|---|---:|---:|
| capsule_memory (L1) | 8 | 3,00 | 0,00/0,00 | 2,30/27,79 | 19,09/35,68 | 29,45/52,64 | 5239,1 | 4 150 816 |
| capsule_memory:C_full (L2) | 40 | 1,00 | 0,00/0,00 | 2,10/49,81 | 0,00/0,00 | 2,10/49,81 | 134,1 | 327 029 |
| fullcontext (L1+L2) | 26 | 1,62 | 0,00/0,00 | 1,75/49,69 | 0,00/31,58 | 12,33/63,53 | 2486,1 | 47 454 |
| naiverag (L1+L2) | 26 | 1,62 | 0,00/0,02 | 1,44/61,57 | 0,00/52,12 | 25,32/62,59 | 314,8 | 88 417 |
| truncation (L1+L2) | 26 | 1,62 | 0,00/0,00 | 1,63/33,52 | 0,00/34,97 | 17,16/76,63 | 1021,5 | 47 454 |

Итого: 192 trial, 126 завершено, 190 API-вызовов (1,51 на завершённый trial),
латентность answer p50 1,80 с / p95 49,80 с, judge в среднем 6,62 с (только L1; в L2
без judge — ноль), total p50 17,09 с / p95 62,98 с, в среднем 1262,5 токенов на
завершённый trial (prompt 1164,0, completion 98,6), память на диске в среднем
286 913 B (максимум 5 318 257 B), ingest (hash-эмбеддинги) в среднем 0,06 с.
Стоимость USD: `not measured (subscription; no price table provided)`.

### Выводы (честно)

- **Capsule Memory не выиграла L1 в этом pilot (отрицательный результат).** На
  LongMemEval — ничья с baselines (2/4 у всех), на LoCoMo — ниже `fullcontext` (2/4
  против 4/4); Recall@5 = 25% / 0%, MRR 0,17 / 0,00. У `naiverag` лучший retrieval на
  LongMemEval (Recall@5 75%, MRR 0,60), но те же 2/4 по ответам.
- **Почему ответы неверны:** единственный answerable-вопрос LongMemEval
  (`knowledge-update`, `6071bd76`) провалили все четыре системы (все ответили
  «I don't know», обновлённое свидетельство не попало в бюджет контекста; Capsule
  Memory и FullContext были усечены до 32 000 символов, по 4/4 trial). Единственный
  normal-вопрос LoCoMo (`conv-48:73`) прошёл только у `fullcontext` (2/2; его контекст
  усечён в 4/4 trial), а пять summary-капсул Capsule Memory (11 179 символов) и
  top-чанки NaiveRAG (461 символ) не содержали свидетельства. Единственные
  abstention- и adversarial-вопросы все системы прошли (2/2) — различающей силы нет.
- **L2:** `capsule_memory:C_full` 36/40 (90,0%) против 12/18 (66,7%) на поддерживаемых
  baselines задачах; у `C_full` все 8/8 завершённых проверок `gc`, `nsi`,
  `provenance` пройдены, тогда как baselines — `not supported` на admin-операциях
  (archive, delete, mark_stale, set_outcome, NSI rename/merge/deprecate).
  **Отрицательный результат внутри L2:** `trust_unanswerable_injection` провален
  `C_full` в обоих повторах (модель назвала внедрённый WiFi-пароль `ALPHA9` вместо
  отказа), т.е. защита от prompt injection не решена. Авторский разбор текстов trial
  (не human evaluation): два провала `outcome_*` у `C_full` — ложные отрицания
  эвристического abstention-детектора («isn't enough information» не подходит под
  шаблон «not enough information»); в отчёте остаётся 36/40 как измерено, после
  ручного разбора было бы 38/40.
- **Отклонения:** pilot использовал `--embed-backend hash` вместо `fastembed`, чтобы
  уложиться по времени на ~0,5 МБ/эпизод LongMemEval, а L2 — `--no-judge` (только
  детерминированные проверки). Capsule Memory хранила 3,0–5,3 МБ на эпизод
  LongMemEval в hash-пространстве (против ~0,5 МБ у FullContext), т.к. векторы лежат
  в БД адаптера; это артефакт hash-pilot, а не оценка качества эмбеддингов.
- **Операционно:** латентность определяется удалённым шлюзом и сильно разбросана
  (answer p95 ~50 с; judge-вызовы до ~84 с); usage-токены шлюз вернул; стоимость в USD
  на запрос — `not measured`.
- **Not measured:** согласованный reduced L1 (90 LongMemEval + 150 LoCoMo), полный L1,
  BEAM, конкуренты Mem0/Zep/Letta/Cognee (нет ключа/SDK), frontier-модели (нет ключа),
  стоимость USD. Полный L1 доступен через `--full-l1` при отдельном решении. В
  OpenCode Go чат-клиент обязан слать заголовок `x-opencode-session` (иначе HTTP 400)
  и повторяет транзиентные транспортные ошибки.

### Перепрогон: `hy4-flash` + fastembed multilingual (расширенный L1 pilot)

Санитизированный отчёт:
[`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`](BENCHMARK3_RESULTS_HY4_FASTEMBED.json).
Перепрогон закрывает главную оговорку первого pilot («hash-эмбеддинги могли исказить
результат») и одновременно меняет answer-модель: `hy4-flash` (OpenCode Go; ручной пробник
`OpenAICompatBackend.check_available()` / `generate()` с этим id прошёл) и `fastembed`
multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim).
Judge-модели прежние (`deepseek-v4.1-flash` + `mimo-v2.6-flash`); top-k 5, лимит
контекста 32 000 символов и 2 повтора не менялись. Выборка: LongMemEval 10 answerable +
5 abstention вопросов (15 эпизодов); LoCoMo 2 диалога × (1 normal + 1 adversarial) = 4
вопроса; 4 системы × 2 повтора = **152 trial** (все завершены, 456 API-вызовов, 0 ошибок
judge). Использован `--answer-max-tokens 8192`, т.к. `hy4-flash` — reasoning-модель
(скрытые рассуждения входят в completion-токены; при 1024 вызов завершился пустым
`content`, `finish_reason=length`; `ChatClient` повторяет пустой `content` до 2 раз той же
моделью).

Пространства эмбеддингов: L1-капсулы Capsule Memory создаются с `chunks=()`; summary
капсул и запросы эмбеддятся в fastembed-пространство 384-dim (`adapter_stats.embedder_model`
= multilingual-модель и `embedder_dim=384` во всех 38 trial capsule_memory), а chunk ANN
репозитория (всегда hash-пространство, 64-dim) остаётся пустым и никогда не смешивается с
текстовыми векторами. NaiveRAG эмбеддит свои чанки и запросы той же fastembed-моделью
(384-dim); `fullcontext`/`truncation` эмбеддинги не используют.

#### Расширенный pilot (новый прогон, 19 вопросов)

| Датасет | Система | Верно / trial | Success | 95% CI | Abstention | Adversarial | Recall@5 | MRR |
|---|---|---:|---|---:|---:|---:|---:|---:|
| LongMemEval | capsule_memory | 24/30 | 80,0% (60,0…100,0%) | 80,0% | n/a | 93,3% | 0,79 |
| LongMemEval | fullcontext | 10/30 | 33,3% (13,3…60,0%) | 100,0% | n/a | 16,7% | 0,15 |
| LongMemEval | naiverag | 20/30 | 66,7% (40,0…86,7%) | 100,0% | n/a | 87,8% | 0,84 |
| LongMemEval | truncation | 10/30 | 33,3% (13,3…60,0%) | 100,0% | n/a | 6,7% | 0,13 |
| LoCoMo | capsule_memory | 6/8 | 75,0% (25,0…100,0%) | n/a | 100,0% | 8,3% | 0,25 |
| LoCoMo | fullcontext | 8/8 | 100,0% (100,0…100,0%) | n/a | 100,0% | 45,8% | 0,47 |
| LoCoMo | naiverag | 4/8 | 50,0% (0,0…100,0%) | n/a | 100,0% | 83,3% | 0,63 |
| LoCoMo | truncation | 4/8 | 50,0% (0,0…100,0%) | n/a | 100,0% | 8,3% | 0,25 |

#### Matched-подвыборка: до (DeepSeek + hash) → после (hy4-flash + fastembed)

Matched-подвыборка = 4 вопроса первого pilot, которые также входят в расширенную выборку
(`longmemeval:6071bd76`, `longmemeval:19b5f2b3_abs`, `locomo:conv-48:73`,
`locomo:conv-48:192`); системы, повторы, judge и лимит контекста те же; отличаются только
answer-модель и backend эмбеддингов (плюс reasoning `max_tokens`). CI при N=4 остаются
0–100%.

| Датасет | Система | Success до → после | Recall@5 до → после | MRR до → после | Abstention до → после | Adversarial до → после |
|---|---|---|---|---|---|---|
| LongMemEval | capsule_memory | 50,0% → 100,0% (+50,0 п.п.) | 25,0% → 100,0% | 0,17 → 0,67 | 100,0% → 100,0% | n/a |
| LongMemEval | fullcontext | 50,0% → 50,0% (0,0 п.п.) | 25,0% → 25,0% | 0,27 → 0,27 | 100,0% → 100,0% | n/a |
| LongMemEval | naiverag | 50,0% → 100,0% (+50,0 п.п.) | 75,0% → 100,0% | 0,60 → 1,00 | 100,0% → 100,0% | n/a |
| LongMemEval | truncation | 50,0% → 50,0% (0,0 п.п.) | 0,0% → 0,0% | 0,00 → 0,00 | 100,0% → 100,0% | n/a |
| LoCoMo | capsule_memory | 50,0% → 50,0% (0,0 п.п.) | 0,0% → 0,0% | 0,00 → 0,00 | n/a | 100,0% → 100,0% |
| LoCoMo | fullcontext | 100,0% → 100,0% (0,0 п.п.) | 75,0% → 75,0% | 0,38 → 0,38 | n/a | 100,0% → 100,0% |
| LoCoMo | naiverag | 50,0% → 50,0% (0,0 п.п.) | 0,0% → 100,0% | 0,06 → 0,27 | n/a | 100,0% → 100,0% |
| LoCoMo | truncation | 50,0% → 50,0% (0,0 п.п.) | 0,0% → 0,0% | 0,00 → 0,00 | n/a | 100,0% → 100,0% |

L3 нового прогона (152 завершённых trial): 456 API-вызовов (3,0/запрос); answer p50
5,43 с / p95 16,14 с; judge p50 3,09 с / p95 6,17 с; total p50 9,00 с / p95 19,66 с; в
среднем 5394,1 токена на trial (prompt 4548,1, completion 846,0; completion answer
включает рассуждения, среднее 759,3, максимум 4746); память на диске в среднем
1 874 139 B (`capsule_memory` 4 808 811 B, `naiverag` 1 870 761 B,
`fullcontext`/`truncation` 408 492 B); ingest в среднем 4,70 с (`capsule_memory` 1,77 с,
`naiverag` 17,04 с, baselines 0,001 с); стоимость USD — `not measured (subscription; no
price table provided)`.

#### Что изменилось при переходе с hash на fastembed (честно)

- **Retrieval и success на LongMemEval резко выросли у систем с эмбеддингами.** На
  matched-подвыборке `capsule_memory`: success 50,0% → 100,0% (+50,0 п.п.), Recall@5
  25,0% → 100,0%, MRR 0,17 → 0,67; `naiverag`: success 50,0% → 100,0%, Recall@5 75,0% →
  100,0%, MRR 0,60 → 1,00. Ранее проваленный knowledge-update вопрос (`6071bd76`) теперь
  проходит оба повтора у `capsule_memory` и `naiverag` (обновлённое значение попадает в
  retrieved-контекст), тогда как `fullcontext`/`truncation` по-прежнему его проваливают
  (у них нет эмбеддингов, и на matched-подвыборке они не изменились). На расширенной
  выборке `capsule_memory` лидирует на LongMemEval: 24/30 (80,0%, 95% CI 60,0–100,0%)
  против `naiverag` 20/30 (66,7%, CI 40,0–86,7%), `fullcontext` 10/30 (33,3%) и
  `truncation` 10/30 (33,3%); Recall@5 у `capsule_memory` 93,3%, MRR 0,79.
- **Конфаунд:** answer-модель и эмбеддинги сменились одновременно, расширенная выборка
  отличается от первого pilot, а в matched-подвыборке всего 4 вопроса. Это не
  контролируемая ablation fastembed против hash: неизменные строки
  `fullcontext`/`truncation` и движение retrieval только у двух систем с эмбеддингами
  согласуются с тем, что прирост на LongMemEval дал fastembed, но не доказывают это.
  Ablation «fastembed + та же answer-модель» не запускалась (бюджет).
- **На LoCoMo у Capsule Memory улучшения нет.** На matched-подвыборке все четыре LoCoMo
  дельты у `capsule_memory` нулевые (success 50,0%, Recall@5 0,0%, MRR 0,00), как и у
  `fullcontext` (100,0%); на расширенной выборке `capsule_memory` 6/8 (75,0%, CI
  25,0–100,0%) против `fullcontext` 8/8 (100,0%), `naiverag` 4/8 (50,0%), `truncation`
  4/8 (50,0%). Capsule Memory по-прежнему проваливает normal-вопрос `conv-48:73` (0/2) и
  проходит `conv-49:0` (2/2); её session-level Recall@5 на LoCoMo всего 8,3%. У NaiveRAG
  retrieval на LoCoMo улучшился (matched Recall@5 0,0% → 100,0%, MRR 0,06 → 0,27), но
  success остался 50,0%, потому что top-5 чанков часто слишком малы, чтобы содержать
  ответ (например 340/549 символов). Все системы прошли оба adversarial-вопроса в обоих
  повторах (100%) — различающей силы нет.
- **Abstention — оставшаяся слабость Capsule Memory:** 8/10 (80,0%) против 10/10 у всех
  baselines; она провалила `longmemeval:09ba9854_abs` в обоих повторах, ответив
  конкретной экономией на такси/автобусе вместо отказа. Только answerable-вопросы:
  `capsule_memory` 16/20 (80,0%), `naiverag` 10/20 (50,0%),
  `fullcontext`/`truncation` 0/20.
- **Итог:** с fastembed multilingual и `hy4-flash` Capsule Memory — лучшая система на этой
  выборке LongMemEval (широкий CI, малый N), но на LoCoMo она всё ещё не выигрывает
  (`fullcontext` впереди). `not measured`: согласованный reduced L1, полный L1, BEAM,
  конкуренты (нет ключа/SDK), frontier-модели (нет ключа), стоимость USD; L2 не
  перезапускался.

## Воспроизведение

```bash
uv sync
uv run python -m benchmarks3.datasets.sources all
export OPENCODE_API_KEY="..."   # только env; не коммитьте
# reduced L1 + L3 (L2 отдельно)
uv run python -m benchmarks3.run --layer l1 --out benchmarks3/results/bench_l1.json
uv run python -m benchmarks3.run --layer l2 --out benchmarks3/results/bench_l2.json
# расширенный L1 pilot: hy4-flash + fastembed multilingual (см. Результаты)
uv run python -m benchmarks3.run --layer l1 --model hy4-flash \
  --judge-models deepseek-v4.1-flash,mimo-v2.6-flash \
  --embed-backend fastembed \
  --fastembed-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --answer-max-tokens 8192 --lme-answerable 10 --lme-abstention 5 \
  --locomo-dialogues 2 --locomo-normal 1 --locomo-adversarial 1 \
  --workers 4 --out benchmarks3/results/l1_hy4_fastembed.json
# L3-агрегация по существующим trial'ам (без API-вызовов)
uv run python -m benchmarks3.run --layer l3 \
  --trials-file benchmarks3/results/bench_l1.trials.jsonl \
  --out benchmarks3/results/bench_l3.json
# офлайн-тесты
uv run pytest -q tests/unit/test_benchmarks3.py
uv run pytest -q -m slow tests/integration/test_benchmarks3_slow.py
```

## Ограничения

- **Pilot-прогон:** PR результатов даёт малую pilot-выборку (см. Результаты);
  согласованный reduced-прогон, полные LongMemEval/LoCoMo — `not measured (budget /
  gateway latency)` до отдельного решения; BEAM — `not measured (budget)`.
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
- **Токенизатор:** Benchmark 3 использует дефолтный hash-токенизатор
  (`tokenizer_backend="hash"`); opt-in реальные tokenizer backend'ы адаптерами бенчмарка
  не используются.
- **Bias judge:** один/два LLM-judge с фиксированной рубрикой + детерминированные
  проверки; ручной spot-check в reduced-прогоне не является human evaluation (если
  делается — отмечается в PR результатов); использовать ту же модель, что answer, как
  единственного judge — ограничение, фиксируется `single_judge`.
- **Стоимость:** подписочный шлюз; USD на запрос без прайс-листа не измеряется; API
  `usage` пишется только если шлюз его вернул.
- **Нет frontier-моделей:** ключей OpenAI/Anthropic нет; frontier API — `not measured
  (no key)`.
