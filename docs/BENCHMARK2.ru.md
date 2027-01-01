# Benchmark 2: различающие возможности (issue #25)

[English](BENCHMARK2.md) · [Benchmark 1](BENCHMARK.ru.md) · [Архитектура](ARCHITECTURE.ru.md)

**Главное:** Benchmark 2 разделяет детерминированные **системные проверки** возможностей,
которые отличают Capsule Memory от чанкового RAG (provenance/dangling/cascade,
GC/lifecycle, NSI, outcome tracking и фильтр prefetch), и **LLM multi-session recall**
(C vs B). Все **20/20 системных проверок** проходят для задокументированной механики C. На
**8 LLM-задачах multi-session и B (RAG с общим накопительным индексом), и C (Capsule
Memory) набирают 8/8**; прироста качества C над B не измерено. B потратил чуть меньше слов
промпта и диска в этом прогоне. Сценарий переиспользования outcome **не реализован как
outcome-aware routing**, а provenance/NSI-статус **не передаётся в LLM-контекст** — это
зафиксировано как gap'ы в [#28](https://github.com/AL0R0T0M/capsule-memory/issues/28) и
[#29](https://github.com/AL0R0T0M/capsule-memory/issues/29), а не как победа C.

## Окружение

- Windows-хост (RTX 2060 SUPER 8 ГБ VRAM, 16 ГБ RAM, i5-9400), та же машина, что в
  Benchmark 1.
- Ollama 0.40.26, `qwen2.5:1.5b-instruct` (Q4_K_M, 986 МБ, GPU, контекст 4096),
  `temperature=0.0`; `embed_backend="fastembed"` с
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 размерности).
- Один фиксированный порядок, seed `0`; один прогревочный вызов на конфигурацию
  (~2,07–2,11 с) исключён из метрик; один прогон на конфигурацию (без доверительных
  интервалов).
- Изменений в `src/` нет. Benchmark 1 (`benchmarks/`, задачи, результаты, таблицы в docs)
  не тронут.

## Что и как измеряется

### Системные проверки (детерминированно, без LLM; только hash-эмбеддинги)

В `benchmarks2/tasks/system.yaml` — **20 проверок**; каждая выполняется в свежем data-каталоге
с инъектируемыми часами через публичные API (`SqliteIndexRepository`, `GarbageCollector`,
`NsiStore`, `OutcomeTracker`, `TurnExecutor`). У каждой проверки есть точный `expected`;
системная проверка проходит, только если все ожидаемые значения совпали.

| Категория | Проверок | Что проверяется |
|---|---:|---|
| Provenance | 5 | архивация A делает ребро B висячим; `dangling`-удаление блокируется, пока есть живой зависимый; `archive` архивирует прямых зависимых и удаляет A; `strict` блокируется; `archive_transitive` архивирует всю цепочку B → A, C → B и удаляет A |
| GC / lifecycle | 2 | TTL (`gc.run()`) помечает 20 старых капсул stale и оставляет 20 свежих active; `archive` + `restore` возвращает капсулу и сохраняет файлы; archive/delete удаляет 10 старых капсул, исключает archived из recall, сохраняет recall свежих и stale, уменьшает persisted-байты после закрытия SQLite |
| NSI | 10 | rename; прямой merge; двухшаговая цепочка merge; split-терминал; merge-into-split; deprecate-терминал; fallback отсутствующей записи в `misc` с `dangling=true`; fallback неизвестной версии NSI; `resolve_nsi_entry` следует за merge; назначение отклоняет split |
| Outcome | 3 | `OutcomeTracker` финализирует `confirmed` / `failed` / `inferred` / `unknown`; `prefetch_skip_outcomes=("failed",)` кэширует 2 хороших соседа и пропускает failed; **gap-проверка:** `FAILED`-капсула с совпадающим summary всё ещё маршрутизируется при `router_top_k=1` (`outcome_aware_routing=false`) |

Системные проверки **не сравнивают** C с B/RAG: это проверки корректности C относительно
задокументированной семантики. Проверка outcome-routing намеренно является детектором gap'а:
она проходит, когда наблюдается текущее (задокументированное) поведение, игнорирующее
outcome.

### LLM multi-session задачи (C vs B)

В `benchmarks2/tasks/llm_multi_session.yaml` — **5 сессий × 2 заметки = 10 заметок** и
**8 вопросов**, требующих фактов из сессий 1–5. Обе конфигурации видят **одни и те же 10
заметок**:

- **B — общий накопительный RAG-индекс:** все заметки сессий режутся на чанки (~400
  символов, overlap 80; каждая короткая заметка — один чанк), кодируются мультиязычным
  fastembed и ищутся top-3 по всему накопленному индексу для каждого запроса.
- **C — Capsule Memory:** один общий репозиторий на все сессии; каждая заметка засевается
  одной `confirmed`-капсулой (summary и payload answer = текст заметки) в своей сессии;
  каждый запрос идёт через `TurnExecutor` с `embed_backend="fastembed"` и
  `llm_backend="ollama"`, свежим id query-сессии, `router_top_k=3`,
  `prefetch_enabled=False`, `kv_checkpoints_enabled=False`, `ann_backend="brute"`.
  Chunk/slice token space остаётся hash (ограничение прототипа).

Шаблон запроса и `build_llm_prompt` одинаковы для B и C. C не использует другую модель или
температуру. В executor C остаётся стандартная архитектура (капсулы, ANN, срезы, trace), но
этот сценарий не проверяет provenance/GC/NSI-статус в промпте: они здесь только системные
(см. gap #29).

### Метрики

- **Системные проверки:** точное сравнение expected/actual; число пройденных по категориям
  и отдельные измеренные значения (число dangling-рёбер, статусы, байты памяти).
- **LLM-задачи:** `task_success` по `contains`/exact; `token_consumption` — среднее число
  слов полного промпта из `build_llm_prompt` (не токенизатор модели); `latency_seconds` —
  только `time.perf_counter()` вокруг `LLMBackend.generate` (среднее/медиана, warmup
  исключён); `memory_growth_bytes` — байты в рабочем каталоге конфигурации (B: JSON с
  чанками и эмбеддингами; C: капсулы/SQLite; fake KVPT отключены в C здесь);
  `cost_per_successful_task` — всего слов промпта / число успешных задач (условная единица,
  не деньги).
- **Recall@K / context precision:** **не измерялись** — формальных эталонных меток
  чанков/капсул для задач не прикладывалось.

## Результаты

### Системные проверки

| Категория | Пройдено | Ключевые наблюдаемые значения (этот прогон) |
|---|---:|---|
| Provenance | **5/5** | archive A → dangling_children `[B]`, 1 висячее ребро; dangling-удаление заблокировано; `archive` архивирует `[B]`; `strict` заблокирован; `archive_transitive` архивирует `[B, C]` |
| GC / lifecycle | **2/2** | TTL: old stale 20, fresh active 20, restore active, файлы сохранены; archive/delete: 20 stale + 1 active, удалено 10, fresh recall true, stale recallable true, archived excluded true, data_dir 265 287 → 255 754 Б |
| NSI | **10/10** | rename → `programming`; прямой merge → `general` (цепочка 1); merge-цепочка → `code` (цепочка 2); split → неактивный `split`; merge-into-split → неактивный `split` (цепочка 2); deprecate → неактивный; отсутствующая/неизвестная версия → `misc`, fallback+dangling; назначение следует за merge; split-назначение отклонено |
| Outcome | **3/3** | tracker: `confirmed`, `failed`, `inferred`, `unknown`; prefetch: 2 хороших закэшировано, 0 failed, 2 запланировано (failed пропущены); routing gap: 1 маршрутизирована, failed-капсула выбрана, outcome-aware routing отсутствует |
| **Итого** | **20/20** | |

Значения памяти при удалении в GC измерены после закрытия соединений SQLite (чтобы WAL не
раздувал «до»). Уменьшение небольшое (~9,5 КБ в этой нагрузке), потому что в маленьком
синтетическом сценарии доминируют строки БД/эмбеддинги; проверка подтверждает, что удаление
архивных капсул уменьшает persisted-байты, а не заявляет большой выигрыш.

### LLM multi-session (qwen2.5:1.5b-instruct, 8 задач)

| Конфигурация | Task success | Успешно | Слов промпта/задачу (среднее) | Всего слов | Latency среднее / медиана (с) | Прирост памяти | Cost per success |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B — общий накопительный RAG** | 100,0% | 8/8 | 65,4 | 523 | 2,175 / 2,178 | 113 816 Б (0,109 МиБ) | 65,4 |
| **C — Capsule Memory** | 100,0% | 8/8 | 65,6 | 525 | 2,159 / 2,152 | 201 280 Б (0,192 МиБ) | 65,6 |

Все восемь задач прошли в обеих конфигурациях: кодовое имя (сессия 1), город запуска
(сессия 1), контакт и бюджет пилота (сессия 2), окно развёртывания (сессия 3), email
поддержки (сессия 4), финальная встреча и офис rollout (сессия 5). Разницы качества C над B
не измерено. Расход слов отличается на 0,25 слова/задачу; разница latency (~0,016 с в
среднем) — шум одного прогона и не включает retrieval/embedding; persisted-след C примерно
в 1,8× больше B в этом маленьком прогоне, потому что C пишет `.capsule` и SQLite, а B —
один компактный JSON с чанками и векторами.

## Что это значит

1. **Различающая механика C корректна на детерминированных проверках.** Обнаружение
   dangling provenance, каскады, TTL/archive/restore lifecycle, очистка persisted-файлов,
   NSI-редиректы/терминалы/fallback, финализация outcome и фильтр prefetch работают, как
   задокументировано. Это свидетельство корректности реализации, а не преимущества в
   качестве LLM-ответов.
2. **Сам по себе multi-session recall не отличает C от сильного RAG.** Когда B держит один
   общий накопительный индекс чанков по тем же заметкам, он показывает те же 8/8 при
   практически том же размере промпта и меньшем диске. Честный отрицательный результат:
   Benchmark 2 не показывает выигрыша капсул в этом сценарии.
3. **Два архитектурных gap'а не позволяют сегодня проверить самые сильные LLM-заявления.**
   - Outcome-aware routing отсутствует: `TurnExecutor._route` игнорирует outcome, и failed-
     капсула всё ещё выбирается. Фильтр prefetch работает, но это не переиспользование на
     этапе retrieval. Отслеживается в
     [#28](https://github.com/AL0R0T0M/capsule-memory/issues/28).
   - Provenance/dangling/NSI-статус не передаётся в реальный LLM-контекст; модель видит
     только текст payload. Поэтому provenance/NSI здесь — системные проверки, а не
     LLM-задачи. Отслеживается в
     [#29](https://github.com/AL0R0T0M/capsule-memory/issues/29).
4. **Outcome reuse не заявлен как измеренный.** Системная проверка подтверждает tracking и
   фильтр prefetch и явно фиксирует routing gap; никакого LLM-выигрыша по success или
   токенам для outcome reuse не заявляется.

## Ограничения

- **Системные проверки — небольшие детерминированные сценарии**, написанные вместе с
  harness, с hash-эмбеддингами и синтетическими капсулами; они проверяют задокументированные
  инварианты, а не продакшн-масштаб, конкурентных писателей, crash recovery или реальные
  распределения заметок. Ожидаемые значения кодируют текущую задокументированную семантику;
  намеренная gap-проверка outcome routing должна измениться при реализации #28.
- **Память — это persisted-байты на диске**, не RAM/VRAM; память GC измерена в маленькой
  синтетической нагрузке после закрытия SQLite. B и C используют разные форматы, поэтому
  сравнение диска индикативно, а не нормализованный storage-бенчмарк.
- **Границы LLM:** только `qwen2.5:1.5b-instruct` (Q4_K_M) на одной машине; 8 задач, 5
  сессий, 10 коротких заметок, один прогон, без доверительных интервалов. Обе конфигурации
  достигли потолка 8/8, поэтому бенчмарк не различает малые различия качества.
  Поведение 7B+/frontier может отличаться; заявлений об этом нет.
- **Засеянные заметки, свежие query-executor'ы.** Заметки C засеваются как завершённые
  капсулы, а каждый запрос выполняется в свежей сессии executor'а с общим репозиторием; это
  cross-session recall, а не многоходовый диалог с динамикой draft/outcome/promotion. Индекс B
  — один общий накопительный chunk-store.
- **Ограничения прототипа остаются:** chunk/ANN token space — hash (даже при fastembed-
  retrieval текста капсул), KV-чекпоинты fake и здесь отключены, `attention_ema` — прокси,
  LoRA — fake. Benchmark 2 не может проверить реальные KV/attention/LoRA.
- **Оценка токенов и границы latency:** слова промпта, не токены токенизатора; latency
  покрывает только backend `generate`; embedding, retrieval, засев и работа SQLite вне него.
- **Не измерялось:** Recall@K/context precision (нет эталонных меток), end-to-end wall time,
  RAM/VRAM, влияние provenance/NSI/outcome на LLM-ответы (gap'ы #28/#29), поведение
  7B/frontier-моделей.

## Воспроизведение

```bash
uv sync --extra fastembed
ollama pull qwen2.5:1.5b-instruct
uv run python benchmarks2/run.py --scenario system --out benchmarks2/results/system.json
uv run python benchmarks2/run.py --scenario llm --model qwen2.5:1.5b-instruct --seed 0 --out benchmarks2/results/llm.json
# одна коллекция из выбранного YAML:
uv run python benchmarks2/run.py --tasks-file benchmarks2/tasks/system.yaml --out benchmarks2/results/system.json
uv run python benchmarks2/run.py --tasks-file benchmarks2/tasks/llm_multi_session.yaml --out benchmarks2/results/llm.json
uv run pytest -q -m slow tests/integration/test_benchmarks2_slow.py
```

`benchmarks2/results/` в `.gitignore`. Объединённые санитизированные сырые отчёты лежат в
[`docs/BENCHMARK2_RESULTS_1.5B.json`](BENCHMARK2_RESULTS_1.5B.json). Обычный CI запускает
системные проверки и mock-backend LLM harness без Ollama и fastembed.

## Follow-up issues, найденные бенчмарком

- [#28 — Outcome-aware routing: use confirmed/inferred experience in retrieval](https://github.com/AL0R0T0M/capsule-memory/issues/28)
- [#29 — Surface provenance/dangling/NSI status in LLM context](https://github.com/AL0R0T0M/capsule-memory/issues/29)

Benchmark 1 не изменён: [docs/BENCHMARK.ru.md](BENCHMARK.ru.md).
