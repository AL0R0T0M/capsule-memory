# Архитектура capsule-memory — Фазы 1 + 2 + 3 + 4 + 5 + 6 (финал прототипа)

[English](ARCHITECTURE.md) | **Русский**

**Прототип закрыт (v1.0.0).** Финальная фаза прототипа системы «капсульной памяти» для
LLM: бинарные капсулы на диске, графовый индекс SQLite + ANN (капсулы, адаптеры и чанки),
версионируемый словарь НСИ с резолвером групп и агентов, GC `content_status` (капсулы и
адаптеры) с проверяемым и каскадным `delete_capsule`, provenance-dangling, slice-cache с
watermark-вытеснением, скользящий буфер, LoRA-банк адаптеров (реальная структура LoRA,
fake-значения), KV-чекпоинты (`.kvpt`, реальная структура KVPT, fake-слои), реальный
фоновый prefetch со своим `PrefetchCache`, семантический роутинг адаптеров (ANN по
текстовым эмбеддингам; hash по умолчанию или опциональный `fastembed`), семантический
outcome-детектор (anchor-based, hash/fastembed, heuristic fallback), `embedding rebuild` и
pipeline хода с детерминированным fake-бэкендом ответов (`FakeLLMBackend`) и opt-in
реальной локальной LLM через Ollama (0.11.0). Всё, что осознанно
не входит в прототип, перечислено в таблице `TODO(Post-prototype)` ниже с обоснованиями.

Фаза 2 добавила: пакет `nsi/` (append-only версии, резолвер, seed), пакет `gc/` (TTL +
явные переходы `content_status`), рёбра `IN_GROUP`, вычисляемые на лету dangling-рёбра
`PROVENANCE`, семантический выбор среза через ANN по чанкам с fallback на хвостовое окно,
CLI `nsi`/`gc`, миграцию БД Фазы 1. Формат капсулы и раскладка заголовка не менялись.

Фаза 3 добавила: LoRA-банк адаптеров (`core/adapter.py`, `format/adapter.py`,
`runtime/adapter_bank.py`, `runtime/adapter_seed.py`, `cache/adapter_cache.py`), агентов
НСИ (`entry_kind: group | agent`), рёбра `AGENT_USES`, маршрутизацию адаптеров
(`runtime/router.py`), fake-применение стека, поля меты капсулы `adapter_ids`/`agent_id`,
CLI `adapter`, seed `config/adapter_seed.yaml` + `scripts/seed_adapters.py`, миграцию БД
Фазы 2 → 3. Формат капсулы не менялся: новые поля META обратно совместимы через дефолты
(`adapter_ids = ()`, `agent_id = null`).

Фаза 4 добавила: KV-чекпоинты (`core/kv_checkpoint.py`, `format/kv_checkpoint.py`,
`runtime/kv_checkpoint_bank.py`, CLI `kv`) — отдельный файл `.kvpt` на пару (капсула,
чанк), связь через индекс (`chunks.kv_checkpoint_path`), формат капсулы **не изменился**
(версия 1, `CHUNK_TABLE` без новых полей, `kv_checkpoint_ref` остаётся null); реальный
триггерный prefetch (`runtime/prefetch.py` — фоновый поток + `sync=True`,
`cache/prefetch_cache.py` — потокобезопасный LRU по байтам, `PrefetchCache`), создание
KV-чекпоинтов на demand load (fake prefill) и их повторное использование; GC адаптеров
(TTL + `archive_adapter`/`restore_adapter`/`mark_adapter_stale`, `AdapterArchivedError` /
`adapter_archived_skipped` в роутере, `record_adapter_access` `stale → active`);
`gc.delete_capsule` с проверкой живых `PROVENANCE`-ссылок; миграцию БД Фазы 3 → 4
(`chunks.kv_checkpoint_path`, `chunks.kv_checkpoint_created_at`).

Фаза 5 добавила: `Embedder` Protocol в `core/embedding.py` — `HashEmbedder` (прежний
feature-hashing, размерность `embedding_dim`) и `FastEmbedder` (опциональный extra
`fastembed>=0.3`: ленивый импорт, `EmbedderUnavailableError` с подсказками для отсутствующего
пакета и ошибок загрузки модели, `dim` по probe-эмбеддингу, модель
`fastembed_model="BAAI/bge-small-en-v1.5"`; рекомендуемая настройка RU + EN —
`MULTILINGUAL_FASTEMBED_MODEL`); **два несравнимых векторных пространства**:
текстовое (`embedder.dim`: капсулы `embedding_text`, запросы capsule-ANN, адаптеры
`adapter_embedding_text(name, role) = "<name> <role>"`, запрос семантического роутинга) и
chunk/hash (`embedding_dim`: чанки `embed_tokens(chunk.tokens)`, запрос выбора среза
`embed_tokens(hash_tokens(text))` — всегда hash, в т.ч. при `embed_backend=fastembed`);
владение эмбеддером в репозитории (`repository.embedder`,
`from_settings(settings, embedder=None) → create_embedder(settings)`); колонку
`adapters.embedding BLOB` и миграцию БД Фазы 4 → 5 (бэкфилл NULL и пересчёт при
несовпадении размерности из сохранённых `name`/`role`, warning
`adapter_embeddings_rebuilt`; несовместимые векторы капсул/чанков пропускаются с warning
`ann_vectors_skipped`, старые BLOB'ы остаются); `AdapterAnnIndex`, `AdapterHit`,
`find_similar_adapters` (архивные пропускаются внутри поиска растущими батчами, warning
`adapter_archived_skipped` с `source="semantic"`), `rebuild_adapter_ann`; семантический
роутинг адаптеров с приоритетом `explicit > agent > semantic > none`, `AdapterRouting.scores`,
warning `semantic_routing_no_hits`, `TurnOutput.routing_source`; каскадное удаление
`delete_capsule(cascade="dangling"|"archive"|"strict")` + `ProvenanceDependentsError`,
`gc_cascade_archive`, `provenance_dependents`; `prefetch_skip_outcomes` (фильтр целей по
outcome до набора `top_k`, якоря не фильтруются, `skipped_by_outcome` в
`prefetch_requested`); CLI `gc delete-capsule --cascade` и
`adapter list --with-scores --query TEXT`; демо Фазы 5 с отдельной сессией
`demo-semantic`. Версия пакета — `0.5.0`.

Фаза 6 (финальная) добавила: **транзитивный `strict`** — `provenance_dependents_transitive`
(итеративный DFS по обратным рёбрам `PROVENANCE` с `seen`-множеством, защита от циклов) и
`provenance_dependents(recursive=True)`; `delete_capsule(cascade="strict")` в репозитории и
GC проверяет всех достижимых на любой глубине и блокирует только `active`/`stale` (аудит
`gc_delete_strict_blocked`); `archived` достижимые — не блокер (**breaking change**
относительно Фазы 5, где `strict` блокировал любой прямой зависимый, включая `archived`);
`dangling`/`archive` остаются прямыми и ничего транзитивно не архивируют;
**`embedding rebuild`**: при открытии репозитория — warning
`capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` с `count`, `expected`,
`hint` и флаги `capsule_embeddings_need_rebuild` / `chunk_embeddings_need_rebuild` (без
авто-пересчёта капсул/чанков; адаптеры по-прежнему авто-пересчитываются при открытии,
Phase 5 `_backfill_adapter_embeddings`), `SqliteIndexRepository.rebuild_embeddings(...) ->
EmbeddingRebuildReport(capsules_rebuilt, chunks_rebuilt, adapters_rebuilt,
capsules_skipped=0, chunks_skipped=0, adapters_skipped=0)` (капсулы/адаптеры — текстовое
пространство `embedder.dim`, чанки — hash `embedding_dim` из токенов `.capsule`-файла;
атомарная транзакция + перестройка ANN; повторный запуск — строгий no-op), CLI
`embedding rebuild [--capsules-only|--chunks-only|--adapters-only|--all]`;
**семантический outcome-детектор** `runtime/outcome_detector.py` (`OutcomeAnchors`,
`OutcomeDetector` с heuristic-first, guard вопросов/запросов и margin-based anchor cosine,
`detect_with_source`, `SignalSource`/`outcome_signal_source="heuristic"|"semantic"|None`)
+ `config/outcome_anchors.yaml` + Settings `outcome_anchors_path`,
`outcome_semantic_min_score`, `outcome_semantic_min_margin`; интеграция в
`OutcomeTracker(outcome_detector=...)` и
`TurnExecutor` (warning `outcome_anchors_unavailable` при отсутствии файла, `ValueError`
fail-fast при битом YAML; `turn_completed.outcome_signal_source`); демо-блоки Фазы 6 после
основной сводки (outcome-детектор, транзитивный `strict` на T0←T1←T2, `embedding rebuild`
на мини-БД). Версия пакета — `0.7.0`.

Пост-прототипный релиз 0.7.0: рекомендуемая мультиязычная модель fastembed
(`MULTILINGUAL_FASTEMBED_MODEL`; дефолт остаётся `BAAI/bge-small-en-v1.5`), обёрнутые ошибки
загрузки модели, медленные real-model тесты (`-m slow`) и `scripts/check_multilingual_fastembed.py`
(issue #4), плюс `kv delete-chunk` (PR #6). Прототип остаётся закрытым.

Пост-прототипный релиз 0.8.0 (follow-up к #4): метаданные `embedding_model` у
капсул/чанков/адаптеров детектят смену модели с той же размерностью (с миграцией и
исключением из ANN до rebuild), а `OutcomeDetector` получает guard вопросов/запросов и
margin-based семантику (близкие конфликты → `None`; negative побеждает равенство только при
`min_margin == 0`). Прототип остаётся закрытым.

Пост-прототипный релиз 0.9.0 (issue #3): opt-in транзитивный каскад архивации
`delete_capsule(cascade="archive_transitive")` архивирует все достижимые
`active`/`stale`-зависимые (проходя через уже архивные узлы, не меняя их) и удаляет цель
в одной транзакции; `dangling`/`archive`/`strict` не меняются. Прототип остаётся закрытым.

Пост-прототипный релиз 0.10.0 (issue #2): opt-in `float16` для артефактов ADPT и KVPT
(`adapter_dtype`/`kv_dtype`, CLI `--dtype`; версии форматов остаются 1, дефолт — `float32`,
float32-артефакты байт-в-байт совместимы). Прототип остаётся закрытым.

Пост-прототипный релиз 0.11.0 (issue #5): opt-in генерация ответов реальной локальной
LLM через Ollama (`llm_backend="ollama"`, `LLMBackend`/`OllamaBackend`, только stdlib
HTTP, без новых зависимостей). `FakeLLMBackend` остаётся детерминированным дефолтом;
капсулы хранят hash-токены, опциональное поле аудита `llm_model` пишется только для
real-backend. Прототип остаётся закрытым.

Пост-прототипный бенчмарк (issue #22): `benchmarks/run.py` сравнивает усечение (A), RAG
(B) и Capsule Memory (C) на 20 автоматических самодостаточных задачах (+ 2 опциональные
human-задачи); методология, результаты, сырой артефакт и ограничения — в
`docs/BENCHMARK.md` / `docs/BENCHMARK.ru.md`. Первый прогон на 1.5B не показал прироста C
над B (B 20/20, C 19/20). Benchmark 1 покрывает только качество retrieval; его границы и
то, что он не измеряет, перечислены в `docs/BENCHMARK.ru.md` («Что этот бенчмарк не
измеряет»). Follow-up [issue #25](https://github.com/AL0R0T0M/capsule-memory/issues/25) реализован в `benchmarks2/` и описан в
`docs/BENCHMARK2.md` / `.ru.md`: усиленный перепрогон v1.1.0 включает 21
детерминированную системную проверку механики provenance/GC/НСИ/outcome и три LLM-сценария
с повторами (60 multi-session, 12 outcome-reuse, 12 provenance/NSI задач; 3 повтора при
temperature 0.3; ablations `B`/`C_full`/`C_no_outcome`/`C_no_provenance`; парные cluster
bootstrap 95% CI). Outcome-aware routing
([#28](https://github.com/AL0R0T0M/capsule-memory/issues/28)) и предупреждения о
provenance/NSI-статусе в real-LLM-контексте
([#29](https://github.com/AL0R0T0M/capsule-memory/issues/29)) реализованы в opt-in-виде
(оба флага по умолчанию `False`). Ключевые результаты: 21/21 системная проверка;
multi-session B 176/180 vs `C_full` 176/180 (разница 0,0 п.п., 95% CI −1,7…+1,7 п.п.);
outcome-reuse `C_full` 36/36 vs B и `C_no_outcome` 0/36; provenance/NSI `C_full` 15/36
(41,7%) vs B 0/36 и `C_no_provenance` 4/36 (11,1%) (`C_full` − `C_no_provenance`
+30,6 п.п., 95% CI +8,3…+55,6 п.п.). Follow-up **7B full** (`qwen2.5:7b-instruct`,
100% GPU) и **OpenCode Go reduced** (`deepseek-v4.1-flash`): multi-session паритет
(180/180 и 60/60, разница 0,0 п.п.), outcome-reuse +100 п.п., но общий provenance/NSI
остаётся низким (7B 44,4% = NSI 83,3% / provenance 5,6%; Go 50,0% = NSI 83,3% /
provenance 16,7%; Go `C_full` − `C_no_provenance` +50,0 п.п., CI +25,0…+75,0);
frontier OpenAI/Anthropic API не измерялись (нет ключа/бюджета). Отрицательные/низкие
результаты и ограничения приведены в `docs/BENCHMARK2.md`; прототип остаётся закрытым.

## Диаграмма слоёв

```
                 ┌──────────────────────────────────────────────────────────────────┐
  cli/           │  cli/app.py  (typer: demo | nsi | gc | adapter | kv | embedding) │
                 │  cli/demo.py · cli/nsi.py · cli/gc.py · cli/adapter.py ·         │
                 │  cli/kv.py · cli/embedding.py · common.py                        │
                 └───────────────────────────────┬──────────────────────────────────┘
                                                 │
                 ┌───────────────────────────────▼──────────────────────────────────┐
  runtime        │  runtime/executor.py         TurnExecutor (pipeline 9 шагов, mock)│
                 │  runtime/router.py           AdapterRouter                       │
                 │                              (explicit > agent > semantic > none)│
                 │  runtime/outcome_detector.py OutcomeDetector (heuristic->anchors)│
                 │  runtime/adapter_bank.py     AdapterBank (create/load/delete)    │
                 │  runtime/adapter_seed.py     seed_adapters                       │
                 │  runtime/kv_checkpoint_bank.py KvCheckpointBank (.kvpt lifecycle)│
                 │  runtime/prefetch.py         Prefetcher (thread / sync=True)     │
                 │  runtime/outcome.py          OutcomeTracker                      │
                 └──┬──────────┬──────────┬──────────┬──────────┬───────────────────┘
                    │          │          │          │          │
       ┌────────────▼──┐ ┌─────▼─────┐ ┌──▼───────┐ ┌▼────────────┐   ┌──────────────────┐
       │ buffer/       │ │ cache/    │ │ index/   │ │ format/     │   │ gc/              │
       │ SlidingBuffer │ │SliceCache │ │Repo(If)  │ │Writer/Reader│   │GarbageCollector  │
       │ сегменты +    │ │watermark, │ │SqliteIndex│ │header/codec │   │capsules+adapters │
       │ провенанс,    │ │LRU+access │ │Repository│ │zstd+msgpack │   │run/archive/rest. │
       │ ротация       │ │+attn EMA  │ │ + 2 ANN  │ │varint CRC32 │   │delete_capsule    │
       │               │ │AdapterCache│ │adapters  │ │adapter.py   │   └────────┬─────────┘
       │               │ │PrefetchCache│ │AGENT_USES│ │ADPT (A/B)   │            │
       │               │ │(bytes LRU)│ │kv_links  │ │kv_checkpoint│            │
       └───────┬───────┘ └─────┬─────┘ └──┬───┬───┘ └──────┬──────┘            │
               │               │          │   │            │                   │
               │               │          │   ▼            │                   │
               │               │          │ ┌────────────┐ │                   │
               │               │          │ │ nsi/       │ │                   │
               │               │          │ │ NsiStore   │ │                   │
               │               │          │ │ NsiResolver│ │                   │
               │               │          │ │ seed.py    │ │                   │
               │               │          │ └─────┬──────┘ │                   │
               └───────────────┴──────────┴───────┴────────┴───────────────────┘
                                         │
                 ┌───────────────────────▼──────────────────────┐
  core           │  core/capsule.py, chunk.py, status.py,       │
  (без I/O)      │  embedding.py, adapter.py, kv_checkpoint.py │
                 │  — модели, валидация, UUIDv7, content_hash,  │
                 │  LoRA и KV-матрицы (fake), Embedder Protocol │
                 │  (HashEmbedder / FastEmbedder) + hash-энкодер│
                 └──────────────────────────────────────────────┘
                 config.py (pydantic-settings) · logging.py (structlog)
```

Зависимости направлены вниз: `core` не знает о других слоях; `format`, `cache`, `buffer`
зависят только от `core`; `index` — от `core` и `nsi` (резолвер групп/агентов); `nsi.store`
работает на общем соединении `SqliteIndex`; `gc` — поверх `IndexRepository` (и опционально
`PrefetchCache`/`kv_dir` для `delete_capsule`); `runtime` собирает всё; `cli` — поверх
`runtime`/`index`/`nsi`/`gc`. `AdapterRouter` зависит от `IndexRepository` и протокола
`AdapterLoader` (его реализует `AdapterBank`), `TurnExecutor → KvCheckpointBank` — через
протокол `KvCheckpointLoader` (`exists/load/create`), поэтому циклических импортов нет.

## Доменные сущности (`core/`)

| Сущность | Поля (основные) | Заметки |
|---|---|---|
| `Capsule` | `capsule_id` (UUIDv7), `timestamp`, `session_id`, `seq`, `tokenizer_id`, `model_id`, `nsi_version`, `payload`, `chunks[]`, `outcome`, `content_status`, `summary`, `provenance_edges[]`, `adapter_ids[]`, `agent_id`, `cache_status` | frozen dataclass; `cache_status` runtime-only и не персистится; `content_hash` — вычисляемое свойство (SHA-256 от токенов чанков + payload); `adapter_ids` (упорядоченный стек применённых LoRA) и `agent_id` — мета-контекст (в `content_hash` не входят) |
| `Chunk` | `chunk_id`, `token_range: TokenRange`, `tokens: tuple[int, ...]`, `kv_checkpoint_ref=None` | `kv_checkpoint_ref` в `CHUNK_TABLE` остаётся `None` и в Фазе 4 (формат капсулы v1 не менялся); связь с KV-чекпоинтом живёт в индексе (`chunks.kv_checkpoint_path`). `TODO(Post-prototype): embed checkpoint ref in capsule file when format v2 is introduced` |
| `ProvenanceEdge` | `source_capsule_id`, `slice_range`, `reason` | запись в META капсулы-наследника и в ребро `PROVENANCE` |
| `CapsulePayload` | `query`, `trace: tuple[TraceEvent, ...]`, `answer` | `TraceEvent(kind, content, tool_name)` покрывает tool calls; в Фазе 3 добавлен `kind="adapter_applied"` |
| `CapsuleMeta` | всё из META-секции, включая `adapter_ids` (по умолчанию `()`), `agent_id` (по умолчанию `None`), `llm_model` (опционально, по умолчанию `None`) и `tokenizer_backend` (опционально, только non-hash backend, по умолчанию `None`) | `to_meta()` у `Capsule` строит её вместе с `content_hash`; старые капсулы без новых полей декодируются с дефолтами (`llm_model` не пишется в msgpack при `None`, поэтому fake-капсулы байт-в-байт прежние) |
| `Adapter` | `adapter_id` (UUIDv7), `name`, `role`, `rank`, `alpha`, `d_model`, `target_modules[]`, `dtype` (`float32` по умолчанию, `float16` или `bfloat16`), `created_at`, `matrix_a` (`d_model × rank`), `matrix_b` (`rank × d_model`), `agent_ids[]`, `nsi_version` | `core/adapter.py`; frozen dataclass, валидация форм/конечности, значения квантуются в `dtype` (binary16 для float16); `content_hash` — свойство, `scaling = alpha / rank` |
| `AdapterMeta` | `adapter_id`, `name`, `role`, `rank`, `alpha`, `d_model`, `target_modules[]`, `dtype`, `created_at`, `agent_ids[]`, `content_hash` (хранится), `nsi_version` | META-секция ADPT; `agent_ids` — денормализация, источник истины — рёбра `AGENT_USES` |
| `KvCheckpoint` | `meta: KvCheckpointMeta`, `layers: tuple[LayerMatrix, ...]` (по слою `n_tokens × d_kv`, `dtype` из meta) | `core/kv_checkpoint.py`; frozen dataclass, валидация форм/конечности; `content_hash` — свойство (SHA-256 гиперпараметров + упакованных слоёв), `layers` коэрцируются в tuple и квантуются в `meta.dtype` |
| `KvCheckpointMeta` | `checkpoint_id` (UUIDv7), `capsule_id`, `chunk_id`, `token_range`, `n_layers`, `n_heads`, `d_kv`, `dtype` (`float32` по умолчанию, `float16` или `bfloat16`), `content_hash` (хранится), `created_at` | META-секция KVPT; один чекпоинт покрывает один чанк капсулы |
| `Embedder` (Protocol, Фаза 5) | `dim: int`, `embed(text) -> tuple[float, ...]`; реализации `HashEmbedder(dim, vocab_size)` и `FastEmbedder(model_name)` | текстовое пространство (капсулы, запросы, адаптеры); `create_embedder(settings)`; `adapter_embedding_text(name, role) = f"{name} {role}"` — единый формат текста адаптера; chunk/hash-пространство (`embed_tokens`, `embedding_dim`) с текстовым не сравнивается |
| `TokenizerBackend` (Protocol, post-prototype #16) | `backend_name`, `model_name`, `vocab_size`, `encode(text) -> list[int]`, `decode(tokens) -> str`, `is_available()`, `check_available()`; реализации `FakeTokenizer` (hash по умолчанию), `LlamaCppTokenizer`, `TransformersTokenizer` | `core/tokenizer.py`; `create_tokenizer_backend(settings)`; `TokenizerUnavailableError`; real tokenizer меняет `encode`/`decode`/`answer_tokens` и метаданные токенизатора капсулы; chunk ANN остаётся feature-hashed |

`nsi_version` — opaque: начиная с Фазы 2 это целочисленный `version_id` НСИ на момент
создания капсулы; у капсул Фазы 1 там строка (`"nsi-0.1"`), такие капсулы резолвятся через
fallback на `misc`. `group_id` в капсуле не хранится — группа задаётся ребром `IN_GROUP`
(капсула → `nsi_entry`) в индексе.

### Статусы

* **`ContentStatus`** (`active` / `stale` / `archived`) — состояние капсулы или адаптера,
  хранится в SQLite, управляется GC (см. раздел GC). `archived` капсулы исключается
  роутером, capsule-ANN и chunk-ANN; `stale` остаётся доступным и при обращении становится
  `active`. Для адаптеров (Фаза 4) `archived` пропускается агентным роутингом (warning
  `adapter_archived_skipped`) и отклоняется `AdapterArchivedError` при явном `adapter_ids`;
  `stale` адаптер доступен и оживает при `record_adapter_access`.
* **`CacheStatus`** (`hot` / `warm` / `evicted`) — эфемерное состояние в RAM, источник
  истины — `SliceCache`: `hot` — есть `pinned`-срез; `warm` — есть хотя бы один срез;
  `evicted` — ни одного. В SQLite не хранится.
* **`Outcome`** (`confirmed` / `inferred` / `unknown` / `failed` / `draft`) — см. Outcome.

## Бинарный формат капсулы (`format/`) — без изменений в Фазах 2–4

Little-endian, без шифрования (`enc_id = 0x00`). Один файл = одна капсула.

```
HEADER (40 байт, "<4sBBBBIII20x")
  0   magic             4s   b"CPSL"
  4   version           u8   0x01
  5   comp_id           u8   0x01 = zstd + trained dict, 0x02 = zstd без словаря
  6   enc_id            u8   0x00 (reserved)
  7   flags             u8   0x00 (reserved)
  8   uncompressed_len  u32  длина META до сжатия
 12   compressed_len    u32  длина META после сжатия
 16   checksum          u32  CRC32 сжатого META-фрейма
 20   reserved          20 B нули
BODY
  META_FRAME     zstd(msgpack(CapsuleMeta)), compressed_len байт
  CHUNK_TABLE    count:u32 + count × запись (36 байт): chunk_id u32 · token_start u32 ·
                 token_end u32 · data_offset u64 · comp_len u32 · uncompressed_len u32 ·
                 checksum u32 · kv_ref_len u32 (=0); порядок по token_start
  PAYLOAD_FRAME  comp_len u32 · uncompressed_len u32 · checksum u32 · zstd(msgpack(payload))
  CHUNK_DATA     по одному zstd-фрейму на чанк (varint token ids), data_offset абсолютный
```

* Длины/чексумма заголовка относятся только к META; целостность проверяется по-секционно
  (CRC32 META-фрейма в заголовке, CRC32 чанка в записи таблицы, CRC32 PAYLOAD-фрейма).
  Целостность файла целиком не проверяется — компромисс ради частичного чтения.
* `comp_id=0x01` требует trained-словарь (`zstd_dict_path`); отсутствие словаря —
  `DictionaryError`, без тихой деградации. `comp_id=0x02` — zstd без словаря.
* Запись атомарная (tmp + `fsync` + `os.replace`); `content_hash` сверяется в `read_all()`.
* `CapsuleReader`: `read_header` (один `pread(40)`), `read_meta`, `read_chunk_table`,
  `read_chunk(path, chunk_id) -> bytes` (только нужный чанк; META, payload и прочие чанки не
  читаются и не распаковываются), `read_chunk_tokens`, `read_payload`, `read_all`.
  На Windows `pread` эмулируется через `os.lseek` + `os.read`.
* Ошибки формата: `BadMagicError`, `UnsupportedVersionError`, `UnsupportedCodecError`,
  `UnsupportedFeatureError`, `ChecksumMismatchError`, `TruncatedFileError`,
  `CorruptDataError`, `ChunkNotFoundError`, `DictionaryError` (все — `FormatError`).

Словарь обучается `scripts/train_zstd_dict.py` на детерминированном синтетическом
корпусе → `tests/fixtures/zstd.dict`.

## Бинарный формат адаптера ADPT (`format/adapter.py`) — Фаза 3

Один файл `<adapters_dir>/<adapter_id>.adpt` = один LoRA-адаптер. Little-endian; та же
семантика `comp_id` и тот же словарь, что у капсул; то же семейство ошибок `FormatError`.
Структура LoRA настоящая (матрицы `A` и `B`, `rank`, `alpha`, `target_modules`, `dtype`),
значения — детерминированные fake (см. «LoRA-адаптеры и агенты»).

```
HEADER (40 байт, "<4sBBBBIII20x")
  0   magic            4s   b"ADPT"
  4   version          u8   0x01
  5   comp_id          u8   0x01 = zstd + trained dict, 0x02 = zstd без словаря
  6   enc_id           u8   0x00 (reserved)
  7   flags            u8   0x00 (reserved)
  8   meta_comp_len    u32  длина META-фрейма после сжатия
 12   meta_uncomp_len  u32  длина META до сжатия
 16   checksum         u32  CRC32 сжатого META-фрейма
 20   reserved         20 B нули
BODY
  META_FRAME    zstd(msgpack(AdapterMeta)), meta_comp_len байт
  CHUNK_TABLE   count:u32 (=2) + count × запись (24 байта, "<IQIII"):
                chunk_id u32 (0 = A, 1 = B) · data_offset u64 (абсолютный) ·
                comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 сжатого фрейма)
  A_FRAME       zstd(A: d_model × rank, dtype LE row-major), отдельный фрейм
  B_FRAME       zstd(B: rank × d_model, dtype LE row-major), отдельный фрейм
```

* Таблица чанков идёт **до** данных — `read_chunk(path, chunk_id)` читает только заголовок,
  таблицу и один фрейм (META и второй фрейм не читаются и не распаковываются).
* `dtype` — `float32` (по умолчанию) или `float16` (IEEE 754 binary16, little-endian через
  `struct` `'e'`, упаковка/распаковка блоками) или `bfloat16` (два байта LE,
  прямое округление к ближайшему чётному); любое другое значение (`int8`, `float64`, ...)
  → ошибка валидации / `CorruptDataError` в мете. **Версия формата остаётся 1**, артефакты float32/float16
  байт-в-байт совместимы. `A` имеет `d_model × rank` элементов, `B` — `rank × d_model`;
  `uncomp_len` в таблице — `elements * 4` для float32 и `elements * 2` для float16/bfloat16;
  `comp_len` и CRC32 относятся к сжатому фрейму.
* Целостность по-секционная: CRC32 META в заголовке, CRC32 каждого чанка в таблице;
  `read_all()` пересчитывает `content_hash` из гиперпараметров + **сырых распакованных байт
  A/B** (в `meta.dtype`) до распаковки и сверяет с `content_hash` из META (расхождение →
  `CorruptDataError`). Частичное чтение (`read_chunk`/`read_meta`/таблица) не трогает второй
  фрейм.
* Запись атомарная через общий `format/writer.py::atomic_write_bytes` (tmp + `fsync` +
  `os.replace`); `pread_exact`/`open_fd` вынесены в `format/fileio.py` и общие для
  `CapsuleReader` и `AdapterReader`.
* `AdapterWriter(dictionary, level=3)` / `AdapterReader(dictionary)` +
  `from_dict_path(path)`; `comp_id=0x01` без словаря → `DictionaryError`.
* Ошибки — те же классы `format/header.py`: `BadMagicError`, `UnsupportedVersionError`,
  `UnsupportedCodecError`, `UnsupportedFeatureError`, `ChecksumMismatchError`,
  `TruncatedFileError`, `CorruptDataError`, `ChunkNotFoundError`, `DictionaryError`.

## Бинарный формат KV-чекпоинта KVPT (`format/kv_checkpoint.py`) — Фаза 4

Один файл `<kv_dir>/<capsule_id>.<chunk_id>.kvpt` = KV-чекпоинт **одного чанка** одной
капсулы (решение Q1-A: плоско с точкой, формат хранит один `chunk_id`). Little-endian; та же
семантика `comp_id`, тот же словарь и то же семейство ошибок `FormatError`, что у капсул и
адаптеров. Структура настоящая (слои `n_layers × (n_tokens × d_kv)`, `n_heads`, `dtype`),
значения слоёв — детерминированные fake (см. «KV-чекпоинты»).

```
HEADER (40 байт, "<4sBBBBIII20x")
  0   magic            4s   b"KVPT"
  4   version          u8   0x01
  5   comp_id          u8   0x01 = zstd + trained dict, 0x02 = zstd без словаря
  6   enc_id           u8   0x00 (reserved)
  7   flags            u8   0x00 (reserved)
  8   meta_comp_len    u32  длина META-фрейма после сжатия
 12   meta_uncomp_len  u32  длина META до сжатия
 16   checksum         u32  CRC32 сжатого META-фрейма
 20   reserved         20 B нули
BODY
  META_FRAME    zstd(msgpack(KvCheckpointMeta)), meta_comp_len байт
  CHUNK_TABLE   count:u32 (=n_layers) + count × запись (24 байта, "<IQIII"):
                chunk_id u32 (= layer_idx, 0..n_layers-1) · data_offset u64 (абсолютный) ·
                comp_len u32 · uncomp_len u32 · checksum u32 (CRC32 сжатого фрейма слоя)
  LAYER_DATA    по одному zstd-фрейму на слой: (n_tokens × d_kv) dtype LE row-major
```

* `META`: `KvCheckpointMeta(checkpoint_id (UUIDv7), capsule_id, chunk_id, token_range,
  n_layers, n_heads, d_kv, dtype, content_hash, created_at)`; `dtype` — `float32` (по
  умолчанию) или `float16` (IEEE 754 binary16 через `struct` `'e'` блоками), или `bfloat16`
  (два байта LE, прямое округление к ближайшему чётному); любое другое
  значение (`int8`, `float64`, ...) → ошибка валидации / `CorruptDataError` в мете. Версия
  формата остаётся 1, артефакты float32/float16 байт-в-байт совместимы; `uncomp_len` —
  `elements * 4` (float32) или `elements * 2` (float16/bfloat16); `token_range` непустой,
  `n_tokens = token_range.length`.
* Таблица идёт до данных: `read_layer(path, layer_idx)` читает заголовок, META (нужна для
  формы/dtype), таблицу и **один** фрейм слоя; остальные слои не читаются и не
  распаковываются. `read_chunk_table` не трогает данные слоёв; `read_meta` — только
  заголовок+META. `read_all()` читает все слои, сверяет `content_hash` с **сырыми
  распакованными байтами слоёв** (в `meta.dtype`) до распаковки, затем собирает
  `KvCheckpoint` (расхождение → `CorruptDataError`).
* CRC32 по-секционно: META в заголовке, каждый слой в записи таблицы; дубликаты
  `chunk_id`, нулевые длины, выход `data_offset` за границы файла, count > `MAX_KV_LAYERS`
  → `CorruptDataError`/`TruncatedFileError`.
* Запись атомарная через `atomic_write_bytes`; `KvCheckpointWriter`/`KvCheckpointReader` +
  `from_dict_path` (как у капсул/адаптеров); `comp_id=0x01` без словаря → `DictionaryError`.
* **Формат капсулы не изменился**: версия 1, `CHUNK_TABLE` без новых полей,
  `kv_checkpoint_ref` остаётся null (`TODO(Post-prototype): embed checkpoint ref in capsule file
  when format v2 is introduced`). Связь «чанк → чекпоинт» хранится в индексе
  (`chunks.kv_checkpoint_path`), а не в капсуле.

### KVPT v2 — реальное состояние (post-prototype `2.0.0.dev0`, issue #13)

Тот же 40-байтный заголовок с `version=2` (валидация принимает версии 1 и 2; любое
другое значение → `UnsupportedVersionError`). V1-артефакты fake-матриц и v1-API
(`write`, `read_meta`, `read_chunk_table`, `read_layer`, `read_all`) не меняются; v2
пишется/читается через `KvCheckpointWriter.write_state` / `KvCheckpointReader.read_state`
/ `read_state_meta`; вызов v1-метода на v2-файле (или наоборот) даёт
`UnsupportedVersionError`.

```
HEADER (40 байт, version=2)
META_FRAME    zstd(msgpack(KvCheckpointStateMeta))
CHUNK_TABLE   count=1 + одна 24-байтная запись (chunk_id=0, data_offset, comp_len,
              uncomp_len, checksum CRC32 фрейма состояния)
STATE_DATA    ОДИН zstd-фрейм с сырыми непрозрачными байтами состояния llama.cpp
```

* `KvCheckpointStateMeta`: `checkpoint_id` (UUIDv7), `capsule_id`, `chunk_id`,
  `token_range`, `model_fingerprint` (SHA-256 байт GGUF-файла), `n_ctx`, `rope_theta`
  (опциональный положительный float или `None`), `tokenizer_id`, `state_sha256`
  (SHA-256 сырых байт состояния), `prefix_sha256` + `prefix_token_count` (same-prefix
  guard: SHA-256 и длина точного префикса токенов llama.cpp), `dtype` (сохранённое поле,
  дефолт `float32`), `content_hash`, `created_at`.
* `state_sha256` сверяется с сырыми распакованными байтами состояния до возврата;
  `content_hash` = SHA-256 по домену `capsule-memory/kv/v2\0` + канонический JSON
  content-полей (id/created_at исключены) + `\0` + сырые байты состояния. V1-хэши/байты
  не затрагиваются. CRC32 по-секционно, усечение, лишние/дублирующиеся записи таблицы и
  подмена хэшей → `FormatError`/`CorruptDataError`. Частичное чтение слоёв — фича v1;
  v2-состояние атомарно и непрозрачно (один фрейм, без нарезки по слоям).
* **Только same-prefix:** v2-состояние — снимок одного контекста llama.cpp для одного
  точного токенного префикса. Оно привязано к `model_fingerprint`, `n_ctx`,
  `tokenizer_id`, `rope_theta` (когда обе стороны его знают) и
  `prefix_sha256`/`prefix_token_count`; его нельзя вставлять в середину другого контекста.
  Это не универсальная KV-память.
* **Хуки backend'а (`runtime/llm_llama_cpp.py`):** `model_fingerprint()` (потоковый
  SHA-256 GGUF, кэшируется; модель не загружает), `tokenizer_id()`, `n_ctx`,
  `rope_theta()` (из метаданных `llama.rope.freq_base`, если есть), `tokenize_text()`,
  `save_state()`/`load_state()` (in-memory через `llama_cpp.Llama`) и
  `capture_prefix_state(text)` (tokenize, reset, `eval(prefix)`, `save_state()`, reset).
  `generate()` не меняется. Нативная persistence через `state_save_file`/
  `state_load_file` остаётся в issue #38.
* **Bank и executor (opt-in):** `Settings.kv_real_state=False` по умолчанию (env
  `CAPSULE_MEMORY_KV_REAL_STATE`); real-ветка используется только при
  `llm_backend="llama_cpp"` (иначе warning `kv_real_state_ignored` и старый путь).
  `KvCheckpointBank.create_real_state(...)` атомарно пишет v2-артефакт и связывает чанк
  через `set_kv_checkpoint` (схема не меняется); `load_real_state(...)` проверяет
  KVPT v2, идентичность, fingerprint/`n_ctx`/tokenizer/RoPE/префикс и при несовпадении
  поднимает `KVCheckpointIncompatibleError` (v1 fake-артефакт несовместим с real KV;
  потерянный файл сбрасывает ссылку + `KvCheckpointNotFoundError`). В
  `TurnExecutor._demand_load_kv` при включённом real: существующий совместимый v2 →
  загрузка состояния в backend (`kv_real_state_loaded`); иначе prefill =
  `capture_prefix_state` для сниппета капсулы → `kv_real_state_created`. Любая
  несовместимость/ошибка логирует `kv_real_state_load_failed`/`kv_real_prefill_failed`/
  `kv_real_state_tokenize_failed` и откатывается на прежний fake v1-путь. При `False`
  (дефолт) demo-числа и v1-поведение байт-в-байт прежние. Prefetch v1 fake-чекпоинты не
  считаются real-состоянием. CLI `kv show` печатает v2-мету/фрейм состояния; `kv create`
  остаётся fake v1. Slow-тест с реальным GGUF пропускается без пакета или модели.

## Индекс (`index/`)

### Схема (`schema.sql`)

* `capsules` — id, `session_id`, `seq`, `timestamp`, `content_hash`, `tokenizer_id`,
  `model_id`, `nsi_version` (JSON-строка или число), `outcome`, `content_status`,
  `summary`, `file_path`, `token_count`, `embedding` (float32 BLOB), `access_count`,
  `attention_ema`, `created_at`, `updated_at`, `last_accessed_at` (якорь TTL для GC),
  `adapter_ids` (JSON-массив, `DEFAULT '[]'`), `agent_id` (NULL) — Фаза 3, зеркало меты
  капсулы для листинга/наблюдаемости (источник истины — META в `.capsule`);
  `UNIQUE(session_id, seq)`; индексы по `session_id`, `(session_id, seq)`, `seq`,
  `content_status`, `outcome`. `cache_status` в схеме отсутствует.
* `chunks` — `(capsule_id, chunk_id, token_start, token_end, embedding,
  kv_checkpoint_path, kv_checkpoint_created_at)`; FK на капсулу с `ON DELETE CASCADE`.
  `embedding` nullable только для строк, мигрированных из БД Фазы 1. Фаза 4:
  `kv_checkpoint_path` (NULL или путь к `kv/<capsule_id>.<chunk_id>.kvpt`) и
  `kv_checkpoint_created_at` (NULL) — **источник истины** для связи «чанк → KV-чекпоинт»
  (файл без ссылки в индексе не используется).
* `nsi_versions` — `version_id INTEGER PRIMARY KEY AUTOINCREMENT`, `created_at`, `comment`.
* `nsi_entries_versioned` — снимок записи в версии: `(version_id, entry_id, canonical_name,
  aliases JSON, status, entry_kind DEFAULT 'group' CHECK IN ('group','agent'),
  merged_into_id, split_into_ids JSON, created_at)`; PK `(version_id, entry_id)`, индекс
  `(entry_id, version_id)`. Только INSERT.
* `adapters` — `adapter_id` PK, `name` UNIQUE, `role`, `rank`, `alpha`, `d_model`, `dtype`,
  `target_modules` (JSON), `file_path`, `content_hash`, `nsi_version`, `created_at`,
  `updated_at`, `content_status` (`active`/`stale`/`archived`, `DEFAULT 'active'`),
  `last_accessed_at`, `access_count`, `embedding` (BLOB, Фаза 5 — текстовый эмбеддинг
  `adapter_embedding_text(name, role)`; NULL только у строк, мигрированных из БД до Фазы 5
  до бэкфилла репозиторием); индекс по `content_status`. Матрицы в SQLite не хранятся —
  только в `.adpt`-файле.
* `edges` — `(src_id, src_type, dst_id, dst_type, kind, ordinal, weight, metadata,
  created_at)`, PK `(src_id, dst_id, kind, ordinal)`; `src_type`/`dst_type`:
  `capsule`, `chunk`, `nsi_entry`, `adapter`; виды: `SEQ_NEXT`, `SEQ_PREV`,
  `SEMANTIC_KNN`, `PROVENANCE`, `CHUNK_OF`, `IN_GROUP`, `AGENT_USES`. Чанки адресуются id
  `"<capsule_id>#<chunk_id>"`, НСИ-записи — собственным `entry_id`, адаптеры — своим
  `adapter_id`. `ordinal` позволяет несколько рёбер одного вида между одной парой узлов
  (несколько `PROVENANCE`-записей).
* `AGENT_USES` — ребро `nsi_entry (agent) -> adapter`, источник истины для связи
  «агент → его адаптеры» (не `agent_ids` в мете). Удаление адаптера удаляет и входящие
  `AGENT_USES` в той же транзакции.

### Миграция БД (`SqliteIndex._migrate`)

Идемпотентно, в транзакции, при `SqliteIndex.__init__`; цепочка Фаза 1 → 2 → 3 → 4 → 5:

* `ALTER TABLE capsules ADD COLUMN last_accessed_at` + бэкфилл `last_accessed_at =
  updated_at` для старых строк (Фаза 1 → 2);
* `ALTER TABLE chunks ADD COLUMN embedding BLOB` (NULL) (Фаза 1 → 2);
* `ALTER TABLE capsules ADD COLUMN adapter_ids TEXT NOT NULL DEFAULT '[]'` и
  `ADD COLUMN agent_id TEXT` (Фаза 2 → 3; старые капсулы читаются как без адаптеров);
* `ALTER TABLE chunks ADD COLUMN kv_checkpoint_path TEXT` и
  `ADD COLUMN kv_checkpoint_created_at TEXT` (Фаза 3 → 4; NULL-дефолт — у старых чанков
  чекпоинтов нет);
* `ALTER TABLE adapters ADD COLUMN embedding BLOB` (Фаза 4 → 5; NULL-дефолт — у старых
  адаптеров эмбеддинга нет; репозиторий при открытии бэкфиллит/пересчитывает его из
  сохранённых `name` + `role`, см. ниже);
* `ALTER TABLE capsules/chunks/adapters ADD COLUMN embedding_model TEXT` (0.7.0 → 0.8.0;
  NULL-дефолт = модель неизвестна для существующих строк, см. «Метаданные эмбеддингов»);
* `ALTER TABLE nsi_entries_versioned ADD COLUMN entry_kind TEXT NOT NULL DEFAULT 'group'`
  (если таблица есть и колонки нет): все записи старых снимков — группы, история
  остаётся семантически корректной без перезаписи строк;
* если CHECK-констрейнт `edges` не содержит `IN_GROUP`, `AGENT_USES` или `'adapter'` —
  таблица пересоздаётся (`edges_previous` → новая с проверками → индексы), старые строки
  переносятся. `CREATE TABLE IF NOT EXISTS adapters` создаётся при применении схемы.
  Покрыто тестами «БД Фазы 2 → миграция → работа» (Фаза 3), «БД Фазы 3 → 4 → работа»,
  «БД Фазы 4 → 5 → работа» и цепочки «Фаза 1 → 4/5» (`tests/unit/index/test_index_phase3.py`,
  `test_index_phase4.py`, `test_index_phase5.py`). Миграция формата файлов не требуется:
  `.capsule`/`.adpt` прежних фаз читаются без изменений, KV-ссылок и adapter-эмбеддингов
  у старых строк просто нет.

Бэкфилл эмбеддингов чанков делает `SqliteIndexRepository._backfill_chunk_embeddings()` при
открытии: для чанков с `embedding IS NULL` токены читаются из файлов капсул
(`CapsuleReader.read_chunk_tokens`, словарь из `zstd_dict_path`) и
`embed_tokens(tokens)` записывается в `chunks.embedding` с
`embedding_model = "hash"` (`HASH_MODEL_NAME`). Если файл капсулы/словарь недоступен, чанк
остаётся без эмбеддинга с warning (`chunk_embedding_backfill_skipped`,
`chunk_embeddings_missing`). Старая таблица-заглушка `nsi_entries` в новых БД не создаётся;
в старых БД остаётся неиспользуемой.

Бэкфилл/пересчёт эмбеддингов адаптеров делает
`SqliteIndexRepository._backfill_adapter_embeddings()` при открытии (Фаза 5): строки с
`embedding IS NULL` получают `embedder.embed(adapter_embedding_text(name, role))`, строки
с BLOB неверной длины (сменился `embed_backend`/модель) **пересчитываются** из тех же
сохранённых `name`/`role`; оба пути записывают `embedding_model = embedder.model_name`.
Факт бэкфилла/пересчёта логируется warning `adapter_embeddings_rebuilt` (`count`,
`backfilled`, `dim_mismatch`, `embedder_dim`, `adapter_ids`). Капсулы и чанки **не
пересчитываются при открытии**. **Same-dimension model mismatch** для адаптеров тоже не
авто-лечится: он даёт `adapter_embeddings_model_mismatch` +
`adapter_embeddings_need_rebuild=True` и исправляется только `embedding rebuild
--adapters-only`.

**Метаданные эмбеддингов (0.8.0): `embedding_model`.** У `capsules`, `chunks` и `adapters`
есть `embedding_model TEXT` (nullable). `Embedder.model_name` — `"hash"` для `HashEmbedder`
и настроенный id модели для `FastEmbedder`; `create_capsule`/`create_adapter` пишут
`embedder.model_name` для капсул/адаптеров, чанки всегда пишут `"hash"` (chunk/hash-
пространство не зависит от `embed_backend`). Строки, мигрированные с <= 0.7.0, имеют
`embedding_model IS NULL` (модель неизвестна). При открытии репозиторий сверяет каждый
не-NULL эмбеддинг и с ожидаемой размерностью, и с ожидаемым именем модели, и логирует по
scope: `capsule_embeddings_dim_mismatch` / `chunk_embeddings_dim_mismatch` (`count`,
`expected=dim`, `expected_bytes`, `hint`) и `capsule_embeddings_model_mismatch` /
`chunk_embeddings_model_mismatch` / `adapter_embeddings_model_mismatch` (`count`,
`expected=model_name`, `hint="run \`capsule-memory embedding rebuild --<scope>-only\`"`).
`capsule_embeddings_need_rebuild`, `chunk_embeddings_need_rebuild` и
`adapter_embeddings_need_rebuild` истинны при dim mismatch, model mismatch или NULL-модели
при не-NULL эмбеддинге. Старые/чужие векторы остаются в SQLite, но **исключаются из
in-memory ANN** (счётчики `ann_vectors_skipped`: `capsule_vectors`, `chunk_vectors`,
`adapter_vectors` и id) до rebuild; `find_similar*` для них ничего не возвращает, и они не
смешиваются с запросами новой модели. Так детектится смена модели с той же размерностью
(например, 384-мерные `BAAI/bge-small-en-v1.5` ↔ `paraphrase-multilingual-MiniLM-L12-v2`).

**`embedding rebuild` + startup warnings (Фаза 6, метаданные 0.8.0).**
`SqliteIndexRepository.rebuild_embeddings(*, capsules=True, chunks=True, adapters=True) ->
EmbeddingRebuildReport(capsules_rebuilt, chunks_rebuilt, adapters_rebuilt,
capsules_skipped=0, chunks_skipped=0, adapters_skipped=0)`:
* капсулы — текстовое пространство: `embedder.embed(summary)` (или `payload.query` из
  `.capsule`-файла при пустом `summary`); нет файла/текста → пропуск + warning
  `capsule_embedding_rebuild_skipped`; результат пишется с
  `embedding_model=embedder.model_name`;
* чанки — hash-пространство: токены из `.capsule`-файла (`CapsuleReader.read_chunk_tokens`) →
  `embed_tokens(tokens, embedding_dim)`; нет файла/ошибка чтения → пропуск + warning
  `chunk_embedding_rebuild_skipped`; результат пишется с `embedding_model="hash"` (никогда не
  текстовый эмбеддер);
* адаптеры — текстовое пространство: `embedder.embed(adapter_embedding_text(name, role))`;
  пишутся с `embedding_model=embedder.model_name`; пропусков нет;
* строки выбираются, если `embedding IS NULL` ИЛИ длина BLOB не совпадает с ожидаемым
  пространством ИЛИ `embedding_model IS NULL` ИЛИ `embedding_model != expected`
  (`embedder.model_name` для капсул/адаптеров, `"hash"` для чанков). Запись в одной
  транзакции SQLite, затем `_rebuild_ann()` (все три ANN-индекса) и пересчёт флагов
  mismatch; повторный запуск — строгий no-op (все счётчики `0`). Адаптеры, авто-вылеченные
  при открытии, дают `adapters_rebuilt = 0`; same-dim model mismatch адаптеров
  пересчитывается здесь.
* **Важно:** `embedding_dim` — это `Settings.embedding_dim` (hash-пространство
  `FakeEncoder.embed_tokens` и чанков), а `embedder.dim` — размерность текстового
  `Embedder`; rebuild сверяет капсулы/адаптеры с `embedder.dim * 4` и
  `embedder.model_name`, чанки — с `embedding_dim * 4` и `"hash"`, и всегда считает чанки
  как `embed_tokens(tokens, embedding_dim)` из токенов `.capsule`-файла.
* **Ограничения:** метаданные хранят только строку настроенного `model_name`, а не веса,
  ревизию или хэш модели; две разные модели с одинаковым именем, кастомный эмбеддер с
  неточным именем или удалённое обновление модели под тем же именем не детектируются.
  Legacy-строки с `embedding_model IS NULL` остаются исключёнными из ANN (и продолжают
  давать model-mismatch warning) до rebuild; чанки без `.capsule`-файла восстановить
  нельзя (в БД только `token_start/token_end` и BLOB), они остаются пропущенными с
  `chunk_embedding_backfill_skipped` / `chunk_embedding_rebuild_skipped`.

### `SqliteIndex` и `SqliteIndexRepository`

`SqliteIndex` — низкоуровневый CRUD + `transaction()` (ACID; вложенные вызовы
присоединяются к внешней транзакции), `connection` (общее соединение для `NsiStore`),
`record`-методы, `list_chunks*`, `set_chunk_embedding`, `dangling_provenance_sources()`;
Фаза 4: `set_chunk_kv_checkpoint` / `get_chunk_kv_checkpoint` /
`clear_chunk_kv_checkpoint` / `list_chunk_kv_checkpoints`,
`update_adapter_content_status`, `delete_adapter`, `delete_capsule(capsule_id, *,
keep_provenance_sources=())` (транзакция: удаляет строку капсулы — чанки уходят по FK
cascade — и все касающиеся её рёбра, **кроме** входящих `PROVENANCE` от капсул из
`keep_provenance_sources`; эти рёбра остаются висеть с `dst_id` на удалённую капсулу).
`ChunkRow` получил опциональные `kv_checkpoint_path: Path | None` и
`kv_checkpoint_created_at: datetime | None` (дефолты `None`, `create_capsule` не менялся).
Фаза 5: `AdapterRow.embedding: bytes | None = None`, `set_adapter_embedding(adapter_id,
embedding: bytes) -> bool`, `list_adapters_without_embedding() -> list[AdapterRow]`;
`insert_adapter`/`_adapter_from_row` читают/пишут `adapters.embedding`.

`IndexRepository(Protocol)` / `SqliteIndexRepository`:

* Фаза 5, владение эмбеддером: `repository.embedder` (свойство протокола);
  `SqliteIndexRepository(..., embedder=None)` — при `None` создаётся `HashEmbedder(
  embedding_dim, vocab_size)` (обратная совместимость конструктора); `from_settings(
  settings, embedder=None)` — при `None` вызывает `create_embedder(settings)` и кладёт его
  в репозиторий. Все потребители (банк/роутер/`FakeEncoder`) берут этот же инстанс.
  Текстовые ANN (capsule + adapter) имеют размерность `embedder.dim`, chunk-ANN —
  `embedding_dim` (два пространства не сравниваются).
* `create_capsule(capsule, *, file_path=None, group_id=None)` — одна транзакция: узел
  капсулы (с `last_accessed_at = timestamp`) + чанки с эмбеддингами
  `encode_embedding(embed_tokens(chunk.tokens, embedding_dim))` (всегда hash-пространство)
  + `CHUNK_OF` + `IN_GROUP` (`group_id` или `misc`) + `PROVENANCE` на каждую запись
  `provenance_edges` (metadata `slice_range`, `reason`) + `SEQ_NEXT/SEQ_PREV` к
  предыдущей капсуле сессии + `SEMANTIC_KNN` (двусторонние, k ≤ `semantic_knn_k`,
  weight = cosine). Эмбеддинг капсулы — `embedder.embed(capsule.embedding_text)` (текстовое
  пространство). После коммита векторы добавляются в capsule-ANN и chunk-ANN.
* `find_similar(query_text, k)` — ANN по эмбеддингам капсул (текстовое пространство,
  `embedder.embed(query_text)`), archived исключаются.
* `find_similar_chunks(query_embedding, top_k, *, capsule_id=None, min_score=None)` —
  ANN по чанкам: растущие батчи (архивные/отфильтрованные пропускаются), опционально
  только чанки одной капсулы и порог; возвращает `ChunkHit(capsule_id, chunk_id,
  token_range, score)`.
* `record_access(capsule_id, *, attention_alpha=None, attention_value=None, now=None) -> bool`
  — в одном UPDATE: `access_count += 1`, `attention_ema = alpha*v + (1-alpha)*ema`
  (`v = attention_value` в `[0,1]`, если задан, иначе прежний прокси `1.0`),
  `last_accessed_at = now`, `updated_at = now` и **`stale -> active`**; `archived` остаётся
  `archived` (статистика обновляется), отсутствующая капсула → `False`; невалидный
  `attention_value` даёт `ValueError` до изменения строки.
* `nsi_current_version() -> int` (`NsiNotSeededError` для пустого словаря),
  `capsule_group_entry_id(capsule_id)`, `resolve_group(capsule_id) -> ResolvedEntry`
  (`NsiKindMismatchError`, если `IN_GROUP` указывает на агента),
  `resolve_nsi_entry(entry_id, *, expected_kind=GROUP) -> NsiEntry` (валидация явной
  ссылки для назначения; `expected_kind=AGENT` — для агентов), `nsi_store`.
* Фаза 3/5, адаптеры: `create_adapter(adapter, *, file_path, agent_ids=(),
  embedding=None)` (одна транзакция: строка `adapters` с `embedding` + `AGENT_USES` для
  каждого уникального агента). При `embedding=None` вектор считается самим репозиторием:
  `embedder.embed(adapter_embedding_text(adapter.name, adapter.role))`; переданный вектор
  (или уже упакованный float32 BLOB) валидируется до любых изменений (длина ==
  `embedder.dim`, конечность, не нулевой) → `ValueError`. BLOB пишется в `adapters.embedding`, в adapter-ANN вектор добавляется после
  коммита. `get_adapter(id)`, `get_adapter_by_name(name)`,
  `list_adapters(content_status=None)` (по имени), `delete_adapter(id) -> bool` (строка +
  входящие `AGENT_USES` в одной транзакции + удаление из adapter-ANN), `add_agent_uses(
  agent_id, adapter_id, now=None) -> bool` (идемпотентный upsert; `False` для
  несуществующего адаптера), `adapters_of_agent(agent_id)` (по имени),
  `agents_of_adapter(adapter_id)` (сортировка), `record_adapter_access(adapter_id,
  now=None) -> bool` — в одном UPDATE: `access_count += 1`, `last_accessed_at = now`,
  `updated_at = now`, **`stale → active`** (как `record_access` у капсул); `archived`
  остаётся `archived` (воскрешает только явный `GarbageCollector.restore_adapter`).
  Фаза 4: `update_adapter_content_status(adapter_id, status, *, now=None,
  last_accessed_at=None) -> bool` (GC адаптеров). Фаза 5:
  `find_similar_adapters(query_embedding, top_k, *, min_score=None) -> list[AdapterHit]`
  (`AdapterHit(adapter_id, name, role, score)`, лучший первым; растущие батчи; архивные
  адаптеры пропускаются внутри поиска, warning `adapter_archived_skipped` с
  `source="semantic"`, `adapter_ids`, `count`; `stale` участвует; `min_score` — порог
  cosine), `rebuild_adapter_ann()` (бэкфилл/пересчёт эмбеддингов + пересборка ANN).
* Фаза 4/5, KV-ссылки и удаление: `kv_checkpoint_path(capsule_id, chunk_id) -> Path | None`,
  `set_kv_checkpoint(capsule_id, chunk_id, path, *, now=None) -> bool` (обновляет
  `kv_checkpoint_path` + `kv_checkpoint_created_at`; `False` для несуществующего чанка),
  `clear_kv_checkpoint(capsule_id, chunk_id) -> bool`, `list_kv_checkpoints(capsule_id) ->
  list[tuple[int, Path, datetime]]` (по `chunk_id`), `live_provenance_sources(capsule_id) ->
  list[str]` (id капсул в статусе `active`/`stale`, имеющих входящее ребро `PROVENANCE` на
  `capsule_id`; `archived` и отсутствующие источники не считаются живыми),
  `provenance_dependents(capsule_id, *, recursive=False) -> list[CapsuleRow]` (прямые
  зависимые по входящим `PROVENANCE`, любой `content_status`, дедуп по капсуле —
  несколько `PROVENANCE`-записей между парой дают одну строку, сортировка по id; с
  `recursive=True` — все достижимые на любой глубине) и
  `provenance_dependents_transitive(capsule_id) -> list[CapsuleRow]` (Фаза 6: итеративный
  DFS по обратным рёбрам `PROVENANCE` с `seen`-множеством — циклы не зацикливают,
  отсутствующие строки и не-capsule источники пропускаются и не обходятся, цель сама в
  результат не входит, сортировка по id), `delete_capsule(capsule_id, *, cascade="dangling"|
  "archive"|"archive_transitive"|"strict"="dangling", keep_provenance_sources=(),
  now=None) -> bool` (Фазы 5–6; `archive_transitive` 0.9.0):
  * `dangling` (дефолт, поведение Фазы 4): прямые `active`/`stale`-зависимые блокируют
    удаление (`ProvenanceDependentsError`), архивные остаются с dangling-ребром;
  * `archive`: прямые `active`/`stale`-зависимые переводятся в `archived` (`updated_at =
    now`) в **той же транзакции**, что и удаление цели; их `PROVENANCE`-рёбра остаются
    dangling; уже архивные не трогаются;
  * `archive_transitive` (0.9.0, opt-in): все достижимые на любой глубине
    `active`/`stale`-зависимые переводятся в `archived` (`updated_at = now`) в **той же
    транзакции**, что и удаление цели. Обход по обратным `PROVENANCE`-рёбрам продолжается
    через уже `archived`-узлы без их изменения (статус и `updated_at` не трогаются); циклы
    обрываются `seen`-множеством. `ProvenanceDependentsError` не бросается; транзитивные
    зависимые архивируются, а не остаются как есть;
  * `strict` (Фаза 6 — **breaking change** относительно Фазы 5): проверяются все
    достижимые на любой глубине зависимые; любой достижимый `active`/`stale` блокирует
    удаление (`ProvenanceDependentsError` со списком всех таких id). `archived`
    достижимые зависимые **не блокер** (в Фазе 5 `strict` блокировал любой прямой
    зависимый, включая `archived`). Удаление при `strict` ничего не архивирует;
  * `ProvenanceDependentsError` (в `index/repository.py`; атрибуты `capsule_id`,
    `dependent_ids: tuple[str, ...]`, `cascade`) бросается до каких-либо изменений БД;
    неизвестный `cascade`/naive `now` → `ValueError`; отсутствующая капсула → `False`.
  `keep_provenance_sources` дополнительно сохраняет входящие `PROVENANCE`-рёбра от
  указанных id (для `archive_transitive` множество keep — все достижимые уже архивные или
  архивируемые каскадом плюс явные id; явные id только сохраняют dangling-рёбра и не
  освобождают достижимый `active`/`stale`-зависимый от архивации). В одной транзакции
  удаляются строка/чанки/касающиеся рёбра (кроме сохранённых `PROVENANCE`); in-memory
  ANN-векторы капсулы и её чанков удаляются сразу. `dangling`/`archive` не трогают
  транзитивные зависимости; только `archive_transitive` их архивирует (`strict` только
  проверяет).
* `create_capsule` пишет `adapter_ids`/`agent_id` из `capsule` в зеркальные колонки
  (сигнатура не менялась); `CapsuleRow` несёт эти поля с дефолтами `()`/`None`.
* `dangling_provenance(capsule_id) -> list[ProvenanceEdgeWithStatus]`,
  `capsules_with_dangling_provenance() -> list[str]`.
* `list_capsules(content_status=None, outcome=None)`, `update_content_status(...,
  now=None, last_accessed_at=None)`, `update_outcome`, `add_edge`/`remove_edge`/`list_edges`
  (фильтры `src_id`, `dst_id`, `kind`), `neighbors`, `get_capsule`, `find_by_session_seq`,
  `list_session`, `latest_in_session`, `next_seq`, `close`; контекстный менеджер.

### ANN (`index/ann.py`)

* Эмбеддинги — два пространства (см. «Эмбеддинги и семантика среза»): текстовое
  (`Embedder` из `core/embedding.py`) и chunk/hash (`embed_tokens`, `hash_tokens`,
  `decode_tokens`, `embed_text` — hash-хелпер обратной совместимости; `ann.embed_text`
  делегирует в `core.embedding.embed_text`).
* Бэкенды с протоколом `AnnIndex` (`add`, `search`, `delete`, `__len__`, cosine):
  `HnswIndex` (hnswlib, `mark_deleted`), `FaissIndex` (faiss-cpu `IndexFlatIP`, tombstones),
  `BruteForceIndex` (чистый Python, всегда доступен). Фабрика `create_ann_index` при
  отсутствии бэкенда деградирует `hnswlib -> faiss -> brute` с warning. `hnswlib` —
  optional extra (нет wheel для Windows/cp312).
* В репозитории три ANN-индекса: capsule-ANN (текстовое пространство, `embedder.dim`),
  adapter-ANN через `AdapterAnnIndex` (`str(adapter_id)`, `add_adapter`/`delete_adapter`/
  `search_adapters`, тоже `embedder.dim`) и `ChunkAnnIndex` (hash-пространство,
  `embedding_dim`; id `"<capsule_id>#<chunk_id>"`, `add_chunk`/`search_chunks`/
  `delete_chunk`). Все три — in-memory производные от SQLite, пересобираются при открытии
  (`_rebuild_ann`; несовместимые по длине BLOB'ы капсул/чанков пропускаются с
  `ann_vectors_skipped`). `delete_capsule` дополнительно удаляет векторы
  капсулы/её чанков из in-memory ANN сразу; `delete_adapter` — вектор адаптера. Два
  пространства никогда не сравниваются: текстовый запрос идёт только в capsule/adapter
  ANN, hash-запрос — только в chunk-ANN.

## НСИ (`nsi/`)

### Модель версий: полный снимок на версию

* `nsi_versions`: `version_id` монотонный (`1, 2, 3, ...`), `created_at`, `comment`.
* Каждая мутация (`add`, `rename`, `merge`, `split`, `deprecate`) публикует **новую
  версию — полный снимок всех записей**; старые версии вечны, модуль не делает UPDATE/DELETE
  по таблицам НСИ. `list_entries_at_version(v)` = строки версии `v`;
  `current_version()` = `MAX(version_id)`.
* **`entry_id` стабилен между версиями**: переименование/слияние меняют только поля записи.
  У записей seed идентификаторы читаемые (`misc`, `general`, `code`, `math`, `code-agent`,
  `math-agent`), у `add` — UUIDv7.
* Запись: `NsiEntry(entry_id, canonical_name, aliases[], status, merged_into_id,
  split_into_ids[], created_at, entry_kind)`, статусы `NsiStatus`: `active`, `deprecated`,
  `merged`, `split`. **Фаза 3:** `entry_kind: NsiEntryKind` (`group` по умолчанию | `agent`)
  — группа капсул (`IN_GROUP`) или агент (владелец адаптеров через `AGENT_USES`).
  Валидация: `merged` требует `merged_into_id` (≠ себя) и запрещает `split_into_ids`;
  `split` требует непустой `split_into_ids` (≠ себя) и запрещает `merged_into_id`;
  `active`/`deprecated` не имеют ни того, ни другого. Канонические имена уникальны без
  учёта регистра; `aliases` — уникальные непустые строки (`aliases` информационны:
  резолвер и группа работают только по `entry_id`).
* `NsiVersion(version_id, created_at, comment)`, `NsiEntryVersioned(version_id, entry)`
  (+ свойство `entry_kind`), `RedirectHop(from_id, to_id, reason)`, `ResolvedEntry`
  (ниже; `ResolvedGroup` — алиас для обратной совместимости имён Фазы 2).

`NsiStore` (на общем соединении `SqliteIndex`, транзакции общие):

* версии: `current_version`, `get_version`, `list_versions`, `count_versions`,
  `create_initial_version(entries, comment, now)`;
* чтение: `get_entry_at_version`, `list_entries_at_version`, `get_current_entry`,
  `list_current_entries`, `list_agents_at_version` / `list_groups_at_version`,
  `list_current_agents` / `list_current_groups`;
* мутации: `add_entries` (батч, для seed), `add_entry(name, aliases, entry_id=None,
  entry_kind=GROUP)`, `rename_entry(id, new_name)` (то же имя — no-op без новой версии),
  `merge_entries(from, into)` (цепочки разрешены; `into` может быть merged; **источник и
  цель обязаны быть одного вида**, иначе `NsiKindMismatchError`), `split_entry(id,
  into_ids)` (все цели того же вида, что и источник), `deprecate_entry(id)`; каждая
  возвращает `NsiEntryVersioned` новой версии и сохраняет `entry_kind`;
* ошибки: `NsiError` → `NsiNotSeededError`, `NsiSeedError`, `NsiEntryNotFoundError`,
  `NsiConflictError`, `NsiResolutionError`, `NsiKindMismatchError` (наследник `NsiError`,
  **не** `NsiResolutionError`: ссылка разрешилась, но вид записи не тот).

### Резолвер (`NsiResolver`)

`resolve(capsule_nsi_version, entry_id) -> ResolvedEntry` (работает одинаково для групп и
агентов; результат несёт `entry_kind`):

1. **Якорь**: `capsule_nsi_version` должен быть известной версией (`int`, не `bool`), а
   `entry_id` — существовать в её снимке. Если нет (`entry_id is None` — нет ребра
   `IN_GROUP`; версия-строка Фазы 1 / неизвестный int; запись отсутствует на версии) →
   fallback на `misc` с аудитом, `fallback_used=True`, `dangling=True`.
2. **Редиректы идут по текущей версии** (последнему снимку): `active` — готово;
   `merged` — шаг на `merged_into_id` (hop `from -> to`, reason `merged`); `split` —
   терминал: возвращается сама split-запись (`entry_id` = её id, `status=split`,
   `split_into_ids` заполнены, `dangling=False`, аудит), автоматически ничего не
   выбирается; `deprecated` — терминал (`status=deprecated`, `dangling=False`, аудит).
3. Битые цепочки: цикл (`seen`-множество, в т.ч. `A -> B -> A`), цепочка длиннее
   `MAX_REDIRECT_HOPS = 32` merged-шагов, отсутствующая цель (`merged_into_id` на
   несуществующую запись) → fallback на `misc` с аудитом, `dangling=True`.
4. **Fallback** резолвит `misc` тем же механизмом (если `misc` слит — идёт по цепочке,
   hops добавляются к `redirect_chain`). Если `misc` отсутствует/не активен (split,
   deprecated, битая цепочка) → `NsiResolutionError`.

`ResolvedEntry` (алиас `ResolvedGroup`): `entry_id`, `canonical_name`, `status`,
`entry_kind` (`group` | `agent`), `dangling`, `redirect_chain`
(`tuple[RedirectHop, ...]`), `split_into_ids`, `fallback_used`, `origin_entry_id`,
`nsi_version` (известная версия капсулы или `None`). `is_active` = `status is ACTIVE and not
dangling`. **`dangling`** = `True`, если ссылка не разрешилась штатно (сработал fallback или
цепочка битая); `split`/`deprecated` — запись найдена, `dangling=False`. `misc` — всегда
группа (`NsiSeedError`, если в seed `misc` объявлен агентом).

`resolve_for_assignment(entry_id, *, expected_kind=GROUP)` — для явного
`TurnInput.group_id` (дефолт `GROUP` сохраняет вызовы Фазы 2), `agent_id` в ходе и
`--agent` у адаптера (`expected_kind=AGENT`): запись обязана существовать в текущей
версии; `merged` доводится до `active`; `split`/`deprecated`/цикл/нет записи →
`NsiResolutionError` / `NsiEntryNotFoundError`; разрешившаяся запись другого вида →
`NsiKindMismatchError` (проверка вида — после проверки активности).`resolve_group(capsule_id)`
в репозитории дополнительно отклоняет агента (`NsiKindMismatchError`): `IN_GROUP` — только
для групп.

Аудит (structlog): `nsi_redirect_resolved` (info), `nsi_split_resolved`,
`nsi_deprecated_resolved`, `nsi_resolution_broken` (`reason`: `cycle`, `chain_too_long`,
`missing_target`, `unknown_nsi_version`, `missing_group_reference`,
`entry_missing_at_capsule_version`), `nsi_fallback_misc`.

### Seed (`config/nsi_seed.yaml`, `nsi/seed.py`, `scripts/seed_nsi.py`)

* YAML: `comment`, `entries: [{entry_id, canonical_name, aliases, kind}]`; `kind` —
  `group` (по умолчанию) или `agent`; обязателен `entry_id: misc` (и только как группа).
  Стартовый набор: 4 группы — `misc` (разное, прочее, other), `general` (общее, общий),
  `code` (код, программирование), `math` (математика) — и 2 агента: `code-agent`
  (код-агент, coder), `math-agent` (математик-агент, mathematician). Валидация структуры →
  `NsiSeedError`.
* `seed_nsi(store, seed_path, now=None) -> SeedResult(version, created_version,
  added_entry_ids)`: пустая БД → версия 1 со всеми записями; иначе добавляется одна новая
  версия только с отсутствующими `entry_id` (`comment = "seed: add ..."`); если все
  `entry_id` уже есть — no-op (версия не создаётся). Существующие записи (в т.ч.
  переименованные/слитые) не перезаписываются. Источник истины после seed — БД.
* `scripts/seed_nsi.py [--data-dir DIR] [--seed PATH]`: идемпотентен, печатает
  `NSI seed applied: version N ...` или `NSI seed already applied ... nothing to do`.

### `IN_GROUP` и группа капсулы

* Группа — не поле капсулы, а ребро `IN_GROUP(capsule -> nsi_entry)`; по умолчанию `misc`.
  `create_capsule(..., group_id=...)` пишет ребро в той же транзакции.
* `TurnExecutor` требует засиженный НСИ: при пустой БД — `NsiNotSeededError` сразу в
  `__init__` (fail fast, без скрытого авто-bootstrap).
* `TurnInput.group_id`: если задан — валидируется до любых изменений состояния
  (`resolve_nsi_entry`: `merged` доводится до `active`, `split`/нет записи → исключение,
  ход не выполняется). Группа капсулы = группа того хода, который вызвал ротацию;
  `None` → `misc`. Если `group_id` передан, а ротации не было — в лог пишется
  `group_id_without_rotation`, nothing не сохраняется.
* При ротации `nsi_version = repository.nsi_current_version()` (int) и
  `IN_GROUP -> разрешённый active entry_id` (или `misc`). `resolve_group(capsule_id)`
  читает `IN_GROUP` и вызывает `NsiResolver.resolve(row.nsi_version, entry_id)`.
* `TODO(Post-prototype)`: автокластеризация НСИ (автоматическое отнесение капсул к группам);
  «перенесённый в новый буфер last-turn не помнит группу прошлого хода».

### CLI `nsi`

`python -m capsule_memory.cli nsi <command> --data-dir DIR` (или `nsi.py` напрямую):
`list [--kind group|agent]` (текущая версия; в строке показан вид `group`/`agent`),
`history` (все версии), `add <name> [--alias ...] [--kind group|agent] [--comment]`
(`--kind agent` — создать агента), `rename <entry_id> <new_name>`, `merge <from_id>
<into_id>`, `split <entry_id> <into...>`, `deprecate <entry_id>`, `resolve
<capsule_id|prefix>` (nsi_version капсулы, `IN_GROUP`, `kind=...`, итог резолва,
`redirect chain`, `split into`). Ошибки → `error: ...` в stderr и код 1.

## GC (`gc/`)

`GarbageCollector(repository, stale_after_days=30.0, adapter_stale_after_days=None,
clock=utc_now, prefetch_cache=None, kv_dir=None)` /
`from_settings(repository, settings, clock=..., prefetch_cache=...)` (берёт
`stale_after_days`, `adapter_stale_after_days`, `kv_dir = data_dir/kv`; `prefetch_cache`
нужен для инвалидации при `delete_capsule`). `adapter_stale_after_days=None` → берётся
`stale_after_days`. Отчёт: `GcReport(scanned, transitions, adapter_transitions,
adapters_scanned)`; `transitions: tuple[GcTransition, ...]` (капсулы, API Фаз 1–3 не
сломан), `adapter_transitions: tuple[AdapterGcTransition, ...]` (Фаза 4;
`AdapterGcTransition(adapter_id, from_status, to_status, reason)`); свойства `changed`
(все переходы), `capsule_ids`, `marked_stale`, `archived`, `restored`, `adapter_ids`,
`adapters_marked_stale`, `adapters_archived`, `adapters_restored`. Ошибки:
`GcTransitionError` (недопустимый переход / отказ `delete_capsule`), `CapsuleNotFoundError`,
`GcAdapterNotFoundError` (адаптер не найден; все — наследники `GcError`, кроме
`CapsuleNotFoundError`).

| Переход (капсулы) | Как | Детали |
|---|---|---|
| `active -> stale` | `gc.run()` (TTL) или `gc.mark_stale(id)` | TTL: `last_accessed_at + stale_after_days < now` (строго); `run()` сканирует только `active`, ничего не архивирует; `mark_stale`: `active -> stale` (reason `manual`), `stale` — no-op, `archived` — `GcTransitionError`, `last_accessed_at` не меняется |
| `stale -> active` | автоматически при обращении (`record_access`) | происходит в `TurnExecutor` при demand load (routed-капсула с срезами); капсула попадает в `TurnOutput.reactivated`; якорь `last_accessed_at` обновляется |
| `active|stale -> archived` | только явный `gc.archive(id)` | `archived` — no-op; в аудит `gc_capsule_archived` пишутся `previous_status` и список входящих `PROVENANCE`-рёбер (`affected_provenance_edges`: `capsule_id`, `ordinal`, `slice_range`, `reason`), `affected_count`; **каскада нет** — зависимые капсулы остаются как есть |
| `archived -> active` | только явный `gc.restore(id)` | не-`archived` → `GcTransitionError`; `last_accessed_at = now` (иначе капсула сразу стала бы stale по TTL), `updated_at = now`; аудит `gc_capsule_restored` |
| `archived -> ...` при обращении | нельзя | `record_access` на архиве обновляет статистику, но статус остаётся `archived` |

| Переход (адаптеры, Фаза 4) | Как | Детали |
|---|---|---|
| `active -> stale` | `gc.run()` (TTL по `adapter_stale_after_days`) или `gc.mark_adapter_stale(id)` | `run()` сканирует `active`-адаптеры вместе с капсулами; переход `AdapterGcTransition(..., "ttl")`; `mark_adapter_stale`: reason `manual`, `stale` — no-op, `archived` — `GcTransitionError`, `last_accessed_at` не меняется |
| `stale -> active` | автоматически при обращении (`record_adapter_access`) | внутри UPDATE (как `record_access` у капсул); происходит в `TurnExecutor._apply_adapters` при fake-применении адаптера |
| `active|stale -> archived` | только явный `gc.archive_adapter(id)` | `archived` — no-op; аудит `gc_adapter_archived` (`previous_status`); **каскада нет** — `AGENT_USES` остаются; `AdapterRouter` при агентном роутинге пропускает archived с warning `adapter_archived_skipped`, явный `adapter_ids` на archived → `AdapterArchivedError` (турн не выполняется) |
| `archived -> active` | только явный `gc.restore_adapter(id)` | не-`archived` → `GcTransitionError`; `last_accessed_at = now`, `updated_at = now`; аудит `gc_adapter_restored` |
| `archived -> ...` при обращении | нельзя | `record_adapter_access` обновляет статистику, но статус остаётся `archived` |

* `last_accessed_at` ставится при создании (= `timestamp`/`created_at`), обновляется в
  `record_access`/`record_adapter_access` и `restore`/`restore_adapter`.
* `run()` логирует `gc_marked_stale`/`gc_adapter_marked_stale` (на переход) и `gc_run`
  (`scanned`, `marked_stale`, `adapters_scanned`, `adapters_marked_stale`).
* Часы инъектируются (в CLI — системное UTC). `TODO(Post-prototype)`: фоновый прогон GC.
* **`gc.delete_capsule(capsule_id, *, cascade="dangling", keep_provenance_sources=())`
  (Фазы 4–6; `archive_transitive` 0.9.0)** — проверяемое удаление с каскадом по
  `PROVENANCE`-зависимым. Возвращает кортеж id зависимых, архивированных каскадом
  (`archive` — прямые; `archive_transitive` — все достижимые; иначе `()`),
  отсортированный по id.
  1. Валидация `cascade ∈ {"dangling", "archive", "archive_transitive", "strict"}` (иначе
     `ValueError`); капсула должна существовать (`CapsuleNotFoundError`).
  2. Предпроверка: для `dangling`/`archive` — прямые зависимые
     (`repository.provenance_dependents(capsule_id)`), для `strict`/`archive_transitive` —
     все достижимые на любой глубине (`repository.provenance_dependents_transitive(capsule_id)`):
     * `dangling` (дефолт, поведение Фазы 4): прямые `active`/`stale`-зависимые блокируют
       удаление → `GcTransitionError` с перечнем их id (`live PROVENANCE ... (archive them
       first)`); архивные не блокируют;
     * `strict` (Фаза 6, **breaking change** относительно Фазы 5): любой достижимый
       `active`/`stale` зависимый (на любой глубине) блокирует → аудит
       `gc_delete_strict_blocked` (`capsule_id`, `cascade="strict"`, `dependent_ids`,
       `count`) и `GcTransitionError` с перечнем всех таких id и `cascade='strict'`.
       Достижимые `archived` не блокируют; если все достижимые архивные — удаление
       проходит. В Фазе 5 `strict` блокировал любой прямой зависимый, включая `archived`;
     * `archive`: только прямые `active`/`stale`-зависимые архивируются в **той же
       транзакции** репозитория (`content_status='archived'`, `updated_at = now` по часам
       GC), затем цель удаляется; уже архивные зависимости не меняются; транзитивные не
       архивируются;
     * `archive_transitive` (0.9.0, opt-in): все достижимые `active`/`stale`-зависимые на
       любой глубине архивируются в **той же транзакции** репозитория
       (`content_status='archived'`, `updated_at = now` по часам GC), затем цель удаляется.
       Обход по обратным `PROVENANCE`-рёбрам продолжается через `archived`-узлы без их
       изменения (статус и `updated_at` не трогаются); циклы обрываются `seen`-множеством.
       Режим никогда не бросает `GcTransitionError` и перечисляет только реально
       архивированные id (архивные узлы на пути в список не входят).
     При отказе **ничего** не меняется (ни БД, ни файлы, ни кэш).
  3. `archived`-зависимые (и архивированные каскадом) сохраняют входящие
     `PROVENANCE`-рёбра как dangling-аудит (dst указывает на удалённую капсулу;
     `dangling_provenance` показывает `dangling=True`, `source_content_status=None`,
     `capsules_with_dangling_provenance` включает источники). Все остальные рёбра,
     касающиеся цели (исходящие, `CHUNK_OF`, `IN_GROUP`, `SEQ_NEXT`/`SEQ_PREV`,
     `SEMANTIC_KNN`, входящие `PROVENANCE` от не-архивных), удаляются;
     `keep_provenance_sources` дополнительно сохраняет указанные входящие `PROVENANCE`
     (для `archive_transitive`: keep — все достижимые архивные/архивируемые каскадом плюс
     явные id; явные id никогда не освобождают достижимый зависимый от архивации).
  4. `ProvenanceDependentsError` из репозитория (например, зависимый появился после
     предпроверки) маппится в `GcTransitionError` с id и режимом каскада (бросают только
     блокирующие режимы; `archive_transitive` никогда не блокирует).
  5. Порядок: транзакция БД (`repository.delete_capsule(..., cascade=..., now=now)`: строка
     `capsules`, чанки по FK cascade, рёбра, при `archive`/`archive_transitive` — архивация
     зависимых, in-memory ANN-векторы) → `unlink(missing_ok=True)` файла `.capsule` и всех
     `.kvpt` цели (ссылки из индекса + glob `kv_dir/<capsule_id>.*.kvpt` если `kv_dir`
     задан; ошибка ФС → warning `gc_unlink_failed`, не исключение) →
     `PrefetchCache.invalidate`: цель, а при `cascade="archive"` — все прямые зависимые, при
     `cascade="archive_transitive"` — все достижимые зависимые (любого статуса, включая
     `archived`-узлы на пути). Если каскад что-то архивировал — аудит `gc_cascade_archive`
     (`capsule_id`, `cascade`, `archived_ids`, `count` с полным списком реально
     архивированных id); затем `gc_capsule_deleted`. Файлы зависимых остаются.
* CLI: `python -m capsule_memory.cli gc run | mark-stale <id> | archive <id> | restore <id>
  | delete-capsule <id> [--cascade dangling|archive|archive_transitive|strict] |
  mark-adapter-stale <aid> | archive-adapter <aid> | restore-adapter <aid> [--data-dir DIR]`;
  id — полный UUID или уникальный префикс (капсулы и адаптеры); `run` печатает и капсулы,
  и адаптеры; `archive` печатает число и список капсул с dangling provenance после
  архивации; `delete-capsule --cascade` — typer-enum (дефолт `dangling`), в режиме
  `archive` печатает `cascade archive: archived N direct dependent(s): ...` или
  `... no direct dependents archived`; в режиме `archive_transitive` печатает
  `cascade archive_transitive: archived N transitive dependent(s): ...` или
  `... no transitive dependents archived`; при отказе → `error:` с перечнем капсул и
  код 1; ошибки → код 1 (неверное значение `--cascade` отклоняется Typer-enum до запуска
  команды).

## Provenance-dangling

* **Не хранится в ребре, вычисляется на лету**: для `PROVENANCE`-ребра `B -> A` смотрим
  `content_status` капсулы `A`; если `A` в `archived` или не найдена → ребро dangling.
  `stale` — не dangling. `gc.archive(A)` ничего не помечает в рёбрах и не каскадирует;
  только пишет аудит-лог. `gc.delete_capsule(A)` (Фаза 4) оставляет входящие
  `PROVENANCE`-рёбра от `archived`-зависимых в таблице `edges` — их `dst` указывает на
  отсутствующую строку `capsules`, поэтому `dangling_provenance(B)` возвращает
  `dangling=True`, `source_content_status=None`; это и есть «висячий провенанс»
  архивной капсулы после удаления источника. Явный тест: `test_gc_phase4.py`,
  `tests/integration/test_phase4_scenario.py`.
* `IndexRepository.dangling_provenance(capsule_id) -> list[ProvenanceEdgeWithStatus]` —
  все `PROVENANCE`-рёбра капсулы, упорядоченные как `list_edges` (`kind, src_id, dst_id,
  ordinal`): `source_capsule_id`, `slice_range`, `reason`, `ordinal`, `dangling`,
  `source_content_status` (`None`, если источник отсутствует). Метаданные парсятся
  защитно: битый `slice_range` → `(0, 0)`, пустой `reason` → `"unknown"`. Отсутствующая
  капсула → `CapsuleNotFoundError`.
* `IndexRepository.capsules_with_dangling_provenance() -> list[str]` — SQL `edges LEFT JOIN
  capsules` по `kind='PROVENANCE'`: `src_id` капсул, у которых есть хотя бы одно ребро в
  `archived` или несуществующую капсулу (отсортировано, DISTINCT).
* Восстановление источника (`gc.restore`) автоматически делает рёбра снова живыми —
  никакого «снятия флага» не требуется.
* `PROVENANCE`-каскад (Фазы 5–6; `archive_transitive` 0.9.0):
  `gc.delete_capsule(cascade="archive")` архивирует только прямые `active`/`stale`-зависимые
  в одной транзакции с удалением источника (их рёбра остаются dangling), `dangling`
  блокирует только живые прямые, `strict` (Фаза 6, breaking change) проверяет
  **транзитивно** всех достижимых и блокирует только `active`/`stale` — `archived` не
  блокер; удаление при `strict` ничего не архивирует. Opt-in `archive_transitive` (0.9.0)
  архивирует все достижимые `active`/`stale`-зависимые, проходит через уже `archived`-узлы
  без их изменения и удаляет источник в одной транзакции (входящие рёбра самой удалённой
  цели от архивных/архивированных каскадом зависимых остаются dangling; циклы
  обрабатываются).

## Эмбеддинги и семантика среза: два векторных пространства

### Текстовый эмбеддер (`core/embedding.py`)

* `Embedder` (Protocol, `@runtime_checkable`): `dim: int`, `model_name: str`,
  `embed(text) -> tuple[float, ...]`.
  * `HashEmbedder(dim=64, vocab_size=32_000)` — поведение Фаз 1–4 (token-bag feature
    hashing через `embed_text`), размерность `embedding_dim`, `model_name="hash"`;
    используется по умолчанию (`embed_backend="hash"`).
  * `FastEmbedder(model_name="BAAI/bge-small-en-v1.5")` — реальные семантические
    эмбеддинги через опциональный `fastembed` (ONNX, CPU; extra
    `uv sync --extra fastembed`). Импорт ленивый (в `__init__`); без пакета —
    `EmbedderUnavailableError` с подсказкой про `uv sync --extra fastembed` (**без тихого
    фолбэка на hash**). Ошибки загрузки модели (неподдерживаемое имя, ошибка скачивания при
    первом запуске, сбой probe) оборачиваются в `EmbedderUnavailableError` с именем модели,
    причиной и подсказками (сеть/кэш, `fastembed.TextEmbedding.list_supported_models()`,
    `uv sync --extra fastembed`). `dim` определяется probe-эмбеддингом `_dim_probe_`; пустой
    probe → `EmbedderUnavailableError`; отсутствие вектора при `embed` → `RuntimeError`.
    `embed_backend="fastembed"` включает его; модель задаётся `fastembed_model`.
    **Дефолт остаётся `BAAI/bge-small-en-v1.5` (только английский, 384 размерности).**
    Для RU + EN рекомендуется `MULTILINGUAL_FASTEMBED_MODEL`
    (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, проверено в fastembed
    0.10.0: 384 размерности, ONNX ~0.22 ГБ, ~50 языков, обрезка 128 токенов, Apache-2.0, без
    префиксов); имена моделей нужно сверять с `fastembed.TextEmbedding.list_supported_models()`
    установленной версии. Первый запуск скачивает модель в кэш fastembed; ONNX по умолчанию
    работает на CPU, обёртка не предоставляет настройки CUDA/провайдеров.
    `FastEmbedder.model_name` — настроенный id модели; он хранится в `embedding_model`
    рядом с векторами. Смена модели с той же размерностью детектится model-mismatch
    warning'ами и исключается из ANN до `embedding rebuild` (см. «Миграция БД»).
    Якоря outcome в 0.8.0 закрыты guard'ом и откалиброваны margin'ом (см. «Outcome-модель»).
* `create_embedder(settings) -> Embedder`: `hash` → `HashEmbedder(embedding_dim,
  vocab_size)`, `fastembed` → `FastEmbedder(fastembed_model)`, иное → `ValueError`.
* `adapter_embedding_text(name, role) = f"{name} {role}"` — канонический формат текста
  адаптера (единая точка для банка, бэкфилла репозитория и тестов).
* **Два пространства, которые никогда не сравниваются** (Фаза 5, Q1-A):
  * **текстовое** (`embedder.dim`): эмбеддинги капсул (`capsule.embedding_text`),
    запросы capsule-ANN (`find_similar`), адаптеры (`adapter_embedding_text(name, role)`),
    запрос семантического роутинга (`TurnInput.text`); ANN: capsule-ANN и adapter-ANN;
  * **chunk/hash** (`embedding_dim`): эмбеддинги чанков
    `embed_tokens(chunk.tokens, embedding_dim)` и запрос выбора среза
    `embed_tokens(hash_tokens(text), embedding_dim)`; ANN: chunk-ANN. Чанки остаются на
    hash при любом `embed_backend` (`embedding_model="hash"`): в капсуле хранятся только
    hash-токены, реального текста чанка нет (fastembed от `"tok123 tok456"` бессмыслен).
    `embedding_dim` — размерность chunk/hash-пространства; `embedder.dim` — текстового
    (равны только при `hash`). Мультиязычная модель влияет только на **текстовое
    пространство** (эмбеддинги капсул и capsule ANN, эмбеддинги/роутинг адаптеров,
    outcome-детектор); эмбеддинги чанков, chunk ANN и выбор срезов всегда остаются в
    hash-пространстве. Векторы, у которых `embedding_model` (или размерность) не совпадает
    с текущим пространством, исключаются из ANN с `ann_vectors_skipped` и остаются в SQLite
    до `embedding rebuild`, который пересчитывает их и заполняет `embedding_model` (см.
    «Миграция БД» и «Outcome-модель» про guard/margin 0.8.0).* `decode_tokens(tokens) -> str` — детерминированный «текст» чанка: `"tok12 tok345"`,
  пустой список → `""`.
* `hash_tokens(text, vocab_size)` (== `FakeEncoder.encode`): если весь текст состоит из слов
  `tok<число>` с id `< vocab_size`, возвращаются ровно эти id (round-trip
  `encode(decode(tokens)) == tokens`); иначе — SHA-256-поток Фазы 1 (~1 токен на 4 байта
  UTF-8). Токены, полученные энкодером, всегда `< vocab_size`.
* `embed_tokens(tokens, dim)` — **feature hashing по мешку token id**: на каждый токен
  `PROJECTIONS_PER_TOKEN = 4` подписанные проекции (`blake2b`) в `dim` корзин, сумма,
  L2-нормализация; пустой мешок — фиксированный единичный вектор.
  `embed_text(text, dim, vocab_size)` == `embed_tokens(hash_tokens(text, vocab_size), dim)`.
* `FakeEncoder(vocab_size, embedding_dim, embedder=None)`: `embed(text) -> list[float]`
  делегирует текстовому эмбеддеру (по умолчанию `HashEmbedder(embedding_dim, vocab_size)`
  — прежнее поведение; в executor'е — `repository.embedder`); `embeddings_dim` остаётся
  размерностью chunk/hash; `embed_tokens(tokens) -> list[float]` всегда hash-пространство;
  `decode` == `decode_tokens`; при hash backend по-прежнему
  `embed(decode(tokens)) == embed_tokens(tokens)`.
  `generate(query, context)` делегирует в `core.llm.fake_generate` (общий с
  `FakeLLMBackend`); реальная генерация ответа живёт в отдельном `LLMBackend` (0.11.0,
  см. ниже) и не меняет hash-токены, эмбеддинги чанков и выбор срезов.
* **Ограничение hash (осознанно, не путать с семантикой)**: эмбеддинг — мешок токенов,
  порядок не важен («кот ест рыбу» и «рыбу ест кот» дадут одинаковый вектор при одинаковом
  наборе id). Идентичные последовательности токенов → cosine 1.0; частичное пересечение id
  → промежуточные значения; нерелевантные → ~1/√dim шума. Так как блочный
  SHA-256-токенизатор даёт одинаковые токены только одинаковому тексту (или его копиям,
  перенесённым провенансом), на практике score ≈ 1.0 у точных совпадений и ≈ 0 у
  остальных. Это плейсхолдер, не реальная семантика (в демо на hash запрос — точный текст
  адаптера, и stdout честно предупреждает об этом). Дисперсия шума ≈ `1/sqrt(dim)`,
  поэтому в демо/тестах `dim = 64` (порог 0.5 ≈ 4σ). Post-prototype #16 добавляет opt-in
  реальный `TokenizerBackend` для `encode`/`decode`/`answer_tokens` и метаданных капсулы,
  но эмбеддинги чанков и chunk ANN по-прежнему остаются в этом feature-hashed
  пространстве (`embed_tokens`, `embedding_dim`); реальный chunk ANN/encoder — отдельный
  follow-up.

### Tokenizer backend (post-prototype, #16)

* `TokenizerBackend` Protocol (`core/tokenizer.py`, `@runtime_checkable`): `backend_name`,
  `model_name`, `vocab_size`, `encode(text) -> list[int]`, `decode(tokens) -> str`,
  `is_available() -> bool`, `check_available() -> None`; `TokenizerUnavailableError` по
  аналогии с `LLMUnavailableError`/`EmbedderUnavailableError` — понятная подсказка и
  **никакого тихого fallback на hash**. `create_tokenizer_backend(settings)` выбирает
  backend и делает fail-fast проверку доступности для non-hash.
* `FakeTokenizer` (дефолт, `Settings.tokenizer_backend="hash"`): делегирует в
  `hash_tokens`/`decode_tokens`; `backend_name="hash"`, внутреннее `model_name="hash"`,
  vocab из `Settings.vocab_size`. Hash-капсулы сохраняют
  `tokenizer_id=Settings.tokenizer_id` (дефолт `"fake-tokenizer-v1"`) и не пишут
  `tokenizer_backend`, поэтому байты META fake-капсул и demo-числа не меняются.
* `LlamaCppTokenizer` (opt-in `tokenizer_backend="llama_cpp"`): lazy
  `llama-cpp-python` (`uv sync --extra llama-cpp`); путь к GGUF из
  `Settings.tokenizer_model` или fallback `Settings.llm_model_path`; `encode` вызывает
  `Llama.tokenize(..., add_bos=False)`, `decode` — `Llama.detokenize`; `model_name` —
  `llama_cpp:gguf:<sha256(gguf)>`; `vocab_size` из `n_vocab` llama.cpp. Нет пути/пакета/
  модели — `TokenizerUnavailableError` с подсказкой.
* `TransformersTokenizer` (opt-in `tokenizer_backend="transformers"`): lazy
  `transformers.AutoTokenizer` (опциональный extra `transformers`, `uv sync --extra
  transformers`), id модели из `Settings.tokenizer_model`; `encode(...,
  add_special_tokens=False)`, `decode(..., skip_special_tokens=False)`; `model_name` — id
  модели; `vocab_size` — словарь токенизатора.
* `FakeEncoder` принимает tokenizer: `encode`/`decode` и
  `answer_tokens = tokenizer.encode(answer)` идут через него. `TurnExecutor` пишет
  `tokenizer_id=tokenizer.model_name` для real backend'ов (hash сохраняет
  `Settings.tokenizer_id`) и опциональный `tokenizer_backend` в META только для non-hash
  (для hash опускается; старые капсулы без поля декодируются как `None`, т.е. `"hash"`).
  `embed_tokens` по token id и feature-hashing (`embedding_dim`) не меняются: chunk ANN
  всегда остаётся в hash-пространстве даже с real tokenizer. Реальный chunk ANN/encoder —
  отдельный issue/PR (issue #16 остаётся открытым до продвижения).
* **Миграция:** переключение на real tokenizer меняет token id в чанках/`answer_tokens` и
  метаданные токенизатора капсулы. Не смешивать hash и real в одном индексе: используйте
  новый `data_dir` или переиндексацию. `TurnExecutor` пишет в лог
  `tokenizer_id_mismatch`, если у существующих капсул другой `tokenizer_id`. Недоступный
  real backend — fail-fast в `TurnExecutor.__init__` (repository закрывается). Env:
  `CAPSULE_MEMORY_TOKENIZER_BACKEND`, `CAPSULE_MEMORY_TOKENIZER_MODEL`. CLI:
  `tokenizer status|encode|decode`.

### LLM-бэкенд ответов (0.11.0)

* `LLMBackend` Protocol (`core/llm.py`, `@runtime_checkable`): `backend_name`, `model_name`,
  `is_available() -> bool`, `check_available() -> None`, `generate(query, *, context=(),
  context_tokens=(), warnings=()) -> str`; `LLMUnavailableError(RuntimeError)` по аналогии с
  `EmbedderUnavailableError` — понятное сообщение/подсказка и **никакого тихого fallback на
  fake**. LLM-бэкенд отделён от tokenizer backend'а: с дефолтным hash-токенизатором
  `FakeEncoder.encode/decode/embed_tokens/embed` не меняются (hash-токены/эмбеддинги для
  чанков/ANN). Opt-in core-`TokenizerBackend` (#16, см. выше) может менять
  `encode`/`decode`/`answer_tokens` и метаданные капсулы, но никогда — эмбеддинги чанков и
  ANN. Реальный текст — в `CapsulePayload` (`query`/`trace`/`answer`);
  `answer_tokens = FakeEncoder.encode(answer)` — hash по умолчанию и real token id под
  real tokenizer.
* `FakeLLMBackend` (дефолт, `Settings.llm_backend="fake"`): детерминированный
  `fake_generate(query, context_tokens)` — байт-в-байт прежний ответ `FakeEncoder.generate`;
  всегда доступен; `context` и `warnings` игнорирует. Fake-поведение, demo-числа,
  trace-события и байты META капсулы не меняются.
* `OllamaBackend` (`runtime/llm_ollama.py`, opt-in `llm_backend="ollama"`, только stdlib
  `urllib.request`, без новых зависимостей): `POST /api/generate` с `model`, `prompt`
  (`build_llm_prompt(query, context, warnings=warnings)`), `stream: false`, options `temperature`,
  `num_predict` (`llm_max_tokens`), `num_ctx` (`llm_n_ctx`); `GET /api/tags` проверяет
  доступность сервера и наличие модели (поддерживается неявный тег `:latest`). Ошибки
  (connection refused/таймаут/HTTP/битый JSON/пустой ответ/нет модели) поднимают
  `LLMUnavailableError` с моделью/URL и подсказками (`ollama serve`, `ollama pull <model>`).
  Реальных вызовов модели в CI нет; slow-тесты пропускаются, если модель недоступна.
* `runtime/llm.py::create_llm_backend(settings)`: `fake` → `FakeLLMBackend`, `ollama` →
  `OllamaBackend` (`Settings.llm_model`, `llm_base_url`, `llm_n_ctx`, `llm_max_tokens`,
  `llm_temperature`, `llm_timeout_seconds`), `opencode_go` → `OpenAICompatBackend`,
  `llama_cpp` → `LlamaCppBackend` (ленивый импорт `runtime/llm_llama_cpp.py`).
  `transformers` не входит (`TODO(Post-prototype)`), файловая persistence нативного
  состояния llama.cpp отложена в #38; Protocol расширяемый.
* `OpenAICompatBackend` (`runtime/llm_openai_compat.py`, `backend_name="opencode_go"`):
  OpenAI-совместимый Chat Completions для подписки OpenCode Go, только stdlib
  `urllib.request`. Ключ читается из `OPENCODE_API_KEY` во время запроса и передаётся
  только в `Authorization: Bearer ...`; никогда не хранится, не логируется и не
  пишется в JSON/docs. Базовый URL — `Settings.llm_opencode_base_url` (дефолт
  `https://opencode.ai/inference/go`); `check_available()` делает
  `GET {base}/v1/models` и проверяет id модели, `generate()` — `POST
  {base}/openai/v1/chat/completions` с сообщениями из `build_llm_prompt`, разделёнными
  на `system` (инструкции/контекст/warnings) и `user` (запрос), `temperature`,
  `max_tokens`, `stream: false`, стабильным `x-opencode-session` и явным `User-Agent`.
  Ошибки → `LLMUnavailableError` (нет ключа, 401/403, 429, 404/model not found,
  timeout/соединение, битый JSON, пустой ответ) без утечки ключа. Дефолт
  `llm_backend="fake"` и дефолт `llm_base_url` для Ollama не меняются.
* `LlamaCppBackend` (`runtime/llm_llama_cpp.py`, opt-in `llm_backend="llama_cpp"`,
  опциональный extra `llama-cpp`, ленивый импорт `llama_cpp`): `llm_model_path` — путь к
  локальному GGUF-файлу; `check_available()` проверяет путь, импортирует `llama_cpp` и
  один раз загружает модель с `llm_n_ctx` и `llm_n_gpu_layers` (дефолт `0` — CPU, `-1` —
  все слои на GPU). `generate()` использует общий промпт (`build_llm_prompt`, включая
  warnings), `llm_temperature` и `llm_max_tokens`; отсутствие пути/пакета, ошибки
  загрузки, битые completion и пустой текст → `LLMUnavailableError` с подсказками
  (`uv sync --extra llama-cpp`, `CAPSULE_MEMORY_LLM_MODEL_PATH`, GGUF/память). KVPT хранит
  hash-токены капсул и не связан с нативным состоянием llama.cpp; файловая persistence
  (`state_save_file`/`state_load_file`) отслеживается в #38. В CI реальный вызов модели
  не выполняется; slow-тест пропускается без optional-пакета или GGUF-файла.
* `TurnExecutor(..., llm_backend=None)`: по умолчанию `FakeLLMBackend`; реальные бэкенды
  (`backend_name != "fake"`) проверяются `check_available()` в конструкторе (fail-fast,
  repository закрывается при ошибке), а ошибки `generate` пробрасываются как
  `LLMUnavailableError` (без fake-fallback). Для real-backend executor передаёт
  человекочитаемый `context` (история сегментов + `payload.answer`/`query`/`summary`
  найденных капсул из demand load) и прежние hash `context_tokens`; fake игнорирует
  `context` и использует `context_tokens`. Шаг 6 пишет реальный ответ в сегмент ANSWER и
  payload.
* Предупреждения provenance/NSI в LLM-контексте (issue #29): `build_llm_prompt(query,
  context=(), *, warnings=())` добавляет отдельный блок `Warnings:` перед `User:`; при
  пустом `warnings` промпт байт-в-байт прежний. Строки предупреждений валидируются,
  экранируются (переводы строк/табуляция/управляющие символы становятся видимыми
  `\\n`/`\\t`/`\\xNN`, чтобы метаданные не могли внедрить новую секцию промпта),
  дедуплицируются, сортируются, обрезаются до `MAX_PROMPT_WARNING_LENGTH=240` символов
  на строку и `MAX_PROMPT_WARNINGS=32` строк. `TurnExecutor` собирает предупреждения
  только для real-backend при `include_provenance_in_context=True` (дефолт `False`):
  dangling-рёбра PROVENANCE (archived/missing источник), состояние резолва НСИ
  (переименование с версии капсулы, merge/redirect, split, deprecated, fallback в `misc`,
  ошибка резолва), `content_status=stale/archived` и `outcome=failed`. Предупреждения
  передаются в `LLMBackend.generate(..., warnings=...)` только при включённом флаге и
  непустом списке; fake их не видит, а старые кастомные backend'ы без ключевого слова
  `warnings` продолжают работать при дефолтном `False`.
* Аудит: опциональные `Capsule.llm_model` / `CapsuleMeta.llm_model` (`None` для fake;
  ключ msgpack пишется только при non-None; старые капсулы декодируются в `None`; колонки
  SQLite/миграции нет); `TraceEvent(kind="llm_generated", content={"backend","model"})`
  только для real-backend; `TurnOutput.llm_backend` (дефолт `"fake"`) / `llm_model`
  (дефолт `None`); логи `turn_completed`/`capsule_created` несут оба поля. `model_id`
  сохраняет прежний смысл (`settings.model_id`). CLI: `llm status` и `llm generate TEXT`.
* Реальные KV для `llama_cpp` — opt-in в ветке `post-prototype` (KVPT v2, только
  same-prefix; см. «KVPT v2» в разделе формата KV); fake KV остаётся дефолтом. Реальное
  внимание для `attention_ema` — opt-in через `attention_backend="transformers"` (#14;
  proxy по умолчанию; `llama_cpp` attention — TODO); реальное обучение/веса LoRA
  остаются `TODO(Post-prototype)`.

### Выбор среза в `TurnExecutor`

На каждую routed-капсулу (строго per-capsule, чанки разных капсул никогда не смешиваются):

1. `query_embedding = encoder.embed_tokens(encoder.encode(text))`
   (`embed_tokens(hash_tokens(text))`, hash-пространство `embedding_dim`, не текстовый
   эмбеддер);
   `repository.find_similar_chunks(query_embedding, slice_top_k, capsule_id=capsule_id,
   min_score=slice_min_score)` — top-k чанков **этой** капсулы с score ≥ порога.
2. Если есть попадания: **каждый выбранный чанк — отдельный срез** (лучший первым): свой
   ключ кэша `(capsule_id, (chunk_start, chunk_end))`, свой `SlicePayload`, свой
   `Segment`-сегмент буфера с провенансом `reason="ann_chunk"`. Не-соседние чанки не
   склеиваются в один диапазон.
3. Если попаданий нет: fallback — хвостовое окно
   `[max(0, token_count - slice_fallback_tokens), token_count)` одним срезом,
   `reason="fallback_tail"`, `score=None`, `chunk_id=None`.

Чтение с диска — по-прежнему частичное: только чанки, пересекающие диапазон среза
(`read_chunk_table` + `read_chunk_tokens` для нужных чанков); mock-prefill логируется с
`selection` (`ann_chunk` / `fallback_tail`). Кэш-хит не читает диск.

Конфиг: `slice_top_k = 3`, `slice_min_score = 0.5`, `slice_fallback_tokens = 512`
(заменил `slice_max_tokens` Фазы 1). `SlicePayload.metadata = {"selection",
"chunk_id"}`; `SlicePayload.reason` — `ann_chunk` / `fallback_tail`. `SliceUse`:
`capsule_id`, `slice_range`, `cache_hit`, `similarity` (router score капсулы),
`selection: SliceSelection`, `score`, `chunk_id`. `TurnOutput.reactivated` — капсулы,
перешедшие `stale -> active` при обращении в этом ходе. При `record_access` на
routed-капсулу — один доступ на капсулу за ход.

## Кэш срезов (`cache/`)

Кэшируются только срезы; ключ `(source_capsule_id, (slice_start, slice_end))`;
`SlicePayload(tokens, source_capsule_id, slice_range, reason, attention_ema, access_count,
pinned, last_access, created_at, metadata)`; `estimated_size() = 8 * len(tokens) + 64`.

* `SliceCache(capacity_bytes, high=0.9, low=0.7, policy, clock)`: `get(key, *,
  attention_value=None)` и `record_access(key, *, attention_value=None)` обновляют LRU,
  `access_count` и `attention_ema = alpha*v + (1-alpha)*ema` (`v = attention_value` в
  `[0,1]`; `None` сохраняет прежний прокси `v = 1.0`); невалидные значения дают
  `ValueError` до мутации; `put` защищает новый ключ и запускает watermark-вытеснение;
  `pin`/`unpin`; `status_of_capsule` (`hot`/`warm`/`evicted`); `stats() -> CacheStats`
  (размер, записи, pinned, watermarks, hits, misses, hit_rate, puts, evictions,
  evicted_bytes).
* В `TurnExecutor` часы кэша — часы executor'а в epoch-секундах (детерминированно с
  fake-часами и согласовано с TTL по wall-clock).
* Вытеснение: при `size_bytes > capacity * high` вытесняются срезы с наименьшим score до
  `size_bytes <= capacity * low`; pinned и защищённые ключи пропускаются:

  ```
  age   = max(0, now - last_access)
  decay = exp(-age / tau)                               # tau = 3600 c
  score = w_recency * decay                             # 0.4
        + w_access  * log1p(access_count) / log1p(max_access_count)   # 0.3
        + w_attn    * attention_ema * decay             # 0.3
  ```

  Вытесняются срезы (не капсулы): файл, запись в SQLite и `content_status` не трогаются.

### Attention provider для `attention_ema` (post-prototype, #14)

* `AttentionProvider` Protocol (`core/attention.py`, `@runtime_checkable`): `backend_name`,
  `model_name`, `is_available()`, `check_available()`,
  `get_attention(token_ids, *, layer=None) -> AttentionResult | None`;
  `AttentionUnavailableError(RuntimeError)` по аналогии с `LLMUnavailableError` с
  подсказкой и **без тихого fallback на proxy** при конструировании.
  `create_attention_provider(settings)` выбирает backend.
* `AttentionResult` (frozen): `backend_name`, `model_name`, `token_count`, `layer`,
  `weights` (распределение внимания **последнего токена запроса** по всем входным
  позициям, усреднённое по всем выбранным слоям — или одному `layer` — и всем головам;
  неотрицательное, конечное, нормализовано к сумме ≈ 1), `mean_weight`, `max_weight`,
  `entropy` (Shannon entropy / `log(token_count)`, в `[0,1]`), `timestamp` (UTC ISO).
  Невалидные веса/формы → `ValueError`/`AttentionUnavailableError`, в кэш не попадают.
* `ProxyAttentionProvider` (дефолт, `attention_backend="proxy"`): `"proxy"`/`"proxy"`,
  `get_attention(...) -> None`; кэш применяет `alpha * 1.0 + (1-alpha) * ema` ровно как
  раньше (провайдер не вызывается; demo-числа не меняются).
* `SliceCache.record_access`/`get` при `attention_value is None` сохраняют прокси; со
  значением в `[0,1]` используют `ema = alpha * value + (1-alpha) * ema` (`alpha = 0.3`).
  При первом real-доступе к срезу (`put` miss) начальный `attention_ema` = attention
  value; для proxy остаётся `plan.score`/router score как раньше. Строка капсулы
  (`SqliteIndexRepository.record_access`) получает среднее slice mass (fallback → proxy
  `1.0`).
* `TransformersAttentionProvider` (opt-in `attention_backend="transformers"`, optional
  extra `transformers` + PyTorch): lazy `AutoTokenizer`/`AutoModelForCausalLM` с
  `output_attentions=True` (eager attention), `torch.no_grad`; `get_attention` возвращает
  пулированное распределение выше. Executor передаёт `slice_tokens + query_tokens`
  (запрос в конце) и считает скаляр **attention mass на позициях среза**:
  `clamp(sum(weights[:len(slice_tokens)]), 0, 1)`. Вход ограничен
  `MAX_ATTENTION_TOKENS = 512` (хвост среза усекается; запрос ≥ 512 → proxy);
  контекст модели/`vocab_size` тоже проверяются. Это сырое внимание последнего токена
  запроса, не attention rollout; CPU-стоимость на каждое обращение к срезу.
* **Совместимость tokenizer (fail-fast):** real attention нужны real token id с тем же
  словарём. `attention_backend="transformers"` требует
  `tokenizer_backend="transformers"` и `tokenizer_model == attention_model`; иначе
  `AttentionUnavailableError` с подсказкой (hash-токены — другой словарь).
  `TurnExecutor.__init__` создаёт провайдер с `check_available()` и закрывает repository
  при ошибке. В рантайме ошибка/`None`/невалидный результат провайдера пишет в лог
  `attention_provider_fallback` и использует proxy для этого вызова (ход не падает).
* **API-модели:** `llm_backend="opencode_go"` и `llm_backend="ollama"` не отдают
  attention; они остаются на proxy (`attention_ema` proxy). Real attention доступен
  только для локальных `transformers`-моделей; `attention_backend="llama_cpp"` —
  явный `TODO(Post-prototype)`, т.к. `llama-cpp-python` не отдаёт матрицы attention
  weights в публичном API (`create_attention_provider` бросает
  `AttentionUnavailableError` с подсказкой использовать `transformers`/`proxy`).
* Наблюдаемость: `TurnOutput.attention_source` (`"proxy"`/`"transformers"`) и
  `TurnOutput.attention_fallbacks`; логи `turn_completed` несут оба поля. Env:
  `CAPSULE_MEMORY_ATTENTION_BACKEND`, `CAPSULE_MEMORY_ATTENTION_MODEL`. CLI:
  `attention status`. Benchmark 1/2/3 real attention не используют (proxy по умолчанию).

## LoRA-адаптеры и агенты (Фаза 3)

### Домен и fake-значения (`core/adapter.py`)

LoRA-структура настоящая: `A` (`d_model × rank`) и `B` (`rank × d_model`), `rank`, `alpha`,
`target_modules`, `dtype` (`float32` по умолчанию, `float16` или `bfloat16`; иное значение → ошибка),
`scaling = alpha / rank`. Значения **fake**, но детерминированные: `generate_lora_matrices`
берёт SHAKE-256 от канонического JSON спецификации (`name`, `role`, `rank`, `alpha`,
`d_model`, `target_modules`, `dtype`); `A` — равномерные float в `[-1/√d_model, +1/√d_model]`,
`B` — в `[-1/√rank, +1/√rank]`, квантуются в целевой dtype при генерации (float32, IEEE 754
binary16 через `struct` `'e'` или bfloat16, поэтому
in-memory значения точно совпадают с байтами
на диске). Одинаковая спецификация → одинаковые матрицы и хеш; `adapter_id`, `created_at`,
`agent_ids`, `nsi_version` в seed не входят. `make_adapter(...)` собирает `Adapter` (UUIDv7,
если id не задан); `agent_ids` сортируются и дедуплицируются. Явные матрицы квантуются в
dtype адаптера. Для bfloat16 конечные Python float округляются напрямую к ближайшему
с выбором чётного при равенстве расстояний (включая субнормальные числа и знаковый ноль,
без промежуточного float32). Неконечные значения матриц и переполнение при округлении
дают `ValueError`, без clamp.

**`content_hash`** = SHA-256 от доменного разделителя `capsule-memory/adapter/v1\0` +
канонического JSON `{alpha, d_model, dtype, name, rank, role, target_modules}` + `\0` +
упакованных `A` и `B` в целевом dtype (float32/float16/bfloat16 LE row-major). **`name` входит в
`content_hash`**: переименование адаптера меняет хеш (имя — часть идентичности артефакта).
Не входят: `adapter_id`, `created_at`, `agent_ids`, `nsi_version`. `AdapterMeta` хранит
`content_hash` как значение; `Adapter.content_hash` — вычисляемое свойство;
`AdapterReader.read_all()` сверяет хеш из META с **сырыми распакованными фреймами** (до
распаковки). Float32-хеши/байты не изменились относительно предыдущих версий.

### `AdapterBank` (`runtime/adapter_bank.py`)

* `create(name, role, agent_ids=(), adapter_id=None, rank=None, alpha=None, d_model=None,
  target_modules=None, dtype=None, now=None) -> Adapter`: имя уникально
  (`AdapterNameConflictError`); требуется засиженный НСИ (`NsiNotSeededError`); каждый
  `agent_id` валидируется через `resolve_nsi_entry(..., expected_kind=AGENT)` (неизвестный
  → `NsiEntryNotFoundError`, группа/не тот вид → `NsiKindMismatchError`), merged-агент
  доводится до активного; `nsi_version = repository.nsi_current_version()`; Фаза 5 —
  `embedding = embed_adapter_text(name, role)` считается **один раз** до записи файла
  (сбой эмбеддера не оставляет `.adpt`/строку); пишет
  `<adapters_dir>/<adapter_id>.adpt` (`AdapterWriter`) и строку + `AGENT_USES` через
  `repository.create_adapter(..., embedding=embedding)` (вектор валидируется/пишется в
  `adapters.embedding` и adapter-ANN; при ошибке БД файл удаляется). Не указанные поля
  берутся из `Settings` (`adapter_rank`, ..., `adapter_dtype`); `dtype=None` использует
  дефолт из Settings, явный `float32`/`float16`/`bfloat16` его переопределяет; невалидный dtype
  падает на валидации до записи артефакта/строки (конструктор также проверяет
  `default_dtype`). Индекс хранит `adapters.dtype` как `"float32"`/`"float16"`/`"bfloat16"`
  (валидируется в store; миграция схемы не нужна).
* `embed_adapter_text(name, role) -> tuple[float, ...]` (публичный, Фаза 5):
  `repository.embedder.embed(adapter_embedding_text(name, role))` — тот же инстанс
  эмбеддера, что у репозитория (один `fastembed` на процесс).
* `load(adapter_id) -> Adapter`: строка в БД обязательна (`AdapterNotFoundError`, даже если
  id есть в кэше); попадание в `AdapterCache` → возврат из памяти; промах → `pread` +
  распаковка `AdapterReader.read_all` (CRC + `content_hash`), сверка `adapter_id` и
  `content_hash` с индексной строкой, `cache.put`.
* `delete(adapter_id) -> bool`: `repository.delete_adapter` (строка + входящие
  `AGENT_USES` + вектор adapter-ANN, одна транзакция), `cache.invalidate(adapter_id)`,
  затем `unlink(missing_ok=True)` (ошибка ФС → warning `adapter_file_unlink_failed`).
* `AdapterBank.from_settings(repository, settings, cache=None, clock=...)`;
  `adapters_dir` = `data_dir/adapters`; writer/reader используют `zstd_dict_path`.
* GC адаптеров (`content_status` TTL + `archive_adapter`/`restore_adapter`/
  `mark_adapter_stale`) живёт в `GarbageCollector` (Фаза 4, см. «GC»); банк остаётся
  create/load/delete. `TODO(Post-prototype)`: реальное обучение/веса адаптеров.

### `AdapterCache` (`cache/adapter_cache.py`)

Простой LRU без watermark и pin: ключ — `adapter_id` (UUID), значение — `Adapter`.
`max_adapters` (по умолчанию из `Settings.adapter_cache_max_adapters = 32`); `get` —
хит продвигает запись в MRU, промах учитывается; `put` — вставка/замена, при превышении
вытесняется LRU (возвращается id вытесненного), замена существующего ключа не вытесняет;
`peek` (без изменения порядка и счётчиков), `invalidate`, `clear` (счётчики живут),
`keys()` (LRU → MRU), `stats() -> AdapterCacheStats(entries, max_adapters, hits, misses,
puts, evictions, lookups, hit_rate)`. Не потокобезопасен (владелец — поток executor'а).

### Маршрутизация (`runtime/router.py`)

`AdapterRouter(repository, loader, *, embedder=None, top_k=2, min_score=0.5)`
(`loader: AdapterLoader` — протокол с `load(adapter_id)`, его реализует `AdapterBank`;
`AdapterRequest` — протокол с properties `adapter_ids`, `agent_id`, `text`; ему
структурно соответствует `TurnInput`). `route(turn_input) -> tuple[Adapter, ...]`;
`route_decision(turn_input) -> AdapterRouting(adapters, source, agent_id, scores=())`.
`embedder=None` (дефолт) **отключает** семантику (поведение Фаз 3–4); при заданном
эмбеддере проверяется `embedder.dim == repository.embedder.dim` (иначе `ValueError`);
`top_k >= 1`, `min_score ∈ [-1, 1]` валидируются в конструкторе.

Приоритет `explicit > agent > semantic > none`:

1. `turn_input.adapter_ids` непуст → применяются ровно эти адаптеры **в порядке списка**
   (`source="explicit"`); дубликаты отбрасываются с сохранением первого вхождения;
   каждый id — UUID и **всегда проверяется по БД** (`repository.get_adapter`), даже если
   есть в кэше (удалённый адаптер не «воскресает»); нет в БД/невалидный id →
   `AdapterNotFoundError`.
2. иначе `turn_input.agent_id` задан → все адаптеры агента по рёбрам `AGENT_USES`,
   **отсортированные по `name`** (затем id) (`source="agent"`); адаптеры грузятся через
   `loader.load` (кэш + диск). У агента нет адаптеров → warning `agent_has_no_adapters`,
   пустой стек, ход выполняется (семантического fallback'а нет).
3. иначе, если задан `embedder` (Фаза 5) → **семантический роутинг** (`source="semantic"`):
   `TurnInput.text` эмбеддится `embedder.embed(text)`, затем
   `repository.find_similar_adapters(query_embedding, top_k, min_score=min_score)`.
   Хиты грузятся лучшими первыми; `AdapterRouting.scores` — кортеж cosine, выровненный с
   `adapters` (у `explicit`/`agent`/`none` — `()`). Архивные адаптеры пропускаются внутри
   `find_similar_adapters` (warning `adapter_archived_skipped` с `source="semantic"`);
   `stale` участвуют (и оживают при `record_adapter_access` в executor'е). Пустой/
   пробельный `text` или отсутствие хитов выше порога → `source="none"`,
   `adapters=()`, `scores=()`, warning `semantic_routing_no_hits` (`query` усечён до 80
   символов, `reason="empty_query"` / `"no_hits_above_threshold"`, `top_k`, `min_score`) и
   `adapter_routing` с `source="none"`; для пустого текста эмбеддер не вызывается.
4. иначе → пустой стек (`source="none"`).

`agent_id` — атрибут хода «от имени кого», ортогональный выбору адаптеров: если задан, он
**всегда валидируется** (должен разрешиться в активного агента: `resolve_for_assignment
(expected_kind=AGENT)`; неизвестный/группа/split/deprecated/битая цепочка →
`AgentNotFoundError` с причиной) и возвращается в `AdapterRouting.agent_id` как
канонический активный `entry_id` (merged-ссылка доводится до цели) — даже если явные
`adapter_ids` победили в маршрутизации. Порядок валидации: сначала явные `adapter_ids`,
затем `agent_id`, и всё это до первого изменения состояния в executor'е. Ошибки:
`AdapterRouterError` → `AdapterNotFoundError`, `AdapterArchivedError`, `AgentNotFoundError`.

**Архивные адаптеры (Фаза 4/5):** если `adapter_id` запрошен явно и адаптер в статусе
`archived` → `AdapterArchivedError` (наследник `AdapterRouterError`, не
`AdapterNotFoundError`): пользователь попросил конкретный адаптер, это ошибка. При агентном
роутинге `archived`-адаптеры **мягко пропускаются** с warning `adapter_archived_skipped`
(на каждый адаптер; в семантическом поиске — внутри `find_similar_adapters` с
`source="semantic"`); если у агента не осталось доступных адаптеров —
`agent_has_no_adapters` и пустой стек, ход выполняется. `stale`-адаптеры доступны во всех
путях (и оживают до `active` в `record_adapter_access` при применении в executor'е).
Порядок проверки явного id: наличие в БД (`AdapterNotFoundError`) → статус
(`AdapterArchivedError`). Вся валидация (`adapter_ids`, `agent_id`) происходит до
семантического поиска и до любых изменений состояния. Маршрутизация stateless (кроме
загрузки адаптеров в кэш); `record_adapter_access` делает executor.

### Интеграция в `TurnExecutor`

* `TurnInput(text, group_id=None, adapter_ids=(), agent_id=None)`: `adapter_ids`
  нормализуется в кортеж непустых строк, `agent_id` — `None | str`.
* В `execute` до любых изменений состояния: валидация `group_id` →
  `adapter_router.route_decision(turn)` (ошибка отклоняет ход целиком: ни `turn_index`, ни
  буфер, ни капсулы, ни кэш-счётчики не меняются). В executor'е роутер собирается с
  `embedder=self._repository.embedder`, `top_k=settings.adapter_router_top_k`,
  `min_score=settings.adapter_router_min_score`; `FakeEncoder` получает тот же эмбеддер
  (`FakeEncoder(..., embedder=repository.embedder)`).
* `TurnOutput.routing_source: str = "none"` (последнее поле, дефолт) — источник
  применённого стека (`explicit` / `agent` / `semantic` / `none`); в лог
  `turn_completed` добавлен `routing_source` (рядом с прежним `adapter_source`).
* **Fake-применение** (`_apply_adapters`): на каждый адаптер в порядке стека —
  `repository.record_adapter_access(id, now=now)` и лог `adapter_applied` (`adapter_id`,
  `name`, `order`, `source`, `agent_id`, `rank`, `alpha`, `scaling`, `target_modules`,
  `composition="fake"`); в payload trace сразу после события `user` добавляются события
  `TraceEvent(kind="adapter_applied", content=JSON{adapter_id, name, order, source})`.
  Ответ `FakeEncoder.generate` от адаптеров не зависит — в Фазах 3–5 наблюдаемы только
  факт, порядок и метаданные применения. `TODO(Post-prototype)`: реальная композиция
  `W + Σ (alpha_i / rank_i) · B_i A_i` и реальные веса.
* В мету капсулы, создаваемой ротацией этого хода, пишутся `adapter_ids` (фактически
  применённый стек в порядке применения) и `agent_id` (разрешённый активный агент, если
  `agent_id` был задан, иначе `None`; при явных `adapter_ids` + `agent_id` — оба).
  `TurnOutput.applied_adapters: tuple[str, ...]` — id адаптеров в порядке применения.
  Если ротации на ходе не было, мета-поля хода видны только в логах/`TurnOutput`.
* Свойства executor'а: `adapter_cache`, `adapter_bank`, `adapter_router`.
* В лог хода (`turn_completed`) добавлены `adapters`, `adapter_source`, `agent_id`,
  `routing_source`; `adapter_routing` для семантики пишет `source="semantic"`, `scores`,
  `query` (усечённый), `top_k`, `min_score`.

### Seed адаптеров (`config/adapter_seed.yaml`, `runtime/adapter_seed.py`, `scripts/seed_adapters.py`)

* YAML: `comment`, `adapters: [{name, role, agents?, rank?, alpha?, d_model?,
  target_modules?}]`; опциональные поля `None` → дефолты `Settings`. Валидация →
  `AdapterSeedError` (наследник `AdapterBankError`); дубликаты имён запрещены.
* Стартовый набор (3 адаптера): `code-helper` (code-assistant → `code-agent`),
  `code-reviewer` (code-review → `code-agent`), `math-reasoner` (math-reasoning →
  `math-agent`); `rank=8`, `alpha=8.0`, `target_modules=[q_proj, v_proj]`.
* `seed_adapters(bank, seed_path, now=None) -> AdapterSeedResult(created, skipped)`
  (свойство `created_names`): адаптеры с уже существующим `name` пропускаются (не
  перезаписываются), отсутствующие создаются через `AdapterBank.create`. НСИ должен быть
  засижен заранее (`NsiNotSeededError`), агенты валидируются (`NsiEntryNotFoundError` /
  `NsiKindMismatchError`).
* `scripts/seed_adapters.py [--data-dir DIR] [--seed PATH]` (дефолты из env
  `CAPSULE_MEMORY_DATA_DIR` / `CAPSULE_MEMORY_ADAPTER_SEED_PATH`): идемпотентен, печатает
  `Adapter seed applied: N created (...), M skipped (...)` или `Adapter seed already
  applied: nothing to create (...)`; ошибки → `Adapter seed failed: ...` в stderr, код 1.

### CLI `adapter`

`python -m capsule_memory.cli adapter <command> --data-dir DIR`:

* `create --name N --role R [--agent ENTRY_ID ...] [--rank] [--alpha] [--d-model]
  [--target-module ...] [--dtype float32|float16|bfloat16]` — создаёт артефакт + строку +
  `AGENT_USES`; `--dtype` по умолчанию из `Settings.adapter_dtype`; печатает
  `created adapter <id>: name=... role=... rank=... alpha=... d_model=...
  target_modules=... agents=... nsi_version=... dtype=...` и `file: <path> (<size> B)`;
* `list [--with-scores] [--query TEXT]` — без `--query`: адаптеры по имени (`adapters: N`;
  пусто → подсказка про seed/create), в строке id, имя, роль, rank/alpha/d_model, агенты,
  `status`; `--with-scores` без `--query` печатает примечание, что нужен `--query`.
  С `--query TEXT` (Фаза 5) — семантический поиск: запрос эмбеддится
  `repository.embedder`, `repository.find_similar_adapters(query_embedding,
  len(rows), min_score=None)` возвращает не-архивные адаптеры лучшими первыми; заголовок
  `semantic search for '<query>': N adapter(s) (embedder=<backend>, dim=<embedder.dim>)`,
  в каждой строке `score=<cosine:.4f>`, архивные не показываются и выводятся отдельной
  строкой `archived adapters skipped: K`; пустой/пробельный `--query` → ошибка (код 1);
* `show <id|prefix>` — строка индекса (включая `dtype=float32|float16|bfloat16`), агенты,
  `content_hash`, `nsi_version`, `content_status`, `access_count`,
  `created_at`/`last_accessed_at`, заголовок ADPT (`version`, `comp_id`) и чанки
  `A`/`B` из `CHUNK_TABLE` (offset, длины, CRC);
* `delete <id|prefix>` — `AdapterBank.delete`: строка, `AGENT_USES`, файл, запись кэша;
  печатает `deleted adapter <id> (<name>); AGENT_USES edges and file removed`.

Id — полный UUID или уникальный префикс (`resolve_adapter_id`: нет совпадений / несколько
→ `error: ...`, код 1). Значения в артефактах — fake; `--dtype` — опциональный Typer-enum
(`float32`/`float16`/`bfloat16`, дефолт из Settings); неверное значение отклоняется enum'ом с кодом 2.
Вывод `adapter list` не меняется (колонка `dtype` не добавляется).

### CLI `embedding`

`python -m capsule_memory.cli embedding rebuild [--capsules-only | --chunks-only |
--adapters-only | --all] [--data-dir DIR]` (Фаза 6; флаги взаимоисключающие, комбинация →
`error:` и код 1; без флагов = `--all`). Открывает `SqliteIndexRepository.from_settings`
(владелец эмбеддера; при `fastembed` без пакета → `error:` с подсказкой и код 1), вызывает
`repository.rebuild_embeddings(capsules=..., chunks=..., adapters=...)` и печатает
`embedding rebuild (<scopes>): capsules=<n> (skipped <s>), chunks=<n> (skipped <s>),
adapters=<n> (skipped <s>)`; если всё уже совпадает — дополнительно
`nothing to rebuild (selected scope already matches expected dims)`. Повторный запуск —
строгий no-op (все счётчики `0`). Прямой запуск `python -m capsule_memory.cli.embedding
rebuild ...` работает (callback-group в Typer, чтобы не схлопывалась единственная команда).

### CLI `llm`

`python -m capsule_memory.cli llm status [--data-dir DIR]` печатает `llm backend`, `model`
(и `base_url` для Ollama) и `status: available`; недоступно → `error:` с подсказкой
(`ollama serve` / `ollama pull <model>`) и код 1, без traceback. `llm generate TEXT
[--data-dir DIR]` вызывает настроенный backend напрямую (без `TurnExecutor`) и печатает
ответ; ошибки → `error:` и код 1. Дефолтный `fake` печатает детерминированный мок-ответ;
`CAPSULE_MEMORY_LLM_BACKEND=ollama` выбирает Ollama.

### Конфигурация и демо

* Новые поля `Settings` (Фаза 3): `adapter_rank=8`, `adapter_alpha=8.0`, `adapter_d_model=64`,
  `adapter_target_modules=("q_proj","v_proj")`, `adapter_dtype=float32` (допустимо:
  `float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_ADAPTER_DTYPE`),
  `adapter_cache_max_adapters=32`, `adapter_seed_path=config/adapter_seed.yaml`; свойство
  `adapters_dir = data_dir / "adapters"`. Версия пакета — `0.3.0`.
* Демо (`cli/demo.py`, Фаза 5): создаёт 3 адаптера (A0 `code-helper`, A1 `code-reviewer`,
  A2 `math-reasoner`), показывает `AGENT_USES`; отдельный блок семантического роутинга в
  изолированной сессии `demo-semantic` (второй `TurnExecutor` на том же `data_dir`, один
  ход, без ротации; на hash запрос `"code-reviewer code-review"` → cosine 1.0 и честное
  предупреждение об приближённой семантике hash в stdout; на fastembed — английская фраза
  `"review code changes"`); ходы 3 (`A1, A0` явно), 4 (`agent_id=code-agent` → стек `A0,
  A1` по имени), 5 (`math-agent` → `A2`), 6 (явно `A0` + `agent_id=math-agent` — явное
  побеждает, агент пишется контекстом), 8 (`code-agent`), 10 (`A2, A0` явно); печатает
  `routing_source` каждого хода, мету капсул из `.capsule`-файлов (`adapter_ids`,
  `agent_id`) и счётчики `AdapterCache`. В демо `prefetch_skip_outcomes=("failed",)`:
  цели с финализированным `failed` не prefetch'атся (scheduled 23→20, PrefetchCache
  16/5→15/6, записей 7→5, 330098→185714 B; hit rate 76.2%→71.4%); `delete-capsule D0
  --cascade archive` архивирует D1 и удаляет D0. Итог: `AdapterCache: 7 hit / 3 miss, hit
  rate 70.0%, записей 3/32`; срезовый кэш и остальная статистика Фазы 2 без изменений.
* Демо (`cli/demo.py`, Фаза 6, финал прототипа): заголовок `Capsule Memory — Phase 6 demo
  (финал прототипа; ...)`; **все числа Фазы 5 выше сохранены** (Prefetcher 20/20,
  PrefetchCache 15/6 = 71.4%, 5 записей, 185714 B, 30 `.kvpt`, 9 капсул, `AdapterCache`
  7/3 и т.д.). После основной сводки — изолированные блоки Фазы 6:
  1) outcome-детектор: `detect('спасибо, всё верно')` → heuristic/confirmed,
     `detect('хорошо')`/`detect('заново')` → semantic confirmed/failed (hash exact anchor),
     `detect('как сварить борщ')` → None/None;
  2) транзитивный `strict`: отдельная сессия `demo-strict`, цепочка T0←T1←T2 (без файлов,
     rows удаляются после демонстрации) → `gc delete-capsule T0 --cascade strict:
     GcTransitionError` перечисляет T1 и T2 (оба active), T0 на месте; очистка сессии;
  3) `embedding rebuild` на отдельной мини-БД `<data_dir>/embedding-rebuild-demo`
     (hash, `embedding_dim` 32 → 64): при открытии — warning'и
     `capsule_embeddings_dim_mismatch` (count=1) / `chunk_embeddings_dim_mismatch` (count=2)
     + авто-пересчёт адаптера (Phase 5); `rebuild --all`: capsules=1, chunks=2, adapters=0,
     dims capsule/chunks/adapter=64, ANN перестроен; повторный запуск — no-op (0/0/0).
     В non-verbose логи `capsule_memory.index.repository` на время мини-блока
     подавляются (детерминизм stdout), warning'и печатаются сводкой; в `--verbose` видны
     structlog-события `capsule_embeddings_dim_mismatch`, `chunk_embeddings_dim_mismatch`,
     `adapter_embeddings_rebuilt`, `embeddings_rebuilt`. Мини-БД не влияет на файлы/сводку
     основной сессии.

## KV-чекпоинты и prefetch (Фаза 4)

Этот раздел описывает дефолтную fake-KV-модель Фазы 4. Opt-in KVPT v2 real state для
`llama_cpp` (`kv_real_state`, same-prefix) описан в «KVPT v2 — реальное состояние» в
разделе формата KVPT выше.

### Домен и fake-слои (`core/kv_checkpoint.py`)

* `KvCheckpointDtype` — `float32` (по умолчанию) или `float16` (IEEE 754 binary16 через
  `struct` `'e'`, упаковка/распаковка блоками) или `bfloat16` (два байта LE,
  прямое округление к ближайшему чётному); любое другое значение (`int8`, `float64`, ...)
  → ошибка (`CorruptDataError` при декодировании меты).
* `generate_fake_kv_layer(capsule_id, chunk_id, layer_idx, token_range, d_kv, *,
  dtype=FLOAT32) -> LayerMatrix`: SHAKE-256 от канонического JSON
  `(capsule_id, chunk_id, layer_idx, token_range, d_kv)` (доменный префикс
  `capsule-memory/kv/v1\0layer\0`); матрица `(n_tokens × d_kv)`, значения uniform в
  `[-1/√d_kv, +1/√d_kv]`, квантованные в `dtype`. Seed не включает `dtype`, поэтому
  float32-значения байт-в-байт прежние, а float16/bfloat16 — тот же поток, округлённый до соответствующего типа.
  Одинаковые входы → одинаковые слои.
* `make_kv_checkpoint(capsule_id, chunk_id, token_range, created_at, n_layers=2, n_heads=4,
  d_kv=64, dtype=FLOAT32, checkpoint_id=None) -> KvCheckpoint` — собирает `KvCheckpointMeta`
  (UUIDv7 `checkpoint_id`, `content_hash`) и слои (передаёт `dtype` в генератор). Валидация:
  `n_layers/n_heads/d_kv >= 1`, `token_range` непустой `TokenRange`,
  `capsule_id/checkpoint_id` — UUIDv7, `created_at` aware, `chunk_id >= 0`, `dtype`
  поддерживается, формы/конечность слоёв; явные слои коэрцируются в `meta.dtype` (конечные
  значения, вызывающие переполнение целевого типа → `ValueError`).
* **`content_hash`** = SHA-256 от `capsule-memory/kv/v1\0` + канонического JSON
  `(capsule_id, chunk_id, token_range, n_layers, n_heads, d_kv, dtype)` + `\0` + упакованных
  слоёв в целевом dtype (`pack_layer`: float32/float16/bfloat16 LE row-major). `checkpoint_id` и
  `created_at` не входят. `KvCheckpointMeta` хранит `content_hash`;
  `KvCheckpoint.content_hash` — вычисляемое свойство; `KvCheckpointReader.read_all` сверяет
  `content_hash` с **сырыми распакованными байтами слоёв** до распаковки. Float32-хеши/байты
  не изменились.
* `pack_layer` / `unpack_layer` — float32/float16/bfloat16 LE row-major, проверка длины.

### Файлы, индекс и политика (`runtime/kv_checkpoint_bank.py`)

* **Один `.kvpt` на пару (капсула, чанк)**: `<data_dir>/kv/<capsule_id>.<chunk_id>.kvpt`
  (решение Q1-A; формат KVPT хранит ровно один `chunk_id`). Путь для чанка строит
  `KvCheckpointBank.path_for`; писатель/читатель — `KvCheckpointWriter/Reader` из
  `format/kv_checkpoint.py` (словарь из `zstd_dict_path`; `comp_id=0x01/0x02`).
* **Источник истины связи** — индекс: `chunks.kv_checkpoint_path` +
  `chunks.kv_checkpoint_created_at` (колонки добавлены миграцией Фазы 3 → 4). Мета капсулы
  и формат капсулы не менялись; `kv_checkpoint_ref` в `CHUNK_TABLE` остаётся null
  (`TODO(Post-prototype): embed checkpoint ref in capsule file when format v2 is introduced`).
* `KvCheckpointBank(repository, *, kv_dir, writer, reader, clock, default_n_layers,
  default_n_heads, default_d_kv, default_dtype)` / `from_settings(repository, settings,
  clock=...)`:
  * `create(capsule_id, chunk_id, token_range, *, n_layers=None, n_heads=None, d_kv=None,
    dtype=None, now=None) -> KvCheckpoint` — `dtype=None` использует `Settings.kv_dtype`
    (`float32`/`float16`/`bfloat16`), явное значение переопределяет; невалидный dtype падает до
    записи файла/ссылки. Генерирует fake-слои, пишет `.kvpt` атомарно
    (`atomic_write_bytes`) и обновляет индекс (`set_kv_checkpoint`); если чанка нет в
    индексе — файл удаляется, `KvCheckpointNotFoundError` (осиротевших файлов не остаётся).
    Повторный вызов для того же чанка перезаписывает артефакт и ссылку (CLI `kv create`
    сам отклоняет существующий чекпоинт ошибкой «already exists»).
  * `load(capsule_id, chunk_id) -> KvCheckpoint` — `pread` + CRC + `content_hash` +
    проверка `capsule_id/chunk_id` против запрошенных; `load_layer(capsule_id, chunk_id,
    layer_idx) -> LayerMatrix` — `pread` одного слоя.
  * **Fallback при потерянном файле:** если ссылка в индексе есть, а `.kvpt` отсутствует —
    warning `kv_checkpoint_file_missing`, `clear_kv_checkpoint` (ссылка сбрасывается в
    NULL) и `KvCheckpointNotFoundError`, чтобы вызывающий код сделал prefill + create.
    Битый/несовпадающий артефакт — `FormatError`/`CorruptDataError` (ссылка не сбрасывается
    автоматически; demand load обрабатывает это как ошибку загрузки → prefill + create с
    атомарной перезаписью).
  * `exists(capsule_id, chunk_id) -> bool` — по индексу (без проверки файла).
  * `delete(capsule_id, chunk_id=None) -> int` — снимает ссылки и удаляет файлы (одного
    чанка или все чанки капсулы), плюс подчищает осиротевшие `<capsule_id>.*.kvpt`;
    возвращает число снятых ссылок индекса; ошибка `unlink` → warning
    `kv_checkpoint_unlink_failed`.
  * `KvCheckpointLoader` (Protocol: `exists`, `load`, `create`) — зависимость
    `TurnExecutor → KvCheckpointBank` через протокол (без циклических импортов).
* **Политика создания — demand load** (в `TurnExecutor`, `_demand_load_kv`): для каждого
  чанка, чьи токены реально читаются выбранными срезами (overlap `token_range` со
  слайсами), по порядку:
  1. **PrefetchCache**: в записи для капсулы есть распакованный `KvCheckpoint` этого
     чанка → использовать (без `pread`);
  2. **индекс**: `exists` → `KvCheckpointBank.load` (`pread` `.kvpt`); `kv_checkpoint_used
     = True`. Ошибка загрузки (потерянный файл → ссылка сброшена; битый/несовпадающий
     артефакт) → warning `kv_checkpoint_load_failed` → шаг 3;
  3. **fake prefill**: лог `kv_prefill` → `KvCheckpointBank.create` (`.kvpt` + ссылка в
     индексе) → `kv_checkpoint_created = True`.
  `kv_checkpoint_used` и `kv_checkpoint_created` независимы и могут быть оба `True` за один
  ход (часть чанков загружена из существующих чекпоинтов, часть — создана впервые).
  `TurnOutput.kv_checkpoint_used`, `TurnOutput.kv_checkpoint_created` отражают это; лог
  `turn_completed` тоже. При `kv_checkpoints_enabled=False` (или `kv_checkpoint_bank=None`)
  шаги KV пропускаются. Слайс-токены по-прежнему читаются из капсулы (или из
  prefetched-капсулы в RAM); загруженные чекпоинты — рабочий набор хода (постоянного
  KV-RAM-кэша в Фазе 4 нет; предзагруженные лежат в `PrefetchCache`).
* Настройки: `kv_checkpoints_enabled=True`, `kv_n_layers=2`, `kv_n_heads=4`, `kv_d_kv=64`,
  `kv_dtype=float32` (допустимо: `float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_KV_DTYPE`),
  `kv_dir = data_dir / "kv"`.
* CLI `kv`: `python -m capsule_memory.cli kv create <capsule_id|prefix> <chunk_id>
  [--dtype float32|float16|bfloat16]` (находит `token_range` чанка в `CHUNK_TABLE` файла капсулы;
  `--dtype` опционален, дефолт из `Settings.kv_dtype`; существующий чекпоинт → ошибка,
  потерянный файл при живой ссылке → пересоздаёт; печатает `dtype=...`),
  `kv show <capsule_id|prefix> <chunk_id>` (ссылка в индексе, header/meta включая
  `dtype=...`, `content_hash`, файл, таблица слоёв;
  потерянный/битый файл → `error:` код 1), `kv delete <capsule_id|prefix>` (все чекпоинты
  капсулы: ссылки + `.kvpt`-файлы), `kv delete-chunk <capsule_id|prefix> <chunk_id>`
  (ссылка и `.kvpt`-файл одного чанка). `TODO(Post-prototype)`: реальные KV-значения.

### Prefetch: `Prefetcher` и `PrefetchCache` (`runtime/prefetch.py`, `cache/prefetch_cache.py`)

Замена заглушки Фазы 1–2 на реальный триггерный фоновый prefetch.

* **`PrefetchCache`** — отдельный от `SliceCache` потокобезопасный (внутренний `RLock`) LRU
  по `capsule_id`, ограниченный `max_bytes` (`prefetch_cache_max_bytes`, дефолт 256 МиБ).
  Хранит `PrefetchedEntry(capsule_id, capsule: Capsule | None, kv_checkpoints:
  tuple[KvCheckpoint, ...], size_bytes)` — **распакованные объекты**, не `SlicePayload` и не
  сырые байты; `size_bytes` — оценка `estimate_prefetched_size` (токены / байты матриц в
  dtype чекпоинта — 4 B float32, 2 B float16/bfloat16 — + метаданные; одна и та же функция для `put`
  и `stats`). Методы: `get` (хит продвигает в MRU и
  обновляет `last_access`), `put(entry) -> tuple[UUID, ...]` (вытесненные id; запись
  больше `max_bytes` не кэшируется — warning `prefetch_entry_too_large`, без вытеснений),
  `peek`, `invalidate`, `clear` (счётчики живут), `keys` (LRU → MRU), `last_access`,
  `stats() -> PrefetchCacheStats(entries, bytes, max_bytes, hits, misses, puts, evictions,
  lookups, hit_rate)`; инъектируемые часы; `__len__`/`__contains__`/`__iter__`.
* **`Prefetcher(repository, prefetch_cache, *, reader=None, kv_reader=None, sync=False,
  clock=time.monotonic, max_queue=128)`** / `from_settings(repository, prefetch_cache,
  settings, *, sync=False, clock=...)`:
  * `schedule(capsule_ids: UUID | Iterable[UUID]) -> tuple[UUID, ...]` — возвращает реально
    поставленные в очередь id. Вызывается в потоке executor'а: здесь же (через repository)
    резолвится неизменяемое задание `_PrefetchJob`: если у капсулы есть KV-ссылки в
    индексе — читать все её `.kvpt`; иначе — читать `.capsule`; для отсутствующей/архивной
    капсулы/без `file_path` задание не создаётся (`prefetch_skipped`); уже лежащая в
    `PrefetchCache` капсула пропускается (`stats().skipped_cached`); дубликат в
    очереди/в работе игнорируется; переполненная очередь → warning `prefetch_queue_full`,
    счётчик `scheduled` откатывается.
  * **Worker-поток** (`threading.Thread(daemon=True, name="capsule-prefetcher")`) никогда не
    трогает SQLite (соединение репозитория однопоточное): только `pread` + распаковка
    (`CapsuleReader.read_all` / `KvCheckpointReader.read_all`) и `PrefetchCache.put`
    (потокобезопасен). Ошибки (нет файла, битый артефакт, mismatch id) → warning
    `prefetch_file_failed` / `prefetch_failed`, задание пропускается, поток не падает.
    Prefetch **никогда не делает prefill** — только чтение с диска в RAM.
  * `drain(timeout=None)` — дождаться обработки очереди (`TimeoutError` по таймауту);
    `close(timeout=5.0)` — идемпотентно, сначала дообрабатывает уже стоящие в очереди
    задания (sentinel в конце FIFO), затем останавливает поток; `scheduled_count`,
    `is_closed`, `prefetch_cache`, `sync`, `max_queue`, контекстный менеджер.
  * `stats() -> PrefetcherStats(scheduled, completed, failed, skipped_cached,
    total_latency_seconds)`; свойства `processed`, `avg_latency_seconds`.
  * **`sync=True`** — без потока: задание выполняется сразу внутри `schedule()`; полностью
    детерминировано (тесты, интеграционный сценарий), `drain()` — no-op. В асинхронном
    режиме латентность — wall-clock (`time.monotonic`), поэтому в детерминированном демо
    печатаются только `scheduled/completed/failed`.
* **Что prefetch'ится** (`TurnExecutor._prefetch_candidates`, вызывается **после хода**,
  после ротации и обновления индекса): якоря — капсулы, затронутые ходом (demand-loaded,
  `telemetry.touched`). Кандидаты:
  1. `SEQ_NEXT` — следующий сосед якоря (limit 1) — идут **первыми**;
  2. `SEMANTIC_KNN` — top-`prefetch_semantic_top_k` (дефолт 2) исходящих рёбер
     `SEMANTIC_KNN` якоря с весом (cosine) `>= prefetch_min_score` (дефолт 0.5), по
     убыванию веса. Используются существующие рёбра (свежий ANN-поиск не делается; нет
     рёбер — нет кандидатов от KNN).
  Список объединяется и дедуплицируется с сохранением порядка (SEQ_NEXT первым).
  **Дефолтного фильтра по outcome нет** (изменение поведения Фазы 1): в Фазах 1–2
  prefetch'ились только `confirmed`/`inferred`, но тогда свежие `draft`-капсулы (главная
  цель — следующая капсула сессии) не prefetch'ились; prefetch — спекулятивная загрузка в
  RAM, она дешёвая. Базово исключаются только `archived` и отсутствующие капсулы.
  **Фаза 5 — `prefetch_skip_outcomes: tuple[str, ...] = ()`:** настройка валидируется в
  `Settings` (только 5 значений `Outcome`, неизвестное → `ValueError`, дубликаты
  убираются с сохранением порядка). Фильтр применяется к **outcome цели-кандидата** в
  `_prefetch_candidates` после проверки archived/missing и **до** инкремента счётчика
  `prefetch_semantic_top_k` (KNN-слоты не тратятся на пропущенные цели; SEQ_NEXT тоже
  фильтруется). **Якоря не фильтруются**: капсула с outcome из списка может оставаться
  якорем и порождать кандидатов для соседей. `prefetch_requested` логирует
  `skipped_by_outcome` — число различных целей, пропущенных фильтром (если после фильтра
  кандидатов не осталось, но пропуски были, лог пишется с `candidates=0, scheduled=[]`).
  Пустой кортеж (дефолт) сохраняет поведение Фазы 4. `TurnOutput.prefetched` — id,
  реально поставленные в очередь в этом ходу (уже закэшированные пропускаются).
* **Demand load и PrefetchCache** (`TurnExecutor`): перед планами срезов для routed-капсулы
  вызывается `_consume_prefetched(capsule_id)`: `PrefetchCache.get` → при хите запись
  **инвалидируется** (не занимать дважды) и `prefetch_hit=True` (флаг хода
  `TurnOutput.prefetch_hit`, лог `prefetch_consumed`). Если в записи есть распакованная
  `Capsule` — токены срезов читаются из неё (`_load_slice(prefetched_capsule=...)`, лог
  `slice_from_prefetch`, без `mock_prefill`/`read_chunk_tokens`/`read_chunk_table`); если
  есть `KvCheckpoint`-ы — они используются шагом 1 политики KV выше (лог
  `kv_checkpoint_from_prefetch`). Запись с KV-чекпоинтами не содержит токенов капсулы:
  срезы при промахе SliceCache читаются штатно (chunk table + токены), KV-слои — из RAM.
* Конфиг: `prefetch_enabled=True`, `prefetch_queue_size=128`, `prefetch_min_score=0.5`,
  `prefetch_semantic_top_k=2`, `prefetch_cache_max_bytes=268435456` (256 МиБ),
  `prefetch_skip_outcomes=()` (Фаза 5).
  `TurnExecutor(..., prefetcher=None, prefetch_cache=None, kv_checkpoint_bank=None)`:
  `prefetch_cache` создаётся свой (если не передан), `prefetcher` — из настроек при
  `prefetch_enabled` (или инъектируется; инъектированный принадлежит вызывающему и не
  закрывается executor'ом), `kv_checkpoint_bank` — `KvCheckpointBank.from_settings` при
  `kv_checkpoints_enabled` (или инъектируется). Свойства executor'а: `prefetch_cache`,
  `kv_checkpoint_bank`, `prefetcher`. `TODO(Post-prototype)`: более умное планирование prefetch
  (приоритеты/aging, предиктивные триггеры).

## Скользящий буфер (`buffer/sliding.py`) — без изменений в Фазе 4

`SlidingBuffer(max_tokens)` — список `Segment(kind, tokens, text, provenance)`
(`USER`/`ANSWER`/`SLICE`, `SegmentProvenance(source_capsule_id, slice_range, reason)`).
`should_rotate()` при `total_tokens >= max_tokens`. `rotate(capsule_id)` возвращает
`RotationResult(rotated, retained, retention, rotated_ranges)`: всё содержимое уходит в
капсулу, в буфере остаётся ровно один последний ход с провенансом
`reason="rotation_carry"` на новую капсулу: `LAST_TURN` (последний `USER` и всё после
него, если сумма < порога), `LAST_USER_ONLY` (только последний `USER`, если ход всё ещё
≥ порога), `EMPTY` (нет `USER`). Причины провенанса срезов теперь `ann_chunk` /
`fallback_tail`, переносимых сегментов — `rotation_carry`.
`TODO(Post-prototype)`: умная семантика границ капсулы (сейчас — только порог токенов).

## Pipeline одного хода (`runtime/executor.py`)

```
TurnInput(text, group_id=None, adapter_ids=(), agent_id=None)
  ├─ валидация group_id (если задан): resolve_nsi_entry -> active entry_id; ошибка -> ход
  │  не выполняется (состояние не меняется)
  ├─ AdapterRouter.route_decision: явные adapter_ids (порядок списка, дедуп, проверка
  │  по БД) > agent_id (resolve active agent) > семантика (embedder.embed(text) ->
  │  find_similar_adapters(top_k, min_score); scores) > none; ошибка -> ход не выполняется
  ├─ Outcome (наблюдение): tick просроченных окон -> observe(text): +1 ход открытым окнам,
  │  сигнал -> confirmed/inferred/unknown/failed; persist в SQLite
  ├─ user-токены (FakeEncoder.encode) -> сегмент USER в буфер
  ├─ адаптеры (fake): _apply_adapters -> record_adapter_access + лог adapter_applied;
  │     trace += adapter_applied (после user); TurnOutput.applied_adapters, routing_source
  ├─ 1. Router: последняя капсула сессии (1.0, "history") + ANN top-k ("ann", текстовое
  │     пространство) + соседи хитов по SEMANTIC_KNN ("semantic_knn", 0.5*score); archived
  │     исключаются; stale и draft видны; топ router_top_k; при
  │     outcome_aware_routing=True failed-капсулы исключаются на всех путях, а
  │     confirmed/inferred выигрывают только равенство score у draft/unknown (затем capsule_id)
  ├─ 2. Demand load (на каждую routed-капсулу): PrefetchCache.get -> при хите запись
  │     инвалидируется и prefetch_hit=True (токены срезов берутся из распакованной
  │     Capsule в записи, если она есть); KV-чекпоинты для чанков, реально читаемых
  │     срезами: из prefetched KvCheckpoint -> индекс + pread .kvpt -> fake prefill +
  │     create (.kvpt + ссылка), флаги kv_checkpoint_used / kv_checkpoint_created;
  │     chunk-ANN по этой капсуле (top_k, min_score) с hash-запросом
  │     embed_tokens(encode(text)) -> срезы-чанки; иначе fallback-хвост; mock-prefill
  │     (лог) + чтение с диска только нужных чанков (partial read; таблица чанков
  │     читается один раз на demand load)
  ├─ 3. Provenance: каждый срез -> сегмент SLICE с SegmentProvenance(..., reason
  │     ann_chunk|fallback_tail); персист рёбер PROVENANCE — при ротации
  ├─ 4. Cache: get -> HIT/miss; miss -> put; pin; _sync_pins держит pinned только срезы,
  │     на которые ссылается буфер
  ├─ 6. Inference step (FakeLLMBackend по умолчанию; Ollama opt-in): generate(text,
  │     context=история/текст найденных капсул, context_tokens=токены буфера,
  │     warnings=только для real-backend при include_provenance_in_context=True и
  │     непустом списке) -> ANSWER;
  │     answer_tokens = FakeEncoder.encode(answer) (настроенный tokenizer: hash по
  │     умолчанию, real tokenizer opt-in #16; векторы chunk ANN остаются hash-space);
  │     trace += user + adapter_applied + tool_call(memory.demand_load, с selection)
  │     + [llm_generated для real-backend] + assistant
  ├─ 7. Rotation: при should_rotate() — draft-капсула: чанк на сегмент, payload (query,
  │     trace, answer), provenance_edges, adapter_ids (применённый стек), agent_id
  │     (разрешённый агент или None); nsi_version = nsi_current_version();
  │     create_capsule(group_id=...) (IN_GROUP -> active группа или misc); файл + индекс;
  │     register_draft в OutcomeTracker; в буфере остаётся последний ход (rotation_carry)
  ├─ 8. Outcome: до конца окна — draft; закрытие в шаге 0 следующего хода или в tick()
  ├─ 9. Index update: record_access на каждую routed-капсулу (access_count,
  │     attention_ema — real attention mass по срезам при attention_backend != proxy,
  │     иначе proxy; для капсулы среднее slice mass; last_accessed_at, stale -> active ->
  │     TurnOutput.reactivated);
  │     рёбра пишутся в create_capsule (SEQ_NEXT/PREV, SEMANTIC_KNN, PROVENANCE,
  │     CHUNK_OF, IN_GROUP); после ротации — _sync_pins + evict_if_needed
  ├─ после хода. Prefetch: якоря = touched-капсулы (не фильтруются по outcome); кандидаты =
  │     SEQ_NEXT (1) + SEMANTIC_KNN top-k (вес >= prefetch_min_score), SEQ_NEXT первыми,
  │     дедуп; archived/отсутствующие исключаются; цели с outcome из
  │     prefetch_skip_outcomes пропускаются до набора top_k; prefetcher.schedule(...) ->
  │     prefetched; фоновый поток (или sync=True) читает .kvpt / .capsule в PrefetchCache;
  │     лог prefetch_requested(candidates, scheduled, skipped_by_outcome)
  └─ TurnOutput(..., slice_uses, evicted_keys, rotated_capsule_id, finalized, prefetched,
     reactivated, buffer_tokens, applied_adapters, kv_checkpoint_used,
     kv_checkpoint_created, prefetch_hit, routing_source="none", llm_backend="fake",
     llm_model=None, attention_source="proxy", attention_fallbacks=0)
```

`TurnExecutor.__init__` создаёт writer/reader (проверка словаря), репозиторий (миграция,
бэкфилл чанк/адаптер-эмбеддингов, проверка dim-mismatch капсул/чанков с warning, пересборка
ANN, владение `Embedder`), проверяет `nsi_current_version()` — `NsiNotSeededError` при
пустой БД; `FakeEncoder`, `AdapterRouter` и `OutcomeDetector` получают
`repository.embedder` (один инстанс эмбеддера на исполнителя); `OutcomeDetector` строится из
`Settings.outcome_anchors_path` / `outcome_semantic_min_score` / heuristic-keywords (битый
YAML → `ValueError`, репозиторий закрывается; отсутствие файла → warning
`outcome_anchors_unavailable`, только heuristic); создаёт `PrefetchCache`
(`prefetch_cache_max_bytes`, часы executor'а), при `prefetch_enabled` —
`Prefetcher.from_settings` (или берёт инъектированный, тогда не владеет им и не закрывает),
при `kv_checkpoints_enabled` — `KvCheckpointBank.from_settings` (или инъектированный
`KvCheckpointLoader`). Бэкенд ответов по умолчанию — `FakeLLMBackend`; при
`llm_backend="ollama"` `create_llm_backend` собирает `OllamaBackend` (`Settings.llm_*`),
и `check_available()` выполняется fail-fast (repository закрывается при ошибке; тихого
fallback на fake нет); внедрённый `llm_backend` используется как есть. `close()`
останавливает собственный prefetcher и закрывает репозиторий.

## Outcome-модель (`runtime/outcome.py`, `runtime/outcome_detector.py`)

Окно наблюдения стартует при создании draft-капсулы и закрывается по первому из:
`outcome_window_turns` последующих пользовательских ходов **или** `outcome_window_seconds`
(3 хода / 300 с; в демо 2 / 30 с). До закрытия — `draft`. При закрытии: негатив → `failed`;
иначе позитив → `confirmed`; иначе был хотя бы один наблюдённый ход → `inferred`; иначе
`unknown`. Ход после истечения окна не считается наблюдением; финализированный outcome
неизменяем, final хранится в SQLite (файл капсулы сохраняет `draft`). Router видит `draft`.
С issue #28 opt-in outcome-aware routing (`outcome_aware_routing=False` по умолчанию) делает
outcome видимым для `_route()`: `failed`-капсулы исключаются из history, ANN-хитов и
соседей `SEMANTIC_KNN`; `confirmed`/`inferred` выигрывают только равенство score у
`draft`/`unknown` (ключ сортировки `(-score, outcome_priority, capsule_id)`); числового
boost или band-priority нет, поэтому confirmed с меньшим score не обходит более релевантный
draft. При включённом флаге окно ANN расширяется до `max(top_k * 4, 16)` до фильтрации,
чтобы failed-хиты не обнуляли top-k. `archived`-капсулы никогда не маршрутизируются.
Дефолт `False` сохраняет историческое routing и demo-числа.
Prefetch с Фазы 4 по умолчанию outcome не фильтрует (см. «Prefetch»): `draft`-капсулы —
основные цели спекулятивной загрузки; `archived`/отсутствующие исключаются; с Фазы 5
фильтр по outcome цели включается настройкой `prefetch_skip_outcomes` (по умолчанию пусто).

**Фаза 6 + 0.8.0 — `OutcomeDetector` (`runtime/outcome_detector.py`) + `config/outcome_anchors.yaml`:**
* `OutcomeSignal = Literal["confirmed", "failed"]`, `SignalSource = Literal["heuristic",
  "semantic"] | None`; `OutcomeAnchors` (pydantic-модель: `positive: list[str]`,
  `negative: list[str]`, `min_score: float ∈ [-1, 1]` дефолт 0.55, `min_margin >= 0`
  дефолт 0.05; пустые/пробельные строки и лишние ключи запрещены).
* `load_outcome_anchors(path, *, default_min_score=0.55, default_min_margin=0.05) ->
  OutcomeAnchors | None`: файла нет / `path=None` → `None` (вызывающий пишет warning); YAML
  `min_score` / `min_margin` приоритетнее `Settings.outcome_semantic_min_score` /
  `Settings.outcome_semantic_min_margin`, при отсутствии — Settings-дефолты; битый YAML,
  не-mapping, неизвестные ключи, неверные типы/значения → `ValueError` (fail fast, без
  тихого fallback).
* `OutcomeDetector(embedder, anchors, *, fallback_to_heuristic=True,
  positive_keywords=DEFAULT_POSITIVE_KEYWORDS, negative_keywords=DEFAULT_NEGATIVE_KEYWORDS)`:
  якорные эмбеддинги считаются один раз в `__init__` (в памяти); `detect(text) ->
  "confirmed"|"failed"|None` и `detect_with_source(text) -> (signal, source)`:
  1. **сначала heuristic** (если `fallback_to_heuristic`): `detect_signal` (подстрочный
     keyword-детектор, регистронезависимый, negative важнее) → `confirmed`/`failed` с
     `source="heuristic"`; `Settings.outcome_positive_keywords`/`negative_keywords`
     передаются executor'ом (кастомные списки работают как раньше); heuristic-ключи не
     менялись;
  2. иначе, если `embedder is None`, текст пустой или якорей нет → `(None, None)`;
  3. **guard вопросов/запросов** (`looks_like_question_or_request(text)`, константы
     `QUESTION_START_WORDS` / `QUESTION_PREFIXES` в коде): guard срабатывает, если
     `strip()` текста заканчивается на `?` / `？`, ИЛИ начинается (регистронезависимо, по
     первому слову) с RU-вопросительных слов (`как`, `что`, `почему`, `зачем`, `где`,
     `когда`, `кто`, `какой`, `какая`, `какое`, `какие`, `сколько`), RU-императивов
     (`расскажи`, `объясни`, `напиши`, `помоги`, `покажи`, `сделай`, `найди`, `переведи`,
     `посчитай`, `сравни`), EN-вопросительных (`how`, `what`, `why`, `where`, `when`, `who`,
     `which`, `can`, `could`, `is`, `are`, `do`, `does`, `did`, `will`, `would`, `should`),
     EN-императивов (`tell`, `explain`, `write`, `help`, `show`, `make`, `find`, `translate`,
     `calculate`, `compare`) или с префиксов `можно ли` / `есть ли`. Guard → `(None, None)`,
     запрос не эмбеддится. Heuristic выполняется до guard'а, поэтому «спасибо, всё верно?»
     остаётся `confirmed/heuristic`, а «переделай, как в прошлый раз» —
     `failed/heuristic`. `TODO(Post-prototype)`: вынести guard-списки в YAML / калибровать
     под модель и домен;
  4. `query = embedder.embed(text)`, cosine с каждым положительным/отрицательным якорем
     (длина векторов должна совпадать), `max_pos` / `max_neg`; отсутствующая сторона
     считается `-1.0`;
  5. **margin-based решение**: `confirmed`, если `max_pos >= min_score` и
     `max_pos - max_neg >= min_margin`; `failed`, если `max_neg >= min_score` и
     `max_neg - max_pos >= min_margin`; иначе `(None, None)`. `source="semantic"` — только
     если сигнал возвращён. Negative побеждает точное равенство только при
     `min_margin == 0` (обратная совместимость); при дефолтном 0.05 близкие конфликты —
     `None`.
  `last_source` — источник последнего вызова; на hash точное совпадение с якорной фразой
  даёт cosine 1.0 (воспроизводимо), нерелевантный текст ≈ 0.
* **Намеренное изменение поведения (0.8.0):** семантические конфликты/близкие пары теперь
  возвращают `None` вместо `failed`/`confirmed`, а вопросы/новые запросы не попадают в
  семантику после heuristic. Причина: ложный outcome хуже пропуска, т.к. outcome влияет на
  prefetch и метаданные капсулы. Дефолт `min_score=0.55` и heuristic-ключи не менялись.
  Известное ограничение: якоря/пороги/guard-списки общие; реальные модели всё ещё могут
  давать ложные срабатывания на необычном не-вопросительном тексте.
  `TODO(Post-prototype)`: калибровать якоря, `min_score`, `min_margin` и guard-списки под
  модель/домен (возможно, конфигурировать в YAML).
* `OutcomeTracker.__init__(..., outcome_detector=None)`: `None` — прежнее поведение
  (только `detect_signal`); с детектором `signal_for` вызывает `detect_with_source`,
  маппит `confirmed → Signal.POSITIVE`, `failed → Signal.NEGATIVE`; свойство
  `last_signal_source` (`"heuristic"`/`"semantic"`/`None`). `TurnExecutor` всегда создаёт
  детектор (`OutcomeDetector(repository.embedder, anchors, fallback_to_heuristic=True,
  positive_keywords=..., negative_keywords=...)`) и передаёт его в трекер;
  `turn_completed` логирует `outcome_signal_source=self._tracker.last_signal_source`.
  `Missing anchors file` → warning `outcome_anchors_unavailable` (`path`, `min_score`,
  `min_margin`, `fallback="heuristic"`), пустые якоря (семантика выключена), heuristic
  работает; при `embedder=None` и пустых якорях `detect` → `None` (окно даёт
  `inferred`/`unknown`).
* Демо Фазы 6 показывает `detect_with_source` на «спасибо, всё верно» (heuristic),
  «хорошо»/«заново» (semantic на hash-якорях), «как сварить борщ» (None; guard).

## Конфигурация (`config.py`)

`Settings(BaseSettings)`, префикс `CAPSULE_MEMORY_`, `.env`. Ключевые параметры:
`data_dir`, `zstd_dict_path` + `zstd_level`, `model_id`/`tokenizer_id`/`nsi_version`
(legacy-значение для ручных капсул)/`vocab_size`/`embedding_dim`/`tokenizer_backend`
(`hash` по умолчанию, `llama_cpp`, `transformers`)/`tokenizer_model` (опциональная модель
real tokenizer или путь к GGUF), `ann_backend` + параметры
HNSW, `router_top_k`, `semantic_knn_k` (≤ 6), `slice_top_k=3`, `slice_min_score=0.5`,
`slice_fallback_tokens=512`, `buffer_max_tokens`, `cache_capacity_bytes`,
`cache_high_watermark=0.9`, `cache_low_watermark=0.7`, `eviction_w_recency=0.4`,
`eviction_w_access=0.3`, `eviction_w_attn=0.3`, `eviction_tau_seconds=3600`,
`attention_ema_alpha=0.3`, `attention_backend` (`proxy` по умолчанию, `transformers`,
`llama_cpp` TODO)/`attention_model` (опциональный id Hugging Face causal-LM; должен
совпадать с `tokenizer_model` при `tokenizer_backend="transformers"`),
`outcome_window_turns=3`, `outcome_window_seconds=300`,
`outcome_positive_keywords`/`outcome_negative_keywords`, `stale_after_days=30.0`,
`nsi_seed_path=config/nsi_seed.yaml`, `prefetch_enabled`, `prefetch_queue_size`,
`log_level`, `log_json`. Поле `slice_max_tokens` Фазы 1 удалено. Фаза 3:
`adapter_rank=8`, `adapter_alpha=8.0`, `adapter_d_model=64`,
`adapter_target_modules=("q_proj","v_proj")`, `adapter_dtype=float32` (допустимо:
`float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_ADAPTER_DTYPE`),
`adapter_cache_max_adapters=32`, `adapter_seed_path=config/adapter_seed.yaml`,
свойство `adapters_dir` (`data_dir/adapters`). Фаза 4: `adapter_stale_after_days=30.0`,
`kv_checkpoints_enabled=True`, `kv_d_kv=64`, `kv_n_layers=2`, `kv_n_heads=4`,
`kv_dtype=float32` (допустимо: `float32`/`float16`/`bfloat16`; env `CAPSULE_MEMORY_KV_DTYPE`),
`kv_dir = data_dir/"kv"`, `prefetch_min_score=0.5`,
`prefetch_semantic_top_k=2`, `prefetch_cache_max_bytes=268435456` (256 МиБ).
Фаза 5: `embed_backend: Literal["hash", "fastembed"] = "hash"`,
`fastembed_model="BAAI/bge-small-en-v1.5"` (непустая строка), `adapter_router_top_k=2`
(≥ 1), `adapter_router_min_score=0.5` (∈ [-1, 1]), `prefetch_skip_outcomes: tuple[str,
...] = ()` (валидатор: только значения `Outcome`, неизвестные → ошибка, дубликаты
убираются с сохранением порядка; `SKIPPABLE_OUTCOMES` — frozenset значений). Пакет
`fastembed>=0.3` — только optional extra (`uv sync --extra fastembed`), обязательных
зависимостей в Фазе 5 не добавлено. `MULTILINGUAL_FASTEMBED_MODEL` — рекомендуемое значение
`fastembed_model` для RU + EN (дефолт выше не меняется). `embedding_dim` — размерность
chunk/hash-пространства;
`embedder.dim` — текстового. Фаза 6: `outcome_anchors_path = Path("config/
outcome_anchors.yaml")`, `outcome_semantic_min_score: float = 0.55` (∈ [-1, 1]),
`outcome_semantic_min_margin: float = 0.05` (≥ 0); обязательных зависимостей не
добавлено (PyYAML уже есть). 0.8.0 добавляет колонки метаданных `embedding_model`
(capsules/chunks/adapters, nullable), `OutcomeAnchors.min_margin` и YAML `min_margin`
(YAML приоритетнее Settings). 0.10.0 разрешает `float16` в `adapter_dtype`/`kv_dtype`
(дефолты остаются `float32`; неподдерживаемые значения отклоняются enum-валидацией
Pydantic); новых ключей Settings не добавлено в 0.10.0. 0.11.0 добавляет opt-in
настройки LLM-генерации: `llm_backend: Literal["fake", "ollama"] = "fake"`,
`llm_model="qwen2.5:1.5b-instruct"` (непустая строка),
`llm_base_url="http://localhost:11434"` (http/https URL), `llm_n_ctx=4096` (≥ 1),
`llm_max_tokens=512` (≥ 1), `llm_temperature=0.0` (∈ [0, 2]),
`llm_timeout_seconds=60.0` (> 0); существующие дефолты не меняются; env-переопределения
используют префикс `CAPSULE_MEMORY_*`. `llama_cpp` добавляет
`llm_backend="llama_cpp"`, `llm_model_path: Path | None = None` (env
`CAPSULE_MEMORY_LLM_MODEL_PATH`), `llm_n_gpu_layers: int = 0` (`ge=-1`; env
`CAPSULE_MEMORY_LLM_N_GPU_LAYERS`) и опциональный extra `llama-cpp`
(`llama-cpp-python>=0.3.0`; обязательной зависимости нет). OpenCode Go добавляет
`llm_backend="opencode_go"`, `llm_opencode_base_url="https://opencode.ai/inference/go"`
(http/https URL; отдельно от дефолта `llm_base_url` для Ollama) и читает ключ только из
`OPENCODE_API_KEY`. Issue #28 добавляет
`outcome_aware_routing: bool = False` (env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`);
дефолт сохраняет историческое routing. Issue #29 добавляет
`include_provenance_in_context: bool = False` (env
`CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`); дефолт сохраняет промпты байт-в-байт и
поведение fake без изменений.

## Закрытые фазы (кратко)

| Веха | Статус |
|---|---|
| Фаза 1: core/format (капсула v1), SQLite+ANN, SliceCache, буфер, mock pipeline, CLI/demo | **закрыто** |
| Фаза 2: NSI (append-only версии, резолвер, seed, IN_GROUP), GC TTL/archive/restore, provenance-dangling, chunk-ANN + fallback, CLI nsi/gc | **закрыто** |
| Фаза 3: ADPT/LoRA-банк, агенты НСИ, AGENT_USES, маршрутизация explicit > agent, AdapterCache, мета капсулы | **закрыто** |
| Фаза 4: KVPT/чекпоинты (связь через индекс), фоновый prefetch + PrefetchCache, GC адаптеров, checked delete_capsule, CLI kv | **закрыто** |
| Фаза 5: Embedder (hash/fastembed), два векторных пространства, adapter ANN + семантический роутинг, `adapters.embedding` + миграция 4→5, каскады dangling/archive/strict (прямые), `prefetch_skip_outcomes`, CLI --cascade / adapter list --query, demo-semantic | **закрыто** |
| Фаза 6: транзитивный `strict` (active/stale на любой глубине; archived не блокер — breaking change vs Фаза 5), `embedding rebuild` + startup warnings, `OutcomeDetector` (heuristic → anchor semantic) + `config/outcome_anchors.yaml`, demo-блоки, финальная зачистка TODO | **закрыто (v0.6.0, прототип закрыт)** |

### TODO(Post-prototype): осознанно вне прототипа (с обоснованиями)

Все маркеры с номером фазы в коде/доках вычищены (grep по шаблону с номером фазы в
`src`, `tests`, `scripts`, `*.md` → **0**); остались только `TODO(Post-prototype)` с
обоснованиями ниже.

| Пункт | Обоснование (почему не в прототипе) | Где |
|---|---|---|
| Семантический детектор границ капсулы | Границы капсулы — порог токенов `SlidingBuffer`; семантическая сегментация требует реальной LLM/обучаемого классификатора и заметно усложняет детерминизм; `rotate_on_confirmed` не добавлялся | `buffer/sliding.py`, `runtime/executor.py::_rotate` |
| Автокластеризация НСИ | НСИ — ручной append-only словарь с seed/CLI/резолвером; авто-кластеризация требует ML-модели и политики слияний/переименований, не нужна для проверки механики групп/агентов | `nsi/` (TODO в доках) |
| `transformers` и файлы нативного состояния | Опциональный `llama_cpp` GGUF-бэкенд реализован (#20); `transformers` остаётся post-prototype. Файловая persistence нативного состояния llama.cpp (`state_save_file`/`state_load_file`, версия/проверка модели и контекста) отслеживается в [#38](https://github.com/AL0R0T0M/capsule-memory/issues/38) | `runtime/llm.py`, `runtime/llm_llama_cpp.py` |
| Воспроизводимая генерация Ollama (`llm_seed`) ([#33](https://github.com/AL0R0T0M/capsule-memory/issues/33)) | `OllamaBackend` не предоставляет опцию seed; повторы оценивают вариативность сэмплирования, но не воспроизводятся точно. Нужны опциональная настройка `llm_seed`, проброс в `/api/generate` и флаги benchmark/CLI; поведение по умолчанию не меняется | `config.py`, `runtime/llm_ollama.py`, `runtime/llm.py`, `benchmarks2/run.py` |
| MoE | Не относится к механике капсульной памяти; требует реальной MoE-модели и роутера экспертов | — |
| Реальное внимание для `attention_ema` ([#14](https://github.com/AL0R0T0M/capsule-memory/issues/14)) | Post-prototype: opt-in `AttentionProvider` (`proxy` по умолчанию, `transformers` с `output_attentions=True` + совместимый real tokenizer) обновляет `attention_ema` среза/капсулы по attention mass; `llama_cpp` attention — TODO (API не отдаёт attention weights); API-модели (`opencode_go`/`ollama`) остаются на proxy; сырое внимание последнего токена, не rollout (issue #14 открыт до продвижения) | `core/attention.py`, `cache/slice_cache.py`, `cache/eviction.py`, `runtime/executor.py` |
| Реальные KV для других backend'ов / послойные K/V ([#13](https://github.com/AL0R0T0M/capsule-memory/issues/13)) | Opt-in KVPT v2 real state для `llama_cpp` реализован в ветке `post-prototype` (`2.0.0.dev0`; только same-prefix, in-memory состояние; v1 fake остаётся дефолтом). Послойные K/V для `transformers`, нативные state-файлы llama.cpp (#38) и продвижение в `main` остаются post-prototype | `core/kv_checkpoint.py`, `format/kv_checkpoint.py`, `runtime/llm_llama_cpp.py`, `runtime/kv_checkpoint_bank.py`, `runtime/executor.py` |
| `kv_checkpoint_ref` в `CHUNK_TABLE` (формат капсулы v2) | Связь «чанк → KV-чекпоинт» полностью работает через индекс (`chunks.kv_checkpoint_path`, источник истины); менять формат капсулы v1 не требовалось | `format/kv_checkpoint.py`, `format/header.py` |
| HTTP/API, Docker, k8s, распределённость, Postgres/Redis/Celery/Kafka | Прототип — single-process SQLite + файлы; эксплуатационная обвязка/масштабирование вне задачи прототипа | — |
| Шифрование (`enc_id=0x00` зарезервирован) | Снято в Фазе 1 как вне скоупа; любое иное значение → `UnsupportedFeatureError` | `format/header.py` |
| JWT-паспорта | Снято в Фазе 1 как вне скоупа | — |
| Реальная композиция LoRA (`W + Σ (alpha_i/rank_i)·B_i·A_i`), реальное обучение/веса адаптеров ([#15](https://github.com/AL0R0T0M/capsule-memory/issues/15)) | В прототипе ADPT-структура/банк/маршрутизация/GC проверены на fake-матрицах; реальные веса и композиция требуют реальной модели и тренера | `core/adapter.py`, `runtime/executor.py::_apply_adapters` |
| Реальный LLM tokenizer/encoder для chunk/hash-пространства ([#16](https://github.com/AL0R0T0M/capsule-memory/issues/16)) | Post-prototype: opt-in `TokenizerBackend` (`hash` по умолчанию, `llama_cpp`, `transformers`) реализован для `encode`/`decode`/`answer_tokens`/`tokenizer_id`/`tokenizer_backend` META; эмбеддинги чанков/chunk ANN по-прежнему используют feature-hashed token id (`embed_tokens`, `embedding_dim`), реальный chunk ANN/encoder — отдельный follow-up (issue #16 открыт до продвижения) | `core/tokenizer.py`, `runtime/executor.py`, `core/embedding.py`, `index/ann.py` |
| Веса/ревизия модели не хранятся в метаданных эмбеддингов | 0.8.0 хранит только строку настроенного `model_name`; изменённая модель под тем же именем, кастомный эмбеддер с неточным именем или обновление модели in-place не детектируются | `index/sqlite_store.py`, `core/embedding.py` |
| Калибровка якорей и порогов outcome под модель/домен | 0.8.0 добавляет guard вопросов/запросов и margin-based семантику, но `min_score=0.55`, `min_margin=0.05`, якоря и guard-списки общие; реальным моделям всё ещё нужна настройка под модель/домен (guard-списки можно вынести в YAML) | `runtime/outcome_detector.py`, `config/outcome_anchors.yaml` |
| Чанки без `.capsule`-файла | В БД хранятся только `token_start/token_end` и BLOB, токены — в `.capsule`; без файла чанк нельзя пересчитать (skip + warning) | `index/repository.py` (`rebuild_embeddings`) |
| Более умное планирование prefetch (приоритеты/aging, предиктивные триггеры) | Триггерный SEQ_NEXT + SEMANTIC_KNN top-k c `prefetch_skip_outcomes` достаточен для проверки фонового prefetch/PrefetchCache | `runtime/prefetch.py` |
| `rename` адаптера | `name` входит в `content_hash` и `adapters.embedding`; переименование = новый артефакт, для прототипа не нужно | `runtime/adapter_bank.py` |
| Фоновый прогон GC | Часы инъектируются, GC запускается явно (`gc run` / `run()`); фоновый scheduler/threading не нужен для механики TTL/переходов | `gc/gc.py` |
| Миграция капсул Фазы 1 на актуальную NSI-группу | Работает fallback на `misc` + аудит; явный скрипт миграции не требовался | `nsi/resolver.py` |
| Более богатый семантический outcome-детектор (LLM-суждения) | Фаза 6 даёт heuristic + anchor-based cosine (hash/fastembed) с порогом и negative-приоритетом; LLM-судья — вне прототипа | `runtime/outcome_detector.py` |
| Мульти-сигнальный outcome с provenance и temporal validity ([#17](https://github.com/AL0R0T0M/capsule-memory/issues/17)) | Один `Outcome` из одного сигнала не хранит provenance/confidence по сигналам (`task_success`, `answer_quality`, `evidence_quality`, `reproducibility`, `confidence`) и `last_verified_at` / `valid_until`; устаревшие факты выглядят свежими | `runtime/outcome.py`, `runtime/outcome_detector.py`, `core/capsule.py`, `core/status.py`, `format/codec.py`, `index/schema.sql` |
| Граница доверия: provenance ≠ trust ([#18](https://github.com/AL0R0T0M/capsule-memory/issues/18)) | Provenance говорит, откуда пришёл контент, но не что ему безопасно следовать; недоверенная память может нести prompt injection, устаревшие инструкции или контент другого агента; меток доверия и политики фильтрации пока нет | `core/capsule.py`, `runtime/router.py`, `runtime/executor.py`, `runtime/prefetch.py`, новый модуль trust-политики/аудита |
| Выделение standalone core-библиотеки ([#21](https://github.com/AL0R0T0M/capsule-memory/issues/21)) | Капсулы/формат/граф/НСИ/GC сейчас поставляются внутри полного пакета с runtime/CLI/опциональными эмбеддингами; выделение — упаковочная работа для переиспользования вне прототипа | `core/`, `format/`, `index/`, `nsi/`, `gc/`, `pyproject.toml` |

Примечания: `hnswlib` — optional extra (нет wheel для Windows/cp312), дефолт `faiss-cpu`,
всегда доступен `BruteForceIndex`, авто-фоллбэк `hnswlib → faiss → brute` (`index/ann.py`).

## Что намеренно не входит в Фазы 1–6 (прототип закрыт)

См. таблицу `TODO(Post-prototype)` выше: MoE, другие real-LLM бэкенды, реальные
prefill/attention/KV, реальные LoRA-веса/обучение/композиция, реальный LLM
tokenizer/encoder для chunk-пространства, семантический детектор границ капсулы,
автокластеризация НСИ, транзитивная
архивация, фоновая GC-служба, HTTP/API, Docker, k8s, распределённость,
Postgres/Redis/Celery/Kafka, шифрование, JWT-паспорта.

## Тестирование

* `tests/unit/`:
  * `test_config.py`, `test_core.py`, `test_embedding.py` (feature hashing, round-trip
    `encode(decode(t)) == t`, partial overlap, пустой мешок), `embedding/test_embedder.py`
    (Фаза 5: `HashEmbedder`, `FastEmbedder` с fake-модулем `fastembed` в `sys.modules`,
    `EmbedderUnavailableError` с подсказками для отсутствующего пакета и обёрнутых ошибок
    загрузки модели, `create_embedder`, `adapter_embedding_text`, `MULTILINGUAL_FASTEMBED_MODEL`,
    медленный тест реального пакета), `embedding/test_multilingual_fastembed.py` (slow:
    реальная мультиязычная модель, консистентность dim RU/EN и относительный cross-lingual
    cosine; skip без fastembed или загружаемой модели), `test_format.py` (unit +
    hypothesis: roundtrip writer→reader, частичное чтение при испорченных других секциях,
    битые CRC, неизвестная версия, пустые чанки, truncated, varint, msgpack),
    `test_ann.py` (все бэкенды + `ChunkAnnIndex` + фейковый hnswlib), `test_index_store.py`,
    `test_repository.py`, `test_cache.py` (инварианты под случайными операциями),
    `test_buffer.py`, `test_outcome.py`, `test_demo.py` (демо Фазы 5/6: NSI с агентами,
    LoRA-банк, маршрутизация и стек из 2, `AdapterCache` 7 hit / 3 miss, мета капсул из
    файлов, `routing_source` по ходам, семантический блок `demo-semantic` (hash warning,
    score 1.0, fastembed-ветка с fake-модулем), KV-чекпоинты `checkpoint_used/created` по
    ходам, `PrefetchCache` 15 hit / 6 miss (71.4%, 5 записей, 185714 B) и `Prefetcher`
    scheduled/completed=20 из-за `prefetch_skip_outcomes=("failed",)`, GC адаптеров,
    `delete-capsule --cascade archive` на D0/D1, детерминированность; Фаза 6-блоки:
    outcome-детектор, strict-цепочка, embedding rebuild мини-БД + no-op, fastembed-ветка
    с fake-модулем и `outcome_signal_source`);
  * `adapter/` (Фаза 3): `test_adapter_core.py` (детерминированная генерация fake-матриц,
    формы/диапазоны/float32, `content_hash` включает `name` и не включает id/created_at/
    agents/nsi_version, валидация моделей; 0.10.0: float16-генерация/квантование/переполнение,
    ширины pack/unpack, hardcoded float32/float16 content-hash регрессии),
    `test_adapter_format.py` (ADPT: заголовок, roundtrip hypothesis со всеми тремя dtype,
    раскладка/смещения, частичное чтение при испорченных других секциях, CRC, truncated,
    битые чанки/таблица, словарь, meta codec, atomic write; 0.10.0: float16-ширины,
    raw-hash до распаковки, legacy float32 roundtrip),
    `test_adapter_cache.py` (LRU, вытеснение, замена, инварианты под случайными
    операциями);
  * `test_bfloat16.py`: точное округление double-to-bfloat16, все конечные кодировки,
    переполнение, знаковый ноль, субнормальные числа, регрессии raw hash; тесты
    форматов и CLI компактных типов также покрывают bfloat16.
  * `kv_checkpoint/` (Фаза 4): `test_kv_core.py` (детерминированные fake-слои
    `(n_tokens × d_kv)`, float32/диапазон, `content_hash` без id/created_at и с
    гиперпараметрами/слоями, валидация `KvCheckpointMeta`/`KvCheckpoint`, pack/unpack;
    0.10.0: float16-генерация/коэрцирование/переполнение, неизменность float32 seed/hash),
    `test_kv_format.py` (KVPT: заголовок 40 B, roundtrip hypothesis plain/dict со всеми тремя
    dtype, раскладка/смещения, `read_layer` без чтения других слоёв, CRC,
    magic/version/truncated, битые таблица/слои, count vs `n_layers`, `content_hash`
    mismatch, meta codec, atomic write, `from_dict_path`; 0.10.0: float16-ширины,
    raw-hash до распаковки, legacy float32 roundtrip);
  * `cache/` (Фаза 4): `test_prefetch_cache.py` — LRU по байтам, `max_bytes`, замена,
    oversized-запись не кэшируется, `invalidate`/`clear` (счётчики живут), инъектируемые
    часы, инварианты под случайными операциями (hypothesis), потокобезопасность
    (несколько потоков);
  * `nsi/`: модели, store (append-only, неизменность старых снимков, rename/merge/split/
    deprecate, конфликты), резолвер (цепочки, `split`/`deprecated`-терминалы, fallback при
    строковой/неизвестной версии, отсутствии записи, цикл `A->B->A`, цепочка > 32,
    `merged` на несуществующую запись / на split, `misc` отсутствует/битый, аудит-логи,
    `resolve_for_assignment`), seed (валидация файла, идемпотентность, не перезаписывает
    изменения, добавляет только отсутствующие id, скрипт `seed_nsi.py`); `test_nsi_agents.py`
    (Фаза 3: `entry_kind`, агенты, `NsiKindMismatchError`, merge/split только одного вида,
    `resolve_for_assignment(expected_kind=...)`, миграция таблицы НСИ Фазы 2);
  * `index/`: `IN_GROUP` и default `misc`, `nsi_current_version`, `resolve_group` с
    цепочкой редиректов и fallback, chunk-эмбеддинги и `find_similar_chunks` (top-k,
    `capsule_id`, `min_score`, archived, батчи), `dangling_provenance` (active/stale/
    archived/missing/битые metadata), `record_access` (`stale->active`, archived не
    воскресает, `last_accessed_at`), миграция БД Фазы 1 (колонки, пересборка `edges`,
    бэкфилл чанк-эмбеддингов из файлов и поиск старых чанков; пропуск бэкфилла без
    словаря/файла); `test_index_phase3.py` (Фаза 3: CRUD адаптеров, `AGENT_USES`,
    `record_adapter_access`, зеркало `adapter_ids`/`agent_id`, отклонение агента в
    `resolve_group`, миграция БД Фазы 2 → 3 и цепочка Фазы 1 → 3); `test_index_phase4.py`
    (Фаза 4: `set/get/clear_chunk_kv_checkpoint`, `list_kv_checkpoints`,
    `record_adapter_access` `stale → active`/archived не воскресает, `live_provenance_sources`,
    `delete_capsule` с сохранением archived PROVENANCE и dangling при missing source, ANN
    очистка, миграция БД Фазы 3 → 4 и цепочка Фазы 1 → 4); `test_index_phase5.py` (Фаза 5:
    миграция 4→5, backfill/rebuild адаптеров, adapter ANN, skip несовместимых векторов,
    каскады dangling/archive/strict, обновлён под Phase 6 strict);
    `test_embedding_metadata.py` (0.8.0: схема/миграция `embedding_model` с 0.7.0,
    NULL-model warning'и, смена модели с тем же dim A/B + hash→fastembed, исключение из
    ANN, rebuild заполняет метаданные, чанки всегда `"hash"`, валидация store),
    `test_index_archive_transitive.py` (0.9.0: `archive_transitive` — цепочка всех
    active, archived на пути не тронут с прежним `updated_at`, active над archived,
    ветвление + stale, цикл, нет зависимых, отсутствующая цель, неизвестный cascade,
    `keep_provenance_sources`, регрессия `dangling`/`archive`/`strict`, откат при сбое
    удаления),
    `test_index_phase6.py` (Фаза 6: `provenance_dependents(recursive=True)` /
    `provenance_dependents_transitive` — цепочка, ветвление, цикл, пустой результат; strict
    транзитивно блокирует active/stale и пропускает archived-only; dangling/archive
    прямые; startup-warning капсул/чанков против `embedder.dim`/`embedding_dim`, отсутствие
    авто-пересчёта; rebuild --all/по scope, ANN после rebuild, идемпотентность (0/0/0),
    fallback summary→query, пропуски без файла/текста, адаптеры auto-healed → 0,
    `adapters-only` чинит битый BLOB при открытом репозитории);
  * `gc/`: TTL и граница, `mark_stale`/`archive`/`restore`, `stale -> active` при доступе,
    аудит архивации со списком рёбер, отсутствие каскада, ошибки переходов; `test_gc_phase4.py`
    (Фаза 4: `run()` по капсулам и адаптерам, независимый `adapter_stale_after_days`,
    `mark_adapter_stale`/`archive_adapter`/`restore_adapter`, `GcAdapterNotFoundError`,
    `delete_capsule`: живые/`stale`-зависимые блокируют (`GcTransitionError` с id),
    archived-зависимые не блокируют и остаются dangling с `source_content_status=None`,
    `.kvpt`-файлы/glob-сироты, `PrefetchCache.invalidate`, ошибка unlink → warning);
    `test_gc_phase5.py` (Фаза 5: каскады `dangling`/`archive`/`strict`,
    `ProvenanceDependentsError` → `GcTransitionError`, `gc_cascade_archive` с
    `archived_ids`/`count`, инвалидация `PrefetchCache` цели и архивированных зависимых,
    возврат списка архивированных, `now` по часам GC, атомарность при сбое удаления,
    транзитивные зависимые не следуют); `test_gc_phase6.py` (Фаза 6: strict на цепочке
    A←B←C — отчёт всех active; B archived/C active → блокирует C; B active/C archived →
    блокирует B; все archived → strict проходит и оставляет dangling; mixed-статусы на
    цепочке; аудит `gc_delete_strict_blocked`; dangling/archive остаются прямыми и
    не трогают PrefetchCache транзитивных); `test_gc_archive_transitive.py` (0.9.0:
    цепочка, archived на пути обходится без изменения, active над archived, ветвление
    + stale, цикл, нет зависимых/только archived, отсутствующая цель, аудит
    `gc_cascade_archive` с полным списком, инвалидация PrefetchCache цели и всех
    достижимых, `keep_provenance_sources` сохраняет рёбра, но не отменяет архивацию);
  * `runtime/`: `FakeEncoder.decode/embed`, fail-fast без НСИ, ANN-срезы по чанкам
    (`slice_top_k`, `slice_min_score`, частичное пересечение токенов), fallback-хвост,
    изоляция чанков разных капсул, кэш-хиты ANN-срезов, `nsi_version` + `IN_GROUP` при
    ротации, `group_id` с merge-резолвом, `group_id` без ротации (лог), отклонение
    невалидной группы без побочных эффектов, `stale -> active` (`reactivated`), archived
    не роутится; `test_adapter_router.py` (маршрутизация: явные id с сохранением порядка
    и дедупом, `agent_id` по имени, явные + `agent_id`-контекст, ошибки/порядок
    валидации, `AdapterBank` create/load/delete), `test_executor_phase3.py` (fake-стек,
    trace/логи/`applied_adapters`, мета капсулы, откат хода без побочных эффектов,
    удаление адаптера, вытеснение кэша), `test_adapter_seed.py` (seed-файл, идемпотентность,
    `scripts/seed_adapters.py`); Фаза 4: `test_kv_checkpoint_bank.py` (create/load/
    load_layer/delete/exists, перезапись, unknown chunk без orphan-файла, потерянный файл →
    warning + сброс ссылки + `KvCheckpointNotFoundError`, corrupt → `FormatError`,
    identity mismatch), `test_prefetcher.py` (`sync=True` и фоновый поток, `schedule`
    UUID/iterable, dedupe, `drain`/таймаут, `close` с дообработкой очереди и идемпотентность,
    `prefetch_queue_full`, пропуск archived/missing/cached, ошибки файлов → warning + skip,
    oversized → failed, `PrefetcherStats`/латентность с инъектируемыми часами),
    `test_executor_phase4.py` (KV: создание → повторная загрузка → потерянный/битый файл
    (оба флага независимы); prefetch-hit капсулы и KV из RAM без чтения чанков; prefetch-
    кандидаты: SEQ_NEXT первыми, SEMANTIC_KNN top-2 по весу ≥ порога, дедуп, archived/
    missing/below-threshold исключены), `test_adapter_router.py` (Фаза 4: archived явно →
    `AdapterArchivedError`, агентный роутинг пропускает с `adapter_archived_skipped`, stale
    маршрутизируется и оживает при доступе); Фаза 5: `test_adapter_bank_phase5.py`
    (эмбеддинг `name role` через `repository.embedder`, один вызов на create, сбой
    эмбеддера не оставляет артефакт/строку, удаление из ANN, text dim ≠ chunk dim),
    `test_adapter_router_phase5.py` (семантика на hash: точное совпадение → score 1.0,
    нерелевантный запрос → `source="none"` без случайных хитов, пустой запрос без вызова
    эмбеддера, приоритет explicit > agent > semantic > none, scores, top_k/min_score,
    archived skip в ANN, stale участвует, `semantic_routing_no_hits` с усечением query,
    `embedder=None` отключает семантику, валидация конструктора),
    `test_executor_phase5.py` (`FakeEncoder` с внедряемым эмбеддером и hash
    `embed_tokens`, fastembed-подобный backend: капсулы в текстовом пространстве, срезы
    `ANN_CHUNK`/`FALLBACK` в hash-пространстве; `routing_source` для semantic/explicit/
    agent/none + мета капсулы; `prefetch_skip_outcomes` фильтрует цели до `top_k`, якорь не
    фильтруется, `skipped_by_outcome` в логе, пустой список = поведение Фазы 4); Фаза 6:
    `test_outcome_detector.py` (heuristic-first, guard вопросов/запросов RU+EN с helper и
    приоритетом heuristic, margin-based positive/negative/none, конфликт → None при margin
    0.05 и negative-wins при min_margin=0, границы min_score/margin, односторонние/пустые
    якоря, `fallback_to_heuristic=False`, `embedder=None` → heuristic-only, hash exact anchor
    воспроизводим, fastembed через `importorskip`, `detect_with_source`/`last_source`,
    валидация `OutcomeAnchors`, YAML loader: приоритет `min_score`/`min_margin`, дефолты
    Settings, отсутствие файла → None, битый YAML/неверные типы/неизвестные ключи →
    `ValueError`; трекер с детектором/без него, маппинг сигналов, `last_signal_source`),
    `test_executor_phase6.py` (executor создаёт
    детектор из anchors YAML, semantic подтверждает черновик по «хорошо», negative
    «заново» → failed, heuristic «спасибо» → confirmed, `turn_completed.
    outcome_signal_source`; отсутствие файла → warning `outcome_anchors_unavailable` и
    heuristic; битый YAML → `ValueError` + репозиторий закрыт; кастомные keywords из
    Settings);
  * `cli/`: `nsi list/history/add/rename/merge/split/deprecate/resolve` (включая цепочки,
    split-терминал, fallback, префиксы id, ошибки, `--kind`), `gc run/mark-stale/archive/
    restore` (включая dangling-вывод и ошибки), `gc delete-capsule` (Фаза 5:
    `--cascade dangling|archive|archive_transitive|strict`, вывод списка архивированных,
    ошибки, неверный enum; цепочка и пустой случай `archive_transitive`),
    `gc mark-adapter-stale/archive-adapter/restore-adapter`, `adapter create/list/
    show/delete` (включая префиксы id, ошибки, отсутствие файла; Фаза 5:
    `list --with-scores --query TEXT` — ранжирование, scores, `archived adapters skipped`,
    пустой запрос, пустой индекс, help), `kv create/show/delete` (`test_kv_cli.py`:
    создание с поиском `token_range` в `CHUNK_TABLE`, повтор → ошибка, потерянный файл →
    показ «missing» и пересоздание, corrupt/отсутствие файла капсулы → ошибки),
    `embedding rebuild` (`test_embedding_cli.py`: `--all` по умолчанию после смены dim,
    счётчики capsules/chunks/adapters + skipped, `--capsules-only`/`--chunks-only`/
    `--adapters-only` (адаптеры auto-healed при открытии → 0), повторный запуск — no-op и
    `nothing to rebuild`, пустая БД, конфликт флагов → exit 1, `fastembed` без пакета →
    exit 1 с подсказкой, help), `python -m capsule_memory.cli
    [.nsi|.gc|.adapter|.kv|.embedding] --help`; 0.10.0: `adapter create --dtype float16`,
    `kv create --dtype float16`, `show` печатает dtype, невалидный enum dtype → exit 2,
    env-дефолты; float16-тесты банков/индекса (`test_adapter_router.py`,
    `test_kv_checkpoint_bank.py`, `test_index_phase3.py`); `test_prefetch_cache.py`
    dtype-aware размер KV; `test_config.py` валидация/env override для float16; 0.11.0:
    `test_llm.py` (FakeLLMBackend == FakeEncoder.generate, prompt builder, фабрика),
    `test_llm_ollama.py` (HTTP `/api/generate`/`/api/tags`, ошибки/подсказки, дефолтный
    urllib transport), `test_llm_meta.py` (опциональный `llm_model` в META round-trip/
    старые доки/неверные типы), `test_executor_llm.py` (fake-регрессия, mock real
    backend: ответ/trace/мета/hash-токены/контекст, fail-fast + без fallback),
    `test_llm_cli.py` (`llm status`/`generate`, env, ошибки); slow Ollama-тесты в
    `tests/integration/test_llm_slow.py`.
* `tests/integration/test_turn_executor.py` — end-to-end Фазы 1 на мок-модели с реальными
  SQLite/файлами/zstd (сценарий пересчитан под chunk-ANN срезы: `ann_chunk` 1.0 на
  повторе запроса, fallback там, где совпадения нет).
* `tests/integration/test_phase2_scenario.py` — сценарий «капсулы с группами → merge →
  резолв с цепочкой → archive источника → dangling у зависимых (без каскада) → restore →
  снова active»; плюс TTL-GC (31 день → все stale → ход реактивирует загруженные
  капсулы), наследие капсул Фазы 1 (fallback `misc`), archive → restore как единственный
  путь воскрешения.
* `tests/integration/test_phase3_scenario.py` — сценарий Фазы 3: `nsi add --kind agent` →
  `adapter create --agent` (AGENT_USES) → ходы с `agent_id` (стек по имени), явными
  `adapter_ids` (порядок списка) и явными + `agent_id`-контекстом → мета капсул из
  `.capsule`-файлов → `adapter list/show` → `adapter delete` → явный ход с удалённым
  адаптером падает `AdapterNotFoundError`, агентный ход откатывается на оставшийся/пустой
  стек.
* `tests/integration/test_phase4_scenario.py` — сценарий Фазы 4 (реальные SQLite/файлы/
  zstd, синхронный prefetcher): ход 1 → первый demand load капсулы → fake prefill →
  создание `.kvpt` (`kv_checkpoint_created`) → ход 2 с той же капсулой → загрузка из
  `.kvpt` (`kv_checkpoint_used`, без create) → ход 3 (ротация C0, prefetch по KNN) → ход 4
  (C0 из `PrefetchCache` → `prefetch_hit`, его KV создаются; SEQ_NEXT C0 → C1 первым
  кандидатом) → ход 5 (C1, prefetched по SEQ_NEXT, в routed → `prefetch_hit`) → GC
  адаптеров (`mark_adapter_stale` → `archive_adapter` → `AdapterArchivedError`/пропуск в
  агентном роутинге → `record_adapter_access` не воскрешает → `restore_adapter` → снова
  применяется) → `delete_capsule(C0)` с живой PROVENANCE → `GcTransitionError` (ничего не
  удалено) → archive живых зависимых → `delete_capsule` OK (`.capsule`, `.kvpt`, ссылки,
  PrefetchCache; archived-зависимые остаются с dangling-рёбрами
  `dangling=True, source_content_status=None`).
* `tests/integration/test_phase5_scenario.py` — сценарий Фазы 5: адаптеры с эмбеддингами →
  семантический запрос находит `code-reviewer` (score 1.0) → ход `routing_source="semantic"`
  + `applied_adapters` + `adapter_ids` в строке и мете `.capsule`-файла →
  `prefetch_skip_outcomes=("failed",)` (failed-цели пропускаются до `top_k`, якорь с
  failed не фильтруется) → `delete_capsule(cascade="archive")` архивирует прямого
  зависимого, удаляет цель, чистит `PrefetchCache`, оставляет dangling PROVENANCE у
  архивных зависимых и не трогает транзитивного внука.
* `tests/integration/test_phase6_scenario.py` — сценарий Фазы 6: A←B←C active →
  `delete_capsule(A, strict)` → `GcTransitionError` со списком B и C (аудит
  `gc_delete_strict_blocked`), dangling сообщает только B, archive архивирует B и удаляет
  A, C остаётся active с dangling PROVENANCE к B; смена `embedding_dim` 8→16 → warning'и
  при открытии (2 капсулы, 4 чанка), адаптер auto-healed, `rebuild_embeddings()` → 2/4/0,
  dims совпадают, ANN ищет C/чанки/адаптер, повторный rebuild — 0/0/0; семантический
  outcome-сценарий (hash, dim=64): `хорошо` → confirmed, `заново` → failed,
  `turn_completed.outcome_signal_source="semantic"`; fastembed-проверка с
  `pytest.importorskip("fastembed")`.
* Опциональные медленные тесты: тесты с `pytest.mark.slow` загружают реальные модели
  fastembed (мультиязычные RU + EN тесты и проверки реального пакета); базовый CI запускает
  `pytest -m "not slow"`, ручной запуск — `uv run pytest -m slow` (или `make test-slow`)
  после `uv sync --extra fastembed`. `scripts/check_multilingual_fastembed.py` — отдельный
  smoke-скрипт; тесты делают skip с понятной причиной, если fastembed или модель недоступны.
* Порог: `pytest --cov=capsule_memory --cov-fail-under=80`; фактическое покрытие — см.
  итоговый отчёт (nsi, gc, index, runtime, adapter, kv_checkpoint, prefetch — каждый
  существенно выше 80%).
