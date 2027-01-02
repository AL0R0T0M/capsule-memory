# Changelog

[English](CHANGELOG.md) | **Русский**

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Даты релизов: `2026-12-28` для 0.6.0 (первый публичный релиз), `2026-12-31` для 1.0.0
(прототип закрыт) и `2027-01-01` для 1.1.0; 0.7.0–0.11.0 следуют датам вмерженных
коммитов (`2026-12-30`–`2026-12-31`). Более ранние фазы 0.1.0–0.5.0 помечены `TBD`, так как исторические даты
не сохранились.

## [Unreleased]

### Added

- Bootstrap staging-ветки `post-prototype` (`2.0.0.dev0`): `docs/POST_PROTOTYPE.md`
  (EN + RU) с планом Фаз 1–3, политикой ветки/версии, стратегией выделения и границами
  same-prefix / возможностей backend'ов; пустой скелет пакета `capsule_memory_runtime`
  (`src/capsule_memory_runtime/`); CI-триггеры теперь также запускаются для ветки
  `post-prototype` (push и pull requests); версия `2.0.0.dev0` в `pyproject.toml`,
  `capsule_memory.__version__`, `capsule_memory_runtime.__version__`, `uv.lock` и
  `User-Agent` OpenCode Go. `main` остаётся на `v1.1.0`.
- Реальные KV state-чекпоинты (KVPT v2, issue #13; `Refs #13` в `post-prototype`):
  KVPT `version=2` с сырыми байтами состояния `llama_cpp` в одном фрейме, META
  `KvCheckpointStateMeta` (`model_fingerprint`, `n_ctx`, `rope_theta`, `tokenizer_id`,
  `state_sha256`, `prefix_sha256`, `prefix_token_count`, `dtype`, `content_hash`),
  same-prefix guard, v1-артефакты и читатели не меняются; у `LlamaCppBackend` —
  in-memory `save_state`/`load_state`, `model_fingerprint`, `tokenizer_id`, `rope_theta`,
  `tokenize_text`, `capture_prefix_state` (`generate` не меняется); у `KvCheckpointBank`
  — `create_real_state`/`load_real_state` + `KVCheckpointIncompatibleError`;
  `Settings.kv_real_state=False` (env `CAPSULE_MEMORY_KV_REAL_STATE`) — opt-in и работает
  только при `llm_backend="llama_cpp"`: загрузка same-prefix или real prefill с fallback
  на fake KV/prefill; CLI `kv show` поддерживает v2; mock + slow-тесты (GGUF slow-тест
  пропускается без модели), docs EN/RU. Схема SQLite не меняется; нативная persistence
  `state_save_file`/`state_load_file` остаётся в #38.
- Harness Benchmark 3 (`benchmarks3/`, API-модели L1/L2/L3; `2.0.0.dev0`): CLI с resume
  (`run.py`), загрузчики/сэмплирование L1 для LongMemEval (500 вопросов, 30 `_abs`
  abstention) и LoCoMo (10 диалогов, 446 adversarial; BEAM — `not measured (budget)`),
  reduced-сэмплирование по умолчанию; синтетические L2-задачи (provenance, GC, NSI,
  outcome reuse, trust boundary; `synthetic; not comparable to public leaderboards`);
  адаптеры Capsule Memory (с `C_full`/ablations и admin-операциями), FullContext,
  NaiveRAG (BM25 + dense RRF), truncation и lazy-заглушки конкурентов (Mem0/Zep/Letta/
  Cognee, `not measured (no key/SDK)` без ключей/SDK; новых обязательных или
  опциональных зависимостей нет); общий OpenCode Go чат-клиент (`OPENCODE_API_KEY` только
  из env), judge с детерминированными проверками + одним/двумя LLM-judge, парный
  cluster bootstrap CI, L3-метрики (латентность p50/p95, токены/usage, память, API-
  вызовы; USD-стоимость — `not measured` на подписке). JSONL-чекпоинт с остановкой на
  429/auth и resume, санитизированный отчёт, gitignored `benchmarks3/results/` и кэш
  датасетов, офлайн mock-тесты + slow live smoke (skip без ключа/датасета),
  `docs/BENCHMARK3.md`/`.ru.md` с методологией (результаты/`docs/BENCHMARK3_RESULTS.json`
  — в PR результатов), CI ruff включает `benchmarks3`.
- Pilot-результаты Benchmark 3 (`docs/BENCHMARK3_RESULTS.json`, `docs/BENCHMARK3.md`/`.ru.md`):
  санитизированный отчёт L1 pilot (LongMemEval 1 answerable + 1 abstention, LoCoMo 1 диалог
  с 1 normal + 1 adversarial; 4 системы × 2 повтора = 32 trial; answer
  `deepseek-v4.1-flash` + два LLM-judge `deepseek-v4.1-flash`/`mimo-v2.6-flash`;
  hash-эмбеддинги), синтетические L2-дифференциаторы (20 задач × 4 системы × 2 повтора =
  160 trial; 94 завершено, 66 `not supported`; только детерминированные проверки) и
  L3-операционные метрики (126 завершённых trial, 190 API-вызовов).
  `capsule_memory:C_full` 36/40 (90,0%) на L2 против 12/18 (66,7%) на поддерживаемых
  baselines задачах, с реальным провалом trust-boundary (ответила на внедрённый
  WiFi-пароль) и двумя ложными отрицаниями эвристического abstention-детектора; L1 pilot
  не показывает преимущества Capsule Memory (ничья на LongMemEval 2/4, ниже
  `fullcontext` 2/4 против 4/4 на LoCoMo). Согласованный reduced L1, полный L1 и BEAM —
  `not measured (budget / gateway latency)`; конкуренты — `not measured (no key/SDK)`.
  Harness: заголовок `x-opencode-session` для OpenCode Go, повторы транзиентных
  транспортных ошибок, judge max tokens 256, `--workers` для параллельных вызовов,
  `--locomo-dialogues`, исправлена агрегация judge-латентности.
- Перепрогон L1 Benchmark 3 с `hy4-flash` + fastembed multilingual
  (`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`, `docs/BENCHMARK3.md`/`.ru.md`):
  расширенный pilot LongMemEval (10 answerable + 5 abstention) и LoCoMo (2 диалога × 1
  normal + 1 adversarial), 4 системы × 2 повтора = 152 trial, answer `hy4-flash`
  (OpenCode Go; пробник `OpenAICompatBackend` с этим id прошёл, `--answer-max-tokens
  8192`, т.к. это reasoning-модель), те же два judge, текстовые эмбеддинги `fastembed`
  multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim;
  L1-капсулы Capsule Memory без chunks, поэтому hash chunk ANN пуст; чанки NaiveRAG —
  fastembed). Результаты: на LongMemEval `capsule_memory` 24/30 (80,0%, CI 60–100%)
  против `naiverag` 20/30 (66,7%), `fullcontext`/`truncation` 10/30 (33,3%); на
  matched-подвыборке old DeepSeek+hash → new у `capsule_memory` success 50%→100%,
  Recall@5 25%→100%, MRR 0,17→0,67 (`naiverag` 50%→100%, R@5 75%→100%, MRR 0,60→1,00;
  `fullcontext`/`truncation` без изменений); LoCoMo `capsule_memory` 6/8 (75,0%) всё ещё
  ниже `fullcontext` 8/8 (100,0%). Конфаунд со сменой answer-модели (не изолированная
  ablation эмбеддингов); согласованный reduced L1, полный L1 и BEAM — `not measured`;
  L2 не перезапускался. Harness: `ChatClient` повторяет пустой `content` (усечение
  reasoning-модели) до 2 раз той же моделью, указывает `finish_reason` в ошибке; stats
  адаптеров пишут `embedder_model`/`embedder_dim` (Capsule Memory также фиксирует, что
  hash chunk space не используется).

- Tokenizer backend для токенов капсул/чанков (#16, `Refs #16`, `post-prototype`):
  `TokenizerBackend` Protocol (`core/tokenizer.py`) с `FakeTokenizer` (hash по умолчанию,
  без изменений), `LlamaCppTokenizer` (lazy `llama-cpp-python`, путь к GGUF из
  `Settings.tokenizer_model` или fallback `llm_model_path`, `llama_cpp:gguf:<sha256>`) и
  `TransformersTokenizer` (lazy `transformers.AutoTokenizer`, новый optional extra
  `transformers`, id модели в `tokenizer_model`); `TokenizerUnavailableError` и fail-fast
  `create_tokenizer_backend(settings)`. Настройки `tokenizer_backend`
  (`hash`/`llama_cpp`/`transformers`, env `CAPSULE_MEMORY_TOKENIZER_BACKEND`) и
  `tokenizer_model` (env `CAPSULE_MEMORY_TOKENIZER_MODEL`). `FakeEncoder`/`TurnExecutor`
  используют tokenizer для `encode`/`decode`/`answer_tokens`; real-капсулы пишут
  `tokenizer_id=tokenizer.model_name` и опциональный `tokenizer_backend` в META только
  для non-hash (hash сохраняет `Settings.tokenizer_id`, поле опускает; старые капсулы
  декодируются как `None`); недоступный real backend — fail-fast в
  `TurnExecutor.__init__` (repository закрывается); при другом `tokenizer_id` у
  существующих капсул в лог пишется `tokenizer_id_mismatch`; `embed_tokens`/chunk ANN
  остаются feature-hashed hash-пространством (реальный chunk ANN — отдельный follow-up).
  CLI `tokenizer status|encode|decode`; unit-тесты с mock llama_cpp/transformers +
  slow-тесты со skip без пакета/GGUF/модели; docs EN/RU.

- Attention provider для `attention_ema` (#14, `Refs #14`, `post-prototype`):
  `AttentionProvider` Protocol (`core/attention.py`) с `ProxyAttentionProvider` (дефолт;
  `get_attention -> None`, прежний прокси `alpha * 1.0`, demo-числа не меняются),
  `TransformersAttentionProvider` (opt-in lazy `transformers` + PyTorch,
  `output_attentions=True`/eager; веса последнего токена запроса, усреднённые по
  слоям/головам, нормализованы в `AttentionResult` с `weights`/`mean_weight`/
  `max_weight`/`entropy`/`timestamp`) и `create_attention_provider(settings)` (fail-fast;
  `llama_cpp` attention — явный TODO `AttentionUnavailableError`, т.к. llama-cpp-python
  не отдаёт attention weights; API-бэкенды `opencode_go`/`ollama` остаются на proxy).
  Настройки `attention_backend` (`proxy` по умолчанию, `transformers`, `llama_cpp`, env
  `CAPSULE_MEMORY_ATTENTION_BACKEND`) и `attention_model` (env
  `CAPSULE_MEMORY_ATTENTION_MODEL`); `attention_backend="transformers"` требует
  `tokenizer_backend="transformers"` с тем же model id (fail-fast; hash-токены
  отклоняются). `SliceCache.record_access`/`get` принимают `attention_value` (валидация
  `[0,1]` до мутации; `ema = alpha*value + (1-alpha)*ema`, `None` сохраняет proxy);
  `SqliteIndexRepository.record_access` принимает опциональный `attention_value`.
  `TurnExecutor` падает fail-fast при недоступном провайдере (repository закрывается),
  использует attention mass на `slice_tokens + query_tokens` (лимит
  `MAX_ATTENTION_TOKENS=512`), инициализирует первый real-доступ среза по attention,
  EMA капсулы — среднее slice mass, при ошибке/`None`/невалидном выводе провайдера
  пишет warning `attention_provider_fallback` и откатывается на proxy; пишет
  `TurnOutput.attention_source`/`attention_fallbacks` (и в логи `turn_completed`). CLI
  `attention status`; unit-тесты с mock transformers/torch + тесты кэша/repository/
  executor/CLI и slow skip-тест; docs EN/RU. Benchmark 1/2/3 не тронуты (proxy default).

## [1.1.0] - 2027-01-01

**Feature-релиз поверх v1.0.0.** Сохраняет все шесть фаз и пост-прототипную работу от
0.7.0 до 0.11.0 (мультиязычный `fastembed`, метаданные `embedding_model` и калибровка
outcome, `archive_transitive`, `float16` для ADPT/KVPT, opt-in Ollama) и добавляет
перечисленное ниже.

### Added

- Opt-in outcome-aware routing (#28): `Settings.outcome_aware_routing` (дефолт `False`,
  env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`). При включении `_route()` исключает
  `failed`-капсулы на всех путях (история сессии, ANN-хиты, соседи `SEMANTIC_KNN`,
  окно ANN расширяется до фильтрации) и разрешает равенство score в пользу
  `confirmed`/`inferred` против `draft`/`unknown` (затем `capsule_id`). Без числового
  boost или band-priority; `archived` никогда не маршрутизируется; дефолт `False`
  сохраняет прежнее routing и demo-числа. Обновлены docs/архитектура; новый
  `tests/unit/runtime/test_outcome_routing.py`.
- Opt-in предупреждения provenance/NSI в real-LLM-контексте (#29):
  `Settings.include_provenance_in_context` (дефолт `False`, env
  `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`). `build_llm_prompt(query,
  context=(), *, warnings=())` добавляет блок `Warnings:` перед `User:`;
  `LLMBackend.generate` получает keyword-only `warnings=()` (Ollama пробрасывает,
  `FakeLLMBackend` игнорирует, старые кастомные backend'ы без него работают при
  дефолтном `False`). Executor собирает предупреждения для routed-капсул только при
  включённом флаге: dangling provenance (archived/missing источник), NSI
  rename/merge/split/deprecated/fallback/ошибка резолва, `content_status=stale/archived`,
  `outcome=failed`. Предупреждения валидируются, экранируются от переводов строк и
  управляющих символов, дедуплицируются, сортируются, ограничены по длине/количеству;
  без warnings промпт байт-в-байт прежний. Обновлены docs/архитектура; тесты в
  `test_llm.py`, `test_llm_ollama.py`, `test_provenance_warnings.py`.
- Усиленный перепрогон Benchmark 2 (v1.1.0): 21/21 детерминированная системная проверка
  (добавлена `outcome_04_routing_enabled` для #28); 60 multi-session задач (10 сессий ×
  3 заметки; исходные 8 задач сохранены), 12 изолированных outcome-reuse задач и 12
  изолированных provenance/NSI задач, по 3 повтора при `temperature=0.3` без
  `llm_seed`; ablations `B`/`C_full`/`C_no_outcome`/`C_no_provenance`; парные cluster
  bootstrap 95% CI (10 000 ресемплов, фиксированный seed) и min/max по повторам.
  Результаты: multi-session B 176/180 vs `C_full` 176/180 (97,8%, разница 0,0 п.п.,
  95% CI −1,7…+1,7 п.п.); outcome `C_full` 36/36 (100%) vs B 0/36 и `C_no_outcome` 0/36;
  provenance/NSI `C_full` 15/36 (41,7%) vs B 0/36 (0%) и `C_no_provenance` 4/36 (11,1%),
  `C_full` − `C_no_provenance` +30,6 п.п. (95% CI +8,3…+55,6 п.п.). Prefetch/GC
  задокументированы как неприменимые к LLM-ablations (покрыты системными проверками).
  Обновлены `docs/BENCHMARK2.md` / `.ru.md` и `docs/BENCHMARK2_RESULTS_1.5B.json`
  (сохранён headline предыдущего v1.0.0), README и ссылки в docs Benchmark 1; версия
  поднята до `1.1.0`. Отрицательные/низкие результаты и ограничения описаны честно.
- Опциональный `bfloat16` для ADPT и KVPT (#19): двухбайтовые little-endian
  значения, прямое округление binary64 к ближайшему с выбором чётного,
  проверка переполнения, выбор через CLI/Settings и соответствующий учёт
  размера в KV prefetch. Байты float32/float16, дефолты, хеши сырых данных
  для прежних типов и версия форматов 1 не меняются; новых зависимостей нет.
- Benchmark 2 (`benchmarks2/`, issue #25): 20 детерминированных системных проверок
  provenance/dangling/cascade, GC/lifecycle, NSI merge/rename/split/fallback и outcome
  tracking/фильтра prefetch, плюс 8 multi-session LLM-задач, сравнивающих B (общий
  накопительный RAG-индекс) и C (Capsule Memory через сессии). Mock-тесты в обычном CI
  и slow smoke с Ollama/fastembed; `benchmarks2/results/` в `.gitignore`.
- `docs/BENCHMARK2.md` / `.ru.md` и `docs/BENCHMARK2_RESULTS_1.5B.json`: 20/20 системных
  проверок проходят; multi-session LLM — 8/8 у B и C (прирост C над B не измерен);
  найденные тогда gap'ы #28/#29 реализованы в 1.1.0, а усиленный перепрогон ниже
  заменяет первоначальный отчёт.
- Harness `benchmarks/` A/B/C (issue #22): 20 автоматических самодостаточных задач
  (7 coding, 7 QA, 6 multi-step) + 2 опциональные human-задачи; CLI `benchmarks/run.py` с
  `--config A|B|C`, `--tasks-file`, `--model`, `--out`, `--seed`; A — усечение до последних
  220 слов, B — fastembed chunk RAG (400/80 символов, top-3), C — Capsule Memory
  `TurnExecutor` с fastembed-текстовым retrieval и генерацией через Ollama; mock-тесты
  harness в обычном CI и slow smoke-тест с реальной моделью; `benchmarks/results/` в
  `.gitignore`.
- `docs/BENCHMARK.md` / `docs/BENCHMARK.ru.md` с методологией, результатами на 1.5B,
  ограничениями и сырым артефактом `docs/BENCHMARK_RESULTS_1.5B.json`. Первый прогон на 20
  задачах не показал прироста C над B (B 20/20, C 19/20) — это отражено честно.
- `pyproject.toml`: `pythonpath = ["."]` для pytest, чтобы пакет `benchmarks` был доступен
  в CI; lint в CI теперь включает `benchmarks`.
- Опциональный in-process GGUF backend `llama_cpp` (#20):
  `Settings.llm_backend="llama_cpp"`, `llm_model_path` (путь к GGUF),
  `llm_n_gpu_layers` (дефолт 0, ge=-1), ленивый импорт `llama-cpp-python` через
  опциональный extra `llama-cpp` (`uv sync --extra llama-cpp`; обязательной зависимости
  нет), `LlamaCppBackend` в `runtime/llm_llama_cpp.py`, `check_available()`/`generate()`
  с общим промптом + warnings и понятными подсказками `LLMUnavailableError`; дефолт
  `llm_backend="fake"` не изменён; mock + slow smoke-тесты; обновлены README EN/RU,
  ARCHITECTURE TODO и CONTRIBUTING; файловая persistence нативного состояния
  (`state_save_file`/`state_load_file`) отложена в #38 (in-memory
  `save_state`/`load_state` удалены как неиспользуемые).
- OpenAI-совместимый Chat Completions backend OpenCode Go (`llm_backend="opencode_go"`):
  `OpenAICompatBackend` использует только stdlib `urllib`, читает `OPENCODE_API_KEY` из
  окружения во время запроса (никогда не хранит/не логирует/не коммитит), проверяет
  доступность через `GET /v1/models` и генерирует через
  `POST /openai/v1/chat/completions` с `build_llm_prompt` (включая `Warnings:`),
  разделённым на system/user сообщения, стабильным заголовком `x-opencode-session` и
  явным `User-Agent`. Понятные `LLMUnavailableError` для отсутствующего ключа,
  401/403, 429, 404/model-not-found, timeout, ошибок соединения, битого JSON и пустых
  ответов. Новая настройка `llm_opencode_base_url` (дефолт
  `https://opencode.ai/inference/go`; существующий дефолт `llm_base_url` для Ollama не
  меняется), `llm_backend="opencode_go"` поддерживается, дефолт `llm_backend="fake"`
  сохранён; подключено в `create_llm_backend`. Harness Benchmark 2 получает
  `--llm-backend opencode_go|ollama`, `--llm-opencode-base-url`, `--llm-multi-limit` и
  `--llm-multi-repeats` (записываются в metadata для reduced-прогонов). Mock
  HTTP-тесты; новых зависимостей нет.
- Расширенное доказательство Benchmark 2 (v1.1.0, только docs/benchmark; версия не
  бампается): **7B full** `qwen2.5:7b-instruct` (Ollama Q4_K_M, 100% GPU, preflight/warm
  2,28 с, 21/21 системная проверка; 60×3 + 12×3 + 12×3): multi-session B и `C_full` по
  180/180 (100%; разница 0,0 п.п.), outcome `C_full` 36/36 vs B/`C_no_outcome` 0/36,
  provenance/NSI `C_full` 16/36 (44,4%; NSI 83,3%, provenance 5,6%) vs B 2/36 и
  `C_no_provenance` 1/36 (`C_full` − `C_no_provenance` +41,7 п.п., CI +16,7…+66,7).
  **OpenCode Go reduced** `deepseek-v4.1-flash` (30 multi × 2 + 12×3 + 12×3;
  `max_tokens=1024` из-за reasoning-токенов; 827 с; без 429): multi 60/60 vs 60/60,
  outcome `C_full` 36/36 vs B 1/36 (substring-артефакт)/`C_no_outcome` 0/36,
  provenance/NSI `C_full` 18/36 (50,0%; NSI 83,3%, provenance 16,7%) vs
  B/`C_no_provenance` 0/36 (`C_full` − `C_no_provenance` +50,0 п.п., CI +25,0…+75,0).
  Добавлена опция harness `--llm-max-tokens`; обновлены `docs/BENCHMARK2.md`/`.ru.md`
  (секции 7B и OpenCode Go, кросс-модельная сводка); новые санитизированные артефакты
  `docs/BENCHMARK2_RESULTS_7B.json` и `docs/BENCHMARK2_RESULTS_GO.json` (без API-ключа);
  frontier OpenAI/Anthropic API остаются `not measured (no API key/budget provided)`.
  `docs/BENCHMARK2_RESULTS_1.5B.json` и Benchmark 1 не тронуты.

### Changed

- README EN/RU ссылаются на бенчмарк; таблица `TODO(Post-prototype)` больше не содержит
  реализованный пункт benchmark; таблица good-first-issues в CONTRIBUTING убирает #22 после
  его закрытия PR бенчмарка; актуальная команда lint включает `benchmarks`.
- Docs: уточнены границы Benchmark 1 («Что этот бенчмарк не измеряет») и добавлена
  ссылка на follow-up #25 (Benchmark 2: различающие возможности); обновлены
  CONTRIBUTING/ARCHITECTURE.
- Документация Benchmark 1 теперь ссылается на реализованный Benchmark 2; временные
  строки `TODO(Post-prototype)` для найденных gap'ов (#28, #29) удалены после реализации
  обеих возможностей; CONTRIBUTING убирает #25; lint в CI включает `benchmarks2`.
- Свежесть документации для v1.1.0: `docs/PUBLISHING.md` (метаданные/About `v1.1.0`,
  1244 тестов / 96,91% / 64 файла, 4 LLM-бэкенда, Benchmark 2 1.5B/7B/OpenCode Go,
  честные оговорки), описание About на GitHub; открытый issue #33 (`llm_seed`) добавлен
  в таблицу `TODO(Post-prototype)` ARCHITECTURE и в CONTRIBUTING (метка `help wanted`);
  README EN/RU называют `outcome_aware_routing` и `include_provenance_in_context`;
  обновлены docstring/help, описание маркера `slow` и устаревшие комментарии Phase 5/
  embedding. Поведение кода не меняется; версия остаётся `1.1.0`.
- Оформлен GitHub Release `v1.1.0` с `docs/RELEASE_NOTES_1.1.0.md` (EN + RU) и
  обновлённым `docs/PUBLISHING.md` (Latest GitHub Release `v1.1.0`); тег `v1.1.0`
  указывает на этот релизный коммит.

### Security

- `.env` и `.env.*` игнорируются git, добавлен `.env.example` только с плейсхолдерами;
  README/CONTRIBUTING (EN/RU) описывают копирование `.env.example` в `.env` для локальных
  ключей, например `OPENCODE_API_KEY`.

## [1.0.0] - 2026-12-31

**Прототип закрыт.** Capsule Memory v1.0.0 — финальный релиз референсного прототипа:
включены все шесть фаз и пост-прототипная работа от 0.7.0 до 0.11.0, все issues прототипа
(#2, #3, #5 и более ранние) закрыты. Это референсная реализация, а не production-
развёртывание; API может измениться в Post-prototype работе.

### Included since v0.6.0

- **0.7.0** — настройка мультиязычной модели fastembed (`MULTILINGUAL_FASTEMBED_MODEL`,
  RU + EN, опциональный extra; `hash` остаётся дефолтом) и `kv delete-chunk`
  (PR #6, PR #7, issue #4).
- **0.8.0** — метаданные `embedding_model` с детектом смены same-dim модели, исключением из
  ANN и `embedding rebuild`; guard вопросов/запросов и margin-калибровка семантического
  outcome-детектора (PR #8).
- **0.9.0** — opt-in транзитивный каскад архивации
  `delete_capsule(cascade="archive_transitive")` (PR #9, issue #3).
- **0.10.0** — opt-in `float16` для артефактов ADPT и KVPT
  (`adapter_dtype`/`kv_dtype`, CLI `--dtype`) (PR #10, issue #2).
- **0.11.0** — opt-in генерация ответов реальной локальной LLM через Ollama
  (`LLMBackend`/`OllamaBackend`, CLI `llm status`/`llm generate`; дефолт остаётся
  детерминированным `FakeLLMBackend`, `llm_backend="fake"`) (PR #11, issue #5).
- Пост-прототипные обновления документации, тестов, миграций и таблицы
  `TODO(Post-prototype)` для пунктов выше.

### Release notes

- **Референсный прототип, не production.** Вклад проекта — архитектура, форматы файлов,
  инварианты и протестированная референсная реализация; API может измениться в
  Post-prototype работе.
- **Дефолтное поведение детерминировано.** `llm_backend="fake"` и `embed_backend="hash"`
  остаются дефолтами; `fastembed` — опциональный extra, Ollama — внешний opt-in сервис.
  Новых обязательных зависимостей после Фазы 2 не добавлялось.
- **Где указано fake/mock — по-прежнему mock:** реальные KV-значения (слои KVPT генерируются
  SHAKE-256), реальное внимание для `attention_ema`, реальное обучение/веса/композиция
  LoRA и реальный токенизатор для чанков/ANN (токены капсул/чанков остаются hash).
  Другие real-LLM бэкенды (`llama.cpp`/`transformers`) не включены.
- **Breaking-изменений относительно 0.11.0 нет:** v1.0.0 — веха релиза.
- **Проверки:** `ruff check src tests scripts`, `mypy --strict src` (61 исходный файл),
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` (1142 passed, 1 skipped,
  9 slow deselected, покрытие 96.77% branch coverage), demo exit 0 с
  `confirmed=4, inferred=1, unknown=1, failed=2, draft=1`, quickstart exit 0. Slow-тесты
  реальных моделей исключены из CI; Ollama-тесты пропускаются с понятной причиной, если
  сервер/модель недоступны.
- **Что не измерялось:** A/B/C-бенчмарк и заявления о производительности в v1.0.0 не
  включены; бенчмарк — отдельная задача Post-prototype.
- Полные release notes: `docs/RELEASE_NOTES_1.0.0.md`.

### Metadata

- Версия пакета поднята до `1.0.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); статус в README/ARCHITECTURE и `docs/PUBLISHING.md` обновлены к релизу.

## [0.11.0] - 2026-12-31

Closes #5: opt-in генерация ответов реальной локальной LLM через Ollama, дефолт остаётся детерминированным fake.

### Added

- `LLMBackend` Protocol, `LLMUnavailableError` и `FakeLLMBackend` в `core/llm.py`
  (`backend_name`, `model_name`, `is_available()`, `check_available()`, `generate(query, *,
  context=(), context_tokens=())`). `FakeEncoder.generate` теперь делегирует в общий
  `fake_generate`; дефолтные ответы, demo-числа и байты META капсул не изменились.
- `OllamaBackend` (`runtime/llm_ollama.py`, только stdlib `urllib.request`, без новых
  обязательных зависимостей): non-streaming `POST /api/generate` с `model`, prompt из истории
  и текста найденных капсул, `stream: false`, options `temperature`/`num_predict`/`num_ctx`;
  проверка доступности `GET /api/tags` (сервер доступен и модель есть; поддерживается
  неявный `:latest`). Ошибки connection/timeout/HTTP/битый JSON/пустой ответ/нет модели
  поднимают `LLMUnavailableError` с моделью/URL и подсказками `ollama serve` /
  `ollama pull <model>`; тихого fallback на fake нет. Фабрика
  `runtime/llm.py::create_llm_backend(settings)`.
- Настройки (opt-in; существующие дефолты не меняются): `llm_backend` (дефолт `"fake"` |
  `"ollama"`), `llm_model="qwen2.5:1.5b-instruct"`, `llm_base_url="http://localhost:11434"`,
  `llm_n_ctx=4096`, `llm_max_tokens=512`, `llm_temperature=0.0` (0–2),
  `llm_timeout_seconds=60.0`; валидация и env-override через `CAPSULE_MEMORY_*`.
- Интеграция `TurnExecutor(..., llm_backend=None)`: дефолт `FakeLLMBackend`; real-бэкенды
  проходят fail-fast `check_available()` в конструкторе (repository закрывается при ошибке),
  ошибки `generate` пробрасываются без fake-fallback. Real-бэкенд получает человекочитаемый
  контекст (история + `payload.answer`/`query`/summary найденных капсул) и hash
  `context_tokens`; `answer_tokens = FakeEncoder.encode(answer)` остаются hash; токены
  капсул/чанков, chunk ANN и срезы не меняются. Опциональный `Capsule/CapsuleMeta.llm_model`
  (ключ msgpack пишется только при non-None; старые капсулы декодируют `None`; SQLite-миграции
  нет), `TraceEvent(kind="llm_generated")` только для real-backend,
  `TurnOutput.llm_backend` (дефолт `"fake"`) / `TurnOutput.llm_model` (дефолт `None`) и поля
  `llm_backend`/`llm_model` в логах `turn_completed` / `capsule_created`.
- CLI `llm status [--data-dir DIR]` (доступность backend/model/base_url; недоступно →
  `error:` с подсказкой и exit 1, без traceback) и `llm generate TEXT [--data-dir DIR]`
  (прямой smoke backend'а, работает и с fake).
- Тесты: `test_llm.py` (Protocol/FakeLLMBackend == FakeEncoder.generate, prompt builder,
  фабрика), `test_llm_ollama.py` (запрос/options, `/api/tags`, ошибки connection/timeout/
  HTTP/битый JSON/пустой ответ и подсказки, дефолтный urllib transport, валидация
  конструктора), `test_llm_meta.py` (`llm_model` round-trip/старые meta/неверные типы и
  hardcoded байт-в-байт регрессия fake-капсулы), `test_executor_llm.py` (fake-регрессия/
  trace/мета, mock real backend: ответ/trace/мета/hash-токены/контекст, fail-fast +
  закрытие repository, без fallback), `test_llm_cli.py` (`llm status`/`llm generate`, env,
  ошибки, help), тесты валидации/env Settings, slow Ollama-тесты в
  `tests/integration/test_llm_slow.py` (skip с понятной причиной, если Ollama/модель
  недоступны); описание маркера `slow` обновлено.
- Документация EN + RU: раздел README «Реальная локальная LLM (Ollama)» (установка,
  `ollama pull`, настройки, рекомендации для 8 ГБ VRAM, что остаётся fake, slow-тесты),
  раздел ARCHITECTURE `LLMBackend`/`OllamaBackend`, обновления pipeline/конструктора/
  настроек/CLI/тестов и TODO-таблицы (остающиеся real KV, attention, обучение LoRA, другие
  бэкенды, tokenizer для чанков), удалена строка good-first-issue из CONTRIBUTING и
  обновлены инструкции slow-тестов.

### Changed

- Версия пакета поднята до `0.11.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); статус-метрики README обновлены по фактическому прогону (1142 non-slow passed,
  1 skipped, 9 slow deselected, покрытие 96.77%).
- Breaking-изменений нет: `llm_backend="fake"` остаётся дефолтом, существующие настройки/
  demo-числа/байты fake-капсул/trace не изменились; KVPT, `attention_ema`, веса LoRA и hash
  токены чанков не затронуты. Бэкенды `llama_cpp`/`transformers` не включены.

## [0.10.0] - 2026-12-31

Closes #2: опциональный `float16` для артефактов адаптеров (ADPT) и KV-чекпоинтов (KVPT).

### Added

- `AdapterDtype.FLOAT16` и `KvCheckpointDtype.FLOAT16` (`"float16"`; IEEE 754 binary16,
  little-endian через `struct` `'e'`, упаковка/распаковка блоками по 2048 элементов).
  Дефолт остаётся `float32`; неподдерживаемые значения (`bfloat16`, `int8`, `float64`, пустая
  строка, ...) дают `ValueError` (декодирование меты оборачивает в `CorruptDataError`).
  `bfloat16` — `TODO(Post-prototype)`.
- Генерация fake-значений квантует в целевой dtype: `generate_lora_matrices` и
  `generate_fake_kv_layer` (новый keyword `dtype`) дают binary16-точные значения для
  float16; явные матрицы/слои коэрцируются в dtype модели; конечные значения вне диапазона
  float16 дают `ValueError` (без clamp). Seed SHAKE для KV не включает `dtype`, поэтому
  float32-значения байт-в-байт прежние.
- Версия формата ADPT/KVPT остаётся 1: `dtype` хранится в META; `uncompressed_len` в
  `CHUNK_TABLE` — `elements * 4` (float32) или `elements * 2` (float16); CRC32 по-прежнему
  покрывает сжатый фрейм. Частичное чтение `read_chunk`/`read_layer` возвращает/распаковывает
  целевой dtype (ширина сырых байт соответствует dtype).
- JSON `content_hash` уже включал `dtype`; теперь хешируются сырые упакованные байты в
  целевом dtype. `read_all()` сверяет `content_hash` с сырыми распакованными байтами
  чанков/слоёв **до** распаковки в матрицы (расхождение/повреждение сырых байт →
  `CorruptDataError`; частичное чтение других фреймов работает). Float32-артефакты и
  content_hash не изменились.
- `Settings.adapter_dtype` / `Settings.kv_dtype` принимают `"float32"` / `"float16"`
  (дефолты остаются `float32`; env override `CAPSULE_MEMORY_ADAPTER_DTYPE` /
  `CAPSULE_MEMORY_KV_DTYPE` работает; Pydantic отклоняет неподдерживаемые значения).
- `AdapterBank.create(..., dtype=None)` / `KvCheckpointBank.create(..., dtype=None)`:
  `None` использует дефолт из Settings, явные `float32`/`float16` переопределяют; валидация
  до записи (невалидный dtype не оставляет артефакт/строку/ссылку). `AdapterBank` проверяет
  `default_dtype` в конструкторе; `adapters.dtype` хранит `"float32"`/`"float16"`
  (защитная валидация в `SqliteStore.insert_adapter`; миграции нет; dtype KV только в мете
  `.kvpt`).
- CLI: опциональный `--dtype float32|float16` у `adapter create` и `kv create` (дефолт из
  Settings; неверное значение отклоняется Typer-enum с кодом 2); вывод `adapter create`
  заканчивается `dtype=...`; `adapter show` и `kv show`/`kv create` печатают `dtype`
  (существующие дефолты не меняются).
- `cache.prefetch_cache.estimate_prefetched_size` учитывает dtype для KV-чекпоинтов
  (2 B/элемент для float16, 4 B для float32 + 256 B метаданных); float32/demo-числа не
  изменились.
- Тесты: float16-генерация/коэрцирование/переполнение/хеш/pack-unpack и hardcoded
  float32-регрессии content_hash в `test_adapter_core.py`/`test_kv_core.py`;
  round-trip writer/reader, ширины `uncompressed_len`, частичное чтение, CRC и raw-hash до
  распаковки в `test_adapter_format.py`/`test_kv_format.py`; Hypothesis-стратегии рисуют оба
  dtype; банки/индекс (round-trip/валидация float16), CLI (`--dtype float16`, show,
  невалидный enum → exit 2, env-дефолт), размер `PrefetchCache` и валидация/override
  Settings.
- Документация EN + RU: раздел README «Компактные артефакты (float16)»; ARCHITECTURE
  (ADPT/KVPT, домен, банки, CLI, PrefetchCache, Settings, тесты); строка
  `TODO(Post-prototype)` теперь только для `bfloat16`; из CONTRIBUTING удалена задача про
  float16.

### Changed

- Версия пакета поднята до `0.10.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); статус-метрики README обновлены по фактическому прогону (1081 non-slow passed,
  1 skipped, 7 slow deselected, покрытие 96.76%).
- Breaking-изменений нет: дефолт `float32`, версии форматов ADPT/KVPT остаются 1, старые
  float32-артефакты читаются и байт-в-байт совместимы; demo-числа не изменились.

## [0.9.0] - 2026-12-31

Closes #3: opt-in транзитивный каскад архивации для `delete_capsule`.

### Added

- Новый явный режим каскада `cascade="archive_transitive"` в `CascadeMode`/`CASCADE_MODES`
  (`index/repository.py`) и CLI `CascadeChoice.ARCHIVE_TRANSITIVE` (`cli/gc.py`): архивирует
  все достижимые `active`/`stale` `PROVENANCE`-зависимые на любой глубине в той же
  транзакции, что и удаление цели (`updated_at = now`), затем удаляет цель. Обход по
  обратным рёбрам продолжается через уже `archived`-узлы без их изменения (статус и
  `updated_at` не трогаются); циклы обрываются `seen`-множеством. Режим не блокирует и
  никогда не бросает `GcTransitionError`; отсутствующая цель → `CapsuleNotFoundError` (GC)
  / `False` (репозиторий).
- GC возвращает все реально архивированные id (отсортированы), логирует
  `gc_cascade_archive` с `cascade="archive_transitive"`, полным списком `archived_ids` и
  `count` (только если список непуст), логирует `gc_capsule_deleted` и инвалидирует
  `PrefetchCache` для цели и всех достижимых зависимых (любого статуса, включая
  `archived`-узлы на пути).
- `keep_provenance_sources` сохраняет смысл: он только сохраняет входящие dangling
  `PROVENANCE`-рёбра от перечисленных id; для `archive_transitive` в keep также входят
  все достижимые уже архивные или архивируемые каскадом зависимые. Явные id никогда не
  освобождают достижимый `active`/`stale`-зависимый от архивации.
- CLI `gc delete-capsule <id> --cascade archive_transitive` печатает
  `cascade archive_transitive: archived N transitive dependent(s): ...` или
  `cascade archive_transitive: no transitive dependents archived`; вывод существующих
  `dangling`/`archive`/`strict` не меняется.
- Тесты: `tests/unit/index/test_index_archive_transitive.py` (цепочка всех active,
  archived на пути не тронут с прежним `updated_at`, active над archived, ветвление +
  stale, цикл, нет зависимых, отсутствующая цель, неизвестный cascade,
  `keep_provenance_sources`, регрессия `dangling`/`archive`/`strict`, откат транзакции при
  сбое удаления), `tests/unit/gc/test_gc_archive_transitive.py` (цепочка, archived на пути,
  active над archived, ветвление, цикл, нет зависимых / только archived, отсутствующая
  цель, аудит `gc_cascade_archive` с полным списком, инвалидация `PrefetchCache` цели и
  всех достижимых, `keep_provenance_sources`), CLI-тест для `--cascade archive_transitive`
  и help.
- Документация EN + RU: раздел GC/каскадов в ARCHITECTURE (семантика режима, обход через
  archived, `keep_provenance_sources`, порядок транзакции, аудит/кэш), удалена строка про
  транзитивную архивацию из таблицы `TODO(Post-prototype)` и обновлены разделы
  TODO/тестов/CLI; README (упоминания GC, статус-метрики, версия); CONTRIBUTING (удалена
  задача про транзитивный каскад). Новых зависимостей и изменений `Settings` нет.

### Changed

- Версия пакета поднята до `0.9.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); статус-метрики README обновлены по фактическому прогону (1047 non-slow passed,
  1 skipped, 7 slow deselected, покрытие 96.73%).
- Breaking-изменений нет: `dangling`, `archive` и `strict` сохраняют прежнее поведение;
  основные числа демо не изменились.

## [0.8.0] - 2026-12-30

Follow-up релиз по итогам проверки реальной мультиязычной модели в #4: метаданные модели
эмбеддингов (смена модели с той же размерностью) и калибровка outcome-детектора.

### Added

- Метаданные эмбеддингов `embedding_model TEXT` (nullable) в `capsules`, `chunks` и
  `adapters`; идемпотентная миграция SQLite с 0.7.0 добавляет колонки (у существующих строк
  `NULL` = модель неизвестна). `Embedder.model_name` — `"hash"` для `HashEmbedder` и
  настроенный id модели для `FastEmbedder`; капсулы/адаптеры пишут `embedder.model_name`,
  чанки всегда пишут `"hash"` даже при `embed_backend="fastembed"`.
- Startup-warning'и `capsule_embeddings_model_mismatch`, `chunk_embeddings_model_mismatch`,
  `adapter_embeddings_model_mismatch` (`count`, `expected`, `hint`) и флаг
  `adapter_embeddings_need_rebuild`; `capsule_embeddings_need_rebuild` /
  `chunk_embeddings_need_rebuild` теперь покрывают dim mismatch, model mismatch и NULL-модель
  при не-NULL эмбеддинге. Старые/чужие векторы исключаются из in-memory ANN
  (`ann_vectors_skipped`) до rebuild.
- `rebuild_embeddings` выбирает строки с `embedding IS NULL`, неверной размерностью,
  `embedding_model IS NULL` или `embedding_model != expected`, и заполняет `embedding_model`
  для всех пересчитанных капсул/чанков/адаптеров. Адаптеры сохраняют авто-heal Фазы 5 для
  NULL/dim mismatch; same-dim model mismatch даёт warning и чинится только
  `embedding rebuild --adapters-only`.
- Guard outcome-детектора `looks_like_question_or_request`: `?`/`？` или RU/EN
  вопросительные слова и императивы запросов (`QUESTION_START_WORDS`, плюс префиксы
  `можно ли` / `есть ли`) срабатывают после heuristic и до семантики; guard возвращает
  `(None, None)` без эмбеддинга запроса.
- Margin-based семантическое решение: `OutcomeAnchors.min_margin` (дефолт 0.05, валидация
  `>= 0`), `Settings.outcome_semantic_min_margin`, YAML `min_margin` (YAML приоритетнее
  Settings) и `load_outcome_anchors(..., default_min_margin=...)`; победившая сторона должна
  достичь `min_score` и опережать другую на `min_margin`, иначе `None`.
- Тесты: `test_embedding_metadata.py` (миграция с 0.7.0, NULL-model warning'и, смена
  fake-модели A/B с тем же dim, hash→fastembed, чанки остаются `"hash"`, исключение из ANN
  и rebuild, валидация store); CLI-тест rebuild проверяет `embedding_model`; guard/margin/
  YAML-тесты outcome-детектора; slow-тест двух реальных 384-мерных моделей fastembed;
  обновлённый slow-тест мультиязычного outcome и smoke-проверки (11).

### Changed

- **Breaking (семантическое поведение):** `OutcomeDetector` больше не трактует близкие
  конфликты как `failed`/`confirmed` — при дефолтном `min_margin=0.05` они возвращают
  `None`; negative побеждает точное равенство только при `min_margin == 0`. Вопросы/запросы
  больше не оцениваются семантически (heuristic по-прежнему первый и не менялся). Причина:
  ложный outcome хуже пропуска, т.к. outcome влияет на prefetch и метаданные капсулы;
  дефолт `min_score=0.55` и heuristic-ключи не менялись.
- **Изменение поведения для мигрированных/старых БД:** legacy-строки
  (`embedding_model IS NULL`) и векторы другой модели исключаются из ANN до
  `embedding rebuild`, который заполняет метаданные/векторы; ранее same-dim векторы
  оставались доступными для поиска сразу. Миграционный тест Фазы 4 → 5 и тест миграции
  Фазы 1 с отсутствующим файлом теперь проверяют warning/исключение до rebuild и поиск
  после rebuild.
- Версия пакета поднята до `0.8.0` (`pyproject.toml`, `capsule_memory.__version__`,
  `uv.lock`); статус-метрики README обновлены по фактическому прогону (1028 non-slow passed,
  1 skipped, 7 slow deselected, покрытие 96.70%).
- Документация EN + RU: README (метаданные эмбеддингов/детект same-dim, guard/margin,
  статус), ARCHITECTURE (миграция/метаданные, исключение из ANN, outcome-детектор
  heuristic → guard → margin, TODO-таблица, тестирование), версия в CONTRIBUTING;
  smoke-скрипт обновлён до 11 проверок.

### Fixed

- Смена модели с той же размерностью (например, 384-мерные `BAAI/bge-small-en-v1.5` ↔
  `paraphrase-multilingual-MiniLM-L12-v2`) детектится по метаданным `embedding_model` и
  даёт warning/need_rebuild вместо тихого сохранения старых векторов.
- Ложные срабатывания outcome на реальной модели на вопросах/коротких запросах («как
  сварить борщ», «как дела?», «расскажи о погоде» и т.п.) подавляются guard'ом; близкие
  семантические сигналы больше не дают ложный outcome.
- Типизация `FastEmbedder` при установленном extra `fastembed` больше не даёт лишний
  `type: ignore` (`import-not-found, unused-ignore`).

## [0.7.0] - 2026-12-30

Минорный пост-прототипный релиз: поддержка мультиязычной модели fastembed (issue #4) и
удаление KV-чекпоинта одного чанка (PR #6).

### Added

- Рекомендуемая настройка мультиязычной модели fastembed `MULTILINGUAL_FASTEMBED_MODEL =
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"` (проверено по fastembed
  0.10.0: 384 размерности, ONNX ~0.22 ГБ, ~50 языков, обрезка 128 токенов, Apache-2.0, без
  префиксов). Дефолтные `embed_backend="hash"` и `BAAI/bge-small-en-v1.5` не меняются; чанки
  и срезы остаются в hash-пространстве.
- `FastEmbedder` оборачивает ошибки загрузки модели (неподдерживаемая модель, ошибка
  скачивания, сбой probe) в `EmbedderUnavailableError` с именем модели, причиной и
  подсказками (сеть/кэш, `fastembed.TextEmbedding.list_supported_models()`,
  `uv sync --extra fastembed`).
- Real-model тесты помечены `pytest.mark.slow`: консистентность dim RU/EN и относительный
  cross-lingual cosine для мультиязычной модели, проверка мультиязычного outcome-детектора и
  существующие проверки реального пакета. Базовый CI запускает `pytest -m "not slow"`; ручной
  запуск — `make test-slow` или `uv run pytest -m slow` после `uv sync --extra fastembed`.
- `scripts/check_multilingual_fastembed.py`: отдельный ручной smoke-скрипт (имя модели, dim,
  cosine RU/EN, outcome anchors, понятные ошибки).
- Регрессионный CLI-тест `embedding rebuild`, где текстовое пространство (`embedder.dim=6`)
  отличается от hash-пространства (`embedding_dim=12`), для `--capsules-only`,
  `--chunks-only`, `--adapters-only`, включая проверку ANN после rebuild.
- Документация (EN + RU): раздел про мультиязычные эмбеддинги в `README.md` /
  `README.ru.md`; обновлены `docs/ARCHITECTURE.md` / `docs/ARCHITECTURE.ru.md` (текстовое и
  hash-пространства, скачивание при первом запуске, CPU по умолчанию, проверенный список
  моделей, оговорка про одинаковый dim, `TODO(Post-prototype)` о хранении имени модели в
  метаданных эмбеддингов); обновлены `CONTRIBUTING.md` / `CONTRIBUTING.ru.md` и статус-метрики.
- CLI `kv delete-chunk <capsule_id|prefix> <chunk_id>`: удаляет KV-чекпоинт одного чанка
  (ссылку в индексе + `.kvpt`-файл), не затрагивая остальные чекпоинты капсулы
  ([#6](https://github.com/AL0R0T0M/capsule-memory/pull/6)). Строка `TODO(Post-prototype)`
  для этой команды удалена из `docs/ARCHITECTURE.md` и `docs/ARCHITECTURE.ru.md`;
  формулировки docstring/help модуля уточнены в том же релизном цикле.

### Changed

- Версия пакета поднята до `0.7.0` (`pyproject.toml`, `capsule_memory.__version__`).
- Зарегистрирован pytest-маркер `slow`; шаг Test в CI запускает
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80`; в `Makefile` добавлена
  цель `test-slow`.

## [0.6.0] - 2026-12-28

Финальный релиз прототипа (Фаза 6). Прототип закрыт.

### Added

- Транзитивный обход `PROVENANCE`: `provenance_dependents(capsule_id, *, recursive=False)`
  и `provenance_dependents_transitive(capsule_id)` (итеративный DFS с защитой от циклов).
- Транзитивный режим `strict` в репозитории и GC: `delete_capsule(cascade="strict")`
  проверяет всех достижимых зависимых на любой глубине, блокирует только `active`/`stale`
  и логирует `gc_delete_strict_blocked`. `dangling`/`archive` остаются прямыми.
- Обслуживание эмбеддингов: стартовые warning'и `capsule_embeddings_dim_mismatch` /
  `chunk_embeddings_dim_mismatch` с подсказками и флагами
  `capsule_embeddings_need_rebuild` / `chunk_embeddings_need_rebuild` (без авто-пересчёта
  капсул/чанков; адаптеры по-прежнему авто-лечатся при открытии).
- `EmbeddingRebuildReport` и `SqliteIndexRepository.rebuild_embeddings(...)`: пересчёт
  NULL/неверной длины BLOB (капсулы/адаптеры в текстовом пространстве, чанки в hash-
  пространстве из токенов `.capsule`), одна транзакция SQLite, перестройка ANN, строгий
  no-op на повторе.
- CLI `embedding rebuild [--capsules-only | --chunks-only | --adapters-only | --all]` с
  взаимоисключающими флагами (дефолт `--all`), счётчиками пропусков и явным выводом no-op.
- `runtime/outcome_detector.py`: `OutcomeAnchors`, `OutcomeDetector` (сначала heuristic,
  затем anchor-based cosine fallback; negative важнее при конфликте/равенстве;
  `detect_with_source` / `last_source`), `load_outcome_anchors` (`min_score` из YAML
  приоритетнее Settings, битый YAML — fail fast с `ValueError`).
- `config/outcome_anchors.yaml` (позитивные/негативные якоря, `min_score: 0.55`);
  `Settings.outcome_anchors_path`, `Settings.outcome_semantic_min_score`.
- `OutcomeTracker(outcome_detector=...)`, `last_signal_source` и
  `turn_completed.outcome_signal_source` (`heuristic` / `semantic` / `None`); отсутствие
  файла якорей логирует `outcome_anchors_unavailable` и оставляет heuristic-only поведение.
- Изолированные блоки демо Фазы 6 после основной сводки: outcome-детектор, транзитивная
  цепочка `T0 <- T1 <- T2`, embedding rebuild на мини-БД (`embedding_dim` 32 -> 64).
- Публикационная обёртка: MIT `LICENSE`, Contributor Covenant 2.1 `CODE_OF_CONDUCT.md`,
  двуязычные README / ARCHITECTURE / PHASES / CHANGELOG / CONTRIBUTING, `docs/DETAILED.md`,
  `docs/PUBLISHING.md`, `.github/workflows/ci.yml`, шаблоны issue/PR,
  `examples/quickstart.py` и его двуязычный README.

### Changed

- **Breaking:** `strict` теперь блокирует только достижимых `active`/`stale` зависимых;
  archived достижимые зависимые не блокеры (цепочка целиком из archived проходит). Фаза 5
  блокировала любой прямой существующий зависимый, включая archived. Это выравнивает
  `strict` с dangling provenance.
- Все TODO с номером фазы заменены на `TODO(Post-prototype)`; документ архитектуры теперь
  содержит сводную таблицу `TODO(Post-prototype)` с обоснованиями.
- Версия поднята до `0.6.0`.

### Fixed

- Дополнительных багфиксов в этом релизе нет; документация теперь явно фиксирует решения и
  ограничения Фаз 5/6 (включая оговорку о недетектируемой смене backend с той же
  размерностью и о невосстановимых чанках без `.capsule`-файла).

## [0.5.0] - TBD

Релиз Фазы 5: эмбеддинги, семантический роутинг адаптеров, каскады.

### Added

- `Embedder` Protocol в `core/embedding.py`: `HashEmbedder` (дефолт) и опциональный
  `FastEmbedder` (`uv sync --extra fastembed`, ленивый импорт, `EmbedderUnavailableError`
  с подсказкой установки, `dim` по probe, дефолт `BAAI/bge-small-en-v1.5`);
  `create_embedder`; `adapter_embedding_text(name, role)`.
- Два векторных пространства: текстовое (`embedder.dim`) для эмбеддингов капсул/адаптеров,
  запросов capsule ANN, роутинга адаптеров и семантических запросов; hash-пространство
  (`embedding_dim`) для эмбеддингов чанков и запросов выбора среза, всегда hash даже с
  `fastembed`.
- Эмбеддер во владении репозитория (`repository.embedder`, `from_settings(settings,
  embedder=None)`); `adapters.embedding BLOB` с миграцией Фазы 4 -> 5 (бэкфилл NULL и
  пересчёт при dim mismatch из сохранённых `name`/`role`, warning
  `adapter_embeddings_rebuilt`).
- Несовместимые векторы капсул/чанков пропускаются с `ann_vectors_skipped` (старые BLOB'ы
  остаются в SQLite; возврат backend'а восстанавливает поиск).
- `AdapterAnnIndex`, `AdapterHit`, `find_similar_adapters` (archived пропускаются внутри
  растущих батчей, warning `adapter_archived_skipped` с `source="semantic"`),
  `rebuild_adapter_ann`, публичный `AdapterBank.embed_adapter_text`.
- Семантический приоритет роутинга адаптеров `explicit > agent > semantic > none`,
  `AdapterRouting.scores`, `semantic_routing_no_hits` с усечённым запросом,
  `TurnOutput.routing_source` и `turn_completed.routing_source`; `embedder=None` отключает
  семантику.
- Параметры конструктора `AdapterRouter`: `embedder`, `top_k=2`, `min_score=0.5`;
  `AdapterRequest` теперь требует `text`; `TurnInput.text` — семантический запрос.
- Режимы каскада `delete_capsule`: `dangling` (дефолт), `archive` (прямые active/stale
  зависимые архивируются в той же транзакции) и `strict` (изначально любой прямой
  зависимый); `ProvenanceDependentsError`, `provenance_dependents`, GC
  `gc_cascade_archive` и инвалидация `PrefetchCache` для цели и архивированных зависимых.
- `prefetch_skip_outcomes: tuple[str, ...] = ()` с валидацией Settings (5 значений
  `Outcome`, дубликаты убираются с сохранением порядка); фильтр целей по outcome после
  archived/missing и до набора `top_k`; якоря не фильтруются; `skipped_by_outcome` в
  `prefetch_requested`.
- CLI `gc delete-capsule --cascade dangling|archive|strict` (archive печатает архивированные
  id) и `adapter list --with-scores [--query TEXT]` (семантическое ранжирование с cosine-
  оценками).
- Демо-сессия `demo-semantic` на втором `TurnExecutor` (один ход, без ротации): точное
  hash-совпадение с cosine 1.0 и честный warning о hash-семантике; fastembed-ветка с
  английским запросом; `prefetch_skip_outcomes=("failed",)` в настройках демо;
  `delete-capsule --cascade archive` на D0/D1.
- `Settings.embed_backend`, `fastembed_model`, `adapter_router_top_k`,
  `adapter_router_min_score`, `prefetch_skip_outcomes`.

### Changed

- **Breaking (позже пересмотрено в 0.6.0):** каскад `strict` блокировал любой прямой
  зависимый, включая archived.
- `FakeEncoder` принимает внедряемый `Embedder`; `embed()` делегирует текстовому
  эмбеддеру (hash по умолчанию сохраняет прежние значения), `embed_tokens()` остаётся в
  hash-пространстве; `_plan_slices` получает hash-запрос `embed_tokens(encode(text))`.
- Числа prefetch в демо изменились осознанно после `prefetch_skip_outcomes=("failed",)`:
  scheduled/completed 23 -> 20, PrefetchCache 16 hit / 5 miss (76.2%) -> 15 / 6 (71.4%),
  записей 7 -> 5, байт 330098 -> 185714.
- Опциональный extra `fastembed>=0.3` добавлен в `pyproject.toml`; новых обязательных
  зависимостей нет.

### Fixed

- Документированных пользовательских багфиксов нет; согласованность эмбеддеров/пространств
  покрыта новыми warning'ами и тестами.

## [0.4.0] - TBD

Релиз Фазы 4: KV-чекпоинты, фоновый prefetch, GC адаптеров.

### Added

- Артефакты KVPT-чекпоинтов (`kv/<capsule_id>.<chunk_id>.kvpt`, один на капсулу+чанк,
  fake-слои SHAKE-256), связь из индекса через `chunks.kv_checkpoint_path` /
  `kv_checkpoint_created_at`; формат капсулы v1 не менялся (`kv_checkpoint_ref` остаётся
  null).
- Политика KV на demand load: `PrefetchCache -> индекс + pread -> fake prefill + create`;
  флаги `kv_checkpoint_used` / `kv_checkpoint_created`; восстановление после
  потерянного/битого файла с warning'ами.
- Реальный триггерный `Prefetcher` (фоновый поток или `sync=True`) с `schedule` / `drain`
  / `close`; потокобезопасный `PrefetchCache`, ограниченный байтами; счётчики hit/miss и
  `prefetch_hit`.
- Кандидаты prefetch: `SEQ_NEXT` (1) первым, затем `SEMANTIC_KNN` top-k по весу
  >= `prefetch_min_score`; archived/missing исключаются.
- GC адаптеров: TTL в `gc run`, `mark_adapter_stale`, `archive_adapter`, `restore_adapter`;
  `AdapterArchivedError` для явных запросов archived; `adapter_archived_skipped` в агентном
  роутинге; `record_adapter_access` `stale -> active`.
- Проверяемое `gc delete-capsule`: живой `PROVENANCE` блокирует удаление; archived
  зависимые сохраняют dangling-рёбра `PROVENANCE`; KV-файлы, `.capsule`-файл и запись
  `PrefetchCache` очищаются.
- CLI `kv` (`create` / `show` / `delete`), команды `gc delete-capsule` и `gc *-adapter`.
- In-place миграция БД Фазы 3 -> 4.

### Changed

- **Breaking изменение поведения:** prefetch больше не фильтрует цели по confirmed/inferred
  outcome (поведение Фаз 1-2 удалено); draft-капсулы префетчатся по умолчанию. Archived и
  missing капсулы исключаются.
- `PrefetchCache` независим от `SliceCache`; prefetcher никогда не делает prefill и не
  трогает SQLite из рабочего потока.

### Fixed

- Документированных пользовательских багфиксов нет; пути восстановления чекпоинтов
  покрыты новыми тестами.

## [0.3.0] - TBD

Релиз Фазы 3: банк LoRA-адаптеров и агенты НСИ.

### Added

- Артефакты ADPT (заголовок 40 байт, META, CHUNK_TABLE, чанки A/B, детерминированные
  fake-матрицы LoRA, SHA-256 контент-хеш, включающий `name`).
- `AdapterBank` (create/load/delete), `AdapterCache` (простой LRU), `AdapterRouter`
  (`explicit > agent`), мета капсулы `adapter_ids` / `agent_id` + зеркальные колонки
  SQLite.
- Агенты НСИ (`entry_kind: group | agent`), рёбра `AGENT_USES`, `NsiKindMismatchError`,
  `resolve_for_assignment(expected_kind=...)`.
- `config/adapter_seed.yaml` и идемпотентный `scripts/seed_adapters.py`; CLI `adapter`
  (`create` / `list` / `show` / `delete`).
- In-place миграция БД Фазы 2 -> 3.

### Changed

- Мета капсулы добавляет `adapter_ids = ()` и `agent_id = null` с обратно совместимыми
  дефолтами; старые капсулы декодируются без адаптеров.

### Fixed

- Документированных багфиксов нет.

## [0.2.0] - TBD

Релиз Фазы 2: НСИ, GC, provenance dangling, выбор среза через chunk-ANN.

### Added

- Append-only версии словаря НСИ (полный снимок на версию), цепочки редиректов (`merge`,
  `split`, `deprecate`), резолвер с fallback на `misc`, `config/nsi_seed.yaml` и
  идемпотентный `scripts/seed_nsi.py`.
- Рёбра `IN_GROUP` и `nsi_version = current` у капсул; миграции с Фазы 1.
- GC `content_status`: TTL `active -> stale`, явные `archive` / `restore` / `mark_stale`,
  `stale -> active` при обращении; аудит-логи.
- Рёбра `PROVENANCE` с dangling-статусом, вычисляемым на лету (archived или
  отсутствующий источник); `dangling_provenance`, `capsules_with_dangling_provenance`.
- Выбор среза через chunk-ANN с cosine-порогом и детерминированным `fallback_tail`; CLI
  `nsi` и `gc`; in-place миграция БД Фазы 1 -> 2.

### Changed

- Причины среза стали `ann_chunk` / `fallback_tail`; извлечение среза `SLICE` из Фазы 1
  заменено.

### Fixed

- Стабилизирован flaky рандомизированный инвариантный тест кэша в `test_cache.py`
  (Hypothesis).

## [0.1.0] - TBD

Релиз Фазы 1: бинарные капсулы, индекс, кэш срезов, скользящий буфер, мок-pipeline.

### Added

- Бинарный формат капсулы CPSL v1 (заголовок 40 байт, zstd + msgpack + varint, таблица
  чанков, payload, попчанковая компрессия, CRC-проверки), атомарный writer и `pread`-
  reader.
- UUIDv7-идентификаторы, контент-хеш, модели Chunk/TokenRange.
- SQLite-индекс + ANN-бэкенды (`hnswlib` — цель, `faiss-cpu` — дефолт, `BruteForceIndex`
  — fallback); поиск по векторам капсул и чанков.
- `SliceCache` с байтовой ёмкостью и high/low watermark, политика вытеснения и метрики;
  `SlidingBuffer` с ротацией; demand/fallback выбор среза.
- Детерминированная мок-модель `FakeEncoder` и 9-шаговый pipeline хода.
- Корневой CLI и детерминированное демо; первые unit/integration-тесты.

### Changed

- Первый релиз; предыдущего API нет.

### Fixed

- Первый релиз.
