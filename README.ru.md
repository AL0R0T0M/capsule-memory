# Capsule Memory

[English](README.md) | **Русский**

Капсульная память для контекста LLM: индексируемые артефакты с provenance, графовый
индекс, НСИ, GC, банк LoRA-адаптеров, KV-чекпоинты, prefetch. Референсный прототип,
v1.1.0 (прототип закрыт в v1.0.0).

[![CI](https://github.com/AL0R0T0M/capsule-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/AL0R0T0M/capsule-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Coverage: 96.91%](https://img.shields.io/badge/coverage-96.91%25-brightgreen.svg)](#статус-прототип-закрыт)

> Референсный прототип капсульной памяти для LLM: бинарные капсулы на диске, графовый
> индекс SQLite + ANN, версионируемый словарь НСИ, GC статусов с provenance, банк
> LoRA-адаптеров, KV-чекпоинты, фоновый prefetch, семантический роутинг адаптеров и
> семантический outcome-детектор. Генератор ответов по умолчанию — детерминированный
> `FakeLLMBackend` (модель не нужна); с 0.11.0 поддерживается opt-in реальная локальная
> LLM через Ollama (`llm_backend="ollama"`). Hash-токены/эмбеддинги, KV-чекпоинты и
> LoRA-адаптеры остаются детерминированными mock-слоями; вклад проекта — архитектура,
> форматы файлов, правила жизненного цикла и протестированная референсная реализация.

## Проблема

Длинноконтекстный инференс тратит VRAM и RAM на поток токенов, который растёт линейно с
каждым ходом. KV-кэш быстр, пока помещается в память, но он большой, плохо индексируется
и плохо разделяется между сессиями. Наивное усечение теряет нить рассуждения. RAG помогает
с внешними документами, но не проектировался вокруг жизненного цикла разговора: в нём нет
семантики «капсула = одна попытка ответа», нет provenance между производным контекстом,
нет GC контентных статусов и нет маршрутизации адаптеров. Не хватает способа
рассматривать контекст как индексируемое версионируемое хранилище переиспользуемых
артефактов, а не как один плоский буфер.

## Идея

Контекст — это индексируемое хранилище артефактов, а не лента токенов, закреплённая в
VRAM. **Капсула** — одна успешная попытка: пользовательский запрос, trace инструментов,
ответ, чанки и метаданные. Капсулы живут на NVMe, индексируются в SQLite + ANN и
подтягиваются в RAM или VRAM только тогда, когда ход их требует (demand paging):

* **VRAM** — только активные срезы и буфер текущего хода;
* **RAM** — LRU-кэши: `SliceCache` для срезов, `PrefetchCache` для распакованных капсул и
  KV-чекпоинтов, `AdapterCache` для загруженных LoRA-адаптеров;
* **NVMe** — капсулы (`.capsule`), адаптеры (`.adpt`), KV-чекпоинты (`.kvpt`) и
  SQLite-индекс (`index.db`).

Капсула — не текстовый чанк. Это артефакт с идентичностью, контент-хешем, outcome,
контентным статусом (`active`/`stale`/`archived`), ортогональным кэш-статусом
(`hot`/`warm`/`evicted`), рёбрами provenance на срезы, из которых она собрана, группой
НСИ и стеком адаптеров / агентом, которые её произвели.

## Как связаны уровни хранения

```
VRAM / активный контекст
  |   буфер текущего хода (SlidingBuffer), закреплённые срезы, активный стек адаптеров
  |   demand paging: загружаются только routed-капсулы и выбранные срезы
  v
RAM (кэши, ограничены байтами/записями)
  |   SliceCache        LRU + watermark-вытеснение, закреплённые активные срезы
  |   PrefetchCache     распакованные капсулы / KV-чекпоинты, LRU по байтам
  |   AdapterCache      простой LRU загруженных LoRA-адаптеров
  |   KV checkpoint RAM KV-слои, префетчнутые под следующий ход
  v
NVMe (долговременное)
  |   capsules/<uuid7>.capsule   бинарная капсула v1 (META, CHUNK_TABLE, PAYLOAD, CHUNKS)
  |   adapters/<uuid7>.adpt      артефакт ADPT (матрицы A/B LoRA, fake-значения)
  |   kv/<capsule_id>.<chunk_id>.kvpt   KV-чекпоинт KVPT (fake-слои)
  |   index.db                  граф SQLite + рёбра + строки таблиц + источник истины для ANN
  |
  +-- ANN (in-memory, пересобирается из SQLite): capsule ANN, adapter ANN, chunk ANN
  +-- текстовый эмбеддер: hash по умолчанию, опционально fastembed (только text space)
```

## Быстрый старт

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

Демо детерминировано: виртуальные часы, 10 мок-ходов, создание капсул, маршрутизация,
KV-чекпоинты, prefetch, GC, каскадное удаление и изолированные блоки Фазы 6 (outcome-
детектор, транзитивный `strict`, embedding rebuild). Полный технический тур — в
[docs/DETAILED.md](docs/DETAILED.md), полный дизайн — в
[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

Локальные ключи: `.env` и `.env.*` игнорируются git. Скопируйте `.env.example` в `.env`
и заполните локальные значения (например, `OPENCODE_API_KEY`); никогда не коммитьте
реальные ключи.

## Как это работает (коротко)

1. **Капсула** — одна успешная попытка в бинарном `.capsule`-файле (заголовок, мета,
   таблица чанков, payload, zstd-сжатые чанки); контент-хеш связывает файл с индексом.
2. **Индекс** — источник истины SQLite; рёбра графа (`PROVENANCE`, `SEQ_NEXT/PREV`,
   `SEMANTIC_KNN`, `CHUNK_OF`, `IN_GROUP`, `AGENT_USES`) и производные in-memory ANN-
   индексы (капсулы, адаптеры, чанки).
3. **НСИ** — append-only версионируемый словарь с редиректами (`merge`, `split`,
   `deprecate`); капсулы ссылаются на версию НСИ и ребро группы, старые имена резолвятся
   в актуальные.
4. **Две оси статусов** — долговременный `content_status` (`active`/`stale`/`archived`,
   управляет GC) и эфемерный `cache_status` (`hot`/`warm`/`evicted`, владелец —
   `SliceCache`) никогда не смешиваются.
5. **GC** — TTL переводит капсулы/адаптеры в `stale`, явные `archive`/`restore`,
   dangling provenance вычисляется на лету, проверяемое `delete_capsule` с каскадами
   `dangling`/`archive`/`archive_transitive` (opt-in транзитивная архивация достижимых
   `active`/`stale`-зависимых с обходом через `archived`-узлы)/`strict`.
6. **Банк LoRA** — настоящая структура ADPT и метаданные, детерминированные fake-матрицы;
   адаптеры маршрутизируются `explicit > agent > semantic > none` через adapter ANN.
7. **KV-чекпоинты** — один `.kvpt` на пару капсула+чанк, связь через индекс; fake prefill
   создаёт чекпоинт при первом demand load, следующие ходы загружают его через `pread`.
8. **Prefetch** — после хода цели `SEQ_NEXT` и `SEMANTIC_KNN` читаются в `PrefetchCache`
   фоновым потоком (или синхронно в тестах); outcome целей можно фильтровать до набора
   top-k.
9. **Семантический outcome** — сначала эвристические ключевые слова, затем guard
   вопросов/запросов, затем margin-based cosine текстового эмбеддинга с позитивными/
   негативными якорями из `config/outcome_anchors.yaml`; `outcome_signal_source`
   сообщает, какой путь сработал.

У каждого раздела есть подробный аналог в [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

### Компактные артефакты (float16 / bfloat16)

Артефакты ADPT и KVPT по умолчанию используют `float32`. Задайте
`adapter_dtype="bfloat16"` / `kv_dtype="bfloat16"` в `Settings` (или `--dtype bfloat16`
для `adapter create` / `kv create`), чтобы хранить матрицы в двухбайтовом little-endian
формате bfloat16; `float16` также поддерживается. Оба компактных типа вдвое уменьшают
несжатые данные. Диапазон показателей bfloat16 совпадает с float32, но значащих битов
меньше, чем у float16. Конечные Python float округляются напрямую к ближайшему с выбором
чётного при равенстве расстояний (включая субнормальные числа и знаковый ноль);
неконечные значения матриц и переполнение до бесконечности отклоняются. Генерация
fake-значений SHAKE не меняется; `content_hash` проверяется по сырым упакованным байтам до
декодирования. Версии форматов остаются 1, дефолт — `float32`, старые артефакты
float32/float16 остаются байт-в-байт совместимыми.

### Пример: что делает один ход

```python
from capsule_memory.runtime.executor import TurnExecutor, TurnInput

with TurnExecutor(settings, session_id="demo") as executor:
    out = executor.execute(TurnInput("как сварить борщ?"))
    print(out.routed, out.slice_uses, out.routed and out.routed[0].source)
    print(out.routing_source, out.prefetched, out.rotated_capsule_id)
```

По порядку один ход валидирует группу и маршрутизацию адаптеров, наблюдает окно outcome,
маршрутизирует капсулы (история + capsule ANN + расширение по `SEMANTIC_KNN`), demand-
загружает срезы через chunk ANN или fallback-окно, обслуживает/сохраняет срезы в
`SliceCache`, запускает мок-энкодер, ротирует скользящий буфер в draft-капсулу
`.capsule`, обновляет статистику доступа и просит prefetcher прогреть `PrefetchCache` к
следующему ходу.

## Мультиязычные эмбеддинги (RU + EN)

`embed_backend="hash"` остаётся дефолтом (детерминированный feature hashing, без модели и
сети). Для реальной семантики установите опциональный extra (`uv sync --extra fastembed`) и
задайте `embed_backend="fastembed"`. Дефолтная модель `BAAI/bge-small-en-v1.5` не меняется и
поддерживает только английский.

Для русского и английского используйте рекомендуемую модель
**`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**
(`MULTILINGUAL_FASTEMBED_MODEL` в `core/embedding.py`). Проверено по fastembed 0.10.0
(версия зафиксирована в `uv.lock`): 384 размерности, ONNX ~0.22 ГБ, ~50 языков, обрезка до
128 токенов, Apache-2.0, префиксы запросов/документов не нужны.

```bash
uv sync --extra fastembed
export CAPSULE_MEMORY_EMBED_BACKEND=fastembed
export CAPSULE_MEMORY_FASTEMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
uv run python scripts/check_multilingual_fastembed.py
```

В PowerShell задайте те же переменные через `$env:CAPSULE_MEMORY_EMBED_BACKEND = "fastembed"`
и `$env:CAPSULE_MEMORY_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`,
либо сконструируйте `Settings(embed_backend="fastembed", fastembed_model=...)` напрямую.

Мультиязычная модель используется только для **текстового пространства**: эмбеддинги и ANN
капсул, эмбеддинги и семантический роутинг адаптеров, семантический outcome-детектор.
Эмбеддинги чанков, chunk ANN и выбор срезов всегда остаются в **hash-пространстве**
(`embedding_dim`) даже с `fastembed` (в капсулах хранятся hash-токены, а не текст чанков);
пространства не смешиваются. Подробности: [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

* Первый запуск скачивает ONNX-модель в кэш fastembed (сеть нужна один раз). `FastEmbedder`
  по умолчанию использует ONNX на CPU и не предоставляет настройки CUDA/провайдеров.
* Отсутствующий пакет, неподдерживаемое имя модели или ошибка скачивания поднимают
  `EmbedderUnavailableError` с именем модели, причиной и подсказками (`uv sync --extra
  fastembed`, сеть/кэш, `fastembed.TextEmbedding.list_supported_models()`).
* `capsules`, `chunks` и `adapters` хранят метаданные `embedding_model`: имя текстовой
  embedding-модели для капсул/адаптеров и всегда `"hash"` для чанков. При старте
  dim/model mismatch или legacy `NULL`-модель логируют warning'и `*_embeddings_model_mismatch`,
  выставляют `*_embeddings_need_rebuild` и исключают векторы из ANN до `embedding rebuild`
  (`uv run python -m capsule_memory.cli embedding rebuild --all` или `--capsules-only`,
  `--chunks-only`, `--adapters-only`). Капсулы/адаптеры пересобираются в текстовом
  пространстве, чанки — в hash-пространстве из токенов `.capsule`. Смена модели с той же
  размерностью (384-мерная английская ↔ 384-мерная мультиязычная) теперь детектится; строки
  после миграции с <= 0.7.0 имеют `embedding_model = NULL` и требуют rebuild.
* Guard + margin для outcome: перед семантикой вопросы/запросы (заканчиваются на `?`/`？`
  или начинаются с RU/EN вопросительных слов / императивов вроде `как`, `что`, `расскажи`,
  `помоги`, `how`, `what`, `tell`, `help`, ...) возвращают `None`; heuristic-ключи
  по-прежнему срабатывают первыми. Семантическое решение требует перевеса победившей
  стороны минимум на `min_margin=0.05` (`outcome_semantic_min_margin` / YAML `min_margin`),
  поэтому близкие конфликты дают `None` вместо ложного outcome. Настраивайте якоря/
  `min_score`/`min_margin` под домен; точные фразы-якоря и heuristic-путь работают как
  задокументировано.
* Медленные real-model тесты: `uv sync --extra fastembed`, затем `uv run pytest -m slow` (или
  `make test-slow`); базовый CI запускает `pytest -m "not slow"` и модели не скачивает.
  В fastembed 0.10.0 `intfloat/multilingual-e5-small` не поддерживается; проверенные
  альтернативы: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768
  размерностей, ~1 ГБ) и `intfloat/multilingual-e5-large` (1024, ~2.24 ГБ, нужны префиксы).

## Локальная модель GGUF через llama.cpp

Укажите путь к своему файлу GGUF. Сервер не нужен.

```bash
uv sync --extra llama-cpp
export CAPSULE_MEMORY_LLM_BACKEND=llama_cpp
export CAPSULE_MEMORY_LLM_MODEL_PATH=/path/to/model.gguf
uv run --extra llama-cpp capsule-memory llm status
uv run --extra llama-cpp capsule-memory llm generate "What is a capsule?"
```

По умолчанию используется CPU (`llm_n_gpu_layers=0`). Для сборки с GPU задайте число
выгружаемых слоёв в `CAPSULE_MEMORY_LLM_N_GPU_LAYERS` (0, 1, …, -1; `-1` — все слои); путь к
модели — `CAPSULE_MEMORY_LLM_MODEL_PATH` (`Settings.llm_model_path`). При ошибке загрузки
возвращается `LLMUnavailableError` с подсказками. Бэкенд fake остаётся вариантом по
умолчанию.

> **Примечание о сборке:** `llama-cpp-python` — только **опциональный** extra (`uv sync
> --extra llama-cpp`); обычный `uv sync`/CI его не устанавливает. В `uv.lock` это sdist
> (~79 МБ, без wheel), поэтому установка extra может потребовать C/C++ toolchain — на
> Windows MSVC Build Tools; GPU-сборка зависит от выбранного wheel/backend
> `llama-cpp-python`. Файловая persistence нативного состояния (`state_save_file`/
> `state_load_file`) пока не реализована; см.
> [#38](https://github.com/AL0R0T0M/capsule-memory/issues/38).

**Реальные KV (opt-in, post-prototype `2.0.0.dev0`, issue #13):** в ветке `post-prototype`
`llama_cpp` может сохранять in-memory состояние модели в чекпоинты KVPT v2 при
`CAPSULE_MEMORY_KV_REAL_STATE=true` (`Settings.kv_real_state`, дефолт `False`). Состояние
валидно только для точного same-prefix (тот же токенный префикс; никогда не вставляется в
другой контекст) и привязано к fingerprint GGUF, `n_ctx`, токенизатору, RoPE base и
`state_sha256`; несовместимое или отсутствующее состояние откатывается на fake KV/prefill.
Нативные state-файлы остаются в issue #38; slow-тест с GGUF пропускается без модели. См.
[docs/POST_PROTOTYPE.md](docs/POST_PROTOTYPE.md) и раздел KVPT v2 в
[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

## Реальная локальная LLM (Ollama)

`llm_backend="fake"` остаётся дефолтом: детерминированный `FakeLLMBackend` не требует модели
и сети, демо и тесты не меняются. Для реальных локальных ответов установите
[Ollama](https://ollama.com/), скачайте модель и выберите HTTP-бэкенд (stdlib `urllib`, без
новых Python-зависимостей):

```bash
ollama pull qwen2.5:1.5b-instruct
export CAPSULE_MEMORY_LLM_BACKEND=ollama
export CAPSULE_MEMORY_LLM_MODEL=qwen2.5:1.5b-instruct
uv run python -m capsule_memory.cli llm status
uv run python -m capsule_memory.cli llm generate "Объясни capsule memory одним предложением."
```

В PowerShell используйте `$env:CAPSULE_MEMORY_LLM_BACKEND = "ollama"` и т.д. или
`Settings(llm_backend="ollama", llm_model=...)`. Настройки: `llm_backend` (`fake` | `ollama` |
`llama_cpp` | `opencode_go`), `llm_model` (`qwen2.5:1.5b-instruct` по умолчанию),
`llm_model_path` (путь к GGUF, по умолчанию `None`), `llm_n_gpu_layers` (0), `llm_base_url`
(`http://localhost:11434`), `llm_opencode_base_url` (`https://opencode.ai/inference/go`),
`llm_n_ctx` (4096), `llm_max_tokens` (512), `llm_temperature`
(0.0, диапазон 0–2), `llm_timeout_seconds` (60). Для 8 ГБ VRAM: модели 1.5B–3B комфортны,
7B Q4 впритык (держите `llm_n_ctx=4096`). `TurnExecutor` передаёт бэкенду человекочитаемую
историю и ответы найденных капсул; токены в капсулах/чанках остаются **hash**-токенами
(`FakeEncoder`), поэтому chunk ANN и срезы не затронуты. Имя реальной модели пишется как
опциональный `llm_model` в META `.capsule`, trace `llm_generated` и логи (для fake
опускается: fake-капсулы/trace не меняются). Недоступный сервер/модель поднимает
`LLMUnavailableError` с подсказкой `ollama serve` / `ollama pull <model>` — тихого fallback
на fake нет. По-прежнему proxy/неизменно по умолчанию: KV-чекпоинты (`.kvpt`), прокси
`attention_ema` (есть opt-in локальный `transformers` attention; Ollama/API attention не
отдают), веса/композиция LoRA; `transformers`-бэкенд для LLM не входит (`LLMBackend`
расширяемый; опциональный `llama_cpp` описан выше). Медленные тесты:
`uv run pytest -m slow` — Ollama-тесты
пропускаются с понятной причиной, если сервер/модель недоступны; базовый CI их не запускает
и не требует установки Ollama.

### OpenCode Go (опциональный OpenAI-совместимый backend)

`llm_backend="opencode_go"` использует шлюз подписки OpenCode Go через тот же
stdlib-`urllib` `LLMBackend` (`OpenAICompatBackend`). API-ключ хранится только в
окружении — он читается из `OPENCODE_API_KEY` во время запроса и никогда не пишется в
репозиторий, логи или JSON/docs:

```bash
export OPENCODE_API_KEY="..."  # держите в секрете; не коммитьте
export CAPSULE_MEMORY_LLM_BACKEND=opencode_go
export CAPSULE_MEMORY_LLM_MODEL=deepseek-v4.1-flash
uv run python -m capsule_memory.cli llm generate "Объясни capsule memory одним предложением."
```

`llm_opencode_base_url` по умолчанию `https://opencode.ai/inference/go` и отделён от
`llm_base_url` для Ollama; доступность проверяется через `GET /v1/models`, генерация идёт
через `POST /openai/v1/chat/completions` со стабильным заголовком `x-opencode-session`.
Дефолт `llm_backend="fake"` сохранён; отсутствие ключа/401/429/timeout/ошибка модели
поднимают `LLMUnavailableError` с подсказками.

## Tokenizer backend (опциональный реальный tokenizer, #16)

`tokenizer_backend="hash"` остаётся дефолтом (`FakeTokenizer` делегирует в
`hash_tokens`/`decode_tokens`; fake-капсулы сохраняют `tokenizer_id="fake-tokenizer-v1"`,
не пишут `tokenizer_backend` и байт-совместимы). Opt-in реальные tokenizer'ы: `llama_cpp`
(`uv sync --extra llama-cpp`, путь к GGUF через `CAPSULE_MEMORY_TOKENIZER_MODEL` или
fallback `llm_model_path`, `model_name=llama_cpp:gguf:<sha256>`) или `transformers`
(`uv sync --extra transformers`, `CAPSULE_MEMORY_TOKENIZER_MODEL=<hugging-face-id>`).
Реальный tokenizer меняет `encode`/`decode`/`answer_tokens` и метаданные капсулы
`tokenizer_id`/`tokenizer_backend`; эмбеддинги чанков и chunk ANN всегда остаются
feature-hashed hash-пространством (`embed_tokens`, `embedding_dim`), реальный chunk ANN —
отдельный issue. Недоступный real backend падает fail-fast с `TokenizerUnavailableError`
(без тихого fallback на hash); не смешивайте hash/real в одном индексе (новый
`data_dir`/переиндексация; `TurnExecutor` пишет в лог `tokenizer_id_mismatch`). CLI:

```bash
uv run python -m capsule_memory.cli tokenizer status
uv run python -m capsule_memory.cli tokenizer encode "hello"
uv run python -m capsule_memory.cli tokenizer decode "1 2 3"
```

## Attention provider для `attention_ema` (opt-in, #14)

`attention_backend="proxy"` — дефолт: каждое обращение к кэшу считается вниманием `1.0`
(детерминированно; API-бэкенды `opencode_go`/`ollama` attention не отдают и остаются на
proxy). Opt-in `attention_backend="transformers"` требует optional extra `transformers`
+ PyTorch **и** совместимый real tokenizer: задайте
`CAPSULE_MEMORY_TOKENIZER_BACKEND=transformers`,
`CAPSULE_MEMORY_TOKENIZER_MODEL` и `CAPSULE_MEMORY_ATTENTION_MODEL` одним и тем же
Hugging Face causal-LM id (hash-токены — другой словарь, отклоняются fail-fast).
`TransformersAttentionProvider` запускает модель с `output_attentions=True`, усредняет
внимание последнего токена запроса по слоям/головам, а executor использует attention
mass на позициях среза как значение EMA (`ema = alpha * value + (1-alpha) * ema`,
`alpha=0.3`); вход ограничен `MAX_ATTENTION_TOKENS=512`. Невалидный/пустой вывод
провайдера логирует `attention_provider_fallback` и использует proxy для этого вызова;
недоступный провайдер падает fail-fast при создании `TurnExecutor`.
`attention_backend="llama_cpp"` — `TODO(Post-prototype)` (llama-cpp-python не отдаёт
attention weights). CLI: `uv run python -m capsule_memory.cli attention status`. Real
attention — сырые веса последнего токена, не attention rollout.

## Что интересного (vs RAG / KV-swap / tiered cache)

* **Капсула — одна успешная попытка, а не текстовый чанк.** Она несёт запрос, trace,
  ответ, чанки, outcome, группу НСИ, стек адаптеров и метаданные агента как единое целое.
* **Рёбра provenance — first-class.** Производная капсула знает, из каких срезов других
  капсул она собрана; это даёт аудит, вычисляемый на лету dangling-статус, безопасность
  удаления и каскадные политики (`dangling` / `archive` / `archive_transitive` / `strict`).
* **Версионируемый НСИ с редиректами.** Группы и агенты — append-only версии словаря;
  цепочки merge/split/deprecate резолвят старые ссылки в актуальные имена без перезаписи
  исторических капсул.
* **Две оси статусов разделены.** Жизненный цикл контента (долговременный GC) и состояние
  кэша (эфемерная RAM) независимы; промах кэша никогда не меняет контентный статус.
* **История breaking change задокументирована.** В Фазе 5 `strict` означал «нет прямых
  зависимых вообще»; в Фазе 6 он изменён на «нет живых (`active`/`stale`) достижимых
  зависимых, archived не блокер» — в соответствии с моделью dangling provenance. См.
  [CHANGELOG.ru.md](CHANGELOG.ru.md) и [docs/PHASES.ru.md](docs/PHASES.ru.md).
* **Два векторных пространства не смешиваются.** Текстовое (`embedder.dim`) покрывает
  эмбеддинги капсул, адаптеров, семантический роутинг и outcome-якоря; hash-пространство
  (`embedding_dim`) — эмбеддинги чанков и выбор срезов, даже при включённом `fastembed`.
  Это обеспечивается репозиторием и проверяется тестами.
* **Прототип честен о своих границах.** Дефолтный `FakeLLMBackend` не запускает LLM;
  opt-in Ollama-бэкенд генерирует реальные ответы, но адаптеры применяются fake-образом,
  KV-слои хеш-генерируются, и у каждой отложенной функции есть письменное обоснование в
  [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

### Инварианты дизайна

* SQLite — источник истины; файлы пишутся атомарно до строки индекса, а in-memory ANN-
  индексы всегда пересобираются из SQLite при открытии.
* `content_status` (GC) и `cache_status` (RAM) ортогональны; только переходы GC меняют
  первый, только операции кэша меняют второй.
* Текстовые эмбеддинги (`embedder.dim`) и chunk/hash-эмбеддинги (`embedding_dim`) никогда
  не сравниваются между собой; каждый вектор проверяется на собственную ожидаемую длину
  BLOB.
* Ход валидирует всё (группу, явные id адаптеров, агента, YAML якорей) до изменения
  состояния; провал валидации отклоняет ход целиком.
* `archived`-капсулы/адаптеры никогда не маршрутизируются и не оживают от обращения;
  вернуть их может только явный `restore`.
* Каждая мутация, затрагивающая несколько строк (капсула + чанки + рёбра, каскадная
  архивация, embedding rebuild), выполняется в одной транзакции SQLite.
* GC и pipeline хода принимают инъектируемые часы; демо и тесты идут на виртуальных часах
  и воспроизводимы.
* Опциональные extras (`fastembed`, `hnswlib`) деградируют с явными warning'ами или
  ошибками; тихого перехода в другое семантическое пространство нет.

## Статус: прототип закрыт

Capsule Memory — **закрытый референсный прототип** (feature-релиз v1.1.0 поверх v1.0.0),
а не production-развёртывание. В ветке `post-prototype` версия пакета — `2.0.0.dev0`
(staging; см. [docs/POST_PROTOTYPE.md](docs/POST_PROTOTYPE.md)); `main` остаётся на
v1.1.0.

* **v1.1.0** — opt-in outcome-aware routing (#28): `Settings.outcome_aware_routing`
  (env `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`, дефолт `False`); opt-in предупреждения
  provenance/NSI/dangling в real-LLM-контексте (#29):
  `Settings.include_provenance_in_context` (env
  `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`, дефолт `False`); и усиленный перепрогон
  Benchmark 2 (21 системная проверка; 60 multi-session + 12 outcome-reuse + 12
  provenance/NSI LLM-задач; 3 повтора; ablations; парные cluster bootstrap CI).
* **v1.0.0** — релиз, закрывающий референсный прототип: включены все шесть фаз и
  пост-прототипные пункты от 0.7.0 до 0.11.0; все issues прототипа закрыты.
* **6 фаз** — формат капсул/индекс/кэш, НСИ/GC/provenance, банк LoRA/агенты,
  KV-чекпоинты/prefetch, семантический роутинг адаптеров/каскады, транзитивный
  strict/rebuild/outcome-детектор.
* **Пост-прототип 0.9.0** — opt-in `delete_capsule(cascade="archive_transitive")` для
  транзитивной архивации достижимых `active`/`stale`-зависимых (issue #3).
* **Пост-прототип 0.10.0** — опциональный `float16` для артефактов ADPT/KVPT
  (`adapter_dtype`/`kv_dtype`, CLI `--dtype`; issue #2).
* **Пост-прототип 0.11.0** — opt-in генерация ответов реальной локальной LLM через
  Ollama (`LLMBackend`, `llm_backend="ollama"`, CLI `llm status`/`generate`; дефолт —
  детерминированный `FakeLLMBackend`; issue #5).
* **1244 тестов passed, 1 skipped, 12 slow-тестов deselected** в базовом CI (опциональные
  extras и модели Ollama не требуются; медленные real-model тесты запускаются через
  `uv run pytest -m slow`; тесты опциональных backend'ов пропускаются, если пакет/модель
  недоступны).
* **Покрытие 96.91%** (branch coverage; порог — 80%).
* **64 исходных файла под `mypy --strict`**, плюс `ruff check src tests scripts benchmarks benchmarks2 benchmarks3`.
* **~50 `TODO(Post-prototype)`** пунктов с обоснованиями, собраны в таблице в
  [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md); фазовых TODO в исходниках — ноль.
* **Версия 1.1.0**; история семантического версионирования — в
  [CHANGELOG.ru.md](CHANGELOG.ru.md).

## Бенчмарк

Воспроизводимый A/B/C-harness (`benchmarks/`, issue #22) сравнивает усечение (A), RAG (B)
и Capsule Memory (C) на 20 самодостаточных задачах coding/QA/multi-step с одной локальной
моделью. Первый прогон на 1.5B показал, что retrieval лучше усечения, но Capsule Memory
не обошла RAG (B 20/20, C 19/20); методология, сырые числа, ограничения и честный
отрицательный результат — в [docs/BENCHMARK.ru.md](docs/BENCHMARK.ru.md).

Второй бенчмарк, [docs/BENCHMARK2.ru.md](docs/BENCHMARK2.ru.md), — усиленный
перепрогон v1.1.0: проходят **21/21 детерминированная системная проверка**; на **60
multi-session задачах × 3 повтора** B и `C_full` набирают по **176/180 (97,8%)**
(парная разница 0,0 п.п., 95% CI −1,7…+1,7 п.п. — прироста C над B нет); на **12
изолированных outcome-reuse задачах × 3 повтора** `C_full` (outcome-aware routing)
набирает **36/36** против **0/36** у B и `C_no_outcome`; на **12 изолированных
provenance/NSI задачах × 3 повтора** `C_full` (warnings в контексте) набирает **15/36
(41,7%)** против **0/36** у B и **4/36 (11,1%)** у `C_no_provenance` (`C_full` −
`C_no_provenance` +30,6 п.п., 95% CI +8,3…+55,6 п.п.). Оба opt-in-флага (#28, #29) по
умолчанию `False`; отрицательные/низкие результаты и ограничения описаны честно.

Follow-up прогоны в том же отчёте: полный **`qwen2.5:7b-instruct`** (Ollama, Q4_K_M,
100% GPU) сохраняет multi-session **180/180 vs 180/180** (разница 0,0 п.п.) и outcome
**+100 п.п.**, provenance/NSI **16/36 (44,4%)** — NSI 83,3%, provenance 5,6%; reduced
прогон **OpenCode Go** на `deepseek-v4.1-flash` (30 multi × 2 + 12×3 + 12×3, сильные
открытые модели по подписке — не frontier) даёт multi **60/60 vs 60/60**, outcome
**+100 п.п.**, provenance/NSI **18/36 (50,0%)** — NSI 83,3%, provenance 16,7%;
`C_full` − `C_no_provenance` **+50,0 п.п.** (95% CI +25,0…+75,0). Сырые артефакты:
[`docs/BENCHMARK2_RESULTS_7B.json`](docs/BENCHMARK2_RESULTS_7B.json) и
[`docs/BENCHMARK2_RESULTS_GO.json`](docs/BENCHMARK2_RESULTS_GO.json) (API-ключ не
хранится). Frontier OpenAI/Anthropic API — `not measured (no API key/budget provided)`.

## Что НЕ сделано (честно)

Это прототип; следующие пункты осознанно вне его скоупа и помечены `TODO(Post-prototype)`
(обоснования — в таблице архитектуры):

* `transformers` LLM-бэкенд и реальный prefill (опциональный `llama_cpp` GGUF-бэкенд
  доступен через `uv sync --extra llama-cpp`); реальные KV-значения (fake-слои SHAKE-256;
  opt-in KVPT v2 real state есть для `llama_cpp`); реальное внимание для `attention_ema`
  — opt-in через локальный `transformers` + совместимый real tokenizer (proxy по
  умолчанию; `llama_cpp` attention TODO); реальный токенизатор (#16) — opt-in для
  `encode`/`decode`/`answer_tokens`, chunk ANN остаётся feature-hashed;
* реальное обучение/веса LoRA и реальная композиция матриц (только fake-применение);
* MoE;
* HTTP/API, Docker, Kubernetes, распределённость, Postgres/Redis/Celery/Kafka;
* шифрование (`enc_id` зарезервирован; любое иное значение — `UnsupportedFeatureError`) и
  JWT-паспорта (оба сняты в Фазе 1; вместо JWT — версия НСИ + `IN_GROUP`);
* автокластеризация НСИ и семантический детектор границ капсулы;
* `kv_checkpoint_ref` в `CHUNK_TABLE` (формат v2); связь через индекс работает без
  изменений.

## Архитектура

Полный дизайн, форматы, инварианты, диаграммы и таблица `TODO(Post-prototype)`:

* [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) — русский (основной язык исходного
  документа);
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — English (primary for GitHub);
* [docs/DETAILED.md](docs/DETAILED.md) — подробный технический README (тур по CLI,
  заметки по фазам, форматы; сохранён из прежнего корневого README, EN);
* [docs/PHASES.ru.md](docs/PHASES.ru.md) — как дизайн эволюционировал в Фазах 1–6,
  breaking changes, отвергнутые идеи;
* [CHANGELOG.ru.md](CHANGELOG.ru.md) — история Keep a Changelog от `0.1.0` до `1.0.0`.

Основные разделы документа архитектуры:

* бинарный формат капсулы (CPSL v1) и его неизменность между фазами;
* форматы адаптера (ADPT) и KV-чекпоинта (KVPT);
* схема SQLite и миграции (Фаза 1 → 5);
* протоколы `SqliteIndex` / `SqliteIndexRepository`, ANN-бэкенды и три индекса;
* версии НСИ, редиректы, fallback и seed;
* GC, две оси статусов, проверяемое/каскадное удаление и provenance-dangling;
* эмбеддинги: hash vs опциональный `fastembed`, два пространства, выбор среза;
* `SliceCache`, LoRA-адаптеры и роутер, KV-чекпоинты, prefetcher и `PrefetchCache`;
* скользящий буфер, 9-шаговый pipeline хода, outcome-модель и семантический детектор;
* конфигурация, стратегия тестирования и полная таблица `TODO(Post-prototype)`.

## Структура репозитория

```text
benchmarks/              run.py (Benchmark 1 A/B/C harness), tasks/tasks.yaml; results/ в .gitignore
benchmarks2/             run.py (Benchmark 2 system + multi-session LLM), tasks/; results/ ignored
benchmarks3/             run.py (Benchmark 3 API L1/L2/L3), adapters/, datasets/ (cache ignored), tasks/
config/                  nsi_seed.yaml, adapter_seed.yaml, outcome_anchors.yaml
docs/                    ARCHITECTURE.md / .ru.md, BENCHMARK.md / .ru.md,
                         BENCHMARK2.md / .ru.md, BENCHMARK3.md / .ru.md, DETAILED.md,
                         PHASES.md / .ru.md,
                         POST_PROTOTYPE.md, PUBLISHING.md, RELEASE_NOTES_1.0.0.md,
                         RELEASE_NOTES_1.1.0.md
examples/                quickstart.py, README.md / README.ru.md
scripts/                 train_zstd_dict.py, seed_nsi.py, seed_adapters.py,
                         check_multilingual_fastembed.py
src/capsule_memory/
  config.py, logging.py
  core/                  capsule, chunk, status, embedding (Embedder, Hash/FastEmbedder),
                         adapter (fake LoRA matrices), kv_checkpoint
  format/                CPSL v1 codec/writer/reader, ADPT, KVPT, fileio
  index/                 schema.sql, sqlite_store, ann (3 wrappers + backends),
                         repository (embedder ownership, ANN, adapters, GC helpers,
                         transitive strict, embedding rebuild)
  nsi/                   models, append-only store, resolver, seed
  gc/                    models, GarbageCollector (TTL/archive/restore, delete_capsule)
  cache/                 slice_cache, eviction, metrics, adapter_cache, prefetch_cache
  buffer/                sliding buffer with provenance
  runtime/               executor (9-step pipeline), router, adapter_bank, adapter_seed,
                         kv_checkpoint_bank, prefetch, outcome, outcome_detector
  cli/                   app, nsi, gc, adapter, kv, embedding, demo
tests/                   unit/ (incl. embedding/, adapter/, kv_checkpoint/, cache/, nsi/,
                         gc/, index/, runtime/, cli/), integration/, fixtures/
.github/                 workflows/ci.yml, ISSUE_TEMPLATE/, PULL_REQUEST_TEMPLATE.md
```

## Разработка

```bash
uv sync --extra fastembed --extra hnswlib   # опциональные extras: реальные эмбеддинги / hnswlib
make all                                    # lint + typecheck + tests (если есть make)
```

Базовые команды:

```bash
uv run ruff check src tests scripts benchmarks benchmarks2 benchmarks3
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
```

Требования: Python 3.12 (закреплён в `.python-version`), [uv](https://docs.astral.sh/uv/),
SQLite и C-free fallback (`faiss-cpu` по умолчанию; `BruteForceIndex` доступен всегда).
`fastembed` — опциональный (`uv sync --extra fastembed`), `hnswlib` — опциональный
(`uv sync --extra hnswlib`). После Фазы 2 обязательных зависимостей не добавлялось.
Процесс PR, good first issues, стиль кода и соглашения о коммитах — в
[CONTRIBUTING.ru.md](CONTRIBUTING.ru.md).

## FAQ

**Это замена RAG?** Нет. Это референсная архитектура для памяти разговора/контекста с
provenance и правилами жизненного цикла. RAG индексирует внешние документы; капсулы —
это попытки с outcome, контентным статусом, provenance и опциональными адаптерами.
Реальная система может использовать оба подхода.

**Можно ли использовать реальную embedding-модель?** Да, для **текстового** пространства:
установите опциональный extra (`uv sync --extra fastembed`), задайте
`embed_backend="fastembed"` и выберите `fastembed_model` (дефолтная
`BAAI/bge-small-en-v1.5` англоязычна; для RU + EN см. раздел «Мультиязычные эмбеддинги»
ниже). Эмбеддинги чанков и выбор срезов остаются в hash-пространстве by design; см.
[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md).

**Почему `FakeEncoder` всё ещё здесь?** `FakeEncoder` владеет hash-токенами и
эмбеддингами чанков/ANN и дефолтной детерминированной моделью (`FakeLLMBackend`), поэтому
CI, демо и форматам не нужны GPU и скачивание модели. Реальная генерация ответов — opt-in
через Ollama (`llm_backend="ollama"`, см. «Реальная локальная LLM»); opt-in реальный KVPT
v2 state (llama_cpp), opt-in real attention/tokenizer (#16/#14) и реальное обучение LoRA
остаются явными `TODO(Post-prototype)`.

**Что будет, если сменить `embed_backend` на существующей БД?** Старые векторы
капсул/чанков не ищутся в новом пространстве, пока вы не выполните
`uv run python -m capsule_memory.cli embedding rebuild --all` (капсулы/адаптеры — в
текстовом пространстве, чанки — в hash из токенов `.capsule`). Смена модели с той же
размерностью (например, 384-мерная английская и 384-мерная мультиязычная) детектится по
сохранённому `embedding_model`: при старте логируется `*_embeddings_model_mismatch`, векторы
исключаются из ANN до `embedding rebuild`, который заполняет имя новой модели. Строки после
миграции с <= 0.7.0 имеют `embedding_model = NULL` и тоже требуют rebuild.

**Где точные цифры?** Текущий main (v1.1.0): 1244 passed, 1 skipped, 12 slow-тестов
deselected, покрытие 96.91% (branch coverage), `mypy --strict` на 64 исходных файлах.
Релиз v1.0.0 проверялся на 1142 passed / 96.77%. Исторические метрики
Фазы 5 (895 tests / 96.78%) и Фазы 6 (955 tests / 96.66%)
сохранены; итоги ранних фаз описаны качественно в [docs/PHASES.ru.md](docs/PHASES.ru.md).

**Как внести вклад?** См. [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md); good first issues
перечислены там и выведены из таблицы `TODO(Post-prototype)`.

## Благодарности и related work

Этот прототип — синтез идей из: **TierKV, PMKS, MFlashKV, KVSwap, OV-Memory, GRACE-Mem,
FlashRT, LatentSkill, Micro-AGI, Fleet Semantic, Agentic JWT** — и других работ в
пространстве LLM memory / KV cache / context management. Это не заявка на новизну
какого-либо отдельного компонента; вклад — интеграция и абстракция «капсула как
единица». См. [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md), чем это отличается от
существующих работ. Внешние URL здесь намеренно не приводятся: устаревшие ссылки и
ошибки атрибуции хуже, чем отсутствие ссылки; если вы поддерживаете один из этих
проектов — исправления приветствуются.

## Лицензия

MIT — см. [LICENSE](LICENSE). Участвуя в проекте, вы соглашаетесь с
[Кодексом поведения](CODE_OF_CONDUCT.md).
