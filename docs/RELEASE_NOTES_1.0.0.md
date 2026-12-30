# Capsule Memory v1.0.0 — prototype closed

**Reference prototype, not production.** Capsule Memory v1.0.0 closes the reference
prototype: all six phases and the post-prototype work from 0.7.0 to 0.11.0 are included.
It is an architecture, file-format and lifecycle study with a tested reference
implementation — not a production deployment, framework or drop-in RAG replacement.
**The API may change in Post-prototype work.**

## What is included

- **Capsules** — one successful attempt (query, tool trace, answer, chunks) stored as a
  binary `.capsule` file with provenance edges, content status, NSI group and optional
  adapter/agent metadata.
- **Index and storage tiers** — SQLite + in-memory ANN index; bounded RAM caches
  (`SliceCache`, `PrefetchCache`, `AdapterCache`); durable `.capsule`, `.adpt`, `.kvpt` and
  `index.db` artifacts on disk.
- **NSI and GC** — append-only versioned dictionary for groups and agents, status axes
  (`content_status` vs `cache_status`), checked `delete_capsule` cascades and provenance
  dangling.
- **Adapter bank** — LoRA-shaped ADPT artifacts, adapter routing by explicit id, agent or
  semantic similarity, and optional `float16` ADPT storage.
- **KV checkpoints and prefetch** — KVPT checkpoint structure, demand-load/prefetch caches
  and background prefetch with outcome filtering.
- **Semantic layer** — optional `fastembed` text embeddings (multilingual RU + EN model
  setting), semantic adapter routing and margin-based outcome detection with a heuristic
  fallback and question/request guard.
- **Turn pipeline** — sliding buffer, demand-loaded slices, provenance, caching, rotation
  into draft capsules, outcome tracking and prefetch.
- **Opt-in real local LLM** — `OllamaBackend` over standard-library HTTP
  (`llm_backend="ollama"`, CLI `llm status` / `llm generate`). The default remains the
  deterministic `FakeLLMBackend` (`llm_backend="fake"`); there is no silent fallback and no
  new mandatory dependency.
- **Post-prototype releases since v0.6.0** — multilingual fastembed (0.7.0),
  `embedding_model` metadata and outcome calibration (0.8.0), transitive
  `archive_transitive` cascade (0.9.0), `float16` ADPT/KVPT (0.10.0) and opt-in Ollama
  generation (0.11.0). All prototype issues are closed.

## Quick start

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

Optional extras and services are opt-in:

```bash
uv sync --extra fastembed                 # real text embeddings (RU + EN)
ollama pull qwen2.5:1.5b-instruct         # external Ollama + 1.5B model
export CAPSULE_MEMORY_LLM_BACKEND=ollama  # default remains "fake"
uv run python -m capsule_memory.cli llm status
uv run pytest -q -m slow                  # slow real-model tests; skip if unavailable
```

See the README ([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.ru.md)) and the
architecture document
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.ru.md))
for formats, invariants and the full `TODO(Post-prototype)` table.

## What this release is not

- **Not production-ready.** The API, storage formats and behavior may change in
  Post-prototype work; use it as a reference and starting point, not as a deployed system.
- **Still fake/mock where stated:** KV checkpoint layers are SHAKE-256 generated, real
  attention for `attention_ema` is not implemented, LoRA adapters are fake-applied and
  there is no real LoRA training/composition, and chunk/ANN tokens still use hash tokens
  rather than a real model tokenizer. Real KV values, real attention, real LoRA training,
  real chunk tokenization and other LLM backends (`llama.cpp`, `transformers`) remain
  `TODO(Post-prototype)`.
- **No benchmark claim.** No A/B/C benchmark or runtime-performance claim is made in
  v1.0.0; benchmarking is a separate Post-prototype task.

## Verification at release

- `uv run ruff check src tests scripts` — clean.
- `uv run mypy --strict src` — clean on 61 source files.
- `uv run pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` —
  **1142 passed, 1 skipped, 9 slow deselected**, **96.77%** branch coverage.
- `uv run python -m capsule_memory.cli.demo` — exit 0,
  `outcomes: confirmed=4, inferred=1, unknown=1, failed=2, draft=1`.
- `uv run python examples/quickstart.py` — exit 0.
- Slow real-model tests are excluded from baseline CI; Ollama tests skip with a clear
  reason when the server/model is unavailable.

## Feedback

Bug reports, architecture critique and Post-prototype proposals are welcome via GitHub
issues: https://github.com/AL0R0T0M/capsule-memory/issues

---

# Capsule Memory v1.0.0 — прототип закрыт

**Референсный прототип, не production.** Capsule Memory v1.0.0 закрывает референсный
прототип: включены все шесть фаз и пост-прототипная работа от 0.7.0 до 0.11.0. Это
исследование архитектуры, форматов файлов и жизненного цикла с протестированной
референсной реализацией — не production-развёртывание, не фреймворк и не drop-in замена
RAG. **API может измениться в Post-prototype работе.**

## Что входит в релиз

- **Капсулы** — одна успешная попытка (запрос, trace инструментов, ответ, чанки) в
  бинарном `.capsule`-файле с рёбрами provenance, контентным статусом, группой НСИ и
  опциональными метаданными адаптеров/агента.
- **Индекс и уровни хранения** — SQLite + in-memory ANN; ограниченные RAM-кэши
  (`SliceCache`, `PrefetchCache`, `AdapterCache`); долговременные артефакты `.capsule`,
  `.adpt`, `.kvpt` и `index.db` на диске.
- **НСИ и GC** — append-only версионируемый словарь групп и агентов, оси статусов
  (`content_status` vs `cache_status`), проверяемые каскады `delete_capsule` и
  provenance-dangling.
- **Банк адаптеров** — ADPT-артефакты LoRA-структуры, маршрутизация адаптеров по явному
  id, агенту или семантическому сходству, опциональное хранение ADPT в `float16`.
- **KV-чекпоинты и prefetch** — структура KVPT-чекпоинтов, demand-load/prefetch-кэши и
  фоновый prefetch с фильтрацией по outcome.
- **Семантический слой** — опциональные текстовые эмбеддинги `fastembed` (настройка
  мультиязычной модели RU + EN), семантический роутинг адаптеров и margin-based
  outcome-детектор с heuristic-fallback и guard'ом вопросов/запросов.
- **Pipeline хода** — скользящий буфер, demand-loaded срезы, provenance, кэширование,
  ротация в draft-капсулы, отслеживание outcome и prefetch.
- **Opt-in реальная локальная LLM** — `OllamaBackend` через стандартный HTTP
  (`llm_backend="ollama"`, CLI `llm status` / `llm generate`). Дефолтом остаётся
  детерминированный `FakeLLMBackend` (`llm_backend="fake"`); тихого fallback и новых
  обязательных зависимостей нет.
- **Пост-прототипные релизы после v0.6.0** — мультиязычный fastembed (0.7.0), метаданные
  `embedding_model` и калибровка outcome (0.8.0), транзитивный каскад
  `archive_transitive` (0.9.0), `float16` для ADPT/KVPT (0.10.0) и opt-in генерация через
  Ollama (0.11.0). Все issues прототипа закрыты.

## Быстрый старт

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

Опциональные extras и сервисы включаются явно:

```bash
uv sync --extra fastembed                 # реальные текстовые эмбеддинги (RU + EN)
ollama pull qwen2.5:1.5b-instruct         # внешняя Ollama + модель 1.5B
export CAPSULE_MEMORY_LLM_BACKEND=ollama  # дефолт остаётся "fake"
uv run python -m capsule_memory.cli llm status
uv run pytest -q -m slow                  # slow-тесты реальных моделей; skip если недоступно
```

Форматы, инварианты и полная таблица `TODO(Post-prototype)` — в README
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.ru.md)) и документе
архитектуры
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.ru.md)).

## Чем этот релиз не является

- **Не production-ready.** API, форматы хранения и поведение могут измениться в
  Post-prototype работе; используйте проект как референс и отправную точку, а не как
  развёрнутую систему.
- **Где указано fake/mock — это по-прежнему mock:** слои KV-чекпоинтов генерируются
  SHAKE-256, реальное внимание для `attention_ema` не реализовано, LoRA-адаптеры
  применяются fake-образом и реального обучения/композиции LoRA нет, а токены
  чанков/ANN остаются hash-токенами, а не токенами реального токенизатора. Реальные
  KV-значения, внимание, обучение LoRA, токенизация чанков и другие LLM-бэкенды
  (`llama.cpp`, `transformers`) остаются в `TODO(Post-prototype)`.
- **Заявлений о бенчмарке нет.** В v1.0.0 нет A/B/C-бенчмарка и заявлений о
  производительности; бенчмарк — отдельная задача Post-prototype.

## Проверки на релизе

- `uv run ruff check src tests scripts` — чисто.
- `uv run mypy --strict src` — чисто, 61 исходный файл.
- `uv run pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` —
  **1142 passed, 1 skipped, 9 slow deselected**, покрытие **96.77%** (branch coverage).
- `uv run python -m capsule_memory.cli.demo` — exit 0,
  `outcomes: confirmed=4, inferred=1, unknown=1, failed=2, draft=1`.
- `uv run python examples/quickstart.py` — exit 0.
- Slow-тесты реальных моделей исключены из базового CI; Ollama-тесты пропускаются с
  понятной причиной, если сервер/модель недоступны.

## Обратная связь

Баги, критика архитектуры и предложения для Post-prototype приветствуются в GitHub
issues: https://github.com/AL0R0T0M/capsule-memory/issues
