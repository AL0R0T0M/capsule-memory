# Capsule Memory v1.1.0 — stronger evidence, more backends, audit fixes

**Reference prototype, not production.** Capsule Memory v1.1.0 is a feature release on top
of v1.0.0 (prototype closed). It adds opt-in outcome-aware routing and provenance/NSI
warnings in real-LLM context, stronger Benchmark 2 evidence for 1.5B / 7B / OpenCode Go,
optional `bfloat16` artifacts, two more LLM backends (`llama_cpp` and `opencode_go`), and
documentation/security audit fixes. It remains an architecture, file-format and lifecycle
study with a tested reference implementation — not a production deployment, framework or
drop-in RAG replacement. **The API may change in Post-prototype work.**

## New in v1.1.0

- **Outcome-aware routing (opt-in, #28)** — `Settings.outcome_aware_routing` (env
  `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`, default `False`). When enabled, `_route()` excludes
  `failed` capsules on all paths (session history, ANN hits, `SEMANTIC_KNN` neighbours) and
  breaks score ties in favour of `confirmed`/`inferred` over `draft`/`unknown`;
  `archived` capsules are never routed. Default `False` keeps the previous routing and demo
  numbers.
- **Provenance/NSI warnings in real-LLM context (opt-in, #29)** —
  `Settings.include_provenance_in_context` (env
  `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`, default `False`).
  `build_llm_prompt(query, context=(), *, warnings=())` adds a bounded, sanitized
  `Warnings:` block before `User:`; `LLMBackend.generate` gains keyword-only `warnings=()`.
  Warnings cover dangling provenance, NSI rename/merge/split/deprecated/fallback/resolution
  failure, `stale`/`archived` content status and `failed` outcome for routed capsules. With
  the flag off the prompt is byte-for-byte unchanged.
- **Stronger Benchmark 2** — 21/21 deterministic system checks; 60 multi-session tasks × 3
  repeats, 12 outcome-reuse tasks × 3 and 12 provenance/NSI tasks × 3 at
  `temperature=0.3` without `llm_seed`; ablations `B` / `C_full` / `C_no_outcome` /
  `C_no_provenance`; paired cluster bootstrap 95% CIs (10,000 resamples) and per-repeat
  min/max. Results are in `docs/BENCHMARK2.md` / `.ru.md` and the sanitized artifacts
  `docs/BENCHMARK2_RESULTS_1.5B.json`, `docs/BENCHMARK2_RESULTS_7B.json` and
  `docs/BENCHMARK2_RESULTS_GO.json`:
  - **1.5B (Ollama `qwen2.5:1.5b-instruct`)**: multi-session B 176/180 vs `C_full`
    176/180 (97.8%, diff 0.0 pp, 95% CI −1.7…+1.7 pp); outcome reuse `C_full` 36/36 vs
    B 0/36 and `C_no_outcome` 0/36; provenance/NSI `C_full` 15/36 (41.7%) vs B 0/36 and
    `C_no_provenance` 4/36 (11.1%), `C_full` − `C_no_provenance` +30.6 pp
    (CI +8.3…+55.6).
  - **7B (Ollama `qwen2.5:7b-instruct`, Q4_K_M, 100% GPU)**: multi-session 180/180 vs
    180/180; outcome `C_full` 36/36 vs B/`C_no_outcome` 0/36; provenance/NSI `C_full`
    16/36 (44.4%; NSI 83.3%, provenance 5.6%) vs B 2/36 and `C_no_provenance` 1/36,
    `C_full` − `C_no_provenance` +41.7 pp (CI +16.7…+66.7).
  - **OpenCode Go reduced (subscription gateway, `deepseek-v4.1-flash`, 30 multi × 2 +
    12×3 + 12×3)**: multi-session 60/60 vs 60/60; outcome `C_full` 36/36 vs B 1/36 (a
    substring artifact) and `C_no_outcome` 0/36; provenance/NSI `C_full` 18/36 (50.0%;
    NSI 83.3%, provenance 16.7%) vs B/`C_no_provenance` 0/36, `C_full` −
    `C_no_provenance` +50.0 pp (CI +25.0…+75.0).
  - **Honest limits**: small synthetic tasks; 1.5B / 7B full and a reduced OpenCode Go run
    only; OpenCode Go is a subscription gateway for strong open models, **not frontier**;
    frontier OpenAI/Anthropic APIs were not measured (no API key/budget); there is no
    `llm_seed` yet (#33), so repeats estimate sampling variability but cannot reproduce
    exact sampling. Overall provenance/NSI success stays low and the 95% CIs overlap
    across models; NSI status warnings are followed better than provenance warnings.
- **Optional `bfloat16` storage for ADPT/KVPT (#19)** — `adapter_dtype` / `kv_dtype` (and
  CLI `--dtype`) accept `bfloat16` alongside `float32` / `float16`; format version stays 1
  and existing float32/float16 bytes, defaults and raw-bytes content hashes are unchanged.
- **Optional `llama_cpp` backend (issue #20)** — `llm_backend="llama_cpp"` runs a local
  GGUF in-process through `llama-cpp-python` installed with the optional extra
  (`uv sync --extra llama-cpp`); Settings `llm_model_path` and `llm_n_gpu_layers`
  (default `0`; `-1` = all layers); lazy import, shared prompt + warnings, clear
  `LLMUnavailableError` hints; default `llm_backend="fake"` unchanged; persistent native
  state files (`state_save_file`/`state_load_file`) are deferred to #38.
- **OpenCode Go backend** — `llm_backend="opencode_go"` uses `OpenAICompatBackend`
  (stdlib `urllib` only): `GET {base}/v1/models` availability check and
  `POST {base}/openai/v1/chat/completions`, with `build_llm_prompt` split into system/user
  messages, a stable `x-opencode-session` header and an explicit `User-Agent`. The key is
  read from `OPENCODE_API_KEY` at request time only and is never stored, logged or
  committed. `Settings.llm_opencode_base_url` defaults to
  `https://opencode.ai/inference/go`; the Ollama `llm_base_url` default is unchanged.
  Clear `LLMUnavailableError` messages cover missing key, 401/403, 429,
  404/model-not-found, timeout, connection errors, invalid JSON and empty responses.
- **Audit fixes (#39/#40)** — `.env` and `.env.*` are ignored by git and a placeholder-only
  `.env.example` is tracked; README/CONTRIBUTING (EN/RU) explain copying it to `.env` for
  local keys. Documentation was refreshed for v1.1.0 (`docs/PUBLISHING.md`, GitHub About,
  `TODO(Post-prototype)` row and CONTRIBUTING entry for open #33, exact flag names in
  README, docstrings/help/`slow` marker/comments); no code behavior changed.

## Still included from v1.0.0

Everything from v1.0.0 remains: all six phases and the post-prototype work from 0.7.0 to
0.11.0 — multilingual `fastembed` (0.7.0), `embedding_model` metadata and outcome
calibration (0.8.0), transitive `archive_transitive` cascade (0.9.0), `float16` ADPT/KVPT
(0.10.0) and opt-in Ollama generation (0.11.0); capsule format v1, SQLite + ANN index,
append-only NSI dictionary, status GC with provenance, LoRA adapter bank, KV checkpoints
and background prefetch.

## Quick start

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

Optional extras, services and local keys are opt-in:

```bash
uv sync --extra fastembed                 # real text embeddings (RU + EN)
uv sync --extra llama-cpp                 # optional in-process GGUF backend
ollama pull qwen2.5:1.5b-instruct         # external Ollama + 1.5B model
export CAPSULE_MEMORY_LLM_BACKEND=ollama  # default remains "fake"
cp .env.example .env                      # local keys only; .env is gitignored
# export OPENCODE_API_KEY="..."           # env only for llm_backend="opencode_go"
uv run python -m capsule_memory.cli llm status
uv run pytest -q -m slow                  # slow real-model tests; skip if unavailable
```

See the README ([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.ru.md)), the
architecture document
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.ru.md))
and Benchmark 2
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/BENCHMARK2.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/BENCHMARK2.ru.md))
for formats, invariants, evidence and the full `TODO(Post-prototype)` table.

## What this release is not

- **Not production-ready.** The API, storage formats and behavior may change in
  Post-prototype work; use it as a reference and starting point, not as a deployed system.
- **Still fake/mock where stated:** KV checkpoint layers are SHAKE-256 generated, real
  attention for `attention_ema` is not implemented, LoRA adapters are fake-applied and
  there is no real LoRA training/composition, and chunk/ANN tokens still use hash tokens
  rather than a real model tokenizer. Real KV values (#13), real attention (#14), real
  LoRA training/composition (#15), a real chunk tokenizer/encoder (#16), the `transformers`
  backend and native llama.cpp state persistence (#38) remain `TODO(Post-prototype)`.
- **Benchmark 2 is not a frontier claim.** It covers synthetic tasks on 1.5B, 7B and a
  reduced OpenCode Go run; it is honest evidence for the differentiating features
  (outcome reuse, provenance/NSI warnings), not a general quality or performance claim.
  Benchmark 1 and the frozen result artifacts were not changed by this release.
- **Open issues remain:** #13–#18, #21, #33, #38.

## Verification at release

- `uv run ruff check src tests scripts benchmarks benchmarks2` — clean.
- `uv run mypy --strict src` — clean on 64 source files.
- `uv run pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` —
  **1244 passed, 1 skipped, 12 slow deselected**, **96.91%** branch coverage.
- `uv run pytest -q -m slow` — **11 passed, 1 skipped** (`llama_cpp` smoke skips without a
  GGUF file).
- `uv run python -m capsule_memory.cli.demo` — exit 0,
  `outcomes: confirmed=4, inferred=1, unknown=1, failed=2, draft=1`.
- `uv run python examples/quickstart.py` — exit 0.
- `uv lock --check` — OK; `llama-cpp-python` is not installed without the extra.
- CI on `main` is green before the release.

## Feedback

Bug reports, architecture critique and Post-prototype proposals are welcome via GitHub
issues: https://github.com/AL0R0T0M/capsule-memory/issues

---

# Capsule Memory v1.1.0 — больше доказательств, больше бэкендов, исправления аудита

**Референсный прототип, не production.** Capsule Memory v1.1.0 — feature-релиз поверх
v1.0.0 (прототип закрыт). Он добавляет opt-in outcome-aware routing и предупреждения
provenance/NSI в real-LLM-контексте, усиленное доказательство Benchmark 2 для 1.5B / 7B /
OpenCode Go, опциональные артефакты `bfloat16`, ещё два LLM-бэкенда (`llama_cpp` и
`opencode_go`) и исправления аудита по документации/безопасности. Это по-прежнему
исследование архитектуры, форматов файлов и жизненного цикла с протестированной
референсной реализацией — не production-развёртывание, не фреймворк и не drop-in замена
RAG. **API может измениться в Post-prototype работе.**

## Новое в v1.1.0

- **Outcome-aware routing (opt-in, #28)** — `Settings.outcome_aware_routing` (env
  `CAPSULE_MEMORY_OUTCOME_AWARE_ROUTING`, дефолт `False`). При включении `_route()`
  исключает `failed`-капсулы на всех путях (история сессии, ANN-хиты, соседи
  `SEMANTIC_KNN`) и разрешает равенство score в пользу `confirmed`/`inferred` против
  `draft`/`unknown`; `archived`-капсулы не маршрутизируются никогда. Дефолт `False`
  сохраняет прежнее поведение и demo-числа.
- **Предупреждения provenance/NSI в real-LLM-контексте (opt-in, #29)** —
  `Settings.include_provenance_in_context` (env
  `CAPSULE_MEMORY_INCLUDE_PROVENANCE_IN_CONTEXT`, дефолт `False`).
  `build_llm_prompt(query, context=(), *, warnings=())` добавляет ограниченный по длине и
  очищенный блок `Warnings:` перед `User:`; `LLMBackend.generate` получает keyword-only
  `warnings=()`. Предупреждения покрывают dangling provenance, NSI
  rename/merge/split/deprecated/fallback/ошибку резолва, `stale`/`archived` контентный
  статус и `failed` outcome для routed-капсул. При выключенном флаге промпт байт-в-байт
  прежний.
- **Усиленный Benchmark 2** — 21/21 детерминированная системная проверка; 60
  multi-session задач × 3 повтора, 12 outcome-reuse задач × 3 и 12 provenance/NSI задач ×
  3 при `temperature=0.3` без `llm_seed`; ablations `B` / `C_full` / `C_no_outcome` /
  `C_no_provenance`; парные cluster bootstrap 95% CI (10 000 ресемплов) и min/max по
  повторам. Результаты — в `docs/BENCHMARK2.md` / `.ru.md` и санитизированных артефактах
  `docs/BENCHMARK2_RESULTS_1.5B.json`, `docs/BENCHMARK2_RESULTS_7B.json` и
  `docs/BENCHMARK2_RESULTS_GO.json`:
  - **1.5B (Ollama `qwen2.5:1.5b-instruct`)**: multi-session B 176/180 vs `C_full`
    176/180 (97,8%, разница 0,0 п.п., 95% CI −1,7…+1,7 п.п.); outcome reuse `C_full`
    36/36 vs B 0/36 и `C_no_outcome` 0/36; provenance/NSI `C_full` 15/36 (41,7%) vs B 0/36
    и `C_no_provenance` 4/36 (11,1%), `C_full` − `C_no_provenance` +30,6 п.п.
    (CI +8,3…+55,6).
  - **7B (Ollama `qwen2.5:7b-instruct`, Q4_K_M, 100% GPU)**: multi-session 180/180 vs
    180/180; outcome `C_full` 36/36 vs B/`C_no_outcome` 0/36; provenance/NSI `C_full`
    16/36 (44,4%; NSI 83,3%, provenance 5,6%) vs B 2/36 и `C_no_provenance` 1/36,
    `C_full` − `C_no_provenance` +41,7 п.п. (CI +16,7…+66,7).
  - **OpenCode Go reduced (шлюз по подписке, `deepseek-v4.1-flash`, 30 multi × 2 + 12×3 +
    12×3)**: multi-session 60/60 vs 60/60; outcome `C_full` 36/36 vs B 1/36
    (substring-артефакт) и `C_no_outcome` 0/36; provenance/NSI `C_full` 18/36 (50,0%;
    NSI 83,3%, provenance 16,7%) vs B/`C_no_provenance` 0/36, `C_full` −
    `C_no_provenance` +50,0 п.п. (CI +25,0…+75,0).
  - **Честные ограничения**: малые синтетические задачи; только 1.5B / 7B full и
    reduced-прогон OpenCode Go; OpenCode Go — шлюз по подписке для сильных открытых
    моделей, **не frontier**; frontier OpenAI/Anthropic API не измерялись (нет ключа/
    бюджета); `llm_seed` пока нет (#33), поэтому повторы оценивают вариативность
    сэмплирования, но не воспроизводят его точно. Общий успех provenance/NSI остаётся
    низким, а 95% CI перекрываются между моделями; NSI-предупреждения выполняются лучше
    provenance-предупреждений.
- **Опциональное хранение `bfloat16` для ADPT/KVPT (#19)** — `adapter_dtype` /
  `kv_dtype` (и CLI `--dtype`) принимают `bfloat16` наряду с `float32` / `float16`;
  версия формата остаётся 1, байты float32/float16, дефолты и content hash по сырым
  байтам не меняются.
- **Опциональный backend `llama_cpp` (issue #20)** — `llm_backend="llama_cpp"` запускает
  локальный GGUF in-process через `llama-cpp-python`, устанавливаемый опциональным extra
  (`uv sync --extra llama-cpp`); настройки `llm_model_path` и `llm_n_gpu_layers` (дефолт
  `0`; `-1` — все слои); ленивый импорт, общий промпт + warnings, понятные подсказки
  `LLMUnavailableError`; дефолт `llm_backend="fake"` не изменён; файловая persistence
  нативного состояния (`state_save_file`/`state_load_file`) отложена в #38.
- **Backend OpenCode Go** — `llm_backend="opencode_go"` использует `OpenAICompatBackend`
  (только stdlib `urllib`): проверка доступности `GET {base}/v1/models` и генерация
  `POST {base}/openai/v1/chat/completions`, `build_llm_prompt` разделяется на system/user
  сообщения, стабильный заголовок `x-opencode-session` и явный `User-Agent`. Ключ
  читается только из `OPENCODE_API_KEY` в момент запроса и никогда не хранится, не
  логируется и не коммитится. `Settings.llm_opencode_base_url` по умолчанию —
  `https://opencode.ai/inference/go`; дефолт `llm_base_url` для Ollama не меняется.
  Понятные `LLMUnavailableError` покрывают отсутствующий ключ, 401/403, 429,
  404/model-not-found, timeout, ошибки соединения, битый JSON и пустой ответ.
- **Исправления аудита (#39/#40)** — `.env` и `.env.*` теперь игнорируются git, а
  `.env.example` только с плейсхолдерами отслеживается; README/CONTRIBUTING (EN/RU)
  объясняют копирование его в `.env` для локальных ключей. Документация обновлена под
  v1.1.0 (`docs/PUBLISHING.md`, About на GitHub, строка `TODO(Post-prototype)` и запись в
  CONTRIBUTING для открытого #33, точные имена флагов в README, docstring/help/маркер
  `slow`/комментарии); поведение кода не менялось.

## Что осталось включённым с v1.0.0

Всё из v1.0.0 сохранено: все шесть фаз и пост-прототипная работа от 0.7.0 до 0.11.0 —
мультиязычный `fastembed` (0.7.0), метаданные `embedding_model` и калибровка outcome
(0.8.0), транзитивный каскад `archive_transitive` (0.9.0), `float16` для ADPT/KVPT
(0.10.0) и opt-in генерация через Ollama (0.11.0); формат капсулы v1, индекс SQLite + ANN,
append-only словарь НСИ, GC статусов с provenance, банк LoRA-адаптеров, KV-чекпоинты и
фоновый prefetch.

## Быстрый старт

```bash
uv sync
uv run python -m capsule_memory.cli.demo
uv run pytest -q
```

Опциональные extras, сервисы и локальные ключи включаются явно:

```bash
uv sync --extra fastembed                 # реальные текстовые эмбеддинги (RU + EN)
uv sync --extra llama-cpp                 # опциональный in-process GGUF-бэкенд
ollama pull qwen2.5:1.5b-instruct         # внешняя Ollama + модель 1.5B
export CAPSULE_MEMORY_LLM_BACKEND=ollama  # дефолт остаётся "fake"
cp .env.example .env                      # только локальные ключи; .env в .gitignore
# export OPENCODE_API_KEY="..."           # только env для llm_backend="opencode_go"
uv run python -m capsule_memory.cli llm status
uv run pytest -q -m slow                  # slow-тесты реальных моделей; skip если недоступно
```

Форматы, инварианты, доказательства и полная таблица `TODO(Post-prototype)` — в README
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/README.ru.md)), документе
архитектуры
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/ARCHITECTURE.ru.md))
и Benchmark 2
([English](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/BENCHMARK2.md),
[Русский](https://github.com/AL0R0T0M/capsule-memory/blob/main/docs/BENCHMARK2.ru.md)).

## Чем этот релиз не является

- **Не production-ready.** API, форматы хранения и поведение могут измениться в
  Post-prototype работе; используйте проект как референс и отправную точку, а не как
  развёрнутую систему.
- **Где указано fake/mock — это по-прежнему mock:** слои KV-чекпоинтов генерируются
  SHAKE-256, реальное внимание для `attention_ema` не реализовано, LoRA-адаптеры
  применяются fake-образом и реального обучения/композиции LoRA нет, а токены
  чанков/ANN остаются hash-токенами, а не токенами реального токенизатора. Реальные
  KV-значения (#13), внимание (#14), обучение/композиция LoRA (#15), реальный
  токенизатор/энкодер чанков (#16), `transformers`-бэкенд и файловая persistence
  нативного состояния llama.cpp (#38) остаются в `TODO(Post-prototype)`.
- **Benchmark 2 — не frontier-заявление.** Это синтетические задачи на 1.5B, 7B и
  reduced-прогоне OpenCode Go; честное доказательство для различающих возможностей
  (outcome reuse, provenance/NSI warnings), а не общее заявление о качестве или
  производительности. Benchmark 1 и замороженные артефакты результатов этим релизом не
  изменялись.
- **Открытые issues остаются:** #13–#18, #21, #33, #38.

## Проверки на релизе

- `uv run ruff check src tests scripts benchmarks benchmarks2` — чисто.
- `uv run mypy --strict src` — чисто, 64 исходных файла.
- `uv run pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` —
  **1244 passed, 1 skipped, 12 slow deselected**, покрытие **96.91%** (branch coverage).
- `uv run pytest -q -m slow` — **11 passed, 1 skipped** (smoke `llama_cpp` пропускается
  без GGUF-файла).
- `uv run python -m capsule_memory.cli.demo` — exit 0,
  `outcomes: confirmed=4, inferred=1, unknown=1, failed=2, draft=1`.
- `uv run python examples/quickstart.py` — exit 0.
- `uv lock --check` — OK; `llama-cpp-python` не устанавливается без extra.
- CI на `main` зелёный перед релизом.

## Обратная связь

Баги, критика архитектуры и предложения для Post-prototype приветствуются в GitHub
issues: https://github.com/AL0R0T0M/capsule-memory/issues
