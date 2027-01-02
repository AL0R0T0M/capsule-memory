# Capsule Memory — post-prototype plan

**Status:** active staging branch `post-prototype`; version `2.0.0.dev0`.
**Base specification:** `main` at `v1.1.0` (prototype closed, 1244 tests, Latest GitHub
Release v1.1.0). The `main` branch is the frozen specification and evidence base; it is
not changed by this plan.

## Purpose

Turn the Phase 1–6 reference prototype into a library with real, opt-in model-backed
capabilities and a thin runtime around it, without breaking the v1 artifact contract or
the deterministic defaults (`fake`, `hash`, `float32`). Phase 1 closes the known fake/mock
gaps, Phase 2 measures the result with Benchmark 3, Phase 3 adds a production-lite runtime.

## Branch, release and version policy

- **`post-prototype` is a staging branch, not a release branch.** It is **never merged
  into `main` without an explicit instruction from the maintainer**. `main` stays at
  `v1.1.0` unless a future decision promotes the branch (or an extracted repository).
- Work arrives as PRs **into `post-prototype`** (base = `post-prototype`), never into
  `main`. `Refs #N` is used while work is only on this branch; `Closes #N` is used only
  when the change is actually in the repository's default branch/release.
- **Version on the branch:** `2.0.0.dev0` (`pyproject.toml`, `capsule_memory.__version__`,
  `capsule_memory_runtime.__version__`, `uv.lock`). `main` stays `1.1.0`. No tag or
  GitHub Release is created from this branch until a promotion decision.
- **Syncing `main` → `post-prototype`** is done with a merge commit (`git merge main`),
  **never rebase**, so history and provenance of main commits are preserved.
- Branch changes must keep the baseline green: `ruff`, `mypy --strict src`,
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80`, `uv lock --check`;
  demo numbers (`confirmed=4, inferred=1, unknown=1, failed=2, draft=1`), Benchmark 1 and
  the frozen Benchmark 2 artifacts/results stay unchanged unless a separate,
  explicitly-scoped benchmark change is requested.

## Repository structure for clean extraction

```
src/capsule_memory/          library: core/, format/, index/, cache/, buffer/, runtime/,
                             nsi/, gc/, cli/ — formats, models, deterministic defaults
src/capsule_memory_runtime/  NEW runtime package: FastAPI, Docker, retry/timeout,
                             observability, backup/restore, real backend orchestration
docs/POST_PROTOTYPE.md       this plan (EN + RU)
docs/POST_PROTOTYPE_RESULTS/ later: Benchmark 3 and post-prototype evidence (not created yet)
```

- **`capsule_memory`** remains the library. Format extensions are allowed only if
  **backward compatible**: v1 artifacts stay readable, v1 `content_hash` values do not
  change, and new layouts use a new format version (for example KVPT v2).
- **`capsule_memory_runtime`** holds runtime-specific code only. It is not imported by
  `capsule_memory` (dependency direction: runtime → library). During extraction the
  package moves to the `capsule-memory-runtime` repository together with its tests,
  Dockerfile and runtime `pyproject.toml`; `capsule-memory` becomes a pinned dependency.
- **Extraction path:** `git subtree split --prefix=src/capsule_memory_runtime` (or
  `git filter-repo --path src/capsule_memory_runtime`) into a dedicated repository.
  Because runtime code never lives in `src/capsule_memory/`, no library history has to be
  rewritten. Library release cadence stays independent (SemVer, v1-compatible readers).
- Nothing in `src/capsule_memory/` may import `capsule_memory_runtime`; import-boundary
  tests are added when the runtime package receives its first code.

## Phase 1 — closing the fake/mock gaps

Each item is opt-in, keeps the deterministic default, and follows the same pattern:
provider boundary separate from the hash/mock generator → versioned artifact or hook →
mock tests + slow real-model test that skips with a clear reason when the optional
package/model is unavailable → documentation EN + RU.

| Step | Gap | Scope | Status |
|---|---|---|---|
| 1.1 | Real KV checkpoints (#13) | KVPT v2 with raw `llama_cpp` state bytes, `model_fingerprint`, `state_sha256`, `prefix_sha256`/`prefix_token_count` same-prefix guard, in-memory `save_state`/`load_state`, opt-in `kv_real_state=False`, fallback to prefill | implemented on `post-prototype` (`feat/kvpt-v2-real-state`); native file persistence stays in 1.5 (#38); issue #13 stays open until promotion |
| 1.2 | Real tokenizer/encoder (#16) | opt-in `TokenizerBackend` (`hash` default, `llama_cpp`, `transformers`) for `encode`/`decode`/`answer_tokens`/`tokenizer_id`/`tokenizer_backend` META; hash capsules/META unchanged; chunk ANN/embeddings stay feature-hashed (real chunk ANN is a separate follow-up) | implemented on `post-prototype` (open until promotion) |
| 1.3 | Real LoRA (#15) | real adapter weights/application via `llama_cpp` / `transformers`; API models do not apply LoRA (metadata only); ADPT v1 stays readable | planned |
| 1.4 | Real attention (#14) | opt-in `AttentionProvider` (`proxy` default, `transformers` with `output_attentions=True` + matching `tokenizer_backend="transformers"` model id) updates slice/capsule `attention_ema` from attention mass; API models (`opencode_go`/`ollama`) stay on proxy; `llama_cpp` attention is TODO (no attention weights in the public API); `attention_source`/`attention_fallbacks` in `TurnOutput`/logs; `attention status` CLI | implemented on `post-prototype` (open until promotion) |
| 1.5 | Native llama.cpp state files (#38) | `state_save_file` / `state_load_file` native persistence with versioned model/context checksum, separate from KVPT; explicit opt-in | planned |

**Real KV is same-prefix only.** A real state checkpoint is a snapshot of a llama.cpp
context for an exact token prefix. KVPT v2 is **not universal memory** and must never be
spliced into the middle of a different context (RoPE/attention positions would be wrong).
Reuse is allowed only when `model_fingerprint`, `n_ctx`, `tokenizer_id`, `state_sha256`
and the token-prefix hash match; otherwise the state is rejected and the caller falls back
to a full prefill. The v1 fake KVPT format remains supported and unchanged.

**Backend capability boundaries:** real KV and real attention/LoRA application are
available only through local model backends (`llama_cpp`; later `transformers` where
applicable). API/completion backends (`opencode_go`, and `ollama` for state capture)
supply generation only; they do not expose KV, attention weights or adapter application —
for them adapters stay metadata and KV checkpoints stay fake or absent.

## Phase 2 — Benchmark 3

Benchmark 3 (`benchmarks3/`, results in `docs/BENCHMARK3_RESULTS.json` and
`docs/BENCHMARK3.md`/`.ru.md`) builds on Benchmark 2 with three levels:

- **L1 — public tasks:** reproducible public datasets/prompts, multiple models, fixed
  seeds where available (`llm_seed`, #33), per-task and aggregate quality.
- **L2 — differentiators:** capsule memory vs RAG vs truncation on provenance, GC,
  NSI redirects, outcome reuse, real KV same-prefix reuse (tokens/latency/VRAM) and
  real adapter routing; ablations with paired cluster bootstrap CIs, as in Benchmark 2.
- **L3 — operational:** restart/restore, cache and persistence behaviour, backup/restore,
  retry/timeout and redaction checks for the production-lite runtime.

Status: `benchmarks3/` (adapters, dataset loaders/sampling, judge, L2 tasks, CLI, mock
tests) is on `post-prototype` (`2.0.0.dev0`); the results PR adds an L1 pilot (32 trials),
L2 (160 trials) and L3 operational metrics in `docs/BENCHMARK3_RESULTS.json` with tables
and honest conclusions in `docs/BENCHMARK3.md`/`.ru.md`. A follow-up expanded L1 pilot with
`hy4-flash` + fastembed multilingual (152 trials, `docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`)
is also on `post-prototype`. The agreed reduced L1, full L1 and BEAM remain `not measured
(budget / gateway latency)`; competitors are `not measured (no key/SDK)`.

Benchmark 1 and Benchmark 2 artifacts (`docs/BENCHMARK_RESULTS_1.5B.json`,
`docs/BENCHMARK2_RESULTS_*.json`) are frozen and are not rewritten by Benchmark 3.

## Phase 3 — production-lite runtime

All runtime code lives in `src/capsule_memory_runtime/`:

- **P0:** structured observability (logs/metrics/traces), retry/timeout policies around
  real backends, secret redaction (keys only from environment, never logged), health and
  readiness checks, graceful shutdown.
- **P1:** FastAPI service (turns, sessions, capsules, GC, adapters, KV), Dockerfile and
  compose profile, backup/restore of index + artifacts, security baseline (auth token,
  redaction, rate limits, no secrets in images or logs).

Production-lite is still a reference implementation, not a production-ready product.

## Out of scope for the first post-prototype iterations

- Merging `post-prototype` into `main` or creating a `2.0.0` tag without an explicit
  decision.
- New mandatory dependencies (optional extras only; `llama-cpp-python` already exists;
  `transformers`/`peft` only if a later step needs them).
- Rewriting v1 formats or changing v1 `content_hash` values; changing deterministic
  defaults, demo numbers, or frozen benchmark artifacts.
- Universal cross-context KV reuse, KV writes into a middle of another context, API-model
  KV/attention/LoRA application.

## Open issues tracked by this plan

#13 (real KV — implemented on `post-prototype`, open until promotion), #14 (real attention — implemented on `post-prototype` via transformers, open until promotion; llama_cpp attention TODO), #15 (real LoRA),
#16 (real tokenizer — implemented on `post-prototype`, open until promotion; real chunk ANN is a follow-up), #21 (standalone core extraction), #33 (`llm_seed` for
reproducible generation), #38 (persistent native llama.cpp state files). Issues #13–#18
stay open while the work lives only on `post-prototype`; they are closed when the change
reaches `main` or is promoted/extracted.

---

# Capsule Memory — план пост-прототипа

**Статус:** активная staging-ветка `post-prototype`; версия `2.0.0.dev0`.
**Базовая спецификация:** `main` на `v1.1.0` (прототип закрыт, 1244 теста, Latest GitHub
Release v1.1.0). `main` — замороженная спецификация и база доказательств; этим планом он
не меняется.

## Цель

Превратить референсный прототип Фаз 1–6 в библиотеку с реальными opt-in возможностями на
реальных моделях и тонким runtime поверх неё, не ломая контракт v1-артефактов и
детерминированные дефолты (`fake`, `hash`, `float32`). Фаза 1 закрывает известные
fake/mock-дыры, Фаза 2 измеряет результат в Benchmark 3, Фаза 3 добавляет
production-lite runtime.

## Политика ветки, релизов и версии

- **`post-prototype` — staging-ветка, не релизная.** Она **никогда не мержится в `main`
  без явного указания мейнтейнера**. `main` остаётся на `v1.1.0`, пока будущее решение
  не продвинет ветку (или выделенный репозиторий).
- Работа приходит PR'ами **в `post-prototype`** (base = `post-prototype`), не в `main`.
  `Refs #N` используется, пока изменение есть только в этой ветке; `Closes #N` — только
  когда изменение реально попало в default-ветку/релиз репозитория.
- **Версия в ветке:** `2.0.0.dev0` (`pyproject.toml`, `capsule_memory.__version__`,
  `capsule_memory_runtime.__version__`, `uv.lock`). `main` остаётся `1.1.0`. Тег и GitHub
  Release из этой ветки не создаются до решения о продвижении.
- **Синхронизация `main` → `post-prototype`** выполняется merge-коммитом
  (`git merge main`), **без rebase**, чтобы сохранять историю и provenance коммитов main.
- Изменения ветки держат baseline зелёным: `ruff`, `mypy --strict src`,
  `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80`, `uv lock --check`;
  demo-числа (`confirmed=4, inferred=1, unknown=1, failed=2, draft=1`), Benchmark 1 и
  замороженные артефакты/результаты Benchmark 2 не меняются, если не запрошено отдельное
  явно ограниченное изменение бенчмарка.

## Структура репозитория для чистого выделения

```
src/capsule_memory/          библиотека: core/, format/, index/, cache/, buffer/, runtime/,
                             nsi/, gc/, cli/ — форматы, модели, детерминированные дефолты
src/capsule_memory_runtime/  НОВЫЙ runtime-пакет: FastAPI, Docker, retry/timeout,
                             observability, backup/restore, оркестрация реальных backend'ов
docs/POST_PROTOTYPE.md       этот план (EN + RU)
docs/POST_PROTOTYPE_RESULTS/ позже: Benchmark 3 и доказательства пост-прототипа (пока не создан)
```

- **`capsule_memory`** остаётся библиотекой. Расширения форматов допустимы только
  **обратно совместимые**: v1-артефакты читаются, v1-значения `content_hash` не меняются,
  новые раскладки получают новую версию формата (например, KVPT v2).
- **`capsule_memory_runtime`** содержит только runtime-специфику. Его не импортирует
  `capsule_memory` (направление зависимостей: runtime → library). При выделении пакет
  переезжает в репозиторий `capsule-memory-runtime` вместе со своими тестами,
  Dockerfile и runtime `pyproject.toml`; `capsule-memory` становится закреплённой
  зависимостью.
- **Путь выделения:** `git subtree split --prefix=src/capsule_memory_runtime` (или
  `git filter-repo --path src/capsule_memory_runtime`) в отдельный репозиторий. Так как
  runtime-код никогда не живёт в `src/capsule_memory/`, историю библиотеки не нужно
  переписывать. Релизный цикл библиотеки независим (SemVer, читатели v1-совместимы).
- Ничто в `src/capsule_memory/` не может импортировать `capsule_memory_runtime`;
  import-boundary тесты добавляются, когда runtime-пакет получит первый код.

## Фаза 1 — закрытие fake/mock-дыр

Каждый пункт opt-in, сохраняет детерминированный дефолт и следует одной схеме: граница
провайдера отдельно от hash/mock-генератора → версионированный артефакт или хук → mock
тесты + slow-тест на реальной модели, который пропускается с понятной причиной, если
опциональный пакет/модель недоступны → документация EN + RU.

| Шаг | Дыра | Объём | Статус |
|---|---|---|---|
| 1.1 | Реальные KV-чекпоинты (#13) | KVPT v2 с сырыми байтами состояния `llama_cpp`, `model_fingerprint`, `state_sha256`, same-prefix guard `prefix_sha256`/`prefix_token_count`, in-memory `save_state`/`load_state`, opt-in `kv_real_state=False`, fallback на prefill | реализовано в `post-prototype` (`feat/kvpt-v2-real-state`); нативная файловая persistence остаётся в 1.5 (#38); issue #13 остаётся открытым до продвижения |
| 1.2 | Реальный tokenizer/encoder (#16) | opt-in `TokenizerBackend` (`hash` по умолчанию, `llama_cpp`, `transformers`) для `encode`/`decode`/`answer_tokens`/`tokenizer_id`/`tokenizer_backend` META; hash-капсулы/META не меняются; chunk ANN/эмбеддинги остаются feature-hashed (реальный chunk ANN — отдельный follow-up) | реализовано в `post-prototype` (открыто до продвижения) |
| 1.3 | Реальные LoRA (#15) | реальные веса/применение адаптеров через `llama_cpp` / `transformers`; API-модели LoRA не применяют (только метаданные); ADPT v1 читается | запланировано |
| 1.4 | Реальное внимание (#14) | opt-in `AttentionProvider` (`proxy` по умолчанию, `transformers` с `output_attentions=True` + совпадающий `tokenizer_backend="transformers"` model id) обновляет `attention_ema` среза/капсулы по attention mass; API-модели (`opencode_go`/`ollama`) остаются на proxy; `llama_cpp` attention — TODO (в публичном API нет attention weights); `attention_source`/`attention_fallbacks` в `TurnOutput`/логах; CLI `attention status` | реализовано в `post-prototype` (открыто до продвижения) |
| 1.5 | Нативные state-файлы llama.cpp (#38) | `state_save_file` / `state_load_file` с версионированной проверкой модели/контекста/чексуммы, отдельно от KVPT; явный opt-in | запланировано |

**Реальный KV — только same-prefix.** Реальный state-чекпоинт — это снимок контекста
llama.cpp для точного токенного префикса. KVPT v2 — **не универсальная память**, и его
нельзя склеивать в середину другого контекста (позиции RoPE/attention станут неверными).
Переиспользование разрешено только при совпадении `model_fingerprint`, `n_ctx`,
`tokenizer_id`, `state_sha256` и хэша токенного префикса; иначе состояние отклоняется, и
вызывающий код делает fallback на полный prefill. Fake-формат KVPT v1 поддерживается и
не меняется.

**Границы возможностей backend'ов:** реальные KV и применение attention/LoRA доступны
только через локальные модельные backend'ы (`llama_cpp`; позже `transformers`, где
применимо). API/completion-backend'ы (`opencode_go`, а для захвата состояния и `ollama`)
дают только генерацию; они не отдают KV, attention-веса или применение адаптеров — для
них адаптеры остаются метаданными, а KV-чекпоинты остаются fake или отсутствуют.

## Фаза 2 — Benchmark 3

Benchmark 3 (`benchmarks3/`, результаты в `docs/BENCHMARK3_RESULTS.json` и
`docs/BENCHMARK3.md`/`.ru.md`) развивает Benchmark 2 на трёх уровнях:

- **L1 — публичные задачи:** воспроизводимые публичные датасеты/промпты, несколько
  моделей, фиксированные seed'ы там, где доступны (`llm_seed`, #33), качество по задачам
  и агрегатам.
- **L2 — дифференциаторы:** capsule memory vs RAG vs truncation по provenance, GC,
  NSI-редиректам, outcome reuse, реальному KV same-prefix reuse (токены/латентность/VRAM)
  и реальному routing адаптеров; ablations с парными cluster bootstrap CI, как в
  Benchmark 2.
- **L3 — операционные:** restart/restore, поведение кэшей и персистентности, backup/restore,
  проверки retry/timeout и redaction для production-lite runtime.

Статус: `benchmarks3/` (адаптеры, загрузчики/сэмплирование датасетов, judge, L2-задачи,
CLI, mock-тесты) в `post-prototype` (`2.0.0.dev0`); PR результатов добавляет L1 pilot
(32 trial), L2 (160 trial) и L3-операционные метрики в `docs/BENCHMARK3_RESULTS.json` с
таблицами и честными выводами в `docs/BENCHMARK3.md`/`.ru.md`. На `post-prototype` также
есть расширенный L1 pilot с `hy4-flash` + fastembed multilingual (152 trial,
`docs/BENCHMARK3_RESULTS_HY4_FASTEMBED.json`). Согласованный reduced L1, полный L1 и BEAM
остаются `not measured (budget / gateway latency)`; конкуренты — `not measured (no
key/SDK)`.

Артефакты Benchmark 1 и Benchmark 2 (`docs/BENCHMARK_RESULTS_1.5B.json`,
`docs/BENCHMARK2_RESULTS_*.json`) заморожены и не перезаписываются Benchmark 3.

## Фаза 3 — production-lite runtime

Весь runtime-код живёт в `src/capsule_memory_runtime/`:

- **P0:** структурированная наблюдаемость (логи/метрики/трейсы), политики retry/timeout
  вокруг реальных backend'ов, redaction секретов (ключи только из окружения, никогда не
  логируются), health/readiness-проверки, graceful shutdown.
- **P1:** FastAPI-сервис (ходы, сессии, капсулы, GC, адаптеры, KV), Dockerfile и
  compose-профиль, backup/restore индекса + артефактов, security baseline (auth token,
  redaction, rate limits, отсутствие секретов в образах и логах).

Production-lite — по-прежнему референсная реализация, а не production-ready продукт.

## Вне скоупа первых итераций пост-прототипа

- Мерж `post-prototype` в `main` или создание тега `2.0.0` без явного решения.
- Новые обязательные зависимости (только optional extras; `llama-cpp-python` уже есть;
  `transformers`/`peft` — только если понадобятся на следующем шаге).
- Переписывание v1-форматов или изменение v1-значений `content_hash`; изменение
  детерминированных дефолтов, demo-чисел или замороженных артефактов бенчмарков.
- Универсальное cross-context KV-переиспользование, запись KV в середину чужого
  контекста, применение KV/attention/LoRA для API-моделей.

## Открытые issues, связанные с планом

#13 (реальные KV — реализованы в `post-prototype`, открыт до продвижения), #14 (реальное внимание — реализовано в `post-prototype` через transformers, открыт до продвижения; llama_cpp attention TODO), #15 (реальные
LoRA), #16 (реальный tokenizer — реализован в `post-prototype`, открыт до продвижения; реальный chunk ANN — follow-up), #21 (выделение standalone core), #33 (`llm_seed`
для воспроизводимой генерации), #38 (персистентные нативные state-файлы llama.cpp).
Issues #13–#18 остаются открытыми, пока работа есть только в `post-prototype`; они
закрываются, когда изменение попадает в `main` или продвигается/выделяется.
