# Publishing Capsule Memory

Guide for maintainers: repository metadata, the release checklist and ready post
templates. English-only; the Habr template is in Russian because Habr is a Russian-language
platform.

## Repository metadata

| Field | Value |
|---|---|
| Repository name | `capsule-memory` |
| Short description / About | `Capsule-based context memory for LLMs: indexable artifacts with provenance, graph index, KV checkpoints, prefetch. Reference prototype, v1.1.0.` |
| Topics | `llm`, `context-memory`, `kv-cache`, `lora`, `sqlite`, `ann`, `provenance`, `garbage-collection`, `python`, `prototype` |
| Website | leave empty (no demo site or docs site is hosted) |
| License | MIT (`LICENSE`) |
| Default branch | `main` |
| First tag / release | `v0.6.0` (initial public release, kept) |
| Latest GitHub Release | `v1.1.0` — title `v1.1.0 — stronger evidence, more backends, audit fixes`, notes from `docs/RELEASE_NOTES_1.1.0.md` |
| Previous release | `v1.0.0` — title `v1.0.0 — prototype closed`, notes from `docs/RELEASE_NOTES_1.0.0.md` |
| Current version on `main` | `v1.1.0` — tagged and released (`v1.1.0`) |
| Social preview | optional: a screenshot of the demo output or the tier diagram from `README.md` |

Use the same description in the About field and launch posts. Do not add
"production-ready", "blazing fast", "SOTA" or benchmarks the repository cannot reproduce.

## Release checklist (completed for v0.6.0, v1.0.0 and v1.1.0)

- [x] Placeholders replaced: copyright holder `AL0R0T0M` (`LICENSE`), GitHub login
      `AL0R0T0M` (`README.md`, `README.ru.md`, badges, URLs), Code of Conduct contact
      Telegram [@igkarpov0000](https://t.me/igkarpov0000) or email
      [gogakarpov25@gmail.com](mailto:gogakarpov25@gmail.com) (`CODE_OF_CONDUCT.md`).
      Release dates: `2026-12-28` for 0.6.0, `2026-12-31` for 1.0.0, `2027-01-01` for
      1.1.0; 0.7.0–0.11.0 follow their merged commits (`2026-12-30`–`2026-12-31`); earlier
      0.1.0–0.5.0 remain `TBD`.
- [x] Read `README.md`, `README.ru.md`, `docs/ARCHITECTURE.md`, `docs/PHASES.md` and this
      file once as a visitor: switchers work, links resolve, no stale TODO or "Phase N"
      promise remains that the code does not keep.
- [x] Public GitHub repository `AL0R0T0M/capsule-memory` exists with `main`, tags `v0.6.0`,
      `v1.0.0` and `v1.1.0`; `uv.lock`, `.python-version` and `config/*.yaml` are tracked;
      `data_dir/`, `demo_data/` and `embedding-rebuild-demo/` are ignored; `.env` and
      `.env.*` are ignored while the placeholder-only `.env.example` is tracked.
- [x] Fill the About description (current text ends with `Reference prototype, v1.1.0.`),
      topics and license (GitHub detects MIT); releases are created from tags and release
      notes (`v0.6.0` kept, `v1.0.0` from `docs/RELEASE_NOTES_1.0.0.md`, `v1.1.0` from
      `docs/RELEASE_NOTES_1.1.0.md`).
- [x] `v1.1.0` tag and GitHub Release created from `docs/RELEASE_NOTES_1.1.0.md` (EN + RU):
      notes cover `llama_cpp` and `opencode_go` backends, outcome-aware routing (#28),
      provenance/NSI warnings in LLM context (#29), and Benchmark 2 results for 1.5B / 7B /
      OpenCode Go. The tag is not moved silently.
- [x] CI is configured in `.github/workflows/ci.yml`: ruff, `mypy --strict src` and
      `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` as separate steps
      on `push` and `pull_request`; badge URLs point to `AL0R0T0M`. No real models, keys or
      Ollama are required in baseline CI.
- [x] Post-prototype issues are labelled (`research`, `security`, `benchmark`,
      `enhancement`, `help wanted`, `good first issue`, `hard`) and linked from
      `CONTRIBUTING.md` / `CONTRIBUTING.ru.md` and the `TODO(Post-prototype)` table.
- [x] Fresh-clone smoke test before announcing: `uv sync`, `uv run python
      -m capsule_memory.cli.demo`, `uv run python examples/quickstart.py`, `uv run pytest -q
      -m "not slow"`. Open the repository links from a logged-out browser window.

## Practical recommendations

* **State the boundary first.** This is a reference prototype, not a product. The default
  answer generator is the deterministic `FakeLLMBackend` (`llm_backend="fake"`); real
  answer generation is opt-in via Ollama (`llm_backend="ollama"`), an optional in-process
  GGUF backend (`llm_backend="llama_cpp"`, `uv sync --extra llama-cpp`, `llm_model_path`),
  or the OpenCode Go subscription gateway (`llm_backend="opencode_go"`, key read only from
  `OPENCODE_API_KEY`). Hash tokens/embeddings, KV checkpoints and LoRA adapters remain
  deterministic mock layers. Saying so in the first two sentences prevents "yet another
  RAG wrapper" and "where are the benchmarks?" dismissals. The value is the architecture,
  formats, invariants and the 1244-test reference implementation.
* **Lead with the one idea.** A capsule is one successful attempt with provenance, status and
  lifecycle, not a text chunk. Show the tier diagram and the three file formats (`.capsule`,
  `.adpt`, `.kvpt`) before listing features.
* **Invite architecture critique.** End with a concrete question ("which invariant would you
  break first?", "what is missing for a real-model port?"). Specific questions get
  answers.
* **Numbers discipline.** Only confirmed, reproducible metrics from the repository:
  v1.1.0 on `main` — 1244 passed, 1 skipped, 12 slow deselected, 96.91% branch coverage,
  `mypy --strict` on 64 source files. Test counts describe code coverage, not runtime
  performance. Do not invent latency, memory or accuracy numbers. Benchmark 2 (synthetic
  A/B/C tasks; 21/21 deterministic system checks) is reproducible via `benchmarks2/run.py`
  and documented in `docs/BENCHMARK2.md`: LLM runs cover 1.5B and 7B via Ollama (60×3,
  12×3, 12×3) and a reduced OpenCode Go run (30×2, 12×3, 12×3). Headline results: multi-
  session parity on all three (176/180 at 1.5B, 180/180 at 7B, 60/60 reduced Go); outcome
  reuse `C_full` 36/36 vs 0/36 (Go B 1/36, a substring artifact); provenance/NSI `C_full`
  15/36 (41.7%) at 1.5B, 16/36 (44.4%) at 7B and 18/36 (50.0%) on Go, with NSI vs
  provenance decomposition 33.3/50.0, 83.3/5.6 and 83.3/16.7; `C_full` − `C_no_provenance`
  ablation +30.6 / +41.7 / +50.0 pp. Repeat only with the caveats: small synthetic tasks,
  no `llm_seed` (issue #33), OpenCode Go is a subscription gateway for strong open models
  (not frontier), and frontier models were not measured.
* **Related work.** Mention TierKV, PMKS, MFlashKV, KVSwap, OV-Memory, GRACE-Mem, FlashRT,
  LatentSkill, Micro-AGI, Fleet Semantic and Agentic JWT only as inspiration, with the
  synthesis-not-novelty disclaimer. Do not attach URLs you have not verified.
* **Language and cadence.** Reddit, Hacker News and X in English; Habr in Russian. Link the
  matching README and `docs/ARCHITECTURE[.ru].md`. Post once per community, adapt rather
  than paste, do not cross-post to several subreddits the same day; reserve an hour to answer
  technical questions with links to specific document sections.
* **Tone.** Restrained, technical, honest about what is not done. The "What's NOT done"
  section is a strength for the right audience; do not hide it.

## Reddit — r/LocalLLaMA

**Title:** Reference prototype: capsule-based context memory for LLMs (binary capsules,
SQLite graph + ANN, versioned NSI, provenance GC, KV checkpoints, LoRA routing)

**Body:**
```text
I have been building a reference prototype for storing LLM context as indexable artifacts ("capsules") instead of one flat token stream. It is now at v1.1.0: all six phases, the post-prototype work from 0.7.0 to 0.11.0, opt-in outcome-aware routing and provenance/NSI warnings in LLM context, a stronger benchmark rerun, and an optional in-process llama.cpp backend.

What a capsule is: one successful attempt (query, tool trace, answer, chunks) stored as a binary .capsule file on disk, indexed by SQLite + ANN, with provenance edges, an NSI group, a content status (active/stale/archived) and optional adapter/agent metadata. VRAM holds only the active turn; RAM holds LRU caches for slices, prefetched capsules/KV checkpoints and LoRA adapters; NVMe holds the durable artifacts.

Current state: 1244 tests passed, 1 skipped, 12 slow tests deselected, 96.91% branch coverage, mypy --strict on 64 source files. It is NOT a production system: answer generation is deterministic FakeLLMBackend by default (llm_backend="fake"). Real generation is opt-in via Ollama (llm_backend="ollama"), an optional in-process GGUF backend (llm_backend="llama_cpp", llama-cpp-python via the optional llama-cpp extra, llm_model_path), or the OpenCode Go subscription gateway (llm_backend="opencode_go", OPENCODE_API_KEY read from the environment only). LoRA matrices, KV layers and chunk/hash tokens stay deterministic mock layers. Real KV values, real attention, real LoRA training and a real chunk tokenizer remain Post-prototype work; MoE / HTTP API / encryption / distributed deployment are intentionally out of scope.

Benchmark 2 (synthetic A/B/C tasks, docs/BENCHMARK2.md): 21/21 deterministic system checks; multi-session parity for C_full vs strong RAG B (176/180 at 1.5B, 180/180 at 7B, 60/60 in a reduced 30x2 OpenCode Go run); outcome reuse 36/36 when outcome-aware routing is on vs 0/36 when off (one 1/36 Go baseline pass is a substring artifact); provenance/NSI success stays low at 41.7% / 44.4% / 50.0% for 1.5B / 7B / OpenCode Go, with NSI warnings working better than provenance warnings. The OpenCode Go run uses deepseek-v4.1-flash through a subscription gateway (strong open model, not frontier); frontier APIs were not measured, and there is no llm_seed option yet.

What may be interesting even if you only care about real inference:
- capsule = attempt, not chunk: outcome + lifecycle + provenance in one unit;
- two status axes kept apart (durable content_status vs ephemeral cache_status);
- versioned NSI dictionary with merge/split/deprecate redirects for groups and agents;
- checked delete_capsule with dangling / archive / strict / archive_transitive cascades;
- semantic adapter routing and outcome detection with hash embeddings by default and optional fastembed (multilingual RU + EN);
- optional float16/bfloat16 ADPT/KVPT artifacts and opt-in Ollama, llama_cpp and OpenCode Go backends;
- opt-in outcome-aware routing (Settings.outcome_aware_routing) and provenance/NSI warnings in real-LLM context (Settings.include_provenance_in_context), both default False.

Quick start: uv sync, then uv run python -m capsule_memory.cli.demo (deterministic, 10 turns). Design: docs/ARCHITECTURE.md; Benchmark 2: docs/BENCHMARK2.md; decision history: docs/PHASES.md. For local keys copy .env.example to .env (.env is gitignored).

For those running local models: what would you replace first to put a real model behind TurnExecutor, and which part of the lifecycle model looks wrong in practice?
```

## Hacker News — Show HN

**Title:** `Show HN: Capsule Memory – capsule-based context memory for LLMs (reference prototype)`

**Body:**
```text
I built a reference prototype of capsule-based context memory for LLMs and closed the prototype at v1.0.0; it is now at v1.1.0. It is a design and implementation study, not a deployable system: the default answer backend is deterministic FakeLLMBackend, real generation is opt-in via Ollama, an optional in-process llama.cpp GGUF backend, or the OpenCode Go subscription gateway, and KV values, LoRA matrices and chunk/hash tokens are deterministic mock layers. The contribution is the architecture, file formats, lifecycle rules and a tested reference implementation.

The core idea: treat context as an indexed store of attempts rather than a token tape. A capsule stores one successful attempt (query, trace, answer, chunks) as a binary file on disk, indexed by SQLite plus ANN, with provenance edges, a GC-managed content status, an append-only NSI group, and optional adapter/agent metadata. VRAM keeps only the active slices; RAM holds bounded LRU caches; NVMe holds capsules (.capsule), adapters (.adpt) and KV checkpoints (.kvpt).

Six phases took it from binary format and sliding buffer to NSI/GC/provenance, LoRA bank, KV checkpoints and background prefetch, semantic adapter routing and cascades, and finally transitive strict deletion, embedding rebuild and a semantic outcome detector. Post-prototype work added multilingual fastembed, embedding-model metadata, outcome calibration, archive_transitive, float16/bfloat16 ADPT/KVPT, opt-in Ollama generation, optional llama_cpp and OpenCode Go backends, outcome-aware routing and provenance/NSI warnings in LLM context. Current state: 1244 passed, 1 skipped, 12 slow deselected, 96.91% branch coverage, mypy --strict on 64 source files, no mandatory dependency added after Phase 2.

Benchmark 2 (synthetic tasks, docs/BENCHMARK2.md) has 21/21 deterministic system checks; multi-session parity 176/180 (1.5B), 180/180 (7B), 60/60 (reduced OpenCode Go run); outcome reuse 36/36 vs 0/36; provenance/NSI only 41.7% / 44.4% / 50.0%, with NSI warnings followed better than provenance. OpenCode Go is a subscription gateway for strong open models, not frontier; frontier APIs and an llm_seed option were not measured.

Design: docs/ARCHITECTURE.md. Benchmark 2: docs/BENCHMARK2.md. Decision history and rejected ideas: docs/PHASES.md. Demo: uv sync && uv run python -m capsule_memory.cli.demo.

I am most interested in criticism of the model itself: capsule-as-attempt, the separation of content status and cache status, and the direct-only archive vs transitive strict delete. What breaks first if this is ported to a real model?
```

## Habr (RU)

**Заголовок:** `Capsule Memory: контекст LLM как индексируемые капсулы — референсный прототип`

**Нарратив:**
```text
[Вступление]
Проблема: контекст растёт линейно, KV-кэш плохо индексируется и не переживает сессию, RAG не про жизненный цикл разговора. Сразу обозначьте границы: это референсный прототип; генератор ответов по умолчанию — детерминированный FakeLLMBackend (llm_backend="fake"), KV/LoRA-значения и hash-токены чанков — mock. Реальная генерация — opt-in: Ollama (llm_backend="ollama"), опциональный in-process GGUF-бэкенд (llm_backend="llama_cpp", extra llama-cpp, llm_model_path) или шлюз подписки OpenCode Go (llm_backend="opencode_go", ключ только из OPENCODE_API_KEY).

[Идея]
Капсула = одна успешная попытка (запрос, trace, ответ, чанки) с provenance, статусом контента, группой НСИ и метаданными адаптеров. Три уровня: VRAM (активный ход), RAM (SliceCache, PrefetchCache, AdapterCache), NVMe (.capsule, .adpt, .kvpt, index.db).

[Что внутри]
Покажите диаграмму уровней и коротко пройдите по 9 шагам хода: маршрутизация капсул и адаптеров, demand load с KV-чекпоинтами, выбор среза через chunk-ANN, provenance, кэш, фоновый prefetch, ротация буфера в draft-капсулу, outcome, обновление индекса. Отдельно — инварианты: SQLite как источник истины, две оси статусов, два векторных пространства, атомарные транзакции. В v1.1.0 добавлены opt-in `outcome_aware_routing` (исключает failed-капсулы из маршрутизации) и `include_provenance_in_context` (предупреждения provenance/NSI/dangling в real-LLM-контексте); оба по умолчанию False.

[История решений]
Шесть фаз и breaking changes: Фаза 4 (prefetch перестал фильтровать draft-цели), Фаза 5 (strict и приоритет semantic-роутинга), Фаза 6 (strict стал транзитивным и блокирует только active/stale). Пост-прототип: мультиязычный fastembed, метаданные embedding_model, калибровка outcome, archive_transitive, float16/bfloat16 для ADPT/KVPT, opt-in Ollama, опциональные llama_cpp и OpenCode Go. Что отвергли: MoE, шифрование, JWT-паспорта, автокластеризация НСИ, семантические границы капсул — и почему.

[Цифры]
Только подтверждённое (v1.1.0): 1244 passed / 1 skipped / 12 slow deselected, 96.91% branch coverage, 64 файла под mypy --strict. Benchmark 2 (синтетика, docs/BENCHMARK2.md): 21/21 системная проверка; multi-session — паритет с сильным RAG (176/180 на 1.5B, 180/180 на 7B, 60/60 в reduced-прогоне Go 30×2); outcome reuse — 36/36 при включённом routing vs 0/36 без него (1/36 у Go-baseline — substring-артефакт); provenance/NSI — 41,7% / 44,4% / 50,0% для 1.5B / 7B / OpenCode Go, при этом NSI-предупреждения работают лучше provenance; абляция C_full − C_no_provenance: +30,6 / +41,7 / +50,0 п.п. Не называйте тесты производительностью, не выдумывайте цифры для Фаз 1–4. Оговорки: малые синтетические задачи, нет llm_seed (#33), OpenCode Go — шлюз для сильных открытых моделей, не frontier; frontier API не измерялись.

[Честные ограничения]
Что не сделано: реальные KV-значения, реальное внимание для attention_ema, реальное обучение/веса LoRA, реальный токенизатор для чанков/ANN, frontier-бенчмарки; HTTP API, распределённость, шифрование — вне скоупа. frontier OpenAI/Anthropic API — not measured (no API key/budget provided). Кому пригодится: исследователям памяти LLM, авторам KV-кэшей и агентных рантаймов, для обучения и как отправная точка для порта на реальную модель.

[Ссылки и приглашение к обсуждению]
Репозиторий: https://github.com/AL0R0T0M/capsule-memory
README (RU): README.ru.md; архитектура (RU): docs/ARCHITECTURE.ru.md; Benchmark 2 (RU): docs/BENCHMARK2.ru.md; release notes v1.1.0: docs/RELEASE_NOTES_1.1.0.md; release notes v1.0.0: docs/RELEASE_NOTES_1.0.0.md; история фаз: docs/PHASES.ru.md.
Вопрос: какой инвариант или формат вы бы изменили первым при переходе на реальную модель?
```

## Twitter / X thread
```text
1/ I closed a reference prototype of capsule-based context memory for LLMs (v1.0.0) and it is now at v1.1.0. Architecture study, not a runner: default answers are deterministic FakeLLMBackend; real generation is opt-in via Ollama, optional llama.cpp GGUF or OpenCode Go. KV/LoRA/chunk-hash layers are mock.
https://github.com/AL0R0T0M/capsule-memory

2/ The idea: context is an indexed store of attempts, not a token tape. A capsule = one successful attempt (query, trace, answer, chunks) as a binary file on NVMe, indexed by SQLite + ANN, with provenance edges, NSI group, content status and adapter meta.

3/ Three tiers: VRAM keeps only active slices; RAM holds bounded LRU caches (slices, prefetched capsules/KV checkpoints, adapters); NVMe holds .capsule, .adpt, .kvpt, index.db. SQLite is the source of truth; files are written atomically before the index row.

4/ Details I like: content_status (GC) and cache_status (RAM) are orthogonal; NSI is an append-only versioned dictionary with merge/split redirects; delete_capsule has dangling, archive, transitive strict and archive_transitive cascades (strict only blocks on active/stale dependents).

5/ v1.1.0 adds opt-in outcome-aware routing (Settings.outcome_aware_routing) and provenance/NSI/dangling warnings in real-LLM context (Settings.include_provenance_in_context), both default False; plus optional llama_cpp and OpenCode Go backends next to fake and Ollama.

6/ Benchmark 2 (synthetic): 21/21 system checks; multi-session parity with strong RAG (176/180 at 1.5B, 180/180 at 7B, 60/60 reduced OpenCode Go 30x2); outcome reuse 36/36 vs 0/36; provenance/NSI only 41.7% / 44.4% / 50.0% (NSI warnings beat provenance). OpenCode Go is a subscription gateway for strong open models, not frontier; no llm_seed yet.

7/ Current: 1244 passed, 1 skipped, 12 slow deselected, 96.91% branch coverage, mypy --strict on 64 files. Honest limits: real KV values, real attention/KV/LoRA, real chunk tokenizer, frontier benchmarks, MoE, HTTP API, encryption and distributed deployment are out of scope.

8/ Design: docs/ARCHITECTURE.md. Benchmark 2: docs/BENCHMARK2.md. Decision history: docs/PHASES.md. What would you replace first to put a real model behind this? Curious about criticism of capsule-as-attempt and direct-only archive vs transitive strict delete.
```

## What not to do

* Do not describe the project as production-ready, a product, a framework or a drop-in RAG
  replacement. It is a reference prototype with a deterministic fake answer backend by
  default and opt-in Ollama, `llama_cpp` and OpenCode Go generation.
* Do not claim unsupported performance, latency, VRAM or accuracy improvements. Benchmark 2
  numbers may only be quoted with their model/run caveats (synthetic tasks, 1.5B/7B Ollama
  and reduced 30x2 OpenCode Go, no `llm_seed`, no frontier models). Do not invent metrics
  for Phases 1–4 or quote test counts as runtime speed.
* Do not add links for related work unless verified; names with the synthesis disclaimer are
  enough. Do not claim novelty for individual components (provenance, ANN, LoRA, KV
  checkpoints, LRU caches).
* Do not hide the "What's NOT done" list or wave limitations away with "it's just a
  prototype" without the rationale from the `TODO(Post-prototype)` table.
* Do not edit `docs/ARCHITECTURE.ru.md` silently to match newer code; record changes in
  `CHANGELOG.md`/`docs/PHASES.md` with the breaking-change note when needed.
* Do not commit `data_dir/`, `demo_data/`, `embedding-rebuild-demo/`, `.env`, `.venv/`,
  `.coverage` or personal paths; do not replace `uv.lock` with an unpinned requirements
  file. Put local keys in `.env` (gitignored; copy `.env.example`).
* Do not post the same text to several subreddits or ask for stars without context; answer
  technical questions with links to the specific document section.

## Publication values

| Value | Where | Current setting |
|---|---|---|
| Copyright holder | `LICENSE` | `AL0R0T0M` |
| GitHub repository | README badges, `docs/PUBLISHING.md` templates | `https://github.com/AL0R0T0M/capsule-memory` |
| Code of Conduct contact | `CODE_OF_CONDUCT.md` | Telegram [@igkarpov0000](https://t.me/igkarpov0000) or email [gogakarpov25@gmail.com](mailto:gogakarpov25@gmail.com) |
| Release dates | `CHANGELOG.md`, `CHANGELOG.ru.md`, `docs/RELEASE_NOTES_1.0.0.md`, `docs/RELEASE_NOTES_1.1.0.md` | `2026-12-28` for 0.6.0; `2026-12-31` for 1.0.0; `2027-01-01` for 1.1.0; `TBD` for 0.1.0–0.5.0 |
| Commit email | git metadata | `147801355+AL0R0T0M@users.noreply.github.com` |
