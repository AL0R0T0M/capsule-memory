# Publishing Capsule Memory

Guide for maintainers: repository metadata, the release checklist and ready post
templates. English-only; the Habr template is in Russian because Habr is a Russian-language
platform.

## Repository metadata

| Field | Value |
|---|---|
| Repository name | `capsule-memory` |
| Short description / About | `Capsule-based context memory for LLMs: indexable artifacts with provenance, graph index, KV checkpoints, prefetch. Reference prototype, v1.0.0.` |
| Topics | `llm`, `context-memory`, `kv-cache`, `lora`, `sqlite`, `ann`, `provenance`, `garbage-collection`, `python`, `prototype` |
| Website | leave empty (no demo site or docs site is hosted) |
| License | MIT (`LICENSE`) |
| Default branch | `main` |
| First tag / release | `v0.6.0` (initial public release, kept) |
| Current release | `v1.0.0` — title `v1.0.0 — prototype closed`, notes from `docs/RELEASE_NOTES_1.0.0.md` |
| Social preview | optional: a screenshot of the demo output or the tier diagram from `README.md` |

Use the same description in the README blockquote, the About field and launch posts. Do not
add "production-ready", "blazing fast", "SOTA" or benchmarks the repository cannot reproduce.

## Release checklist (completed for v0.6.0; refreshed for v1.0.0)

- [x] Placeholders replaced: copyright holder `AL0R0T0M` (`LICENSE`), GitHub login
      `AL0R0T0M` (`README.md`, `README.ru.md`, badges, URLs), Code of Conduct contact
      Telegram [@igkarpov0000](https://t.me/igkarpov0000) or email
      [gogakarpov25@gmail.com](mailto:gogakarpov25@gmail.com) (`CODE_OF_CONDUCT.md`).
      Release dates: `2026-12-28` for 0.6.0, `2026-12-31` for 1.0.0; 0.7.0–0.11.0 follow
      their merged commits (`2026-12-30`–`2026-12-31`); earlier 0.1.0–0.5.0 remain `TBD`.
- [x] Read `README.md`, `README.ru.md`, `docs/ARCHITECTURE.md`, `docs/PHASES.md` and this
      file once as a visitor: switchers work, links resolve, no stale TODO or "Phase N"
      promise remains that the code does not keep.
- [x] Public GitHub repository `AL0R0T0M/capsule-memory` exists with `main`, tags `v0.6.0`
      and `v1.0.0`; `uv.lock`, `.python-version` and `config/*.yaml` are tracked;
      `data_dir/`, `demo_data/` and `embedding-rebuild-demo/` are ignored.
- [x] Fill the About description, topics and license (GitHub detects MIT); releases are
      created from tags and release notes (`v0.6.0` kept, `v1.0.0` from
      `docs/RELEASE_NOTES_1.0.0.md`).
- [x] CI is configured in `.github/workflows/ci.yml`: ruff, `mypy --strict src` and
      `pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80` as separate steps
      on `push` and `pull_request`; badge URLs point to `AL0R0T0M`. No real models or
      Ollama are required in baseline CI.
- [x] Post-prototype issues are labelled (`research`, `security`, `benchmark`,
      `enhancement`, `help wanted`, `good first issue`, `hard`) and linked from
      `CONTRIBUTING.md` / `CONTRIBUTING.ru.md` and the `TODO(Post-prototype)` table.
- [x] Fresh-clone smoke test before announcing: `uv sync`, `uv run python
      -m capsule_memory.cli.demo`, `uv run python examples/quickstart.py`, `uv run pytest -q
      -m "not slow"`. Open the repository links from a logged-out browser window.

## Practical recommendations

* **State the boundary first.** This is a reference prototype, not a product. The default
  answer generator is the deterministic `FakeLLMBackend` (`llm_backend="fake"`); real local
  answer generation is opt-in via Ollama (`llm_backend="ollama"`). Hash tokens/embeddings,
  KV checkpoints and LoRA adapters remain deterministic mock layers. Saying so in the first
  two sentences prevents "yet another RAG wrapper" and "where are the benchmarks?"
  dismissals. The value is the architecture, formats, invariants and the 1142-test reference
  implementation.
* **Lead with the one idea.** A capsule is one successful attempt with provenance, status and
  lifecycle, not a text chunk. Show the tier diagram and the three file formats (`.capsule`,
  `.adpt`, `.kvpt`) before listing features.
* **Invite architecture critique.** End with a concrete question ("which invariant would you
  break first?", "what is missing for a real-model port?"). Specific questions get answers.
* **Numbers discipline.** Only confirmed, reproducible metrics from the repository:
  v1.0.0 — 1142 passed, 1 skipped, 9 slow deselected, 96.77% branch coverage,
  `mypy --strict` on 61 source files; Phase 5 — 895 passed / 96.78%; Phase 6 — 955 passed /
  96.66%. Test counts describe code coverage, not runtime performance. Do not invent
  latency, memory or quality numbers; the A/B/C benchmark is a separate Post-prototype task
  and no performance claims are made in v1.0.0.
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
I have been building a reference prototype for storing LLM context as indexable artifacts ("capsules") instead of one flat token stream, and v1.0.0 closes the prototype: all six phases plus the post-prototype work from 0.7.0 to 0.11.0.

What a capsule is: one successful attempt (query, tool trace, answer, chunks) stored as a binary .capsule file on disk, indexed by SQLite + ANN, with provenance edges, an NSI group, a content status (active/stale/archived) and optional adapter/agent metadata. VRAM holds only the active turn; RAM holds LRU caches for slices, prefetched capsules/KV checkpoints and LoRA adapters; NVMe holds the durable artifacts.

Current state: 1142 tests passed, 1 skipped, 9 slow tests deselected, 96.77% branch coverage, mypy --strict on 61 source files. It is NOT a production system: answer generation is deterministic FakeLLMBackend by default, real local generation is opt-in via Ollama (llm_backend="ollama"), and LoRA matrices, KV layers and chunk/hash tokens stay deterministic mock layers. Real KV values, real attention, real LoRA training and a real chunk tokenizer remain Post-prototype work; MoE / HTTP API / encryption / distributed deployment are intentionally out of scope.

What may be interesting even if you only care about real inference:
- capsule = attempt, not chunk: outcome + lifecycle + provenance in one unit;
- two status axes kept apart (durable content_status vs ephemeral cache_status);
- versioned NSI dictionary with merge/split/deprecate redirects for groups and agents;
- checked delete_capsule with dangling / archive / strict / archive_transitive cascades;
- semantic adapter routing and outcome detection with hash embeddings by default and optional fastembed (multilingual RU + EN);
- optional float16 ADPT/KVPT artifacts and an opt-in Ollama backend with no new mandatory dependency.

Quick start: uv sync, then uv run python -m capsule_memory.cli.demo (deterministic, 10 turns). Design: docs/ARCHITECTURE.md; release notes: docs/RELEASE_NOTES_1.0.0.md; decision history: docs/PHASES.md.

For those running local models: what would you replace first to put a real model behind TurnExecutor, and which part of the lifecycle model looks wrong in practice?
```

## Hacker News — Show HN

**Title:** `Show HN: Capsule Memory – capsule-based context memory for LLMs (reference prototype)`

**Body:**
```text
I built a reference prototype of capsule-based context memory for LLMs and closed the prototype at v1.0.0. It is a design and implementation study, not a deployable system: the default answer backend is deterministic FakeLLMBackend, real local generation is opt-in via Ollama, and KV values, LoRA matrices and chunk/hash tokens are deterministic mock layers. The contribution is the architecture, file formats, lifecycle rules and a tested reference implementation.

The core idea: treat context as an indexed store of attempts rather than a token tape. A capsule stores one successful attempt (query, trace, answer, chunks) as a binary file on disk, indexed by SQLite plus ANN, with provenance edges, a GC-managed content status, an append-only NSI group, and optional adapter/agent metadata. VRAM keeps only the active slices; RAM holds bounded LRU caches; NVMe holds capsules (.capsule), adapters (.adpt) and KV checkpoints (.kvpt).

Six phases took it from binary format and sliding buffer to NSI/GC/provenance, LoRA bank, KV checkpoints and background prefetch, semantic adapter routing and cascades, and finally transitive strict deletion, embedding rebuild and a semantic outcome detector. Post-prototype work added multilingual fastembed, embedding-model metadata, outcome calibration, archive_transitive, float16 ADPT/KVPT, and opt-in Ollama generation. Current state: 1142 passed, 1 skipped, 9 slow deselected, 96.77% branch coverage, mypy --strict on 61 source files, no mandatory dependency added after Phase 2.

Design: docs/ARCHITECTURE.md. Release notes: docs/RELEASE_NOTES_1.0.0.md. Decision history and rejected ideas: docs/PHASES.md. Demo: uv sync && uv run python -m capsule_memory.cli.demo.

I am most interested in criticism of the model itself: capsule-as-attempt, the separation of content status and cache status, and the direct-only archive vs transitive strict delete. What breaks first if this is ported to a real model?
```

## Habr (RU)

**Заголовок:** `Capsule Memory: контекст LLM как индексируемые капсулы — референсный прототип`

**Нарратив:**
```text
[Вступление]
Проблема: контекст растёт линейно, KV-кэш плохо индексируется и не переживает сессию, RAG не про жизненный цикл разговора. Сразу обозначьте границы: это референсный прототип; генератор ответов по умолчанию — детерминированный FakeLLMBackend, реальная локальная LLM — opt-in через Ollama; KV/LoRA-значения и hash-токены чанков — mock.

[Идея]
Капсула = одна успешная попытка (запрос, trace, ответ, чанки) с provenance, статусом контента, группой НСИ и метаданными адаптеров. Три уровня: VRAM (активный ход), RAM (SliceCache, PrefetchCache, AdapterCache), NVMe (.capsule, .adpt, .kvpt, index.db).

[Что внутри]
Покажите диаграмму уровней и коротко пройдите по 9 шагам хода: маршрутизация капсул и адаптеров, demand load с KV-чекпоинтами, выбор среза через chunk-ANN, provenance, кэш, фоновый prefetch, ротация буфера в draft-капсулу, outcome, обновление индекса. Отдельно — инварианты: SQLite как источник истины, две оси статусов, два векторных пространства, атомарные транзакции.

[История решений]
Шесть фаз и breaking changes: Фаза 4 (prefetch перестал фильтровать draft-цели), Фаза 5 (strict и приоритет semantic-роутинга), Фаза 6 (strict стал транзитивным и блокирует только active/stale). Пост-прототип: мультиязычный fastembed, метаданные embedding_model, калибровка outcome, archive_transitive, float16 для ADPT/KVPT, opt-in Ollama. Что отвергли: MoE, шифрование, JWT-паспорта, автокластеризация НСИ, семантические границы капсул — и почему.

[Цифры]
Только подтверждённое: v1.0.0 — 1142 passed / 1 skipped / 9 slow deselected, 96.77% branch coverage, 61 файл под mypy --strict. Исторически: Фаза 5 — 895 passed / 96.78%, Фаза 6 — 955 passed / 96.66%. Не выдумывайте цифры для Фаз 1–4 и не называйте тесты производительностью.

[Честные ограничения]
Что не сделано: реальные KV-значения, реальное внимание для attention_ema, реальное обучение/веса LoRA, реальный токенизатор для чанков/ANN, другие LLM-бэкенды; HTTP API, распределённость, шифрование. A/B/C-бенчмарк — отдельная задача Post-prototype, заявлений о производительности нет. Кому пригодится: исследователям памяти LLM, авторам KV-кэшей и агентных рантаймов, для обучения и как отправная точка для порта на реальную модель.

[Ссылки и приглашение к обсуждению]
Репозиторий: https://github.com/AL0R0T0M/capsule-memory
README (RU): README.ru.md; архитектура (RU): docs/ARCHITECTURE.ru.md; release notes: docs/RELEASE_NOTES_1.0.0.md; история фаз: docs/PHASES.ru.md.
Вопрос: какой инвариант или формат вы бы изменили первым при переходе на реальную модель?
```

## Twitter / X thread
```text
1/ I closed a reference prototype of capsule-based context memory for LLMs (v1.0.0). Architecture study, not a runner: default answers are deterministic FakeLLMBackend, real local generation is opt-in via Ollama, and KV/LoRA/chunk-hash layers are mock. The contribution is the design + formats + tested reference code.
https://github.com/AL0R0T0M/capsule-memory

2/ The idea: context is an indexed store of attempts, not a token tape. A capsule = one successful attempt (query, trace, answer, chunks) as a binary file on NVMe, indexed by SQLite + ANN, with provenance edges, NSI group, content status and adapter meta.

3/ Three tiers: VRAM keeps only active slices; RAM holds bounded LRU caches (slices, prefetched capsules/KV checkpoints, adapters); NVMe holds .capsule, .adpt, .kvpt, index.db. SQLite is the source of truth; files are written atomically before the index row.

4/ Details I like: content_status (GC) and cache_status (RAM) are orthogonal; NSI is an append-only versioned dictionary with merge/split redirects; delete_capsule has dangling, archive, transitive strict and archive_transitive cascades (strict only blocks on active/stale dependents).

5/ Six phases, closed: formats/index/cache -> NSI/GC/provenance -> LoRA bank/agents -> KV checkpoints/prefetch -> semantics/cascades -> transitive strict, embedding rebuild, anchor-based outcome detector. Post-prototype added multilingual fastembed, embedding_model metadata, outcome calibration, float16 ADPT/KVPT and opt-in Ollama.

6/ Current: 1142 passed, 1 skipped, 9 slow deselected, 96.77% branch coverage, mypy --strict on 61 files. Honest limits: real KV values, real attention/KV/LoRA, real chunk tokenizer, MoE, HTTP API, encryption and distributed deployment are out of scope; no performance benchmark is claimed yet.

7/ Design: docs/ARCHITECTURE.md. Release notes: docs/RELEASE_NOTES_1.0.0.md. Decision history: docs/PHASES.md. What would you replace first to put a real model behind this? Curious about criticism of capsule-as-attempt and direct-only archive vs transitive strict delete.
```

## What not to do

* Do not describe the project as production-ready, a product, a framework or a drop-in RAG
  replacement. It is a closed reference prototype with a deterministic fake answer backend by
  default and opt-in Ollama generation.
* Do not claim performance, latency, VRAM or accuracy improvements; no A/B/C benchmark or
  runtime-performance claim is included in v1.0.0. Do not invent metrics for Phases 1–4 or
  quote test counts as runtime speed.
* Do not add links for related work unless verified; names with the synthesis disclaimer are
  enough. Do not claim novelty for individual components (provenance, ANN, LoRA, KV
  checkpoints, LRU caches).
* Do not hide the "What's NOT done" list or wave limitations away with "it's just a
  prototype" without the rationale from the `TODO(Post-prototype)` table.
* Do not edit `docs/ARCHITECTURE.ru.md` silently to match newer code; record changes in
  `CHANGELOG.md`/`docs/PHASES.md` with the breaking-change note when needed.
* Do not commit `data_dir/`, `demo_data/`, `embedding-rebuild-demo/`, `.venv/`, `.coverage`
  or personal paths; do not replace `uv.lock` with an unpinned requirements file.
* Do not post the same text to several subreddits or ask for stars without context; answer
  technical questions with links to the specific document section.

## Publication values

| Value | Where | Current setting |
|---|---|---|
| Copyright holder | `LICENSE` | `AL0R0T0M` |
| GitHub repository | README badges, `docs/PUBLISHING.md` templates | `https://github.com/AL0R0T0M/capsule-memory` |
| Code of Conduct contact | `CODE_OF_CONDUCT.md` | Telegram [@igkarpov0000](https://t.me/igkarpov0000) or email [gogakarpov25@gmail.com](mailto:gogakarpov25@gmail.com) |
| Release dates | `CHANGELOG.md`, `CHANGELOG.ru.md`, `docs/RELEASE_NOTES_1.0.0.md` | `2026-12-28` for 0.6.0; `2026-12-31` for 1.0.0; `TBD` for 0.1.0–0.5.0 |
| Commit email | git metadata | `147801355+AL0R0T0M@users.noreply.github.com` |
