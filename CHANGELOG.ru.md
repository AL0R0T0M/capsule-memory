# Changelog

[English](CHANGELOG.md) | **Русский**

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Даты релизов: `2026-12-28` для 0.6.0 (первый публичный релиз); более ранние фазы помечены
`TBD`, так как исторические даты не сохранились.

## [0.9.0] - 2026-XX-XX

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

## [0.8.0] - 2026-XX-XX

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

## [0.7.0] - 2026-XX-XX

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
