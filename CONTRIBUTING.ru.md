# Как внести вклад в Capsule Memory

[English](CONTRIBUTING.md) | **Русский**

Спасибо, что заглянули. Capsule Memory — закрытый референсный прототип (v0.6.0): архитектура
и протестированная референсная реализация завершены в объёме, который ставил себе этот
репозиторий. Вклад всё равно приветствуется — особенно баг-репорты, тесты краевых случаев,
исправления документации и небольшие пост-прототипные задачи из списка ниже.

## Основные правила

* Будьте адекватны. Прочитайте [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
* Не меняйте документированное поведение молча. Инварианты из
  [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) (два векторных пространства, две оси
  статусов, SQLite как источник истины, атомарная запись файла до строки индекса) —
  несущие.
* Если нашли противоречие кода и документации, откройте issue или пометьте `TODO(review)` в
  PR, а не переписывайте историю молча.
* Не добавляйте обязательную зависимость без обсуждения в issue. Опциональные функции —
  через extra и ленивый импорт.

## Настройка окружения

Требования: Python 3.12 (закреплён в `.python-version`) и [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra fastembed --extra hnswlib   # extras нужны только для соответствующих путей
make all                                    # lint + typecheck + tests (если есть make)
```

Те же команды на любой платформе:

```bash
uv run ruff check src tests scripts
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
uv run python -m capsule_memory.cli.demo
uv run python examples/quickstart.py
```

Базовый CI работает без опциональных extras; тесты `fastembed`/`hnswlib` пропускаются, если
этих extras нет (`955 passed, 4 skipped` на момент публикации).

## Good first issues

Полное обоснование каждого отложенного пункта — в таблице `TODO(Post-prototype)` в
[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md). Это удобные точки входа; откройте issue
и заявите о задаче до начала большого PR.

| Задача | Область / где | Размер | Критерий готовности |
|---|---|---|---|
| Матрица тестов с реальной embedding-моделью | `core/embedding.py`, `tests/unit/embedding/` | Small–Medium | параметризованные тесты второй `fastembed_model`, документировано через `Settings.fastembed_model`; новых обязательных зависимостей нет |
| Удаление одного chunk KV-чекпоинта из CLI | `cli/kv.py`, `runtime/kv_checkpoint_bank.py` | Small | команда вызывает существующий `KvCheckpointBank.delete`; тесты для отсутствующих/битых файлов и очистки индекса |
| Поддержка adapter `dtype` `float16` | `core/adapter.py`, `format/adapter.py` | Medium | round-trip и валидация формата; детерминированные fake-значения; документация обновлена |
| Пример мультиязычной `fastembed_model` | `config.py`, `docs/`, `examples/` | Medium | документирована не-английская модель, тест/пример поведения текстового пространства; chunk/hash-пространство не меняется |
| Фоновая команда/сервис GC | `gc/gc.py`, `cli/gc.py` | Medium | опциональный запуск по расписанию с инъектируемыми часами, семантика явного `gc run` не меняется |
| Транзитивный каскад `archive` | `gc/gc.py`, `index/repository.py` | Medium | новый явный режим каскада; `dangling`/`archive` остаются прямыми; тесты для циклов и смешанных статусов |
| `kv_checkpoint_ref` в формате капсулы v2 | `format/`, `core/kv_checkpoint.py` | Medium | новая версия формата с обратно совместимым чтением v1; связь через индекс не меняется |
| HTTP API вокруг `TurnExecutor` | новый модуль | Medium | тонкий опциональный слой на публичных API, дефолты ядра не меняются |
| Реальный сигнал внимания для `attention_ema` | `cache/eviction.py`, `runtime/executor.py` | Hard | инъектируемый провайдер внимания; детерминированный fallback сохранён; тесты кэша |
| Семантический детектор границ капсулы | `buffer/sliding.py`, `runtime/executor.py` | Hard | opt-in политика границ с детерминированными тестами; порог токенов остаётся дефолтом |
| Ассистент автокластеризации НСИ | `nsi/`, `scripts/` | Hard | проверяемые предложения, проходящие через обычные merge/redirects `NsiStore`; НСИ остаётся append-only |
| Адаптер реальной модели (замена `FakeEncoder`) | новый пакет | Hard | публичный API `TurnExecutor` сохранён; детерминированный `FakeEncoder` остаётся тестовым дефолтом |

Не планируется в этом репозитории: шифрование, JWT-паспорта, MoE, распределённое
развёртывание (Postgres/Redis/Celery/Kafka), реальные KV/LoRA-веса — см. отвергнутые идеи в
[docs/PHASES.ru.md](docs/PHASES.ru.md).

## Процесс работы

1. Откройте issue (шаблоны bug report / feature request) с описанием проблемы,
   воспроизведением и ожидаемым поведением.
2. Сделайте fork и ветку от `main`: `fix/...`, `feat/...` или `docs/...`.
3. Держите изменение сфокусированным. Добавляйте/обновляйте тесты для изменения поведения.
4. Запустите базовые команды выше; PR должен оставаться зелёным.
5. Обновляйте обе языковые версии пользовательской документации: `README.md` +
   `README.ru.md`, `docs/ARCHITECTURE.md` + `docs/ARCHITECTURE.ru.md`, `docs/PHASES.md` +
   `docs/PHASES.ru.md`, `CHANGELOG.md` + `CHANGELOG.ru.md`, `CONTRIBUTING.md` +
   `CONTRIBUTING.ru.md` (и `examples/README.md` + `examples/README.ru.md`). Свитчеры языков
   должны указывать на правильные относительные пути.
6. Добавьте запись в `## [Unreleased]` в обоих `CHANGELOG.md` и `CHANGELOG.ru.md`.
7. Откройте PR по шаблону; CI запускает ruff, `mypy --strict src` и pytest с порогом
   покрытия.

## Стиль кода

* **Форматирование/линт:** `ruff` с конфигурацией репозитория (`pyproject.toml`). Длина
  строки 100, Python 3.12, `from __future__ import annotations` в новых модулях.
* **Типы:** `mypy --strict src` должен проходить для новых/изменённых файлов. Не добавляйте
  `# type: ignore` без короткой причины в комментарии.
* **Тесты:** pytest, стремитесь к высокому branch coverage (порог 80%; базовая линия
  96.66%). Предпочитайте детерминированные часы и временные каталоги. Hypothesis
  используется для инвариантов кэша — сохраняйте воспроизводимость (явный seed или
  `derandomize`).
* **Логирование:** `capsule_memory.logging.get_logger` с event-именами и keyword-полями
  (`turn_completed`, `capsule_rotated`, ...), не f-string сообщения.
* **Ошибки:** поднимайте доменные исключения (`FormatError`, `NsiNotSeededError`,
  `UnsupportedFeatureError`, ...) и не деградируйте молча там, где архитектура обещает
  явный warning или ошибку.
* **Векторные пространства:** текстовое (`embedder.dim`) и chunk/hash (`embedding_dim`)
  никогда не сравниваются между собой; сохраняйте проверки длин.
* **Опциональные extras:** импорт внутри метода или под существующей ошибкой; базовый
  прогон тестов без extras должен оставаться зелёным.

## Сообщения коммитов

Стиль Conventional Commits, короткий императивный заголовок, тело — «почему»:

```text
feat(router): add semantic adapter scores to turn output
fix(gc): block strict delete on reachable stale dependents
docs(readme): describe embedding rebuild workflow
test(cache): add watermark eviction regression test
```

## Чеклист pull request

- [ ] Изменение относится к одному issue и не затрагивает несвязанные модули.
- [ ] Тесты добавлены/обновлены; `uv run pytest -q --cov=capsule_memory --cov-fail-under=80`
      проходит.
- [ ] `uv run ruff check src tests scripts` проходит.
- [ ] `uv run mypy --strict src` проходит.
- [ ] Демо по-прежнему завершается с кодом 0 (`uv run python -m capsule_memory.cli.demo`).
- [ ] Пользовательская документация обновлена на EN и RU (со свитчерами), если поведение
      изменилось.
- [ ] `CHANGELOG.md` и `CHANGELOG.ru.md` обновлены в `[Unreleased]`.
- [ ] Секреты, локальные каталоги данных (`data_dir/`, `demo_data/`) и артефакты сборки не
      закоммичены.

## Сообщения об уязвимостях

Пожалуйста, не открывайте публичный issue об уязвимости. Используйте приватный канал
репозитория (GitHub Security Advisories после создания репозитория) и приложите шаги
воспроизведения. Это прототип без развёрнутого сервиса; тем не менее парсинг форматов и
работа с путями файлов заслуживают внимательного отчёта.
