# Как внести вклад в Capsule Memory

[English](CONTRIBUTING.md) | **Русский**

Спасибо, что заглянули. Capsule Memory — закрытый референсный прототип (v1.0.0): архитектура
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
uv run ruff check src tests scripts benchmarks
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
uv run python -m capsule_memory.cli.demo
uv run python examples/quickstart.py
```

Опциональные real-model тесты помечены `slow` и не запускаются базовым CI:

```bash
uv sync --extra fastembed
uv run pytest -m slow
uv run python scripts/check_multilingual_fastembed.py
# реальные slow-тесты LLM (Ollama; skip, если сервер/модель недоступны)
ollama pull qwen2.5:1.5b-instruct
uv run pytest -m slow
```

Базовый CI работает без опциональных extras/Ollama и исключает медленные тесты моделей
(`pytest -m "not slow"`); тесты `fastembed`/`hnswlib` пропускаются, если этих extras нет,
а Ollama slow-тесты пропускаются, если сервер/модель недоступны.

## Good first issues

Полное обоснование каждого отложенного пункта и полный список issues — в таблице
`TODO(Post-prototype)` в [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md). Откройте или
заявите issue до начала большого PR.

| Issue | Метки | Область / где | Размер | Критерий готовности |
|---|---|---|---|---|
| [#19](https://github.com/AL0R0T0M/capsule-memory/issues/19) — добавить `bfloat16` для ADPT/KVPT | `enhancement`, `good first issue` | `core/adapter.py`, `core/kv_checkpoint.py`, `format/*`, `cli/*` | Small–Medium | `bfloat16` работает end-to-end для обоих форматов; байты float32/float16 не меняются; тесты + доки |
| [#20](https://github.com/AL0R0T0M/capsule-memory/issues/20) — опциональный `llama_cpp` LLM-бэкенд | `enhancement`, `help wanted` | `core/llm.py`, `runtime/llm*.py`, `config.py`, опциональный extra | Medium–Hard | opt-in бэкенд за опциональным extra; интеграция с `LLMBackend`/`TurnExecutor`; fake-дефолт не меняется; mock + slow-тесты |
| [#21](https://github.com/AL0R0T0M/capsule-memory/issues/21) — выделить standalone core-библиотеку | `enhancement`, `help wanted` | `core/`, `format/`, `index/`, `nsi/`, `gc/`, `pyproject.toml` | Hard | core-пакет с минимальными зависимостями и документированным API, обратно совместимые импорты `capsule_memory`, тесты границ импорта |
| [#25](https://github.com/AL0R0T0M/capsule-memory/issues/25) — Benchmark 2: различающие возможности | `research`, `benchmark`, `help wanted` | `benchmarks/`, `docs/BENCHMARK2*.md` (или раздел в `docs/BENCHMARK*.md`) | Medium–Hard | проверяемые сценарии provenance/GC/NSI/outcome reuse/multi-session, mock-тесты в CI, честные docs/результаты и ограничения |

Research/hard-пункты (#13–#18) перечислены в таблице `TODO(Post-prototype)` и не являются
good first issues.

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
  96.78%). Предпочитайте детерминированные часы и временные каталоги. Hypothesis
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
- [ ] `uv run ruff check src tests scripts benchmarks` проходит.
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
