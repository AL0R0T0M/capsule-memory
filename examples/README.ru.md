# Примеры

[English](README.md) | **Русский**

Запускаемые примеры без дополнительных зависимостей, построенные на публичном API Capsule
Memory. Они используют детерминированную мок-модель (`FakeEncoder`) и не требуют GPU, сети
или опциональных extras.

## Quickstart

```bash
uv sync
uv run python examples/quickstart.py
```

`quickstart.py` сам сидит словарь НСИ (поэтому `scripts/seed_nsi.py` не нужен) и выполняет
четыре хода в свежем каталоге `data_dir/quickstart/` (игнорируется git, пересоздаётся при
каждом запуске). Скрипт проходит реальный pipeline `TurnExecutor`: ротацию капсул, кэш
срезов, KV-чекпоинты, prefetch и финализацию outcome.

Ожидаемый вывод (ID и хеши зависят от запуска; структура стабильна):

```text
data dir: .../data_dir/quickstart
turn 1: routed=0 slices=0 cache_hits=0 rotated=- routing_source=none prefetch_hit=False kv_created=False kv_used=False
         finalized=[-] prefetched=0 buffer_tokens=37
turn 2: routed=0 slices=0 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=False kv_created=False kv_used=False
         finalized=[-] prefetched=0 buffer_tokens=43
turn 3: routed=1 slices=1 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=False kv_created=True kv_used=False
         finalized=[01a2be6b=confirmed] prefetched=1 buffer_tokens=7
turn 4: routed=2 slices=2 cache_hits=0 rotated=01a2be6b routing_source=none prefetch_hit=True kv_created=True kv_used=False
         finalized=[01a2be6b=inferred] prefetched=2 buffer_tokens=6
capsules created: 3
  ...
```

Что означают поля:

* `routed` / `slices` — капсулы, выбранные роутером, и срезы, прикреплённые к буферу.
* `cache_hits` — срезы, обслуженные из `SliceCache` (пока активны, они закреплены).
* `rotated` — префикс id draft-капсулы `.capsule`, созданной при достижении
  `buffer_max_tokens=48`; `-` — на этом ходу ротации не было.
* `routing_source` — путь маршрутизации адаптеров: `explicit`, `agent`, `semantic` или
  `none`. Если адаптеры не засижены и не созданы, будет `none`; стеки адаптеров — в демо.
* `prefetch_hit` — routed-капсула взята из `PrefetchCache` (прогрет фоновым prefetcher'ом
  после предыдущего хода).
* `kv_created` / `kv_used` — KV-чекпоинт создан fake prefill при demand load; `kv_used`
  становится true, когда читается существующий `.kvpt`-файл.
* `finalized` — outcome более ранних draft-капсул, закрытых окном наблюдения
  (`outcome_window_turns=1`): «Thanks, that was correct.» подтверждает draft, обычный
  следующий ход выводит `inferred`.
* `capsules created` — строки сессии после четырёх ходов: две прежние draft-капсулы плюс
  текущая (ещё открытая, поэтому `outcome=draft`).

Скрипт пишет только в `data_dir/quickstart/` (`capsules/`, `kv/`, `index.db`); удалите этот
каталог для чистого старта. Помните, что это прототип с мок-моделью: «капсулы» содержат
мок-ответ и hash-эмбеддинги, а не реальные KV-значения LLM.

## Куда дальше

* [Главный README](../README.ru.md) — идея, уровни хранения, быстрый старт и честные
  ограничения.
* [`docs/DETAILED.md`](../docs/DETAILED.md) — полный технический тур по форматам, CLI и
  фазам (EN).
* [`docs/ARCHITECTURE.ru.md`](../docs/ARCHITECTURE.ru.md) — полный дизайн (есть
  [English](../docs/ARCHITECTURE.md)).
* Полное детерминированное демо с merge НСИ, адаптерами, роутингом, GC и каскадами:
  `uv run python -m capsule_memory.cli.demo` (данные в `demo_data/`).
* Запуск тестов: `uv run pytest -q`.

Если добавляете пример, делайте его самодостаточным (сидьте НСИ, если используется
`TurnExecutor`), запускаемым обычной командой `uv run python examples/<name>.py`, и
документируйте здесь на двух языках.
