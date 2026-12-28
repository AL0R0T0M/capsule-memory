# Contributing to Capsule Memory

**English** | [Русский](CONTRIBUTING.ru.md)

Thanks for taking a look. Capsule Memory is a closed reference prototype (v0.6.0): the
architecture and the tested reference implementation are complete for what this repository
set out to prove. Contributions are still welcome — especially bug reports, test coverage
for edge cases, documentation fixes and well-scoped post-prototype additions listed below.

## Ground rules

* Be decent. Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
* Do not silently change documented behavior. Invariants in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (two vector spaces, the two status axes,
  SQLite as the source of truth, atomic writes before index rows) are load-bearing.
* If you find a contradiction between code and docs, open an issue or mark it
  `TODO(review)` in the PR instead of quietly rewriting history.
* Do not add a mandatory dependency without discussing it in an issue first. Optional
  features go behind an extra and import lazily.

## Development setup

Requirements: Python 3.12 (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra fastembed --extra hnswlib   # optional extras are only needed for those paths
make all                                    # lint + typecheck + tests (when make is available)
```

Equivalent commands on any platform:

```bash
uv run ruff check src tests scripts
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
uv run python -m capsule_memory.cli.demo
uv run python examples/quickstart.py
```

Baseline CI runs without the optional extras; tests for `fastembed`/`hnswlib` are skipped
when those extras are missing (`955 passed, 4 skipped` on the publication baseline).

## Good first issues

The full rationale for every deferred item is in the `TODO(Post-prototype)` table in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). These are good entry points; open an issue to
claim one before starting a large PR.

| Issue | Area / where | Size | What success looks like |
|---|---|---|---|
| Real embedding model test matrix | `core/embedding.py`, `tests/unit/embedding/` | Small–Medium | parametrized tests for a second `fastembed_model`, documented via `Settings.fastembed_model`; no new mandatory dependency |
| Deleting a single chunk KV checkpoint from CLI | `cli/kv.py`, `runtime/kv_checkpoint_bank.py` | Small | command calling existing `KvCheckpointBank.delete`; tests for missing/corrupt files and index cleanup |
| Adapter `dtype` `float16` support | `core/adapter.py`, `format/adapter.py` | Medium | format round-trip and validation tests; deterministic fake values; docs updated |
| Multilingual `fastembed_model` example | `config.py`, `docs/`, `examples/` | Medium | documented non-English model, a test or example showing text-space behavior; chunk/hash space unchanged |
| Background GC command/service | `gc/gc.py`, `cli/gc.py` | Medium | optional scheduled run with injectable clock, no change to explicit `gc run` semantics |
| Transitive `archive` cascade | `gc/gc.py`, `index/repository.py` | Medium | new explicit cascade option; `dangling`/`archive` stay direct; tests for cycles and mixed statuses |
| `kv_checkpoint_ref` in capsule format v2 | `format/`, `core/kv_checkpoint.py` | Medium | new format version with backward-compatible v1 reader; index link unchanged |
| HTTP API around `TurnExecutor` | new module | Medium | thin optional layer using public APIs, no change to core prototype defaults |
| Real attention signal for `attention_ema` | `cache/eviction.py`, `runtime/executor.py` | Hard | injectable attention provider; deterministic fallback preserved; cache tests |
| Semantic capsule boundary detector | `buffer/sliding.py`, `runtime/executor.py` | Hard | opt-in boundary policy with deterministic tests; token threshold remains the default |
| NSI auto-clustering assistant | `nsi/`, `scripts/` | Hard | reviewed suggestions that go through normal `NsiStore` merges/redirects; NSI stays append-only |
| Real model adapter (`FakeEncoder` replacement) | new package | Hard | keeps `TurnExecutor` public API; deterministic `FakeEncoder` remains the test default |

Not planned for this repository: encryption, JWT passports, MoE, distributed deployment
(Postgres/Redis/Celery/Kafka), real KV/LoRA weights — see the rejected ideas in
[docs/PHASES.md](docs/PHASES.md).

## Workflow

1. Open an issue (bug report or feature request template) describing the problem, reproduction
   and expected behavior.
2. Fork the repository and branch from `main`: `fix/...`, `feat/...` or `docs/...`.
3. Keep the change focused. Add or update tests for behavior changes.
4. Run the baseline commands above; the PR must stay green.
5. Update both language versions for user-facing docs: `README.md` + `README.ru.md`,
   `docs/ARCHITECTURE.md` + `docs/ARCHITECTURE.ru.md`, `docs/PHASES.md` + `docs/PHASES.ru.md`,
   `CHANGELOG.md` + `CHANGELOG.ru.md`, `CONTRIBUTING.md` + `CONTRIBUTING.ru.md` (and
   `examples/README.md` + `examples/README.ru.md`). Keep the language switchers pointing at
   the right relative paths.
6. Add an entry under `## [Unreleased]` in both `CHANGELOG.md` and `CHANGELOG.ru.md`.
7. Open the PR using the template; CI runs ruff, `mypy --strict src` and pytest with the
   coverage gate.

## Code style

* **Formatting/lint:** `ruff` with the repository configuration (`pyproject.toml`).
  Line length 100, Python 3.12, `from __future__ import annotations` in new modules.
* **Types:** `mypy --strict src` must pass for new or changed files. Do not add
  `# type: ignore` without a short reason in a comment.
* **Tests:** pytest, target high branch coverage (the gate is 80%; the baseline is 96.66%).
  Prefer deterministic clocks and temporary directories. Hypothesis is used for cache
  invariants — keep randomized tests reproducible with an explicit seed or `derandomize`.
* **Logging:** use `capsule_memory.logging.get_logger` with event-style names and keyword
  fields (`turn_completed`, `capsule_rotated`, ...), not f-string messages.
* **Errors:** raise the domain error types (`FormatError`, `NsiNotSeededError`,
  `UnsupportedFeatureError`, ...) and never degrade silently where the architecture promises
  an explicit warning or failure.
* **Vector spaces:** text space (`embedder.dim`) and chunk/hash space (`embedding_dim`) are
  never compared with each other; keep the assertions and length checks.
* **Optional extras:** import inside the method or guard with the existing error, and keep
  the baseline test run green without extras.

## Commit messages

Conventional Commits style, short imperative subject, optional body explaining "why":

```text
feat(router): add semantic adapter scores to turn output
fix(gc): block strict delete on reachable stale dependents
docs(readme): describe embedding rebuild workflow
test(cache): add watermark eviction regression test
```

## Pull request checklist

- [ ] The change is scoped to one issue and does not touch unrelated modules.
- [ ] Tests added/updated; `uv run pytest -q --cov=capsule_memory --cov-fail-under=80` passes.
- [ ] `uv run ruff check src tests scripts` passes.
- [ ] `uv run mypy --strict src` passes.
- [ ] Demo still exits 0 (`uv run python -m capsule_memory.cli.demo`).
- [ ] User-facing docs updated in EN and RU (with switchers) where behavior changed.
- [ ] `CHANGELOG.md` and `CHANGELOG.ru.md` updated under `[Unreleased]`.
- [ ] No secrets, local data directories (`data_dir/`, `demo_data/`) or build artifacts committed.

## Reporting security issues

Please do not open a public issue for a vulnerability. Use the repository's private
security reporting channel (GitHub Security Advisories once the repository exists) and
include reproduction steps. This is a prototype without a deployed service; still, format
parsing and file-path handling deserve a careful report.
