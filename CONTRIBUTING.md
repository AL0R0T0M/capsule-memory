# Contributing to Capsule Memory

**English** | [Русский](CONTRIBUTING.ru.md)

Thanks for taking a look. Capsule Memory is a closed reference prototype (v1.0.0): the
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
uv run ruff check src tests scripts benchmarks
uv run mypy --strict src
uv run pytest -q --cov=capsule_memory --cov-fail-under=80
uv run python -m capsule_memory.cli.demo
uv run python examples/quickstart.py
```

Optional real-model tests are marked `slow` and are not run by baseline CI:

```bash
uv sync --extra fastembed
uv run pytest -m slow
uv run python scripts/check_multilingual_fastembed.py
# real local LLM slow tests (Ollama; skipped when server/model unavailable)
ollama pull qwen2.5:1.5b-instruct
uv run pytest -m slow
```

Baseline CI works without optional extras/Ollama and excludes slow model tests
(`pytest -m "not slow"`); `fastembed`/`hnswlib` tests are skipped when those extras are
missing, and Ollama slow tests skip when the server/model is unavailable.

## Good first issues

The full rationale for every deferred item and the complete issue list are in the
`TODO(Post-prototype)` table in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Open or claim an
issue before starting a large PR.

| Issue | Labels | Area / where | Size | What success looks like |
|---|---|---|---|---|
| [#19](https://github.com/AL0R0T0M/capsule-memory/issues/19) — add `bfloat16` support for ADPT/KVPT | `enhancement`, `good first issue` | `core/adapter.py`, `core/kv_checkpoint.py`, `format/*`, `cli/*` | Small–Medium | `bfloat16` works end-to-end for both formats; float32/float16 bytes stay unchanged; tests + docs updated |
| [#20](https://github.com/AL0R0T0M/capsule-memory/issues/20) — optional `llama_cpp` LLM backend | `enhancement`, `help wanted` | `core/llm.py`, `runtime/llm*.py`, `config.py`, optional extra | Medium–Hard | opt-in backend behind an optional extra; `LLMBackend`/`TurnExecutor` integration; fake default unchanged; mock + slow tests |
| [#21](https://github.com/AL0R0T0M/capsule-memory/issues/21) — extract standalone core library | `enhancement`, `help wanted` | `core/`, `format/`, `index/`, `nsi/`, `gc/`, `pyproject.toml` | Hard | minimal-dependency core package with documented API, backward-compatible `capsule_memory` imports and import-boundary tests |
| [#25](https://github.com/AL0R0T0M/capsule-memory/issues/25) — Benchmark 2: differentiating features | `research`, `benchmark`, `help wanted` | `benchmarks/`, `docs/BENCHMARK2*.md` (or a section in `docs/BENCHMARK*.md`) | Medium–Hard | verifiable provenance/GC/NSI/outcome-reuse/multi-session scenarios, mock CI tests, honest docs/results and limitations |

Research/hard items (#13–#18) are tracked in the `TODO(Post-prototype)` table and are not
good first issues.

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
* **Tests:** pytest, target high branch coverage (the gate is 80%; the baseline is 96.78%).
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
- [ ] `uv run ruff check src tests scripts benchmarks` passes.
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
