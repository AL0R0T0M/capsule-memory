## Summary

What problem does this PR solve and why? Link the issue: `Closes #...`.

## Changes

- ...
- ...

## How it was verified

```text
# commands run and relevant results
```

## Checklist

- [ ] Focused change; no unrelated edits.
- [ ] Tests added or updated for behavior changes.
- [ ] `uv run ruff check src tests scripts` passes.
- [ ] `uv run mypy --strict src` passes.
- [ ] `uv run pytest -q --cov=capsule_memory --cov-fail-under=80` passes.
- [ ] Demo still exits 0 (`uv run python -m capsule_memory.cli.demo`).
- [ ] User-facing docs updated in EN and RU where behavior changed (switchers kept valid).
- [ ] `CHANGELOG.md` and `CHANGELOG.ru.md` updated under `[Unreleased]`.
- [ ] Breaking changes are explicitly marked (API, format, cascade semantics or defaults).

## Notes for reviewers

Anything worth a second look: design trade-offs, `TODO(review)` markers, follow-up issues.
