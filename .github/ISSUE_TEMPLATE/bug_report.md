---
name: Bug report
about: Report incorrect behavior, a crash or a format/index inconsistency
title: "bug: "
labels: ["bug", "triage"]
assignees: []
---

## What happened

A clear and short description of the incorrect behavior.

## Expected behavior

What you expected to happen instead. If a document promises it, link the section in
`docs/ARCHITECTURE.md` (for example, an invariant or a status transition).

## Reproduction

Steps or a minimal script. Public APIs only, please; include the relevant `Settings` fields
(especially `embed_backend`, `ann_backend`, `zstd_dict_path`, `data_dir`) and the Python
version.

```bash
uv sync
uv run python ...
```

```text
# actual output / traceback (trimmed to the relevant part)
```

## Environment

- OS:
- Python version (`uv run python --version`):
- Capsule Memory version (`pyproject.toml`): 0.6.0
- Optional extras installed (`fastembed`, `hnswlib`): no / yes

## Checks

- [ ] I reproduced this on a fresh data directory (deleted `data_dir/` or used a temp dir).
- [ ] I searched existing issues and did not find a duplicate.
- [ ] This is not a security vulnerability (those go through private reporting; see
      `CONTRIBUTING.md`).
