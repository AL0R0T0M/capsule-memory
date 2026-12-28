---
name: Feature request
about: Suggest a post-prototype addition or a design improvement
title: "feat: "
labels: ["enhancement"]
assignees: []
---

## Problem

What is hard or impossible today? Link the relevant section of `docs/ARCHITECTURE.md` or an
item from the `TODO(Post-prototype)` table if this is already a deferred feature.

## Proposed change

Describe the smallest change that addresses the problem. If it touches formats, schema,
public APIs or invariants, say how existing data and tests are affected.

## Alternatives considered

Other approaches you thought about and why they are worse or too large for a first PR.

## Scope check

- [ ] This is not on the rejected list in `docs/PHASES.md` (MoE, encryption, JWT passports,
      NSI auto-clustering, semantic capsule boundaries, transitive cascade archive, real
      attention/KV/LoRA weights) — or there is a new reason to revisit it.
- [ ] This does not add a mandatory dependency.
- [ ] I am willing to work on a PR for this (optional).
