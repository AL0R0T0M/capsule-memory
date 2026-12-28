"""Fixtures for NSI tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore

REPO_SEED_PATH = Path(__file__).resolve().parents[3] / "config" / "nsi_seed.yaml"


@pytest.fixture
def nsi_store(tmp_path: Path) -> Iterator[NsiStore]:
    store = NsiStore.open(tmp_path / "index.db")
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def seeded_store(nsi_store: NsiStore, fixed_now: datetime) -> NsiStore:
    seed_nsi(nsi_store, REPO_SEED_PATH, now=fixed_now)
    return nsi_store
