"""Load the starter NSI dictionary (config/nsi_seed.yaml) into the NSI database.

Idempotent: the first run creates version 1 with all seed entries; a repeated run adds only
missing seed entry_ids in a new version (or does nothing). After seeding, the database is
the source of truth.

Usage::

    uv run python scripts/seed_nsi.py [--data-dir DIR] [--seed config/nsi_seed.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from capsule_memory.config import Settings
from capsule_memory.nsi.models import NsiError
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with index.db (default: CAPSULE_MEMORY_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=None,
        help="Seed file (default: CAPSULE_MEMORY_NSI_SEED_PATH or config/nsi_seed.yaml)",
    )
    args = parser.parse_args(argv)

    settings = Settings() if args.data_dir is None else Settings(data_dir=args.data_dir)  # type: ignore[call-arg]
    seed_path: Path = args.seed if args.seed is not None else settings.nsi_seed_path

    try:
        with NsiStore.open(settings.index_db_path) as store:
            result = seed_nsi(store, seed_path)
    except NsiError as exc:
        print(f"NSI seed failed: {exc}", file=sys.stderr)
        return 1

    if result.created_version:
        added = ", ".join(result.added_entry_ids)
        print(
            f"NSI seed applied: version {result.version.version_id} "
            f"({len(result.added_entry_ids)} entries added: {added}) -> {settings.index_db_path}"
        )
    else:
        print(
            f"NSI seed already applied: current version {result.version.version_id}, "
            f"nothing to do -> {settings.index_db_path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
