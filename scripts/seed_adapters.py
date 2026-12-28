"""Load the starter adapter bank (config/adapter_seed.yaml) into the adapter index.

Idempotent: adapters whose ``name`` already exists are skipped, missing ones are created
through AdapterBank (AGENT_USES edges to the NSI agents are written, .adpt artifacts are
stored in ``<data_dir>/adapters/``). The NSI dictionary must be seeded first
(``scripts/seed_nsi.py``): agents are validated against it.

Usage::

    uv run python scripts/seed_adapters.py [--data-dir DIR] [--seed config/adapter_seed.yaml]
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from capsule_memory.config import Settings
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.models import NsiError
from capsule_memory.runtime.adapter_bank import AdapterBank, AdapterBankError
from capsule_memory.runtime.adapter_seed import seed_adapters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with index.db / adapters/ (default: CAPSULE_MEMORY_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=None,
        help="Seed file (default: CAPSULE_MEMORY_ADAPTER_SEED_PATH or config/adapter_seed.yaml)",
    )
    args = parser.parse_args(argv)

    settings = Settings() if args.data_dir is None else Settings(data_dir=args.data_dir)  # type: ignore[call-arg]
    seed_path: Path = args.seed if args.seed is not None else settings.adapter_seed_path

    try:
        with SqliteIndexRepository.from_settings(settings) as repository:
            bank = AdapterBank.from_settings(repository, settings)
            result = seed_adapters(bank, seed_path, now=datetime.now(UTC))
    except (AdapterBankError, NsiError, OSError, ValueError) as exc:
        print(f"Adapter seed failed: {exc}", file=sys.stderr)
        return 1

    if result.created:
        created = ", ".join(result.created_names)
        skipped = ", ".join(result.skipped) or "—"
        print(
            f"Adapter seed applied: {len(result.created)} created ({created}), "
            f"{len(result.skipped)} skipped ({skipped}) -> {settings.adapters_dir}"
        )
    else:
        print(
            f"Adapter seed already applied: nothing to create "
            f"({len(result.skipped)} skipped: {', '.join(result.skipped)}) "
            f"-> {settings.adapters_dir}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
