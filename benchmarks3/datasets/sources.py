"""Public dataset sources and local cache (never commit downloaded data).

Sources:
- LongMemEval cleaned (``xiaowu0162/longmemeval-cleaned`` on Hugging Face): the 277 MB
  ``longmemeval_s_cleaned.json`` (500 questions, ~115k-token haystacks) and the 15 MB
  ``longmemeval_oracle.json`` (oracle evidence sessions only, useful for loader tests).
- LoCoMo (``snap-research/locomo`` ``data/locomo10.json``, 10 dialogues, 1986 QA incl.
  446 adversarial).

The cache directory ``benchmarks3/datasets/cache/`` is git-ignored.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"

LONGMEMEVAL_URLS: dict[str, str] = {
    "s_cleaned": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
        "longmemeval_s_cleaned.json"
    ),
    "oracle": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
        "longmemeval_oracle.json"
    ),
}
LONGMEMEVAL_FILES: dict[str, str] = {
    "s_cleaned": "longmemeval_s_cleaned.json",
    "oracle": "longmemeval_oracle.json",
}
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_FILENAME = "locomo10.json"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    print(f"downloading {url} -> {destination.name}", file=sys.stderr)
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(destination)


def ensure_dataset(
    name: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    variant: str = "s_cleaned",
    download: bool = True,
) -> Path:
    """Return the local path of a cached dataset file, optionally downloading it.

    ``name`` is ``longmemeval`` (variant ``s_cleaned`` or ``oracle``) or ``locomo``.
    """
    key = name.strip().lower()
    if key == "longmemeval":
        if variant not in LONGMEMEVAL_URLS:
            raise ValueError(f"unknown LongMemEval variant {variant!r}; known: s_cleaned, oracle")
        url = LONGMEMEVAL_URLS[variant]
        filename = LONGMEMEVAL_FILES[variant]
    elif key == "locomo":
        url = LOCOMO_URL
        filename = LOCOMO_FILENAME
    else:
        raise ValueError(f"unknown dataset: {name!r}")
    path = cache_dir / filename
    if path.is_file() and path.stat().st_size > 0:
        return path
    if not download:
        raise FileNotFoundError(
            f"{path} is missing; run `python -m benchmarks3.datasets.sources {key}` or pass "
            "an explicit dataset file path"
        )
    _download(url, path)
    return path


def _main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print("usage: python -m benchmarks3.datasets.sources <longmemeval|locomo|all> [variant]")
        return 0
    targets = ["longmemeval", "locomo"] if args[0] == "all" else [args[0]]
    variant = args[1] if len(args) > 1 else "s_cleaned"
    for target in targets:
        path = ensure_dataset(target, variant=variant)
        print(f"{target}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
