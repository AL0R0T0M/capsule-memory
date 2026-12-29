"""Manual smoke check for the recommended multilingual fastembed model (RU + EN).

Run after installing the optional extra (the first run downloads the ONNX model)::

    uv sync --extra fastembed
    uv run python scripts/check_multilingual_fastembed.py
    uv run python scripts/check_multilingual_fastembed.py \
        --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Checks covered: dimension consistency for Russian and English, relative cross-lingual
cosine similarity (close RU/EN vs unrelated texts), and the semantic outcome detector on
the anchors from ``config/outcome_anchors.yaml``. Exits non-zero with a clear message when
``fastembed`` is missing or the model cannot be loaded. This script is not part of the
default CI; related checks live in the slow tests (``uv run pytest -m slow``).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from collections.abc import Sequence

from capsule_memory.core.embedding import (
    MULTILINGUAL_FASTEMBED_MODEL,
    EmbedderUnavailableError,
    FastEmbedder,
)
from capsule_memory.runtime.outcome_detector import OutcomeDetector, load_outcome_anchors

ANCHORS_PATH = "config/outcome_anchors.yaml"


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def _configure_stdio() -> None:
    """Never crash on a legacy console code page that cannot encode Russian text."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(ValueError, OSError):  # closed/detached stream
            reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Smoke-check a multilingual fastembed model (RU + EN) for Capsule Memory."
    )
    parser.add_argument(
        "--model",
        default=MULTILINGUAL_FASTEMBED_MODEL,
        help=f"fastembed model name (default: {MULTILINGUAL_FASTEMBED_MODEL})",
    )
    parser.add_argument(
        "--anchors",
        default=ANCHORS_PATH,
        help=f"outcome anchors YAML (default: {ANCHORS_PATH})",
    )
    args = parser.parse_args(argv)

    try:
        embedder = FastEmbedder(model_name=args.model)
    except EmbedderUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "hint: install the optional extra with `uv sync --extra fastembed`, check network "
            "access / the fastembed cache, and verify the model name with "
            "`fastembed.TextEmbedding.list_supported_models()`.",
            file=sys.stderr,
        )
        return 1

    print(f"model: {embedder.model_name}")
    print(f"dim: {embedder.dim}")

    ru_close = embedder.embed("Как сварить борщ?")
    en_close = embedder.embed("How do I cook borscht?")
    ru_unrelated = embedder.embed("Уравнение Шрёдингера в квантовой механике")
    en_unrelated = embedder.embed("The stock market fell after the earnings report")
    close_score = _cosine(ru_close, en_close)
    unrelated_ru = _cosine(ru_close, ru_unrelated)
    unrelated_en = _cosine(ru_close, en_unrelated)
    print(f"cos(ru_close, en_close)   = {close_score:.4f}")
    print(f"cos(ru_close, ru_unrelated) = {unrelated_ru:.4f}")
    print(f"cos(ru_close, en_unrelated) = {unrelated_en:.4f}")

    checks: list[tuple[str, bool]] = [
        ("dim > 0", embedder.dim > 0),
        (
            "consistent dim for RU and EN",
            len(ru_close) == len(en_close) == embedder.dim,
        ),
        ("close RU/EN > unrelated RU", close_score > unrelated_ru),
        ("close RU/EN > unrelated EN", close_score > unrelated_en),
    ]

    anchors = None
    try:
        anchors = load_outcome_anchors(args.anchors)
    except ValueError as exc:
        print(f"error: cannot load outcome anchors: {exc}", file=sys.stderr)
        return 1
    if anchors is None:
        print(f"error: outcome anchors file not found: {args.anchors}", file=sys.stderr)
        return 1
    detector = OutcomeDetector(embedder, anchors)
    for text in ("хорошо", "заново", "спасибо", "расскажи о погоде"):
        signal, source = detector.detect_with_source(text)
        print(f"outcome {text!r}: signal={signal} source={source}")
    checks.append(
        (
            "outcome 'хорошо' -> confirmed/semantic",
            detector.detect_with_source("хорошо") == ("confirmed", "semantic"),
        )
    )
    checks.append(
        (
            "outcome 'заново' -> failed/semantic",
            detector.detect_with_source("заново") == ("failed", "semantic"),
        )
    )
    checks.append(
        (
            "outcome 'расскажи о погоде' -> None/None",
            detector.detect_with_source("расскажи о погоде") == (None, None),
        )
    )

    failed = False
    for label, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        failed = failed or not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
