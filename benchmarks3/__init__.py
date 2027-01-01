"""Benchmark 3: public L1 (LongMemEval / LoCoMo), L2 differentiators, L3 operational metrics.

The package is API-model oriented: answer and judge models, real memory-system adapters
(Capsule Memory, baselines and optional lazy competitors), resumable JSONL checkpoints and
sanitized JSON reports. See ``docs/BENCHMARK3.md`` for methodology and limitations.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "2.0.0.dev0"
