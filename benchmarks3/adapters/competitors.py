"""Optional competitor adapters (Mem0, Zep/Graphiti, Letta, Cognee).

Only availability checks and lazy imports live here. No competitor SDK is added as a
mandatory dependency (or to ``pyproject.toml``); install the SDK and provide its API key
in the environment to run a competitor. Wiring is deliberately conservative: without a
verified SDK/key pair the runner records ``not measured (no key/SDK)`` for the competitor
and continues with Capsule Memory + baselines.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any

from .base import AdapterUnavailableError, IngestSession, RetrievedContext


@dataclass(frozen=True, slots=True)
class CompetitorSpec:
    """Static description of an optional competitor integration."""

    name: str
    sdk_module: str
    key_env: str | None
    install_hint: str


COMPETITORS: dict[str, CompetitorSpec] = {
    "mem0": CompetitorSpec(
        name="mem0",
        sdk_module="mem0",
        key_env="MEM0_API_KEY",
        install_hint="pip install mem0ai (or run Mem0 OSS locally with your own LLM key)",
    ),
    "zep": CompetitorSpec(
        name="zep",
        sdk_module="zep_cloud",
        key_env="ZEP_API_KEY",
        install_hint="pip install zep-cloud (or graphiti-core for the OSS Graphiti variant)",
    ),
    "letta": CompetitorSpec(
        name="letta",
        sdk_module="letta",
        key_env="LETTA_API_KEY",
        install_hint="pip install letta (or run a local Letta server)",
    ),
    "cognee": CompetitorSpec(
        name="cognee",
        sdk_module="cognee",
        key_env="COGNEE_API_KEY",
        install_hint="pip install cognee",
    ),
}


def competitor_availability(name: str) -> tuple[bool, str]:
    """Return ``(available, reason)`` for a competitor without importing its SDK."""
    spec = COMPETITORS.get(name)
    if spec is None:
        raise KeyError(f"unknown competitor: {name!r}")
    if spec.key_env and not os.getenv(spec.key_env):
        return False, f"not measured (no {spec.key_env})"
    if importlib.util.find_spec(spec.sdk_module) is None:
        return False, f"not measured (no SDK {spec.sdk_module}; {spec.install_hint})"
    return False, (
        f"not measured ({spec.name} SDK/key present, but adapter wiring is not verified "
        "in this release; see benchmarks3/README.md)"
    )


class OptionalCompetitorAdapter:
    """Placeholder adapter used when a competitor is requested but cannot be measured."""

    def __init__(self, name: str, *, work_dir: object = None, **options: Any) -> None:
        del work_dir, options
        if name not in COMPETITORS:
            raise KeyError(f"unknown competitor: {name!r}")
        self.name = name
        _available, reason = competitor_availability(name)
        raise AdapterUnavailableError(reason)

    def reset(self) -> None:
        raise AdapterUnavailableError("competitor adapter is unavailable")

    def ingest(self, session: IngestSession) -> None:
        del session
        raise AdapterUnavailableError("competitor adapter is unavailable")

    def query(self, question: str, *, top_k: int = 5) -> RetrievedContext:
        del question, top_k
        raise AdapterUnavailableError("competitor adapter is unavailable")

    def admin(self, operation: str, **params: Any) -> bool:
        del operation, params
        return False

    def stats(self) -> dict[str, Any]:
        return {"items": 0, "memory_bytes": None, "available": False}

    def close(self) -> None:
        pass
