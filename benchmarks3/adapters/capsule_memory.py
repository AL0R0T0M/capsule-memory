"""Capsule Memory adapter for Benchmark 3 (sessions -> capsules, summary embedding retrieval).

The adapter uses the public ``SqliteIndexRepository`` APIs (capsule creation, text-space
capsule ANN ``find_similar``, GC, NSI, outcomes). Answer/judge generation is shared by the
runner for every system so the answer model and prompt stay identical. L2 differentiator
scenarios exercise opt-in flags (``outcome_aware_routing``, ``include_provenance_in_context``)
and ``admin`` lifecycle/NSI operations.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from capsule_memory.config import Settings
from capsule_memory.core.capsule import (
    Capsule,
    CapsulePayload,
    ProvenanceEdge,
    uuid7,
)
from capsule_memory.core.chunk import TokenRange
from capsule_memory.core.status import ContentStatus, Outcome
from capsule_memory.format.writer import CapsuleWriter
from capsule_memory.gc.gc import GarbageCollector
from capsule_memory.index.repository import SqliteIndexRepository
from capsule_memory.nsi.models import NsiError, NsiStatus
from capsule_memory.nsi.seed import seed_nsi
from capsule_memory.nsi.store import NsiStore

from .base import (
    AdapterUnavailableError,
    IngestSession,
    RetrievedContext,
    dir_size_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NSI_SEED = REPO_ROOT / "config" / "nsi_seed.yaml"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
_OUTCOME_TIE_PRIORITY = {
    Outcome.CONFIRMED: 0,
    Outcome.INFERRED: 1,
    Outcome.UNKNOWN: 2,
    Outcome.DRAFT: 3,
    Outcome.FAILED: 4,
}


@dataclass(slots=True)
class _Entry:
    capsule_id: UUID
    session_id: str
    text: str
    message_ids: tuple[str, ...]


class CapsuleMemoryAdapter:
    """Memory-system adapter backed by Capsule Memory's index and capsule artifacts."""

    name = "capsule_memory"

    def __init__(
        self,
        work_dir: Path | None = None,
        *,
        embed_backend: str = "hash",
        fastembed_model: str | None = None,
        outcome_aware_routing: bool = False,
        include_provenance_in_context: bool = False,
    ) -> None:
        self._owns_work_dir = work_dir is None
        self._work_dir = (
            Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="cm3-"))
        )
        self._work_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "data_dir": self._work_dir / "capsule_memory",
            "embed_backend": embed_backend,
            "ann_backend": "brute",
            "embedding_dim": 64,
            "zstd_dict_path": None,
            "kv_checkpoints_enabled": False,
            "prefetch_enabled": False,
        }
        if fastembed_model is not None:
            kwargs["fastembed_model"] = fastembed_model
        try:
            self._settings = Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]
            self._settings.capsules_dir.mkdir(parents=True, exist_ok=True)
            self._repository = SqliteIndexRepository.from_settings(self._settings)
        except Exception as exc:  # pragma: no cover - depends on optional extra
            raise AdapterUnavailableError(
                f"capsule_memory adapter cannot initialise ({embed_backend}): {exc}"
            ) from exc
        if DEFAULT_NSI_SEED.exists():
            with NsiStore.open(self._settings.index_db_path) as store:
                if store.current_version() is None:
                    seed_nsi(store, DEFAULT_NSI_SEED, now=T0)
        self._writer = CapsuleWriter.from_dict_path(None)
        self._gc = GarbageCollector.from_settings(
            self._repository, self._settings, clock=lambda: T0
        )
        self._outcome_aware_routing = outcome_aware_routing
        self._include_provenance_in_context = include_provenance_in_context
        self._entries: dict[UUID, _Entry] = {}
        self._by_session: dict[str, UUID] = {}
        self._seq = 0

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def repository(self) -> SqliteIndexRepository:
        return self._repository

    def reset(self) -> None:
        self.close()
        shutil.rmtree(self._work_dir / "capsule_memory", ignore_errors=True)
        self._entries.clear()
        self._by_session.clear()
        self._seq = 0
        self._settings = Settings(
            _env_file=None,
            data_dir=self._work_dir / "capsule_memory",
            embed_backend=self._settings.embed_backend,
            fastembed_model=self._settings.fastembed_model,
            ann_backend="brute",
            embedding_dim=64,
            zstd_dict_path=None,
            kv_checkpoints_enabled=False,
            prefetch_enabled=False,
        )  # type: ignore[call-arg]
        self._settings.capsules_dir.mkdir(parents=True, exist_ok=True)
        self._repository = SqliteIndexRepository.from_settings(self._settings)
        if DEFAULT_NSI_SEED.exists():
            with NsiStore.open(self._settings.index_db_path) as store:
                if store.current_version() is None:
                    seed_nsi(store, DEFAULT_NSI_SEED, now=T0)
        self._gc = GarbageCollector.from_settings(
            self._repository, self._settings, clock=lambda: T0
        )

    def _ensure_group(self, name: str) -> str:
        with NsiStore.open(self._settings.index_db_path) as store:
            for item in store.list_current_entries():
                if item.entry.canonical_name == name:
                    return item.entry.entry_id
            added = store.add_entry(name, now=T0)
            return added.entry.entry_id

    def ingest(self, session: IngestSession) -> None:
        text = session.text().strip()
        if not text:
            return
        metadata = session.metadata or {}
        edges: list[ProvenanceEdge] = []
        for source_session in metadata.get("provenance_sources", ()):
            source_capsule = self._by_session.get(str(source_session))
            if source_capsule is not None:
                edges.append(
                    ProvenanceEdge(
                        source_capsule_id=source_capsule,
                        slice_range=TokenRange(0, 1),
                        reason="benchmark_l2",
                    )
                )
        try:
            outcome = Outcome(str(metadata.get("outcome", Outcome.CONFIRMED.value)))
        except ValueError:
            outcome = Outcome.CONFIRMED
        group_id: str | None = None
        group_name = metadata.get("nsi_group")
        if isinstance(group_name, str) and group_name.strip():
            group_id = self._ensure_group(group_name.strip())
        nsi_version = self._repository.nsi_current_version()
        capsule = Capsule(
            capsule_id=uuid7(),
            timestamp=T0 + timedelta(seconds=self._seq),
            session_id=session.session_id,
            seq=self._seq,
            tokenizer_id=self._settings.tokenizer_id,
            model_id=self._settings.model_id,
            nsi_version=nsi_version,
            payload=CapsulePayload(query=text, answer=text),
            chunks=(),
            outcome=outcome,
            content_status=ContentStatus.ACTIVE,
            summary=text,
            provenance_edges=tuple(edges),
        )
        path = self._settings.capsules_dir / f"{capsule.capsule_id}.capsule"
        self._writer.write(capsule, path)
        self._repository.create_capsule(capsule, file_path=path, group_id=group_id)
        entry = _Entry(
            capsule_id=capsule.capsule_id,
            session_id=session.session_id,
            text=text,
            message_ids=tuple(
                message.message_id or "" for message in session.messages if message.message_id
            ),
        )
        self._entries[capsule.capsule_id] = entry
        self._by_session[session.session_id] = capsule.capsule_id
        self._seq += 1

    def _warnings_for(self, capsule_id: UUID) -> list[str]:
        """Mirror the executor's Phase 6 provenance/NSI/status/outcome warnings."""
        warnings: list[str] = []
        record = self._repository.get_capsule(capsule_id)
        if record is not None:
            if record.content_status in (ContentStatus.STALE, ContentStatus.ARCHIVED):
                warnings.append(
                    f"capsule {capsule_id}: content_status={record.content_status.value}"
                )
            if record.outcome is Outcome.FAILED:
                warnings.append(f"capsule {capsule_id}: outcome=failed")
        for edge in self._repository.dangling_provenance(capsule_id):
            if not edge.dangling:
                continue
            source_status = (
                edge.source_content_status.value
                if edge.source_content_status is not None
                else "missing"
            )
            warnings.append(
                f"capsule {capsule_id}: dangling provenance from {source_status} capsule "
                f"{edge.source_capsule_id} (tokens {edge.slice_range.start}-"
                f"{edge.slice_range.end}, reason={edge.reason})"
            )
        try:
            resolved = self._repository.resolve_group(capsule_id)
        except NsiError as exc:
            warnings.append(f"capsule {capsule_id}: NSI group resolution failed: {exc}")
            return warnings
        if resolved.fallback_used or resolved.dangling:
            origin = resolved.origin_entry_id or "none"
            warnings.append(
                f"capsule {capsule_id}: NSI group {origin} fallback -> "
                f"{resolved.canonical_name} ({resolved.entry_id}) [dangling]"
            )
            return warnings
        if resolved.status is NsiStatus.SPLIT:
            targets = ", ".join(resolved.split_into_ids)
            warnings.append(
                f"capsule {capsule_id}: NSI group {resolved.canonical_name} "
                f"({resolved.entry_id}) was split into {targets}"
            )
            return warnings
        if resolved.status is NsiStatus.DEPRECATED:
            warnings.append(
                f"capsule {capsule_id}: NSI group {resolved.canonical_name} "
                f"({resolved.entry_id}) is deprecated"
            )
            return warnings
        if resolved.redirect_chain:
            origin = resolved.origin_entry_id or resolved.entry_id
            reasons = ",".join(hop.reason for hop in resolved.redirect_chain)
            warnings.append(
                f"capsule {capsule_id}: NSI group {origin} resolved to "
                f"{resolved.entry_id} ({resolved.canonical_name}) via {reasons}"
            )
            return warnings
        # Same entry id and no redirect: detect a rename since the capsule's NSI version.
        origin = resolved.origin_entry_id or resolved.entry_id
        version = resolved.nsi_version
        if isinstance(version, int) and not isinstance(version, bool):
            old = self._repository.nsi_store.get_entry_at_version(origin, version)
            if old is not None and old.canonical_name != resolved.canonical_name:
                warnings.append(
                    f"capsule {capsule_id}: NSI group {origin} renamed from "
                    f"{old.canonical_name!r} to {resolved.canonical_name!r}"
                )
        return warnings

    def query(self, question: str, *, top_k: int = 5) -> RetrievedContext:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self._entries:
            return RetrievedContext(texts=(), source_ids=(), metadata={"strategy": "capsule"})
        total = len(self._entries)
        fetch = min(total, max(top_k * 4, top_k)) if self._outcome_aware_routing else top_k
        hits = self._repository.find_similar(question, fetch)
        if self._outcome_aware_routing:
            scored: list[tuple[float, int, str, Any]] = []
            for hit in hits:
                record = hit.record
                if record.outcome is Outcome.FAILED:
                    continue
                priority = _OUTCOME_TIE_PRIORITY.get(record.outcome, 9)
                scored.append((-round(float(hit.score), 12), priority, str(record.capsule_id), hit))
            scored.sort(key=lambda item: (item[0], item[1], item[2]))
            hits = [item[3] for item in scored[:top_k]]
        else:
            hits = hits[:top_k]
        texts: list[str] = []
        source_ids: list[str] = []
        warnings: list[str] = []
        scores: list[float] = []
        for hit in hits:
            entry = self._entries.get(hit.record.capsule_id)
            if entry is None:
                continue
            texts.append(entry.text)
            source_ids.append(entry.session_id)
            source_ids.extend(self._entries[hit.record.capsule_id].message_ids)
            scores.append(float(hit.score))
            if self._include_provenance_in_context:
                warnings.extend(self._warnings_for(hit.record.capsule_id))
        return RetrievedContext(
            texts=tuple(texts),
            source_ids=tuple(dict.fromkeys(source_ids)),
            metadata={
                "strategy": "capsule_summary_ann",
                "scores": scores,
                "warnings": tuple(dict.fromkeys(warnings)),
            },
        )

    def _target(self, params: dict[str, Any]) -> UUID:
        raw_capsule = params.get("capsule_id")
        if isinstance(raw_capsule, UUID):
            return raw_capsule
        if isinstance(raw_capsule, str):
            return UUID(raw_capsule)
        session_id = params.get("session_id")
        if isinstance(session_id, str) and session_id in self._by_session:
            return self._by_session[session_id]
        raise KeyError(f"unknown benchmark target: {params!r}")

    def _nsi_entry(self, name: str) -> str:
        with NsiStore.open(self._settings.index_db_path) as store:
            for item in store.list_current_entries():
                if item.entry.canonical_name == name:
                    return item.entry.entry_id
        raise KeyError(f"NSI entry not found: {name!r}")

    def admin(self, operation: str, **params: Any) -> bool:
        if operation == "archive":
            self._gc.archive(self._target(params))
            return True
        if operation == "restore":
            self._gc.restore(self._target(params))
            return True
        if operation == "mark_stale":
            self._gc.mark_stale(self._target(params))
            return True
        if operation == "delete":
            cascade = str(params.get("cascade", "dangling"))
            self._gc.delete_capsule(self._target(params), cascade=cascade)  # type: ignore[arg-type]
            return True
        if operation == "set_outcome":
            outcome = Outcome(str(params["outcome"]))
            return bool(self._repository.update_outcome(self._target(params), outcome))
        if operation == "nsi_rename":
            with NsiStore.open(self._settings.index_db_path) as store:
                store.rename_entry(
                    self._nsi_entry(str(params["entry"])), str(params["new_name"]), now=T0
                )
            return True
        if operation == "nsi_merge":
            with NsiStore.open(self._settings.index_db_path) as store:
                store.merge_entries(
                    self._nsi_entry(str(params["source"])),
                    self._nsi_entry(str(params["target"])),
                    now=T0,
                )
            return True
        if operation == "nsi_deprecate":
            with NsiStore.open(self._settings.index_db_path) as store:
                store.deprecate_entry(self._nsi_entry(str(params["entry"])), now=T0)
            return True
        return False

    def stats(self) -> dict[str, Any]:
        embedder = getattr(self._repository, "embedder", None)
        return {
            "items": len(self._entries),
            "memory_bytes": dir_size_bytes(self._work_dir),
            "embed_backend": self._settings.embed_backend,
            "embedder_model": getattr(embedder, "model_name", None),
            "embedder_dim": getattr(embedder, "dim", None),
            # L1 adapter creates capsules with chunks=(), so the repository chunk ANN
            # (always hash space, embedding_dim=64) is empty; capsule retrieval uses
            # the text-space embedder (fastembed when selected).
            "chunk_embedding_space": "hash (unused: L1 capsules have no chunks)",
            "outcome_aware_routing": self._outcome_aware_routing,
            "include_provenance_in_context": self._include_provenance_in_context,
        }

    def close(self) -> None:
        repository = getattr(self, "_repository", None)
        if repository is not None:
            repository.close()
            self._repository = None  # type: ignore[assignment]
