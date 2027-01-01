"""Runtime package for Capsule Memory post-prototype work (see docs/POST_PROTOTYPE.md).

Runtime-specific code (FastAPI service, Docker, retry/timeout, observability,
backup/restore, real backend orchestration) lives here, separate from the
``capsule_memory`` library. Extracted to its own repository in a later phase.
"""

from __future__ import annotations

__version__ = "2.0.0.dev0"
