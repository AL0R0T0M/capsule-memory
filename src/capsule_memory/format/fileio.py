"""Low-level positional file reads shared by capsule and adapter readers."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from capsule_memory.format.header import CorruptDataError, TruncatedFileError

# os.pread exists on POSIX only; on Windows it is emulated with lseek+read on a private fd.
_POSIX_PREAD: Callable[[int, int, int], bytes] | None = cast(
    "Callable[[int, int, int], bytes] | None", getattr(os, "pread", None)
)


def pread_exact(fd: int, offset: int, size: int) -> bytes:
    """Read exactly ``size`` bytes at absolute ``offset`` using pread semantics."""
    if size == 0:
        return b""
    if offset < 0:
        raise CorruptDataError(f"negative file offset: {offset}")
    parts: list[bytes] = []
    remaining = size
    position = offset
    if _POSIX_PREAD is not None:
        while remaining > 0:
            part = _POSIX_PREAD(fd, remaining, position)
            if not part:
                break
            parts.append(part)
            remaining -= len(part)
            position += len(part)
    else:  # pragma: no cover - Windows path (no os.pread)
        os.lseek(fd, offset, os.SEEK_SET)
        while remaining > 0:
            part = os.read(fd, remaining)
            if not part:
                break
            parts.append(part)
            remaining -= len(part)
    data = b"".join(parts)
    if len(data) != size:
        raise TruncatedFileError(
            f"short read at offset {offset}: wanted {size} bytes, got {len(data)}"
        )
    return data


@contextmanager
def open_fd(path: Path) -> Iterator[int]:
    """Open ``path`` read-only (binary) for positional reads."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        yield fd
    finally:
        os.close(fd)
