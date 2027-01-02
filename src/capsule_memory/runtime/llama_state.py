"""Trusted local snapshots for the raw-completion backend, independent of KVPT."""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

_MAGIC = b"CMLL\x01"
_HEADER_LIMIT = 8192


def identity(model: Any, gguf: Path, version: str, gpu_layers: int) -> dict[str, object]:
    with gguf.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "gguf_sha256": digest,
        "llama_cpp_python": version,
        "context": model.n_ctx(),
        "gpu_layers": gpu_layers,
        "vocab": model.n_vocab(),
        "byteorder": sys.byteorder,
        "tokenizer": "embedded-gguf",
        "prompt": "build_llm_prompt-v1/raw-completion",
    }


def save(path: Path, model: Any, expected: dict[str, object]) -> None:
    state = model.save_state()
    count = int(state.n_tokens)
    native = state.llama_state
    if not native or len(native) != state.llama_state_size or not 0 < count <= model.n_ctx():
        raise ValueError("Invalid or empty native state. Generate a completion first.")
    # Only the live prefix is initialized. Default llama.cpp sampling leaves
    # the Python scores array uninitialized when logits_all is disabled.
    ids = state.input_ids[:count].astype("<i4").tobytes()
    header = (
        json.dumps(
            {"identity": expected, "count": count, "seed": int(state.seed), "size": len(native)},
            sort_keys=True,
        ).encode()
        + b"\n"
    )
    if len(header) > _HEADER_LIMIT:
        raise ValueError("Native state header too large")
    checksum = hashlib.sha256()
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            for chunk in (_MAGIC, header, ids, native):
                checksum.update(chunk)
                out.write(chunk)
            out.write(checksum.digest())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read(path: Path, model: Any, expected: dict[str, object], state_type: Any) -> Any:
    """Check framing, compatibility and checksum before calling native code."""
    import numpy as np

    with path.open("rb") as stream:
        if stream.read(len(_MAGIC)) != _MAGIC:
            raise ValueError("Expected CMLL native state version 1 (KVPT is incompatible)")
        header = stream.readline(_HEADER_LIMIT)
        if not header.endswith(b"\n"):
            raise ValueError("Invalid native state header")
        meta = json.loads(header)
        for key, value in expected.items():
            if meta["identity"].get(key) != value:
                raise ValueError(f"Incompatible native state: {key}")
        count, size, seed = meta["count"], meta["size"], meta["seed"]
        if (
            any(type(v) is not int for v in (count, size, seed))
            or not 0 < count <= model.n_ctx()
            or size <= 0
        ):
            raise ValueError("Invalid native state dimensions")
        if os.fstat(stream.fileno()).st_size - stream.tell() != 4 * count + size + 32:
            raise ValueError("Invalid native state length")
        ids = stream.read(4 * count)
        native = stream.read(size)
        checksum = hashlib.sha256(_MAGIC + header + ids)
        checksum.update(native)
        if checksum.digest() != stream.read(32):
            raise ValueError("Native state checksum mismatch")
    tokens = np.frombuffer(ids, dtype="<i4")
    if np.any(tokens < 0) or np.any(tokens >= model.n_vocab()):
        raise ValueError("Invalid native token id")
    inputs = np.zeros_like(model.input_ids)
    inputs[:count] = tokens
    return state_type(
        input_ids=inputs,
        scores=np.zeros_like(model.scores[:count]),
        n_tokens=count,
        llama_state=native,
        llama_state_size=size,
        seed=seed,
    )
