"""Train a zstd dictionary on a synthetic corpus of capsule-like samples.

The corpus mixes:
* varint-encoded token id sequences (chunk payloads), Zipf-like token distribution;
* msgpack-encoded metadata and payload documents with realistic field names/values.

Usage::

    uv run python scripts/train_zstd_dict.py [--out tests/fixtures/zstd.dict]

The script is deterministic for a fixed ``--seed``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import msgpack
import zstandard as zstd

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "zstd.dict"

_WORDS = [
    "капсула", "память", "срез", "буфер", "индекс", "ход", "ответ", "вопрос", "подтверждено",
    "выведено", "неизвестно", "переделай", "спасибо", "верно", "нет", "контекст", "сессия",
    "проверка", "схема", "словарь", "сжатие", "формат",
    "capsule", "memory", "slice", "buffer", "index", "turn", "answer", "query", "outcome",
    "context", "session", "verify",
]
_OUTCOMES = ["confirmed", "inferred", "unknown", "failed", "draft"]
_CONTENT_STATUSES = ["active", "stale", "archived"]
_KINDS = ["user", "tool_call", "assistant"]


def _encode_varints(tokens: list[int]) -> bytes:
    out = bytearray()
    for token in tokens:
        value = token
        while True:
            byte = value & 0x7F
            value >>= 7
            if value:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                break
    return bytes(out)


def _zipf_token(rng: random.Random, vocab_size: int) -> int:
    """Cheap Zipf-like token: small ids are exponentially more frequent."""
    if rng.random() < 0.7:
        return rng.randrange(0, 256)
    if rng.random() < 0.8:
        return rng.randrange(0, 4096)
    return rng.randrange(0, vocab_size)


def _chunk_sample(rng: random.Random, vocab_size: int) -> bytes:
    length = rng.randint(48, 360)
    return _encode_varints([_zipf_token(rng, vocab_size) for _ in range(length)])


def _sentence(rng: random.Random) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(4, 12))) + "?"


def _meta_sample(rng: random.Random, index: int) -> bytes:
    now = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=index * 17)
    edges = [
        {
            "source_capsule_id": str(uuid.UUID(int=rng.getrandbits(128))),
            "slice_range": [rng.randrange(0, 64), rng.randrange(64, 128)],
            "reason": "slice_extracted",
        }
        for _ in range(rng.randint(0, 2))
    ]
    doc: dict[str, Any] = {
        "capsule_id": str(uuid.UUID(int=rng.getrandbits(128))),
        "content_hash": f"{rng.getrandbits(256):064x}",
        "timestamp": now.isoformat(),
        "session_id": f"session-{rng.randint(1, 50)}",
        "seq": index,
        "tokenizer_id": "fake-tokenizer-v1",
        "model_id": "fake-llm-v1",
        "nsi_version": "nsi-0.1",
        "outcome": rng.choice(_OUTCOMES),
        "content_status": rng.choice(_CONTENT_STATUSES),
        "summary": _sentence(rng),
        "provenance_edges": edges,
    }
    return msgpack.packb(doc, use_bin_type=True)


def _payload_sample(rng: random.Random, index: int) -> bytes:
    query = _sentence(rng)
    answer = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(6, 20))) + "."
    trace: list[dict[str, Any]] = [
        {"kind": "user", "content": query, "tool_name": None},
        {
            "kind": "tool_call",
            "content": json.dumps({"capsules": [str(index)], "cache_hits": rng.randint(0, 3)}),
            "tool_name": "memory.demand_load",
        },
        {"kind": "assistant", "content": answer, "tool_name": None},
    ]
    return msgpack.packb({"query": query, "trace": trace, "answer": answer}, use_bin_type=True)


def build_corpus(samples: int, seed: int, vocab_size: int = 32_000) -> list[bytes]:
    """Build a deterministic synthetic corpus."""
    rng = random.Random(seed)
    corpus: list[bytes] = []
    for index in range(samples):
        bucket = index % 10
        if bucket < 6:
            corpus.append(_chunk_sample(rng, vocab_size))
        elif bucket < 8:
            corpus.append(_meta_sample(rng, index))
        else:
            corpus.append(_payload_sample(rng, index))
    return corpus


def train(corpus: list[bytes], dict_size: int) -> bytes:
    """Train a zstd dictionary and return its raw bytes."""
    trained = zstd.train_dictionary(dict_size, corpus)
    return bytes(trained.as_bytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output dictionary path")
    parser.add_argument("--size", type=int, default=16_384, help="dictionary size in bytes")
    parser.add_argument("--samples", type=int, default=900, help="number of synthetic samples")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    args = parser.parse_args(argv)

    corpus = build_corpus(args.samples, args.seed)
    dictionary = train(corpus, args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(dictionary)
    total = sum(len(sample) for sample in corpus)
    print(
        f"trained zstd dictionary: {len(dictionary)} bytes from {len(corpus)} samples "
        f"({total} bytes of corpus) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
