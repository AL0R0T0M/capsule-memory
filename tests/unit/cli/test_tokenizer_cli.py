"""CLI tests for the ``tokenizer`` subcommand (status / encode / decode)."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from typer.testing import CliRunner

import capsule_memory.cli.tokenizer as tokenizer_cli
from capsule_memory.cli.app import app
from capsule_memory.core.embedding import decode_tokens, hash_tokens
from capsule_memory.core.tokenizer import TokenizerUnavailableError

runner = CliRunner()


def _out(result: Any) -> str:
    return str(result.output) + (str(result.stderr) if result.stderr else "")


def _run(*args: str) -> Any:
    return runner.invoke(app, list(args))


def test_tokenizer_status_encode_decode_default_hash() -> None:
    expected_status = (
        "tokenizer backend: hash\n"
        "model: hash\n"
        "vocab_size: 32000\n"
        "status: available\n"
        "chunk_ann: hash (feature-hashed token ids; real chunk ANN is a separate issue)\n"
    )
    status = _run("tokenizer", "status")
    assert status.exit_code == 0, _out(status)
    assert _out(status) == expected_status

    text = "привет, токенизатор!"
    encoded = _run("tokenizer", "encode", text)
    assert encoded.exit_code == 0, _out(encoded)
    tokens = hash_tokens(text, vocab_size=32_000)
    assert _out(encoded).strip() == " ".join(str(token) for token in tokens)

    decoded = _run("tokenizer", "decode", ",".join(str(t) for t in tokens))
    assert decoded.exit_code == 0, _out(decoded)
    assert _out(decoded).strip() == decode_tokens(tokens)

    space_separated = _run("tokenizer", "decode", "1 2 3")
    assert space_separated.exit_code == 0, _out(space_separated)
    assert _out(space_separated).strip() == "tok1 tok2 tok3"


def test_tokenizer_decode_rejects_bad_ids() -> None:
    empty = _run("tokenizer", "decode", " , ")
    assert empty.exit_code == 1
    assert "token ids must not be empty" in _out(empty)
    bad = _run("tokenizer", "decode", "1,abc")
    assert bad.exit_code == 1
    assert "invalid token id" in _out(bad)
    negative = _run("tokenizer", "decode", "1,-2")
    assert negative.exit_code == 1
    assert "non-negative integer" in _out(negative)


def test_tokenizer_status_real_backend_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Stub:
        backend_name = "transformers"
        model_name = "org/model"
        vocab_size = 1234

        def check_available(self) -> None:
            return None

        def encode(self, text: str) -> list[int]:
            return [ord(char) for char in text]

        def decode(self, tokens: Any) -> str:
            return "".join(chr(token) for token in tokens)

    monkeypatch.setattr(tokenizer_cli, "create_tokenizer_backend", lambda settings: _Stub())
    status = _run("tokenizer", "status")
    assert status.exit_code == 0, _out(status)
    out = _out(status)
    assert "tokenizer backend: transformers" in out
    assert "model: org/model" in out
    assert "vocab_size: 1234" in out
    assert "status: available" in out
    assert "chunk_ann: hash" in out

    encoded = _run("tokenizer", "encode", "hi")
    assert encoded.exit_code == 0, _out(encoded)
    assert _out(encoded).strip() == f"{ord('h')} {ord('i')}"
    decoded = _run("tokenizer", "decode", "104,105")
    assert decoded.exit_code == 0, _out(decoded)
    assert _out(decoded).strip() == "hi"


def test_tokenizer_encode_decode_runtime_errors_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingStub:
        backend_name = "llama_cpp"
        model_name = "llama_cpp:gguf:test"
        vocab_size = 10

        def check_available(self) -> None:
            return None

        def encode(self, text: str) -> list[int]:
            raise ValueError("encode failed")

        def decode(self, tokens: Any) -> str:
            raise ValueError("decode failed")

    monkeypatch.setattr(tokenizer_cli, "create_tokenizer_backend", lambda settings: _FailingStub())
    encoded = _run("tokenizer", "encode", "x")
    assert encoded.exit_code == 1
    assert "encode failed" in _out(encoded)
    decoded = _run("tokenizer", "decode", "1")
    assert decoded.exit_code == 1
    assert "decode failed" in _out(decoded)


def test_tokenizer_unavailable_exits_1_with_hint_no_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unavailable(_settings: Any) -> Any:
        raise TokenizerUnavailableError(
            "Set CAPSULE_MEMORY_TOKENIZER_MODEL to an existing GGUF file"
        )

    monkeypatch.setattr(tokenizer_cli, "create_tokenizer_backend", _unavailable)
    for args in (("status",), ("encode", "x"), ("decode", "1")):
        result = _run("tokenizer", *args)
        assert result.exit_code == 1, _out(result)
        out = _out(result)
        assert "error:" in out
        assert "CAPSULE_MEMORY_TOKENIZER_MODEL" in out
        assert "Traceback" not in out


def test_tokenizer_env_config_used_and_transformers_error_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAPSULE_MEMORY_TOKENIZER_BACKEND", "transformers")
    monkeypatch.setenv("CAPSULE_MEMORY_TOKENIZER_MODEL", "org/missing-model")

    class _BrokenAuto:
        @classmethod
        def from_pretrained(cls, name: str) -> Any:
            raise RuntimeError(f"not cached: {name}")

    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=_BrokenAuto)
    )
    result = _run("tokenizer", "status")
    assert result.exit_code == 1
    out = _out(result)
    assert "Cannot load transformers tokenizer" in out
    assert "org/missing-model" in out
    assert "Traceback" not in out
