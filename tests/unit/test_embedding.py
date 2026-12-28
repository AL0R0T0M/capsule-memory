"""Tests for the mock tokenizer and feature-hashing embeddings (core/embedding.py)."""

from __future__ import annotations

import math

import pytest

from capsule_memory.core.embedding import (
    DEFAULT_VOCAB_SIZE,
    PROJECTIONS_PER_TOKEN,
    decode_tokens,
    embed_text,
    embed_tokens,
    hash_tokens,
)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


# --- decode / encode round-trip ---------------------------------------------------------


def test_decode_tokens_format() -> None:
    assert decode_tokens([]) == ""
    assert decode_tokens([12]) == "tok12"
    assert decode_tokens([12, 345, 0]) == "tok12 tok345 tok0"
    assert decode_tokens([2**31]) == "tok2147483648"
    with pytest.raises(ValueError, match="non-negative integer"):
        decode_tokens([-1])
    with pytest.raises(ValueError, match="non-negative integer"):
        decode_tokens([True])


def test_encode_decoded_pseudo_text_roundtrip() -> None:
    sequences = [[], [0], [12, 345, 0], list(range(0, 100, 7)), [31_999, 31_998]]
    for tokens in sequences:
        text = decode_tokens(tokens)
        assert hash_tokens(text) == tokens
    # ids are bounded by vocab_size, so an id outside the vocabulary cannot round-trip
    # through the escape and is hashed as ordinary text instead (never happens for
    # tokens produced by the encoder)
    assert decode_tokens([50_000]) == "tok50000"
    assert hash_tokens("tok50000") != [50_000]
    assert hash_tokens("tok50000", vocab_size=100_000) == [50_000]


def test_hash_tokens_escape_rules() -> None:
    # whitespace around decoded words is tolerated (split() semantics)
    assert hash_tokens("  tok12\ttok7 \n") == [12, 7]
    # non-canonical number forms still parse by value
    assert hash_tokens("tok0012") == [12]
    # id >= vocab_size disables the escape -> regular hashing
    hashed = hash_tokens("tok40000 tok1")
    assert hashed != [40_000, 1]
    # mixed text is not decoded pseudo-text
    mixed = hash_tokens("tok12 курица tok1")
    assert mixed != [12, 1]
    # a custom vocab_size bounds the escape
    assert hash_tokens("tok500", vocab_size=1000) == [500]
    assert hash_tokens("tok500", vocab_size=100) != [500]
    # "ток" (cyrillic) is not the escape prefix
    assert hash_tokens("ток12") != [12]


def test_hash_tokens_regular_text_matches_phase1_behaviour() -> None:
    assert hash_tokens("") == []
    tokens = hash_tokens("капсульная память")
    data = "капсульная память".encode()
    assert len(tokens) == (len(data) + 3) // 4
    assert tokens == hash_tokens("капсульная память")
    assert all(0 <= token < DEFAULT_VOCAB_SIZE for token in tokens)
    assert hash_tokens("капсульная память", vocab_size=10) != tokens
    assert all(0 <= token < 10 for token in hash_tokens("капсульная память", vocab_size=10))
    # a single whitespace char still yields one token (max(1, ...))
    assert len(hash_tokens(" ")) == 1
    with pytest.raises(ValueError, match="vocab_size"):
        hash_tokens("x", vocab_size=0)


# --- embeddings -------------------------------------------------------------------------


def test_embed_empty_text_is_a_fixed_unit_vector() -> None:
    empty = embed_text("", 16)
    assert len(empty) == 16
    assert _norm(empty) == pytest.approx(1.0)
    assert empty == embed_text("", 16)
    assert empty == embed_tokens([], 16)
    assert embed_tokens([1], 16) != empty


def test_embed_identical_text_scores_one() -> None:
    first = embed_text("как сварить борщ", 64)
    second = embed_text("как сварить борщ", 64)
    assert first == second
    assert _cosine(first, second) == pytest.approx(1.0)
    assert _norm(first) == pytest.approx(1.0)


def test_embed_decoded_tokens_equals_token_bag_embedding() -> None:
    tokens = [5, 17, 5, 400, 12]  # repeated token counts twice
    from_text = embed_text(decode_tokens(tokens), 32)
    from_tokens = embed_tokens(tokens, 32)
    assert from_text == from_tokens
    # order does not matter: bag of token ids
    permuted = embed_text(decode_tokens([12, 400, 5, 17, 5]), 32)
    assert _cosine(from_text, permuted) == pytest.approx(1.0)


def test_embed_partial_overlap_is_between_zero_and_one() -> None:
    dim = 128
    shared = [11, 22, 33, 44]
    query = embed_tokens(shared, dim)
    longer = embed_tokens([*shared, 55, 66, 77, 88, 99, 101, 111, 121], dim)
    unrelated = embed_tokens(list(range(5000, 5008)), dim)
    partial = _cosine(query, longer)
    noise = _cosine(query, unrelated)
    # shared tokens contribute positively; with many projections per token the cosine is
    # clearly above the unrelated noise floor and strictly below 1.0
    assert 0.2 < partial < 1.0
    assert abs(noise) < partial
    assert abs(noise) < 0.5


def test_embed_vocab_size_affects_text_but_not_decoded_tokens() -> None:
    text = "x" * 20
    small_vocab = embed_text(text, 16, vocab_size=100)
    big_vocab = embed_text(text, 16, vocab_size=DEFAULT_VOCAB_SIZE)
    assert small_vocab != big_vocab
    decoded = decode_tokens([3, 4, 5])
    assert embed_text(decoded, 16, vocab_size=100) == embed_text(decoded, 16)
    # already-tokenized chunks are embedded directly via embed_tokens
    assert embed_tokens([50_000], 16) == embed_tokens([50_000], 16)
    assert embed_tokens([50_000], 16) != embed_tokens([50_001], 16)
    # ... while the text path needs the id to be inside the vocabulary to round-trip
    assert embed_tokens([50_000], 16) == embed_text(decode_tokens([50_000]), 16, vocab_size=100_000)


def test_embed_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        embed_tokens([1], 0)
    with pytest.raises(ValueError, match="non-negative integer"):
        embed_tokens([-5], 8)
    with pytest.raises(ValueError, match="non-negative integer"):
        embed_tokens([False], 8)
    assert PROJECTIONS_PER_TOKEN == 4
