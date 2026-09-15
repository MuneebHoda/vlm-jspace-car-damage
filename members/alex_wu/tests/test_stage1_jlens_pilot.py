"""Unit tests for the Stage 1 J-Lens pilot's pure-logic pieces."""

from __future__ import annotations

import pytest

from members.alex_wu.experiments.stage1_jlens_pilot import single_token_candidates


class _FakeTokenizer:
    """Encodes each word by its position in a fixed vocabulary, for deterministic tests."""

    def __init__(self, single_token_words: dict[str, int], multi_token_words: set[str]):
        self._single = single_token_words
        self._multi = multi_token_words

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._single:
            return [self._single[text]]
        if text in self._multi:
            return [999, 998]
        raise KeyError(f"unexpected probe text: {text!r}")


def test_single_token_candidates_keeps_only_single_token_words() -> None:
    tokenizer = _FakeTokenizer(
        single_token_words={" crack": 101, " dent": 102},
        multi_token_words={" glass shatter"},
    )
    result = single_token_candidates(tokenizer, [" crack", " dent", " glass shatter"])
    assert result == {" crack": 101, " dent": 102}


def test_single_token_candidates_raises_when_none_survive() -> None:
    tokenizer = _FakeTokenizer(single_token_words={}, multi_token_words={" glass shatter"})
    with pytest.raises(ValueError, match="no single-token candidates"):
        single_token_candidates(tokenizer, [" glass shatter"])


def test_single_token_candidates_preserves_input_order() -> None:
    tokenizer = _FakeTokenizer(
        single_token_words={" crack": 101, " dent": 102, " scratch": 103}, multi_token_words=set()
    )
    result = single_token_candidates(tokenizer, [" scratch", " crack", " dent"])
    assert list(result.keys()) == [" scratch", " crack", " dent"]
