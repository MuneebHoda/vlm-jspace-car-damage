"""Unit tests for the Stage 1 J-Lens pilot's pure-logic pieces."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from members.alex_wu.experiments.stage1_jlens_pilot import (
    readout_logits,
    single_token_candidates,
    sweep_layers,
)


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


def test_readout_logits_applies_norm_then_head() -> None:
    final_norm = nn.LayerNorm(4, elementwise_affine=False)
    lm_head = nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(6, 4))
    hidden = torch.tensor([1.0, 2.0, 3.0, 4.0])

    result = readout_logits(hidden, final_norm, lm_head)

    expected = lm_head(final_norm(hidden))
    assert torch.allclose(result, expected)
    assert result.shape == (6,)


def test_readout_logits_rejects_non_vector_hidden() -> None:
    final_norm = nn.LayerNorm(4, elementwise_affine=False)
    lm_head = nn.Linear(4, 6, bias=False)
    hidden = torch.zeros(2, 4)

    with pytest.raises(ValueError, match="single .* vector"):
        readout_logits(hidden, final_norm, lm_head)


def test_sweep_layers_picks_fractional_depths() -> None:
    result = sweep_layers(40, fractions=(0.25, 0.5, 0.75, 0.9))
    assert result == [10, 20, 30, 36]


def test_sweep_layers_clamps_to_second_to_last_layer() -> None:
    result = sweep_layers(4, fractions=(0.9,))
    assert result == [2]


def test_sweep_layers_deduplicates_and_sorts() -> None:
    result = sweep_layers(10, fractions=(0.5, 0.51))
    assert result == [5]


def test_sweep_layers_rejects_too_few_layers() -> None:
    with pytest.raises(ValueError, match="at least two"):
        sweep_layers(1)


def test_sweep_layers_rejects_out_of_range_fraction() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        sweep_layers(10, fractions=(1.0,))
