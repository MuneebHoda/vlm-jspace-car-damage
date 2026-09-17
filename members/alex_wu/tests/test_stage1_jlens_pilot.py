"""Unit tests for the Stage 1 J-Lens pilot's pure-logic pieces."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from members.alex_wu.experiments.stage1_jlens_pilot import (
    CONDITION_BLANK,
    CONDITION_REAL_ORIGINAL,
    CONDITION_REAL_PARAPHRASE,
    CONDITION_SHUFFLED,
    evaluate_decision_rule,
    normalized_sensitivity,
    pick_distinct_labeled_images,
    readout_logits,
    shuffle_image_patches,
    single_token_candidates,
    sweep_layers,
)
from vlm_jspace.data.cardd import CardDImage, CardDSplit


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


def _four_quadrant_image() -> Image.Image:
    image = Image.new("RGB", (4, 4))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for index, color in enumerate(colors):
        r, c = divmod(index, 2)
        for y in range(r * 2, r * 2 + 2):
            for x in range(c * 2, c * 2 + 2):
                image.putpixel((x, y), color)
    return image


def test_shuffle_image_patches_preserves_size_and_content() -> None:
    image = _four_quadrant_image()
    shuffled = shuffle_image_patches(image, grid=2, seed=1)
    assert shuffled.size == image.size
    assert sorted(image.get_flattened_data()) == sorted(shuffled.get_flattened_data())


def test_shuffle_image_patches_actually_moves_tiles() -> None:
    image = _four_quadrant_image()
    shuffled_a = shuffle_image_patches(image, grid=2, seed=1)
    shuffled_b = shuffle_image_patches(image, grid=2, seed=2)
    assert list(shuffled_a.get_flattened_data()) != list(shuffled_b.get_flattened_data())


def test_shuffle_image_patches_rejects_small_grid() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        shuffle_image_patches(_four_quadrant_image(), grid=1, seed=0)


def test_shuffle_image_patches_rejects_grid_larger_than_image() -> None:
    with pytest.raises(ValueError, match="at least grid"):
        shuffle_image_patches(_four_quadrant_image(), grid=8, seed=0)


def test_normalized_sensitivity_divides_by_row_norm() -> None:
    assert normalized_sensitivity(6.0, 3.0) == 2.0


def test_normalized_sensitivity_rejects_non_positive_row_norm() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        normalized_sensitivity(1.0, 0.0)


def _image(image_id: int, *, labels: tuple[str, ...], eligible: bool = True) -> CardDImage:
    return CardDImage(
        image_id=image_id,
        split="validation",
        relative_path=Path(f"CarDD_COCO/val2017/{image_id:012d}.jpg"),
        width=640,
        height=480,
        labels=labels,
        regions=(),
        eligible=eligible,
        exclusion_reasons=() if eligible else ("no_damage_annotations",),
    )


def _split(images: tuple[CardDImage, ...]) -> CardDSplit:
    return CardDSplit(split="validation", annotation_sha256="0" * 64, categories=(), images=images)


def test_pick_distinct_labeled_images_returns_requested_count() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",)),
            _image(2, labels=("scratch",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(split, "scratch", count=2, exclude=frozenset())
    assert [image.image_id for image in picked] == [1, 2]


def test_pick_distinct_labeled_images_skips_excluded_identities() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",)),
            _image(2, labels=("scratch",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(
        split, "scratch", count=2, exclude=frozenset({"validation:1"})
    )
    assert [image.image_id for image in picked] == [2, 3]


def test_pick_distinct_labeled_images_skips_ineligible() -> None:
    split = _split(
        (
            _image(1, labels=("scratch",), eligible=False),
            _image(2, labels=("scratch",)),
        )
    )
    picked = pick_distinct_labeled_images(split, "scratch", count=1, exclude=frozenset())
    assert [image.image_id for image in picked] == [2]


def test_pick_distinct_labeled_images_raises_when_not_enough_left() -> None:
    split = _split((_image(1, labels=("scratch",)), _image(2, labels=("scratch",))))
    with pytest.raises(ValueError, match="only 1 eligible unused images"):
        pick_distinct_labeled_images(split, "scratch", count=2, exclude=frozenset({"validation:1"}))


def _condition(name: str, layer: int, normalized_values: dict[str, float]) -> dict[str, object]:
    return {
        "condition": name,
        "prompt": "irrelevant for this test",
        "step_a": {},
        "step_b": {
            str(layer): {
                word: {"raw": value, "normalized": value}
                for word, value in normalized_values.items()
            }
        },
    }


def test_evaluate_decision_rule_matches_recorded_crack_validation_13() -> None:
    """Regression check: reproduces the by-hand result already recorded in
    plans/2026-09-15-stage1-discovery-controls.md's Outcome section for
    crack on validation:13 (2 of 4 checks passed)."""
    results = {
        "conditions": [
            _condition(
                CONDITION_REAL_ORIGINAL,
                9,
                {" crack": 1.201, " weather": 1.399, " banana": 0.808, " elephant": 0.473},
            ),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" crack": 0.706}),
            _condition(CONDITION_BLANK, 9, {" crack": 0.607}),
            _condition(CONDITION_SHUFFLED, 9, {" crack": 0.786}),
        ]
    }
    outcome = evaluate_decision_rule(results, " crack", layer=9)
    assert outcome.check_1_beats_blank is True
    assert outcome.check_2_beats_shuffled is True
    assert outcome.check_3_survives_paraphrase is False
    assert outcome.check_4_beats_random_labels is False
    assert outcome.passed_count == 2
    assert outcome.losing_random_labels == (" weather",)


def test_evaluate_decision_rule_matches_recorded_dent_validation_34_paraphrase_survives() -> None:
    """dent on validation:34 is the one case where the paraphrase condition rose
    (+24.3%) instead of collapsing -- confirms check_3 reads a rise as a pass."""
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.0}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.243}),
            _condition(CONDITION_BLANK, 9, {" dent": 0.9}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 0.9}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_3_survives_paraphrase is True


def test_evaluate_decision_rule_boundary_margin_exactly_at_threshold_passes() -> None:
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.05}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.05}),
            _condition(CONDITION_BLANK, 9, {" dent": 1.0}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 1.0}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_1_beats_blank is True
    assert outcome.check_2_beats_shuffled is True


def test_evaluate_decision_rule_random_label_tie_counts_as_losing() -> None:
    results = {
        "conditions": [
            _condition(CONDITION_REAL_ORIGINAL, 9, {" dent": 1.0, " weather": 1.0}),
            _condition(CONDITION_REAL_PARAPHRASE, 9, {" dent": 1.0}),
            _condition(CONDITION_BLANK, 9, {" dent": 0.5}),
            _condition(CONDITION_SHUFFLED, 9, {" dent": 0.5}),
        ]
    }
    outcome = evaluate_decision_rule(results, " dent", layer=9)
    assert outcome.check_4_beats_random_labels is False
    assert outcome.losing_random_labels == (" weather",)
