"""Tests for the pure, GPU-free primitives in stage4a_damage_localization.py.
GPU-touching primitives (read_neuron_activations) and main() orchestration
are verified manually against a real model/image instead, matching every
prior stage's convention (see test_stage3a_neuron_attribution.py etc.)."""

import random

import pytest
from PIL import Image

from members.alex_wu.experiments.stage4a_damage_localization import (
    compute_region_deltas,
    mask_region,
    select_random_control_region,
    summarize_localization_comparison,
)


def test_mask_region_fills_only_the_given_rectangle():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.0, 3.0, 4.0, 2.0), fill=(128, 128, 128))
    assert masked.getpixel((3, 4)) == (128, 128, 128)  # inside the box
    assert masked.getpixel((0, 0)) == (255, 0, 0)  # outside the box, unchanged


def test_mask_region_does_not_mutate_the_input_image():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    mask_region(image, (0.0, 0.0, 5.0, 5.0))
    assert image.getpixel((1, 1)) == (255, 0, 0)


def test_mask_region_rounds_float_bbox_coordinates():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.4, 2.6, 3.4, 3.6), fill=(0, 0, 0))
    assert masked.getpixel((3, 4)) == (0, 0, 0)


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def test_select_random_control_region_matches_requested_size():
    rng = random.Random(0)
    region = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 20.0),
        exclude_bboxes=[(0.0, 0.0, 1.0, 1.0)],
        rng=rng,
    )
    assert region[2:] == (10.0, 20.0)


def test_select_random_control_region_stays_inside_the_image():
    rng = random.Random(1)
    region = select_random_control_region(
        image_width=50,
        image_height=50,
        region_size=(15.0, 15.0),
        exclude_bboxes=[(0.0, 0.0, 1.0, 1.0)],
        rng=rng,
    )
    x, y, w, h = region
    assert x >= 0 and y >= 0 and x + w <= 50 and y + h <= 50


def test_select_random_control_region_never_overlaps_the_excluded_bbox():
    rng = random.Random(2)
    exclude = (10.0, 10.0, 10.0, 10.0)
    for _ in range(50):
        region = select_random_control_region(
            image_width=40,
            image_height=40,
            region_size=(5.0, 5.0),
            exclude_bboxes=[exclude],
            rng=rng,
        )
        assert not _overlaps(region, exclude)


def test_select_random_control_region_never_overlaps_any_of_several_excluded_bboxes():
    rng = random.Random(4)
    excludes = [(0.0, 0.0, 10.0, 10.0), (30.0, 30.0, 10.0, 10.0)]
    for _ in range(50):
        region = select_random_control_region(
            image_width=40,
            image_height=40,
            region_size=(5.0, 5.0),
            exclude_bboxes=excludes,
            rng=rng,
        )
        assert not any(_overlaps(region, exclude) for exclude in excludes)


def test_select_random_control_region_is_deterministic_for_a_given_rng_seed():
    region_a = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 10.0),
        exclude_bboxes=[(0.0, 0.0, 1.0, 1.0)],
        rng=random.Random(42),
    )
    region_b = select_random_control_region(
        image_width=100,
        image_height=100,
        region_size=(10.0, 10.0),
        exclude_bboxes=[(0.0, 0.0, 1.0, 1.0)],
        rng=random.Random(42),
    )
    assert region_a == region_b


def test_select_random_control_region_raises_when_no_placement_fits():
    rng = random.Random(3)
    with pytest.raises(ValueError):
        select_random_control_region(
            image_width=20,
            image_height=20,
            region_size=(15.0, 15.0),
            exclude_bboxes=[(0.0, 0.0, 20.0, 20.0)],
            rng=rng,
            max_attempts=10,
        )


def test_compute_region_deltas_uses_absolute_difference():
    deltas = compute_region_deltas(
        baseline={7: 0.5, 9: -0.2},
        masked_real={7: 0.8, 9: -0.9},
        masked_control={7: 0.5, 9: -0.3},
    )
    assert deltas[7] == {
        "real_region_delta": pytest.approx(0.3),
        "control_region_delta": pytest.approx(0.0),
    }
    assert deltas[9] == {
        "real_region_delta": pytest.approx(0.7),
        "control_region_delta": pytest.approx(0.1),
    }


def test_compute_region_deltas_handles_a_zero_baseline_without_dividing():
    deltas = compute_region_deltas(baseline={3: 0.0}, masked_real={3: 0.4}, masked_control={3: 0.0})
    assert deltas[3]["real_region_delta"] == pytest.approx(0.4)


def test_summarize_localization_comparison_computes_mean_and_gap():
    summary = summarize_localization_comparison(real_deltas=[0.4, 0.6], control_deltas=[0.1, 0.1])
    assert summary["mean_real_region_delta"] == pytest.approx(0.5)
    assert summary["mean_control_region_delta"] == pytest.approx(0.1)
    assert summary["real_minus_control"] == pytest.approx(0.4)


def test_summarize_localization_comparison_handles_empty_lists():
    summary = summarize_localization_comparison(real_deltas=[], control_deltas=[])
    assert summary == {
        "mean_real_region_delta": 0.0,
        "mean_control_region_delta": 0.0,
        "real_minus_control": 0.0,
    }
