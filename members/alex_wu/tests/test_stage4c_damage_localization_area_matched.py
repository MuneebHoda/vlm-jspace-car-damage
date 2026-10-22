"""Tests for the one new pure, GPU-free function stage4c adds. Everything
else is imported directly from stage4a_damage_localization.py and
stage4b_damage_localization_expanded.py (already tested there) or is
GPU-touching/main() orchestration verified manually against a real run
instead, matching this project's established convention."""

import random

import pytest

from members.alex_wu.experiments.stage4c_damage_localization_area_matched import (
    select_area_matched_control_regions,
)


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def test_select_area_matched_control_regions_single_region_returns_one_matching_box():
    rng = random.Random(0)
    result = select_area_matched_control_regions(
        image_width=100,
        image_height=100,
        real_bboxes=[(0.0, 0.0, 10.0, 20.0)],
        rng=rng,
    )
    assert len(result) == 1
    assert result[0][2:] == (10.0, 20.0)


def test_select_area_matched_control_regions_multiple_regions_each_matches_its_own_size():
    rng = random.Random(1)
    real_bboxes = [(0.0, 0.0, 10.0, 10.0), (60.0, 60.0, 20.0, 15.0)]
    result = select_area_matched_control_regions(
        image_width=100,
        image_height=100,
        real_bboxes=real_bboxes,
        rng=rng,
    )
    assert len(result) == 2
    assert result[0][2:] == (10.0, 10.0)
    assert result[1][2:] == (20.0, 15.0)


def test_select_area_matched_control_regions_results_never_overlap_each_other_or_the_reals():
    rng = random.Random(2)
    real_bboxes = [(5.0, 5.0, 10.0, 10.0), (70.0, 5.0, 10.0, 10.0)]
    for _ in range(20):
        result = select_area_matched_control_regions(
            image_width=100,
            image_height=100,
            real_bboxes=real_bboxes,
            rng=rng,
        )
        all_boxes = list(real_bboxes) + result
        for i, box_a in enumerate(all_boxes):
            for box_b in all_boxes[i + 1 :]:
                assert not _overlaps(box_a, box_b)


def test_select_area_matched_control_regions_propagates_value_error_when_no_room():
    rng = random.Random(3)
    with pytest.raises(ValueError):
        select_area_matched_control_regions(
            image_width=20,
            image_height=20,
            real_bboxes=[(0.0, 0.0, 15.0, 15.0)],
            rng=rng,
            max_attempts=10,
        )
