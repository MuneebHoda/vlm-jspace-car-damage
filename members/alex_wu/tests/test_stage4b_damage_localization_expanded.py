"""Tests for the one new pure, GPU-free function stage4b adds. Everything
else is imported directly from stage4a_damage_localization.py (already
tested there) or is GPU-touching/main() orchestration verified manually
against a real run instead, matching this project's established
convention."""

import pytest

from members.alex_wu.experiments.stage4b_damage_localization_expanded import (
    average_control_region_deltas,
)


def test_average_control_region_deltas_averages_across_draws():
    result = average_control_region_deltas(
        baseline={7: 0.5, 9: -0.2},
        control_draws=[
            {7: 0.7, 9: -0.1},  # |delta|: 0.2, 0.1
            {7: 0.3, 9: -0.4},  # |delta|: 0.2, 0.2
            {7: 0.5, 9: -0.3},  # |delta|: 0.0, 0.1
        ],
    )
    assert result[7] == pytest.approx((0.2 + 0.2 + 0.0) / 3)
    assert result[9] == pytest.approx((0.1 + 0.2 + 0.1) / 3)


def test_average_control_region_deltas_single_draw_matches_plain_abs_difference():
    result = average_control_region_deltas(baseline={3: 1.0}, control_draws=[{3: 1.5}])
    assert result[3] == pytest.approx(0.5)


def test_average_control_region_deltas_handles_empty_draws_list():
    result = average_control_region_deltas(baseline={3: 1.0, 4: -2.0}, control_draws=[])
    assert result == {3: 0.0, 4: 0.0}
