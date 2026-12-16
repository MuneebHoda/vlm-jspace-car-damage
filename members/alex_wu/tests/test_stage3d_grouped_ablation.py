"""Unit tests for Stage 3d's pure grouped-vs-additive comparison logic."""

from __future__ import annotations

import pytest

from members.alex_wu.experiments.stage3d_grouped_ablation import (
    compare_grouped_to_additive,
    sum_individual_drops,
)


def test_sum_individual_drops_adds_up_each_neurons_own_drop() -> None:
    assert sum_individual_drops([0.1, 0.2, 0.3]) == pytest.approx(0.6)


def test_sum_individual_drops_handles_empty_list() -> None:
    assert sum_individual_drops([]) == 0.0


def test_compare_grouped_to_additive_zero_when_grouped_matches_the_sum() -> None:
    # If ablating all five neurons together drops exactly as much as the
    # five individual drops add up to, the neurons contribute independently.
    result = compare_grouped_to_additive(grouped_drop=0.6, stable_drops=[0.1, 0.2, 0.3])
    assert result["grouped_drop"] == 0.6
    assert result["additive_prediction"] == pytest.approx(0.6)
    assert result["grouped_minus_additive"] == pytest.approx(0.0)


def test_compare_grouped_to_additive_positive_means_synergistic() -> None:
    # Grouped ablation hurts MORE than independence predicts.
    result = compare_grouped_to_additive(grouped_drop=1.0, stable_drops=[0.1, 0.2, 0.3])
    assert result["grouped_minus_additive"] == pytest.approx(0.4)


def test_compare_grouped_to_additive_negative_means_redundant() -> None:
    # Grouped ablation hurts LESS than independence predicts -- the
    # neurons overlap, so removing all of them doesn't cost as much as
    # removing each one alone would suggest.
    result = compare_grouped_to_additive(grouped_drop=0.2, stable_drops=[0.1, 0.2, 0.3])
    assert result["grouped_minus_additive"] == pytest.approx(-0.4)
