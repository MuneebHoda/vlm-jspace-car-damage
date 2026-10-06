"""Unit tests for Stage 3a's pure neuron-attribution logic."""

from __future__ import annotations

import random

import pytest
import torch

from members.alex_wu.experiments.stage3a_neuron_attribution import (
    select_random_control_neurons,
    stable_neurons_across_images,
    summarize_ablation_comparison,
    top_k_neuron_indices,
)


def test_top_k_neuron_indices_returns_the_k_largest_by_absolute_value() -> None:
    gradients = torch.tensor([0.1, -5.0, 0.3, 2.0, -0.05, 4.5])
    result = top_k_neuron_indices(gradients, k=3)
    assert result == [1, 5, 3]


def test_top_k_neuron_indices_handles_k_equal_to_length() -> None:
    gradients = torch.tensor([1.0, -2.0, 3.0])
    result = top_k_neuron_indices(gradients, k=3)
    assert sorted(result) == [0, 1, 2]


def test_top_k_neuron_indices_breaks_ties_by_lowest_index_first() -> None:
    gradients = torch.tensor([2.0, 2.0, 2.0, 1.0])
    result = top_k_neuron_indices(gradients, k=2)
    assert result == [0, 1]


def test_stable_neurons_across_images_keeps_neurons_in_at_least_min_images() -> None:
    per_image = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    result = stable_neurons_across_images(per_image, min_images=2)
    assert sorted(result) == [2, 3, 4]


def test_stable_neurons_across_images_drops_neurons_seen_only_once() -> None:
    per_image = [[1], [2], [3]]
    result = stable_neurons_across_images(per_image, min_images=2)
    assert result == []


def test_stable_neurons_across_images_handles_empty_input() -> None:
    result = stable_neurons_across_images([], min_images=2)
    assert result == []


def test_select_random_control_neurons_excludes_the_given_set() -> None:
    rng = random.Random(0)
    result = select_random_control_neurons(
        exclude=[0, 1, 2], intermediate_size=10, count=3, rng=rng
    )
    assert len(result) == 3
    assert set(result).isdisjoint({0, 1, 2})


def test_select_random_control_neurons_is_deterministic_for_a_given_rng_seed() -> None:
    result_a = select_random_control_neurons(
        exclude=[], intermediate_size=100, count=5, rng=random.Random(42)
    )
    result_b = select_random_control_neurons(
        exclude=[], intermediate_size=100, count=5, rng=random.Random(42)
    )
    assert result_a == result_b


def test_summarize_ablation_comparison_computes_mean_drops() -> None:
    # stable_drops/control_drops are ALREADY-computed drops (baseline_logprob
    # - ablated_logprob, computed by the caller -- see main()'s own call
    # site), so this is a plain mean of each list, not a baseline-relative
    # computation inside the function itself.
    result = summarize_ablation_comparison(
        baseline_logprob=-1.0,
        stable_drops=[2.0, 3.0],
        control_drops=[0.1, -0.1],
    )
    assert result["mean_stable_drop"] == 2.5
    assert result["mean_control_drop"] == pytest.approx(0.0)
    assert result["stable_minus_control"] == pytest.approx(2.5)


def test_summarize_ablation_comparison_handles_empty_lists() -> None:
    result = summarize_ablation_comparison(baseline_logprob=-1.0, stable_drops=[], control_drops=[])
    assert result["mean_stable_drop"] == 0.0
    assert result["mean_control_drop"] == 0.0
    assert result["stable_minus_control"] == 0.0
