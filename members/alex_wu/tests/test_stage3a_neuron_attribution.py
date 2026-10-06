"""Unit tests for Stage 3a's pure neuron-attribution logic."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage3a_neuron_attribution import top_k_neuron_indices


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
