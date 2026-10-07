"""Unit tests for Stage 3b's pure neuron-set-extraction logic."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage3b_cross_class_ablation import (
    extract_neuron_sets,
    renormalize_over_classes,
)


def test_extract_neuron_sets_returns_stable_and_control_neurons() -> None:
    summary = {
        "crack": {
            "10": {"stable_neurons": [1, 2, 3], "control_neurons": [4, 5, 6]},
        }
    }
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == [1, 2, 3]
    assert control == [4, 5, 6]


def test_extract_neuron_sets_returns_empty_lists_for_missing_class() -> None:
    stable, control = extract_neuron_sets({}, "crack", 10)
    assert stable == []
    assert control == []


def test_extract_neuron_sets_returns_empty_lists_when_stable_neurons_was_empty() -> None:
    summary = {"crack": {"10": {"stable_neurons": [], "control_neurons": []}}}
    stable, control = extract_neuron_sets(summary, "crack", 10)
    assert stable == []
    assert control == []


def test_renormalize_over_classes_matches_manual_softmax_over_the_subset() -> None:
    # A full "vocabulary" of 5 logits; token ids 1 and 3 are the "classes".
    # Renormalizing over just those two must match log_softmax computed on
    # the 2-element subset directly, not on the full 5-element vector.
    logits = torch.tensor([10.0, 1.0, 10.0, 2.0, 10.0])
    result = renormalize_over_classes(logits, [1, 3])
    expected = torch.log_softmax(torch.tensor([1.0, 2.0]), dim=-1)
    assert torch.allclose(result, expected)


def test_renormalize_over_classes_sums_to_one_in_probability_space() -> None:
    logits = torch.tensor([5.0, -3.0, 0.5, 7.0])
    result = renormalize_over_classes(logits, [0, 1, 2, 3])
    assert torch.allclose(result.exp().sum(), torch.tensor(1.0), atol=1e-6)
