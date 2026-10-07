"""Unit tests for Stage 3b's pure neuron-set-extraction logic."""

from __future__ import annotations

from members.alex_wu.experiments.stage3b_cross_class_ablation import extract_neuron_sets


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
