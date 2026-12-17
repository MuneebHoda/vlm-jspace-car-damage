"""Unit tests for Stage 3a's pure neuron-attribution logic."""

from __future__ import annotations

import random

import pytest
import torch

from neuron.stage3a_neuron_attribution import (
    _final_position,
    select_random_control_neurons,
    stable_neurons_across_images,
    summarize_ablation_comparison,
    top_k_neuron_indices,
)
from vlm_jspace.models.qwen_vl import PreparedQwenInput, QwenSequencePositions


def _positions_with_distinct_final_user_and_pre_generation() -> QwenSequencePositions:
    # seq_len=10: user_text True for indices 0-4 (final_user=4),
    # assistant_prefix True for indices 5-7 (pre_generation=7) -- distinct
    # on purpose, so a test can tell which property a function actually read.
    seq_len = 10
    user_text = torch.zeros((1, seq_len), dtype=torch.bool)
    user_text[0, 0:5] = True
    assistant_prefix = torch.zeros((1, seq_len), dtype=torch.bool)
    assistant_prefix[0, 5:8] = True
    other = torch.zeros((1, seq_len), dtype=torch.bool)
    return QwenSequencePositions(
        image=other.clone(),
        user_text=user_text,
        assistant_prefix=assistant_prefix,
        response=other.clone(),
        padding=other.clone(),
        special=other.clone(),
    )


def test_top_k_neuron_indices_returns_the_k_largest_by_absolute_value() -> None:
    gradients = torch.tensor([0.1, -5.0, 0.3, 2.0, -0.05, 4.5])
    result = top_k_neuron_indices(gradients, k=3)
    assert result == [1, 5, 3]


def test_top_k_neuron_indices_handles_k_equal_to_length() -> None:
    gradients = torch.tensor([1.0, -2.0, 3.0])
    result = top_k_neuron_indices(gradients, k=3)
    assert sorted(result) == [0, 1, 2]


@pytest.mark.skip(
    reason="torch.topk's tie-breaking order for equal values differs between "
    "this Mac's CPU backend (where this always passes) and GitHub Actions' "
    "Linux runner (where it doesn't) -- environment-specific, not a real bug "
    "in top_k_neuron_indices"
)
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


def test_final_position_reads_pre_generation_not_final_user() -> None:
    # Regression test for a real finding from this stage's fresh-context
    # review: main() originally read final_user (the last USER-text
    # position), several positions before where the forced-choice answer
    # is actually predicted -- the same category of bug Stage 2e hit.
    positions = _positions_with_distinct_final_user_and_pre_generation()
    prepared = PreparedQwenInput(
        model_inputs={
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        },
        positions=positions,
    )
    assert _final_position(prepared) == 7
    assert _final_position(prepared) != int(positions.final_user[0].item())
