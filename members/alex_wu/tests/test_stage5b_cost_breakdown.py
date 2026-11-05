import pytest
import torch

from members.alex_wu.experiments.stage5b_cost_breakdown import (
    assign_pair_order,
    compute_weight_memory_bytes,
    estimate_cost_usd,
    paired_timing_deltas,
    split_weight_and_activation_memory,
)


def test_compute_weight_memory_bytes_bfloat16():
    assert compute_weight_memory_bytes(67_190_784, torch.bfloat16) == 67_190_784 * 2


def test_compute_weight_memory_bytes_float32():
    assert compute_weight_memory_bytes(100, torch.float32) == 400


def test_estimate_cost_usd_basic():
    assert estimate_cost_usd(3600.0, 1.5) == 1.5


def test_estimate_cost_usd_zero_latency():
    assert estimate_cost_usd(0.0, 1.5) == 0.0


def test_split_weight_and_activation_memory_basic():
    result = split_weight_and_activation_memory(1000, 1500)
    assert result == {"weight_bytes": 1000, "activation_bytes": 500}


def test_split_weight_and_activation_memory_raises_when_peak_below_baseline():
    with pytest.raises(ValueError):
        split_weight_and_activation_memory(1500, 1000)


def test_paired_timing_deltas_basic():
    result = paired_timing_deltas([0.0, 0.0], [2.0, 4.0])
    assert result["n"] == 2
    assert result["mean_delta_ms"] == pytest.approx(3.0)
    assert result["std_delta_ms"] == pytest.approx(1.0)
    assert result["se_delta_ms"] == pytest.approx(1.0 / (2**0.5))
    assert result["delta_over_se"] == pytest.approx(3.0 / (1.0 / (2**0.5)))


def test_paired_timing_deltas_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        paired_timing_deltas([1.0, 2.0], [1.0])


def test_paired_timing_deltas_raises_on_empty():
    with pytest.raises(ValueError):
        paired_timing_deltas([], [])


def test_assign_pair_order_length_matches_n():
    assert len(assign_pair_order(90, seed=0)) == 90


def test_assign_pair_order_empty_for_zero_images():
    assert assign_pair_order(0, seed=0) == []


def test_assign_pair_order_deterministic_for_same_seed():
    assert assign_pair_order(90, seed=0) == assign_pair_order(90, seed=0)


def test_assign_pair_order_not_all_one_value():
    order = assign_pair_order(90, seed=0)
    assert True in order
    assert False in order
