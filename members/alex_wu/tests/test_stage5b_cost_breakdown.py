import torch

from members.alex_wu.experiments.stage5b_cost_breakdown import (
    compute_weight_memory_bytes,
    estimate_cost_usd,
)


def test_compute_weight_memory_bytes_bfloat16():
    assert compute_weight_memory_bytes(67_190_784, torch.bfloat16) == 67_190_784 * 2


def test_compute_weight_memory_bytes_float32():
    assert compute_weight_memory_bytes(100, torch.float32) == 400


def test_estimate_cost_usd_basic():
    assert estimate_cost_usd(3600.0, 1.5) == 1.5


def test_estimate_cost_usd_zero_latency():
    assert estimate_cost_usd(0.0, 1.5) == 0.0
