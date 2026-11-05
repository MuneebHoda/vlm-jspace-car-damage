"""Tests for the pure, GPU-free resize primitives in
stage5_real_pruning_benchmark.py. GPU-touching orchestration (main()) is
verified manually against a real model instead, matching every prior
stage's convention (see test_stage4a_damage_localization.py etc.)."""

import pytest
import torch
from torch import nn

from members.alex_wu.experiments.stage5_real_pruning_benchmark import (
    build_pruned_mlp,
    resize_linear_cols,
    resize_linear_rows,
)


def test_resize_linear_rows_keeps_only_the_given_output_rows_exactly():
    linear = nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(6, 4))
    resized = resize_linear_rows(linear, [1, 3, 4])
    assert resized.weight.shape == (3, 4)
    assert torch.equal(resized.weight, linear.weight[[1, 3, 4], :])


def test_resize_linear_rows_preserves_bias_on_kept_rows():
    linear = nn.Linear(4, 6, bias=True)
    resized = resize_linear_rows(linear, [0, 2, 5])
    assert torch.equal(resized.bias, linear.bias[[0, 2, 5]])


def test_resize_linear_rows_output_matches_full_linear_restricted_to_kept_rows():
    linear = nn.Linear(4, 6, bias=True)
    x = torch.randn(1, 4)
    resized = resize_linear_rows(linear, [0, 2, 5])
    with torch.no_grad():
        full_out = linear(x)
        resized_out = resized(x)
    assert torch.allclose(resized_out[0], full_out[0, [0, 2, 5]], atol=1e-6)


def test_resize_linear_cols_keeps_only_the_given_input_columns_exactly():
    linear = nn.Linear(6, 3, bias=False)
    resized = resize_linear_cols(linear, [1, 3, 4])
    assert resized.weight.shape == (3, 3)
    assert torch.equal(resized.weight, linear.weight[:, [1, 3, 4]])


def test_resize_linear_cols_output_matches_full_linear_when_dropped_inputs_are_zero():
    linear = nn.Linear(6, 3, bias=True)
    keep = [1, 3, 4]
    x_full = torch.zeros(1, 6)
    x_full[0, keep] = torch.randn(3)
    resized = resize_linear_cols(linear, keep)
    with torch.no_grad():
        full_out = linear(x_full)
        resized_out = resized(x_full[:, keep])
    assert torch.allclose(resized_out, full_out, atol=1e-6)


def test_build_pruned_mlp_output_matches_full_mlp_restricted_to_kept_neurons():
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 6, bias=False)
            self.up_proj = nn.Linear(4, 6, bias=False)
            self.down_proj = nn.Linear(6, 4, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    mlp = TinyMLP()
    keep = [0, 2, 5]
    pruned = build_pruned_mlp(mlp, keep)
    x = torch.randn(1, 4)
    with torch.no_grad():
        full_intermediate = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
        expected = full_intermediate[0, keep] @ mlp.down_proj.weight[:, keep].T
        actual = pruned(x)[0]
    assert torch.allclose(actual, expected, atol=1e-5)


def test_build_pruned_mlp_raises_clearly_when_mlp_is_missing_a_required_attribute():
    class NotAnMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 6, bias=False)
            self.up_proj = nn.Linear(4, 6, bias=False)
            # no down_proj

    with pytest.raises(AttributeError):
        build_pruned_mlp(NotAnMLP(), [0, 1])
