"""Stage 5: real pruning benchmark. Replaces this project's theoretical
~1.9% parameter-savings estimate with real, measured numbers: actually
shrinks layer 34's MLP down to the 72 stage3f-selected neurons (not zeroed,
as pruning_validation_v2 does), then measures real parameter count,
inference wall-clock time, and peak GPU memory for the full model versus
this actually-pruned model, on the same 90-image held-out set
pruning_validation_v2 uses. Runs on Colab; nothing GPU-bound here runs
locally.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

_REQUIRED_MLP_ATTRS = ("gate_proj", "up_proj", "down_proj", "act_fn")


def resize_linear_rows(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear:
    """A NEW nn.Linear with out_features = len(keep_indices), in_features
    unchanged -- weight (and bias, if present) rows at keep_indices, in the
    given order, cloned from `linear`. Same dtype/device as `linear`."""
    weight = linear.weight[list(keep_indices), :].clone()
    resized = nn.Linear(
        linear.in_features, len(keep_indices), bias=linear.bias is not None
    ).to(device=linear.weight.device, dtype=linear.weight.dtype)
    with torch.no_grad():
        resized.weight.copy_(weight)
        if linear.bias is not None:
            resized.bias.copy_(linear.bias[list(keep_indices)].clone())
    return resized


def resize_linear_cols(linear: nn.Linear, keep_indices: Sequence[int]) -> nn.Linear:
    """A NEW nn.Linear with in_features = len(keep_indices), out_features
    unchanged -- weight columns at keep_indices, in the given order, cloned
    from `linear`. Bias copied unchanged if present (bias is per-output-row,
    unaffected by which input columns are kept)."""
    weight = linear.weight[:, list(keep_indices)].clone()
    resized = nn.Linear(
        len(keep_indices), linear.out_features, bias=linear.bias is not None
    ).to(device=linear.weight.device, dtype=linear.weight.dtype)
    with torch.no_grad():
        resized.weight.copy_(weight)
        if linear.bias is not None:
            resized.bias.copy_(linear.bias.clone())
    return resized


class PrunedQwenMLP(nn.Module):
    """Same computation as transformers' Qwen2MLP.forward, over resized
    gate_proj/up_proj/down_proj."""

    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear, act_fn: nn.Module):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def build_pruned_mlp(mlp: nn.Module, keep_indices: Sequence[int]) -> nn.Module:
    """A real, smaller replacement for `mlp`'s computation: gate_proj and
    up_proj keep only `keep_indices`' output rows, down_proj keeps only the
    matching input columns. Raises AttributeError if `mlp` is missing any
    of gate_proj/up_proj/down_proj/act_fn."""
    for name in _REQUIRED_MLP_ATTRS:
        if not hasattr(mlp, name):
            raise AttributeError(f"mlp is missing required attribute {name!r}")
    return PrunedQwenMLP(
        resize_linear_rows(mlp.gate_proj, keep_indices),
        resize_linear_rows(mlp.up_proj, keep_indices),
        resize_linear_cols(mlp.down_proj, keep_indices),
        mlp.act_fn,
    )
