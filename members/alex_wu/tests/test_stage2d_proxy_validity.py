"""Unit tests for Stage 2d's proxy-word validity pure-logic pieces."""

from __future__ import annotations

import torch
from torch import nn

from members.alex_wu.experiments.stage2d_proxy_validity import (
    ProxyValidityTrial,
    aggregate_proxy_validity,
    apply_multi_source_swap,
    scoped_multi_source_swap_hooks,
)


def test_apply_multi_source_swap_reduces_to_single_source_case() -> None:
    # Same hand-computed case as stage2_lens_swap's apply_swap test:
    # h = [1, 0, 0], src = [1, 0, 0] (unit), tgt = [0, 1, 0] (unit)
    # coeff = h.src = 1 -> h - 1*src + 1*tgt = [0, 1, 0]
    h = torch.tensor([[1.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_multi_source_swap(h, [src], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_apply_multi_source_swap_removes_two_orthogonal_components() -> None:
    # h = [1, 1, 0], src1 = [1, 0, 0], src2 = [0, 1, 0] (both unit, orthogonal)
    # tgt = [0, 0, 1] (unit)
    # coeff1 = h.src1 = 1, coeff2 = h.src2 = 1
    # h - 1*src1 - 1*src2 + (1+1)*tgt = [1,1,0] - [1,0,0] - [0,1,0] + [0,0,2] = [0,0,2]
    h = torch.tensor([[1.0, 1.0, 0.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))


def test_apply_multi_source_swap_leaves_component_orthogonal_to_all_sources_untouched() -> None:
    # h has no component along either src -> both coefficients are 0 -> h unchanged
    h = torch.tensor([[0.0, 0.0, 5.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, h)


def test_apply_multi_source_swap_broadcasts_across_multiple_positions() -> None:
    h = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]))


def test_apply_multi_source_swap_works_with_bf16_tensors() -> None:
    # Real usage runs the model (and every direction/hidden-state tensor) in
    # bfloat16. torch.linalg.solve's LU factorization has no bf16 kernel on
    # either CPU ("lu_cpu") or CUDA ("lu_factor_cusolver") -- the joint
    # projection must solve in a supported dtype internally and cast back,
    # not assume the caller's dtype is solver-compatible.
    h = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.bfloat16)
    src1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.bfloat16)
    src2 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.bfloat16)
    tgt = torch.tensor([0.0, 0.0, 1.0], dtype=torch.bfloat16)
    result = apply_multi_source_swap(h, [src1, src2], tgt)
    assert result.dtype == torch.bfloat16
    assert torch.allclose(result.float(), torch.tensor([[0.0, 0.0, 2.0]]), atol=1e-2)


def test_apply_multi_source_swap_handles_correlated_sources_via_joint_projection() -> None:
    # h = s1 exactly, s2 is correlated with s1 (not orthogonal, cos = 1/sqrt(2)).
    # h lies entirely within span(s1, s2) along s1's own axis -- the correct
    # joint projection removes h completely (h was never partly along s2
    # beyond what s1 already accounts for), leaving nothing but the target
    # injection. Independently subtracting each source's own dot-product
    # coefficient over-removes/sign-flips here (verified by hand: naive
    # per-direction coefficients are c1=1, c2=1/sqrt(2), giving a nonzero,
    # sign-flipped residual) -- this is exactly the failure mode a fresh
    # reviewer found in the first version of this formula.
    h = torch.tensor([[1.0, 0.0, 0.0]])
    s1 = torch.tensor([1.0, 0.0, 0.0])
    s2 = torch.tensor([1.0, 1.0, 0.0]) / (2**0.5)
    tgt = torch.tensor([0.0, 0.0, 1.0])
    result = apply_multi_source_swap(h, [s1, s2], tgt)
    # Entire source-subspace component of h removed (h was exactly s1, so
    # the correct joint coefficients are c1=1, c2=0 -- s2 contributes
    # nothing new), total injected coefficient is 1 -> result = tgt exactly.
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 1.0]]), atol=1e-5)


def test_scoped_multi_source_swap_hooks_transforms_output_while_active() -> None:
    layer = nn.Identity()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        result = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))


def test_scoped_multi_source_swap_hooks_removes_hook_after_exit() -> None:
    layer = nn.Identity()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        pass
    result = layer(h)
    assert torch.allclose(result, h)  # unchanged -- hook no longer active


def test_scoped_multi_source_swap_hooks_handles_tuple_outputs() -> None:
    class _TupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return x, "extra"

    layer = _TupleLayer()
    src1 = torch.tensor([1.0, 0.0, 0.0])
    src2 = torch.tensor([0.0, 1.0, 0.0])
    tgt = torch.tensor([0.0, 0.0, 1.0])
    h = torch.tensor([[1.0, 1.0, 0.0]])

    with scoped_multi_source_swap_hooks({layer: ([src1, src2], tgt)}):
        result, extra = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 0.0, 2.0]]))
    assert extra == "extra"


def test_aggregate_proxy_validity_computes_rates_per_class_layer_condition() -> None:
    trials = [
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            condition="secondary_only",
            succeeded=False,
            partial_succeeded=True,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="scratch",
            condition="secondary_only",
            succeeded=False,
            partial_succeeded=False,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="dent",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
        ProxyValidityTrial(
            source_class="lamp broken",
            layer=32,
            target_class="scratch",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_proxy_validity(trials, [32], ["lamp broken"])
    assert result["lamp broken"]["32"]["secondary_only"] == {
        "total": 2,
        "success_rate": 0.0,
        "partial_success_rate": 0.5,
    }
    assert result["lamp broken"]["32"]["combined"] == {
        "total": 2,
        "success_rate": 1.0,
        "partial_success_rate": 1.0,
    }


def test_aggregate_proxy_validity_zero_trials_is_zero_not_division_error() -> None:
    result = aggregate_proxy_validity([], [32], ["tire flat"])
    assert result["tire flat"]["32"]["secondary_only"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }
    assert result["tire flat"]["32"]["combined"] == {
        "total": 0,
        "success_rate": 0.0,
        "partial_success_rate": 0.0,
    }


def test_aggregate_proxy_validity_keeps_classes_and_layers_independent() -> None:
    trials = [
        ProxyValidityTrial(
            source_class="glass shatter",
            layer=34,
            target_class="crack",
            condition="combined",
            succeeded=True,
            partial_succeeded=True,
        ),
    ]
    result = aggregate_proxy_validity(trials, [32, 34], ["glass shatter", "tire flat"])
    assert result["glass shatter"]["34"]["combined"]["total"] == 1
    assert result["glass shatter"]["32"]["combined"]["total"] == 0
    assert result["tire flat"]["34"]["combined"]["total"] == 0
