"""Unit tests for Stage 2d's proxy-word validity pure-logic pieces."""

from __future__ import annotations

import torch

from members.alex_wu.experiments.stage2d_proxy_validity import apply_multi_source_swap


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
