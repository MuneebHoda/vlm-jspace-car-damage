from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor, nn

from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.steering import (
    AppliedAddition,
    SteeringError,
    additive_delta,
    matched_random_delta,
    unit_direction,
)


class AddBlock(nn.Module):
    def __init__(self, amount: float) -> None:
        super().__init__()
        self.amount = amount

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.amount


def run(blocks: nn.ModuleList, hidden: Tensor) -> Tensor:
    for block in blocks:
        hidden = block(hidden)
    return hidden


def test_zero_strength_is_identity_and_hook_targets_one_layer_and_token() -> None:
    source = torch.tensor([[1.0, 2.0, 3.0]])
    zero, norm = additive_delta(source, torch.ones_like(source), 0)
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    assert norm == 0

    blocks = nn.ModuleList([AddBlock(1), AddBlock(2)])
    hidden = torch.zeros(1, 3, 3)
    addition = AppliedAddition(position=1, delta=torch.tensor([[0.5, -0.5, 1.0]]), actual_norms=[])
    with scoped_decoder_residual_hooks(
        blocks,
        [ResidualHookSpec("targeted", 1, replacement=addition, capture=False)],
    ):
        assert not blocks[0]._forward_hooks and len(blocks[1]._forward_hooks) == 1
        changed = run(blocks, hidden)

    expected = torch.full_like(hidden, 3)
    expected[0, 1] += torch.tensor([0.5, -0.5, 1.0])
    torch.testing.assert_close(changed, expected)
    assert addition.actual_norms == pytest.approx([math.sqrt(1.5)])
    assert all(not block._forward_hooks for block in blocks)


def test_hook_cleanup_after_intervention_failure() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    bad = AppliedAddition(position=1, delta=torch.zeros(1, 2), actual_norms=[])

    with pytest.raises(SteeringError, match="match"):
        with scoped_decoder_residual_hooks(
            blocks, [ResidualHookSpec("bad", 0, replacement=bad, capture=False)]
        ):
            run(blocks, torch.zeros(1, 3, 4))

    assert not blocks[0]._forward_hooks


def test_seeded_random_controls_match_the_targeted_actual_norm() -> None:
    source = torch.linspace(-2, 2, 32, dtype=torch.bfloat16).reshape(1, -1)
    targeted, target_norm = additive_delta(source, torch.arange(1, 33), 5.0)
    first, first_norm = matched_random_delta(source, target_norm, seed=101)
    repeated, repeated_norm = matched_random_delta(source, target_norm, seed=101)
    different, different_norm = matched_random_delta(source, target_norm, seed=202)

    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, different)
    assert first_norm == pytest.approx(target_norm, rel=0.02)
    assert repeated_norm == pytest.approx(target_norm, rel=0.02)
    assert different_norm == pytest.approx(target_norm, rel=0.02)
    assert torch.isfinite(targeted).all()


@pytest.mark.parametrize(
    "direction",
    [torch.zeros(4), torch.tensor([0.0, float("nan")]), torch.zeros(2, 2)],
)
def test_invalid_directions_are_rejected(direction: Tensor) -> None:
    with pytest.raises(SteeringError):
        unit_direction(direction)
