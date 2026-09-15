from __future__ import annotations

from collections import namedtuple

import pytest
import torch
from torch import Tensor, nn

from vlm_jspace.models.hooks import (
    ResidualHookError,
    ResidualHookSpec,
    scoped_decoder_residual_hooks,
)


class AddBlock(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.value


def run(blocks: nn.ModuleList, hidden: Tensor) -> Tensor:
    for block in blocks:
        hidden = block(hidden)
    return hidden


def test_observer_and_zero_replacement_are_exact_identities() -> None:
    blocks = nn.ModuleList([AddBlock(1), AddBlock(2)])
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    mask = torch.tensor([[False, True, False], [False, False, True]])
    baseline = run(blocks, hidden)

    with scoped_decoder_residual_hooks(blocks, [ResidualHookSpec("observed", 0, mask)]) as observed:
        observer_output = run(blocks, hidden)
    with scoped_decoder_residual_hooks(
        blocks, [ResidualHookSpec("zero", 0, mask, lambda selected: selected + 0)]
    ) as zero:
        zero_output = run(blocks, hidden)

    torch.testing.assert_close(observer_output, baseline, rtol=0, atol=0)
    torch.testing.assert_close(zero_output, baseline, rtol=0, atol=0)
    assert observed.activations["observed"].shape == (2, 4)
    assert observed.activations["observed"].device.type == "cpu"
    assert not observed.activations["observed"].requires_grad
    assert zero.activations["zero"].shape == (2, 4)
    assert all(not block._forward_hooks for block in blocks)


def test_nonzero_replacement_changes_only_selected_residuals() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    hidden = torch.zeros(1, 3, 2)
    mask = torch.tensor([[False, True, False]])

    with scoped_decoder_residual_hooks(
        blocks, [ResidualHookSpec("delta", 0, mask, lambda selected: selected + 0.25)]
    ):
        changed = run(blocks, hidden)

    torch.testing.assert_close(changed[0, 1], torch.full((2,), 0.25))
    torch.testing.assert_close(changed[0, [0, 2]], torch.zeros(2, 2))


def test_multi_hook_registration_order_is_preserved() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    hidden = torch.ones(1, 2, 2)
    specs = [
        ResidualHookSpec("first", 0, replacement=lambda selected: selected + 1),
        ResidualHookSpec("second", 0, replacement=lambda selected: selected * 3),
    ]

    with scoped_decoder_residual_hooks(blocks, specs) as trace:
        result = run(blocks, hidden)

    torch.testing.assert_close(trace.activations["first"], torch.ones_like(hidden))
    torch.testing.assert_close(trace.activations["second"], torch.full_like(hidden, 2))
    torch.testing.assert_close(result, torch.full_like(hidden, 6))


def test_tuple_namedtuple_and_mapping_outputs_keep_their_structure() -> None:
    Pair = namedtuple("Pair", ["hidden", "aux"])

    class StructuredBlock(nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.kind = kind

        def forward(self, hidden: Tensor) -> object:
            if self.kind == "tuple":
                return (hidden, "aux")
            if self.kind == "namedtuple":
                return Pair(hidden, "aux")
            return {"hidden_states": hidden, "aux": "kept"}

    hidden = torch.zeros(1, 2, 3)
    for kind in ("tuple", "namedtuple", "mapping"):
        block = StructuredBlock(kind)
        with scoped_decoder_residual_hooks(
            [block], [ResidualHookSpec(kind, 0, replacement=lambda value: value + 1)]
        ):
            output = block(hidden)
        if isinstance(output, tuple):
            torch.testing.assert_close(output[0], torch.ones_like(hidden))
            assert output[1] == "aux"
        else:
            assert isinstance(output, dict)
            torch.testing.assert_close(output["hidden_states"], torch.ones_like(hidden))
            assert output["aux"] == "kept"


def test_invalid_layer_position_and_replacement_fail_clearly() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    with pytest.raises(ResidualHookError, match="outside"):
        with scoped_decoder_residual_hooks(blocks, [ResidualHookSpec("bad", 1)]):
            pass
    with pytest.raises(ResidualHookError, match="boolean"):
        with scoped_decoder_residual_hooks(blocks, [ResidualHookSpec("bad", 0, torch.ones(1, 2))]):
            pass
    with pytest.raises(ResidualHookError, match="shape must match"):
        with scoped_decoder_residual_hooks(
            blocks, [ResidualHookSpec("bad", 0, torch.ones(1, 4, dtype=torch.bool))]
        ):
            run(blocks, torch.zeros(1, 2, 3))
    with pytest.raises(ResidualHookError, match="preserve"):
        with scoped_decoder_residual_hooks(
            blocks,
            [ResidualHookSpec("bad", 0, replacement=lambda value: value[..., :1])],
        ):
            run(blocks, torch.zeros(1, 2, 3))
    assert all(not block._forward_hooks for block in blocks)


def test_exception_cleanup_and_repeated_scopes_never_accumulate_hooks() -> None:
    blocks = nn.ModuleList([AddBlock(0)])
    with pytest.raises(RuntimeError, match="synthetic failure"):
        with scoped_decoder_residual_hooks(blocks, [ResidualHookSpec("first", 0)]):
            assert len(blocks[0]._forward_hooks) == 1
            raise RuntimeError("synthetic failure")
    assert not blocks[0]._forward_hooks
    with scoped_decoder_residual_hooks(blocks, [ResidualHookSpec("second", 0)]):
        assert len(blocks[0]._forward_hooks) == 1
    assert not blocks[0]._forward_hooks


def test_gradient_mode_freezes_weights_but_keeps_activation_path_only_in_scope() -> None:
    blocks = nn.ModuleList([nn.Linear(3, 3, bias=False, dtype=torch.float64) for _ in range(2)])
    for parameter in blocks.parameters():
        parameter.requires_grad_(False)
    source_mask = torch.tensor([[False, True]])
    target_mask = torch.tensor([[False, True]])
    with scoped_decoder_residual_hooks(
        blocks,
        [
            ResidualHookSpec("source", 0, source_mask),
            ResidualHookSpec("target", 1, target_mask),
        ],
        mode="gradient",
        gradient_root_layer=0,
    ) as trace:
        run(blocks, torch.ones(1, 2, 3, dtype=torch.float64))
        source = trace.activations["source"]
        target = trace.activations["target"]
        assert source.shape == (1, 3) and source.requires_grad and target.grad_fn is not None
        gradient = torch.autograd.grad(target.sum(), source)[0]
        assert bool(torch.isfinite(gradient).all()) and bool(gradient.ne(0).any())
        assert all(not parameter.requires_grad for parameter in blocks.parameters())

    assert trace.activations == {}
    assert all(not block._forward_hooks for block in blocks)
