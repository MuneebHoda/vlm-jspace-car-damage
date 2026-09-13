from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from jlens.fitting import jacobian_for_prompt, valid_position_mask
from jlens.lens import JacobianLens
from torch import Tensor, nn

from vlm_jspace.lens.reference import (
    JacobianContractError,
    aggregate_full_jacobian,
    analytic_causal_jacobian,
    capture_activations,
    causal_toy_transform,
    central_difference_jacobian,
    explicit_autograd_jacobian,
    mean_prompt_jacobians,
    reference_readouts,
    upstream_style_vjp_jacobian,
)

CURRENT = torch.tensor(
    [[1.0, 2.0, -0.5], [0.25, -1.0, 3.0], [2.0, 0.5, 0.75]],
    dtype=torch.float64,
)
FUTURE = torch.tensor(
    [[0.5, -0.25, 1.0], [1.5, 0.75, -0.5], [-1.0, 0.5, 2.0]],
    dtype=torch.float64,
)
ROOT = Path(__file__).resolve().parents[2]


def source(seq_len: int = 4) -> Tensor:
    values = torch.arange(seq_len * 3, dtype=torch.float64).reshape(seq_len, 3) / 7
    return values.requires_grad_(True)


def transform(value: Tensor) -> Tensor:
    return causal_toy_transform(value, CURRENT, FUTURE)


@pytest.mark.parametrize("dim_batch", [1, 2, 4])
def test_analytic_autograd_and_batched_vjp_agree(dim_batch: int) -> None:
    activation = source()
    positions = torch.ones(4, dtype=torch.bool)
    analytic = aggregate_full_jacobian(analytic_causal_jacobian(4, CURRENT, FUTURE), positions)
    explicit = explicit_autograd_jacobian(transform, activation, positions)
    vjp = upstream_style_vjp_jacobian(
        transform(activation), activation, positions, dim_batch=dim_batch
    )

    torch.testing.assert_close(analytic, CURRENT + 1.5 * FUTURE)
    torch.testing.assert_close(explicit, analytic)
    torch.testing.assert_close(vjp, analytic)


@pytest.mark.parametrize("epsilon", [1e-3, 1e-5, 1e-7])
def test_central_finite_differences_agree_across_epsilons(epsilon: float) -> None:
    activation = source()
    positions = torch.ones(4, dtype=torch.bool)
    expected = CURRENT + 1.5 * FUTURE

    finite = central_difference_jacobian(transform, activation.detach(), positions, epsilon=epsilon)

    torch.testing.assert_close(finite, expected, rtol=1e-7, atol=1e-7)


def test_matrix_orientation_is_target_rows_by_source_columns() -> None:
    matrix = CURRENT + 1.5 * FUTURE
    residual_column = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64)

    expected_column = matrix @ residual_column
    row_major_result = residual_column @ matrix.T

    torch.testing.assert_close(row_major_result, expected_column)
    assert not torch.allclose(residual_column @ matrix, expected_column)


def test_future_sources_cannot_influence_earlier_targets() -> None:
    activation = source()
    explicit = torch.autograd.functional.jacobian(transform, activation)

    for target_position in range(4):
        for future_source_position in range(target_position + 1, 4):
            torch.testing.assert_close(
                explicit[target_position, :, future_source_position, :],
                torch.zeros_like(CURRENT),
                rtol=0,
                atol=0,
            )


def test_skipped_and_padded_positions_are_excluded() -> None:
    activation = source()
    positions = torch.tensor([False, True, True, False])
    expected = CURRENT + 0.5 * FUTURE

    analytic = aggregate_full_jacobian(analytic_causal_jacobian(4, CURRENT, FUTURE), positions)
    vjp = upstream_style_vjp_jacobian(transform(activation), activation, positions, dim_batch=2)

    torch.testing.assert_close(analytic, expected)
    torch.testing.assert_close(vjp, expected)


def test_unequal_prompt_lengths_receive_equal_context_weight() -> None:
    two_positions = torch.ones(2, dtype=torch.bool)
    four_positions = torch.ones(4, dtype=torch.bool)
    short = aggregate_full_jacobian(analytic_causal_jacobian(2, CURRENT, FUTURE), two_positions)
    long = aggregate_full_jacobian(analytic_causal_jacobian(4, CURRENT, FUTURE), four_positions)

    context_mean = mean_prompt_jacobians([short, long])
    position_weighted_mean = (2 * short + 4 * long) / 6

    torch.testing.assert_close(short, CURRENT + 0.5 * FUTURE)
    torch.testing.assert_close(long, CURRENT + 1.5 * FUTURE)
    torch.testing.assert_close(context_mean, CURRENT + FUTURE)
    assert not torch.allclose(context_mean, position_weighted_mean)


def test_detached_source_or_target_fails_clearly() -> None:
    activation = source()
    positions = torch.ones(4, dtype=torch.bool)

    with pytest.raises(JacobianContractError, match="target is detached"):
        upstream_style_vjp_jacobian(
            transform(activation).detach(), activation, positions, dim_batch=2
        )
    with pytest.raises(JacobianContractError, match="must require gradients"):
        upstream_style_vjp_jacobian(
            transform(activation), activation.detach(), positions, dim_batch=2
        )


def test_nonfinite_gradient_is_rejected() -> None:
    activation = source()
    target = activation * torch.tensor(float("nan"), dtype=activation.dtype)

    with pytest.raises(JacobianContractError, match="must be finite"):
        upstream_style_vjp_jacobian(
            target, activation, torch.ones(4, dtype=torch.bool), dim_batch=2
        )


def test_frozen_parameters_keep_activation_gradient_path_and_hooks_clean_up() -> None:
    blocks = nn.ModuleList([nn.Linear(3, 3, bias=False, dtype=torch.float64) for _ in range(2)])
    for parameter in blocks.parameters():
        parameter.requires_grad_(False)
    recorder = None

    with pytest.raises(RuntimeError, match="synthetic failure"):
        with capture_activations(blocks, [0, 1], start_graph_at=0) as recorder:
            hidden = source().detach()
            for block in blocks:
                hidden = block(hidden)
            captured_source = recorder.activations[0]
            captured_target = recorder.activations[1]
            assert captured_source.requires_grad
            assert all(not parameter.requires_grad for parameter in blocks.parameters())
            assert torch.autograd.grad(captured_target.sum(), captured_source)[0] is not None
            raise RuntimeError("synthetic failure")

    assert recorder is not None and recorder.activations == {}
    assert all(not block._forward_hooks for block in blocks)


class CausalBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("current", CURRENT)
        self.register_buffer("future", FUTURE)

    def forward(self, hidden: Tensor) -> Tensor:
        seq_len = hidden.shape[1]
        causal = torch.ones(seq_len, seq_len, dtype=hidden.dtype, device=hidden.device).tril(
            diagonal=-1
        )
        return hidden @ self.current.T + causal @ hidden @ self.future.T


class TinyUpstreamModel(nn.Module):
    n_layers = 2
    d_model = 3
    tokenizer = SimpleNamespace()

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), CausalBlock()])

    def encode(self, text: str, *, max_length: int = 128) -> Tensor:
        length = min(len(text), max_length)
        return torch.arange(length).remainder(self.d_model).reshape(1, -1)

    def forward(self, input_ids: Tensor) -> SimpleNamespace:
        hidden = torch.nn.functional.one_hot(input_ids, self.d_model).to(torch.float64)
        for block in self.layers:
            hidden = block(hidden)
        return SimpleNamespace(last_hidden_state=hidden)

    def unembed(self, residual: Tensor) -> Tensor:
        return residual


def test_pinned_upstream_estimator_matches_independent_analytic_result() -> None:
    model = TinyUpstreamModel()
    positions = valid_position_mask(4, skip_first=0)
    expected = aggregate_full_jacobian(
        analytic_causal_jacobian(4, CURRENT, FUTURE), positions
    ).float()

    actual, seq_len, n_valid = jacobian_for_prompt(
        model,
        "abcd",
        source_layers=[0],
        target_layer=1,
        dim_batch=2,
        skip_first=0,
    )

    assert (seq_len, n_valid) == (4, 3)
    torch.testing.assert_close(actual[0], expected, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="must all be < target_layer"):
        jacobian_for_prompt(
            model,
            "abcd",
            source_layers=[1],
            target_layer=1,
            dim_batch=2,
            skip_first=0,
        )


def test_reference_readouts_match_upstream_on_identical_state() -> None:
    model = TinyUpstreamModel()
    matrix = CURRENT + 0.5 * FUTURE
    lens = JacobianLens({0: matrix}, n_prompts=1, d_model=3)
    input_ids = model.encode("abcd", max_length=4)
    baseline = model.forward(input_ids).last_hidden_state.detach()

    ours = reference_readouts(
        lens, model, "abcd", layer=0, target_layer=1, position=-1, max_seq_len=4
    )
    after_observer = model.forward(input_ids).last_hidden_state.detach()
    upstream_jacobian, upstream_model, upstream_ids = lens.apply(
        model, "abcd", layers=[0], positions=[-1], max_seq_len=4
    )
    upstream_logit, _, _ = lens.apply(
        model,
        "abcd",
        layers=[0],
        positions=[-1],
        max_seq_len=4,
        use_jacobian=False,
    )

    torch.testing.assert_close(ours.input_ids, upstream_ids)
    torch.testing.assert_close(ours.logit_lens, upstream_logit[0])
    torch.testing.assert_close(ours.jacobian_lens, upstream_jacobian[0])
    torch.testing.assert_close(ours.model_logits, upstream_model)
    torch.testing.assert_close(after_observer, baseline, rtol=0, atol=0)
    assert all(not block._forward_hooks for block in model.layers)

    with pytest.raises(JacobianContractError, match="final pre-normalization target"):
        reference_readouts(lens, model, "abcd", layer=0, target_layer=0, position=-1, max_seq_len=4)


def test_small_model_fit_and_evaluation_prompts_are_disjoint() -> None:
    spec = json.loads((ROOT / "configs" / "jlens-text-reference.json").read_text())
    fit_ids = {prompt["id"] for prompt in spec["prompts"] if prompt["split"] == "fit"}
    evaluation_ids = {prompt["id"] for prompt in spec["prompts"] if prompt["split"] == "evaluation"}

    assert fit_ids and evaluation_ids
    assert fit_ids.isdisjoint(evaluation_ids)
    assert all(prompt["origin"] == "project-authored" for prompt in spec["prompts"])
