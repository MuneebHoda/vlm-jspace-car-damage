"""Signed reconstruction, rank accounting, BF16 application and donor independence."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_restoration_groups import prepared
from torch import nn

from vlm_jspace.compact import (
    bf16_source,
    fit_reusable,
    fit_svd,
    metrics,
    project,
    random_basis,
    reconstruct,
    reusable_source,
    signed_pursuit,
)
from vlm_jspace.compact_report import audit_greedy, replay_bf16
from vlm_jspace.compact_transport import compatible, fit_transport, transport_rows
from vlm_jspace.experiments import REVISION
from vlm_jspace.jspace import build_token_dictionary
from vlm_jspace.lens.reference import (
    aggregate_full_jacobian,
    analytic_causal_jacobian,
    causal_toy_transform,
)
from vlm_jspace.models.restoration import restoration_hooks
from vlm_jspace.models.spatial import region_site


def test_signed_group_solver_recovers_negative_coefficients_and_nested_supports():
    target = torch.tensor([[-2.0, 3.0, -0.5], [1.0, -4.0, 2.0]])
    dictionary = torch.eye(3)
    result = signed_pursuit(target, dictionary, budgets=(1, 2, 3))
    assert torch.equal(reconstruct(result[3]), target.double())
    assert bool(result[3]["coefficients"].lt(0).any())
    assert result[1]["indices"] == result[3]["indices"][:1]
    errors = [(target - reconstruct(result[k])).norm() for k in (1, 2, 3)]
    assert errors == sorted(errors, reverse=True)
    audit_greedy(target, dictionary, result[3])
    corrupt = {**result[3], "coefficients": result[3]["coefficients"] + 1}
    with pytest.raises(ValueError, match="coefficients"):
        audit_greedy(target, dictionary, corrupt)


def test_auditor_rejects_nonwinning_support_and_solver_does_not_assume_nnls():
    target = torch.tensor([[-10.0, 1.0, 0.0]])
    result = signed_pursuit(target, torch.eye(3), budgets=(1,))[1]
    assert result["indices"] == [0] and result["coefficients"].item() == -10
    with pytest.raises(ValueError, match="winner"):
        audit_greedy(
            target,
            torch.eye(3),
            {"indices": [1], "vectors": torch.eye(3)[[1]], "coefficients": torch.ones(1, 1)},
        )


def test_zero_delta_and_dependent_atoms_have_explicit_actual_rank():
    zero = signed_pursuit(torch.zeros(2, 3), torch.eye(3), budgets=(1, 5))[5]
    measured = metrics(torch.zeros(2, 3), reconstruct(zero), zero["vectors"], zero["coefficients"])
    assert measured["relative_error"] == 0 and measured["cosine"] is None
    vectors = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    target = torch.tensor([[2.0, 0.0, 0.0]])
    result = metrics(target, target, vectors, torch.tensor([[1.0, 1.0]]))
    assert result["selected_components"] == 2 and result["effective_span_rank"] == 1
    assert result["nonzero_coefficients"] == 2


@pytest.mark.parametrize(
    "dictionary", [torch.ones(3, 3), torch.full((3, 3), float("nan")), torch.eye(2)]
)
def test_solver_rejects_invalid_dictionary(dictionary):
    with pytest.raises(ValueError):
        signed_pursuit(torch.ones(2, 3), dictionary, budgets=(1,))


def test_svd_is_uncentered_image_balanced_reproducible_and_orthonormal():
    groups = {
        "train:a": [torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]])],
        "train:b": [torch.tensor([[0.0, 1.0, 0.0]])],
    }
    state = torch.random.get_rng_state().clone()
    basis = fit_svd(groups, k=2)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(basis, fit_svd(groups, k=2))
    assert torch.allclose(basis @ basis.T, torch.eye(2, dtype=torch.float64), atol=1e-12)
    assert abs(float(basis[0, 0])) == pytest.approx(1)
    doubled = {**groups, "train:a": [groups["train:a"][0].repeat(4, 1)]}
    other = fit_svd(doubled, k=2)
    assert torch.allclose(basis.T @ basis, other.T @ other, atol=1e-6)
    target = torch.tensor([[2.0, 3.0, 4.0]])
    payload = project(target, basis, 2)
    m = metrics(target, reconstruct(payload), payload["vectors"], payload["coefficients"])
    assert m["relative_error"] ** 2 + m["retained_energy"] == pytest.approx(1)
    with pytest.raises(ValueError, match="orthonormal"):
        project(target, torch.ones(2, 3), 1)


@pytest.mark.parametrize("k", [1, 5, 10, 25])
def test_random_subspaces_have_matched_rank_and_actual_bf16_norm(k):
    width = 32
    basis = random_basis(width, k, 17)
    assert torch.equal(basis, random_basis(width, k, 17))
    assert torch.allclose(basis @ basis.T, torch.eye(k, dtype=torch.float64), atol=1e-12)
    masked = torch.zeros(8, width, dtype=torch.bfloat16)
    edit = torch.randn(3, width, generator=torch.Generator().manual_seed(4))
    primary, applied = bf16_source(masked, [1, 2, 3], edit)
    control = reconstruct(project(edit, basis, k))
    source, matched = bf16_source(
        masked, [1, 2, 3], control, norm_target=applied["applied_bf16_edit_norm"]
    )
    assert matched["norm_match_valid"] and matched["norm_relative_error"] <= 0.001
    assert torch.equal(source[[0, 4, 5, 6, 7]], masked[[0, 4, 5, 6, 7]])
    assert matched["applied_bf16_edit_norm"] == float(source.double().norm())
    assert primary.dtype == source.dtype == torch.bfloat16


def test_bf16_full_difference_matches_native_and_hooks_preserve_generated_positions():
    p = prepared()
    clean = torch.arange(24).reshape(8, 3).to(torch.bfloat16)
    masked = torch.ones_like(clean)
    positions = [1, 3]
    source, _ = bf16_source(
        masked, positions, clean[positions].double() - masked[positions].double()
    )
    assert torch.equal(source[positions], clean[positions])
    blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    for length in (8, 10, 14):
        original = torch.ones(1, length, 3, dtype=torch.bfloat16)
        with restoration_hooks(
            blocks, [region_site(p, positions)], clean_states={0: source}
        ) as trace:
            changed = blocks[0](original)
        assert torch.equal(changed[0, positions], clean[positions])
        outside = sorted(set(range(length)) - set(positions))
        assert torch.equal(changed[:, outside], original[:, outside])
        assert trace.max_state_error == trace.max_unselected_error == 0
        assert trace.calls[0]["generated_positions_checked"] == length - 8
    _, unmatched = bf16_source(masked, positions, torch.ones(2, 3), norm_target=1e-10)
    assert not unmatched["norm_match_valid"]
    with pytest.raises(ValueError):
        bf16_source(masked.float(), positions, torch.ones(2, 3))


def test_applied_bf16_replay_uses_saved_scale_and_rejects_unfaithful_values():
    masked = torch.ones(6, 32, dtype=torch.bfloat16)
    edit = torch.randn(3, 32, generator=torch.Generator().manual_seed(17)).double()
    source, recorded = bf16_source(masked, [1, 2, 3], edit, norm_target=5.0)
    reconstructed, actual = replay_bf16(
        masked, [1, 2, 3], edit, source[[1, 2, 3]], recorded["scale"], 5.0
    )
    assert torch.equal(source, reconstructed)
    assert actual == recorded
    corrupt = source[[1, 2, 3]].clone()
    corrupt[0, 0] += 1
    with pytest.raises(ValueError, match="do not round"):
        replay_bf16(masked, [1, 2, 3], edit, corrupt, recorded["scale"], 5.0)
    with pytest.raises(ValueError, match="rescaled"):
        replay_bf16(masked, [1, 2, 3], edit, source[[1, 2, 3]], 0.5, None)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_saved_bf16_replay_verifies_exact_float32_midpoint_conversion(sign):
    masked = torch.zeros(2, 1, dtype=torch.bfloat16)
    edit = torch.tensor([[sign * (1.00390625 + 2**-30)]], dtype=torch.float64)
    saved = edit.float().to(torch.bfloat16)
    assert saved.item() == sign
    source, _ = replay_bf16(masked, [1], edit, saved, 1.0, None)
    assert torch.equal(source[1:], saved) and source[0].item() == 0
    direct_nearest = torch.full_like(saved, sign * 1.0078125)
    replay_bf16(masked, [1], edit, direct_nearest, 1.0, None)
    with pytest.raises(ValueError, match="do not round"):
        replay_bf16(masked, [1], edit, torch.full_like(saved, sign * 1.015625), 1.0, None)


def test_reusable_interface_has_no_evaluation_clean_or_label_input_and_selects_all_images():
    p = prepared()
    a, b = torch.zeros(1, 3584), torch.zeros(1, 3584)
    a[0, 0], b[0, 0] = 2, 1
    groups = {
        "train:a": [a],
        "train:b": [b],
    }
    prototype = fit_reusable(groups, torch.eye(2, 3584, dtype=torch.float64), 2)
    assert prototype["spatial_policy"] == "all_image_no_annotation_at_inference"
    assert not prototype["deployment_validated"]
    kwargs = {"prototype": prototype}
    source, application = reusable_source(
        torch.zeros(8, 3584, dtype=torch.bfloat16), p, evaluation_image="train:new", **kwargs
    )
    assert application["norm_match_valid"]
    assert source[[0, 5, 6, 7]].count_nonzero() == 0
    with pytest.raises(ValueError, match="disjoint"):
        reusable_source(
            torch.zeros(8, 3584, dtype=torch.bfloat16), p, evaluation_image="train:a", **kwargs
        )
    response = replace(p.positions, response=torch.ones_like(p.positions.image))
    with pytest.raises(ValueError):
        reusable_source(
            torch.zeros(8, 3584, dtype=torch.bfloat16),
            replace(p, positions=response),
            evaluation_image="train:new",
            **kwargs,
        )
    with pytest.raises(ValueError, match="provenance"):
        reusable_source(
            torch.zeros(8, 3584, dtype=torch.bfloat16),
            p,
            evaluation_image="train:new",
            prototype={**prototype, "model_revision": "wrong"},
        )


def test_dictionary_orientation_and_late_layer_transport_are_not_relabelled():
    head = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    gain = torch.tensor([2.0, 0.5])
    j = torch.tensor([[1.0, 3.0], [-2.0, 1.0]])
    result = build_token_dictionary(head, gain, torch.arange(2), jacobian=j, device="cpu")
    expected = (head * gain) @ j
    assert torch.allclose(result, expected / expected.norm(dim=1, keepdim=True))
    with pytest.raises(ValueError, match="incompatible"):
        compatible({"revision": REVISION, "source_layer": 22, "target_layer": 27}, 3584)


class CausalBlock(nn.Module):
    def forward(self, hidden):
        return causal_toy_transform(
            hidden[0],
            torch.tensor([[1.0, 2.0], [0.0, 3.0]], dtype=hidden.dtype),
            torch.tensor([[-1.0, 0.5], [2.0, 0.0]], dtype=hidden.dtype),
        ).unsqueeze(0)


class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), CausalBlock()])

    def forward(self, **kwargs):
        hidden = torch.arange(10, dtype=torch.float64).reshape(1, 5, 2)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


def test_real_gradient_hook_transport_agrees_with_asymmetric_analytic_contract():
    base = TinyBase()
    wrapper = nn.Module()
    wrapper.model = base
    runtime = SimpleNamespace(
        model=wrapper,
        architecture=SimpleNamespace(decoder_blocks=base.layers),
        device=torch.device("cpu"),
    )
    p = SimpleNamespace(
        model_inputs={
            "input_ids": torch.ones(1, 5, dtype=torch.long),
            "attention_mask": torch.ones(1, 5),
        },
        on=lambda device: {},
    )
    actual, report = transport_rows(runtime, p, [0, 1], skip_first=1)
    c = torch.tensor([[1.0, 2.0], [0.0, 3.0]], dtype=torch.float64)
    f = torch.tensor([[-1.0, 0.5], [2.0, 0.0]], dtype=torch.float64)
    expected = aggregate_full_jacobian(
        analytic_causal_jacobian(5, c, f), torch.tensor([False, True, True, True, False])
    )
    assert torch.allclose(actual.double(), expected, atol=1e-6, rtol=0)
    assert not torch.allclose(actual.double(), expected.T)
    assert report["valid_positions"] == 3
    assert all(not b._forward_hooks for b in base.layers)
    p.model_inputs["attention_mask"][0, -1] = 0
    with pytest.raises(ValueError, match="unpadded"):
        transport_rows(runtime, p, [0], skip_first=1)


def test_full_fit_is_blocked_by_measured_forecast_before_expensive_dimensions(monkeypatch):
    import vlm_jspace.compact_transport as module

    calls = []

    def rows(runtime, context, dimensions, **kwargs):
        calls.append(list(dimensions))
        return torch.zeros(len(dimensions), 3584), {"seconds": 10.0, "rows": len(dimensions)}

    monkeypatch.setattr(module, "transport_rows", rows)
    matrix, record = fit_transport(
        None, [None] * 4, cap_seconds=1200, check=lambda: None, remaining=lambda: 10000
    )
    assert matrix is None and record["status"] == "blocked" and len(calls) == 4
    assert all(len(c) == 4 for c in calls)


@pytest.mark.parametrize("cap,approved,probe_seconds", [(1200, 1200, 0.00001), (2700, 2700, 0.28)])
def test_feasible_complete_fit_averages_contexts_with_the_correct_metadata(
    monkeypatch, cap, approved, probe_seconds
):
    import vlm_jspace.compact_transport as module

    calls = []
    saved_contexts = []
    saved_probes = []

    def rows(runtime, context, dimensions, **kwargs):
        assert kwargs["deterministic_backward"] is (approved == 2700)
        calls.append(len(dimensions))
        return torch.full((len(dimensions), 3584), float(context)), {
            "seconds": probe_seconds,
            "rows": len(dimensions),
        }

    monkeypatch.setattr(module, "transport_rows", rows)
    matrix, record = fit_transport(
        None,
        [1, 2, 3, 4],
        cap_seconds=cap,
        check=lambda: None,
        remaining=lambda: 10000,
        approved_cap_seconds=approved,
        save_context=lambda index, rows: saved_contexts.append((index, float(rows[0, 0]))),
        deterministic_backward=approved == 2700,
        save_probe=saved_probes.append,
    )
    assert matrix.shape == (3584, 3584) and matrix[0, 0] == 2.5
    assert calls == [4] * (8 if approved == 2700 else 4) + [3584] * 4
    assert len(saved_probes) == 1 and saved_probes[0].shape == (2, 4, 4, 3584)
    compatible(record, 3584)
    assert record["probe_replay_max_abs_error"] == 0
    assert saved_contexts == [(0, 1.0), (1, 2.0), (2, 3.0), (3, 4.0)]


def test_original_transport_cap_cannot_silently_be_extended():
    with pytest.raises(ValueError, match="separately authorized"):
        fit_transport(
            None, [None] * 4, cap_seconds=2700, check=lambda: None, remaining=lambda: 10000
        )


def test_oom_blocks_jspace_without_fabricating_an_approximation(monkeypatch):
    import vlm_jspace.compact_transport as module

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("synthetic")

    monkeypatch.setattr(module, "transport_rows", fail)
    matrix, record = fit_transport(
        None, [None] * 4, cap_seconds=1200, check=lambda: None, remaining=lambda: 10000
    )
    assert matrix is None and record["reason"] == "block0_gradient_graph_oom"


@pytest.mark.parametrize("fail", [False, True])
def test_deterministic_gradient_scope_restores_prior_settings(fail):
    from vlm_jspace.compact_transport import _deterministic_gradients

    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        with pytest.raises(RuntimeError) if fail else nullcontext():
            with _deterministic_gradients(True):
                assert torch.are_deterministic_algorithms_enabled()
                assert not torch.is_deterministic_algorithms_warn_only_enabled()
                if fail:
                    raise RuntimeError("synthetic")
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_nondeterministic_probes_are_saved_and_reject_full_fit(monkeypatch):
    import vlm_jspace.compact_transport as module

    calls = []
    saved = []

    def rows(runtime, context, dimensions, **kwargs):
        assert len(dimensions) == 4 and kwargs["deterministic_backward"] is True
        calls.append(context)
        return torch.full((4, 3584), float(len(calls) % 2)), {"seconds": 0.01, "rows": 4}

    monkeypatch.setattr(module, "transport_rows", rows)
    with pytest.raises(ValueError, match="before full fitting"):
        fit_transport(
            None,
            [None] * 4,
            cap_seconds=1200,
            check=lambda: None,
            remaining=lambda: 10000,
            deterministic_backward=True,
            save_probe=saved.append,
        )
    assert len(calls) == 8 and len(saved) == 1 and saved[0].shape == (2, 4, 4, 3584)
