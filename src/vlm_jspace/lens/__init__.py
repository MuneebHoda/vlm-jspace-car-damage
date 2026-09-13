"""Audited Jacobian-lens mathematics and reference adapters."""

from .reference import (
    JacobianContractError,
    ReadoutTensors,
    analytic_causal_jacobian,
    capture_activations,
    causal_toy_transform,
    central_difference_jacobian,
    explicit_autograd_jacobian,
    mean_prompt_jacobians,
    reference_readouts,
    upstream_style_vjp_jacobian,
)

__all__ = [
    "JacobianContractError",
    "ReadoutTensors",
    "analytic_causal_jacobian",
    "capture_activations",
    "causal_toy_transform",
    "central_difference_jacobian",
    "explicit_autograd_jacobian",
    "mean_prompt_jacobians",
    "reference_readouts",
    "upstream_style_vjp_jacobian",
]
