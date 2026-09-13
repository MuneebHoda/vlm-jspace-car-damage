"""Audited Jacobian-lens mathematics and reference adapters."""

from .reference import (
    JacobianContractError,
    analytic_causal_jacobian,
    capture_activations,
    causal_toy_transform,
    central_difference_jacobian,
    explicit_autograd_jacobian,
    mean_prompt_jacobians,
    upstream_style_vjp_jacobian,
)

__all__ = [
    "JacobianContractError",
    "analytic_causal_jacobian",
    "capture_activations",
    "causal_toy_transform",
    "central_difference_jacobian",
    "explicit_autograd_jacobian",
    "mean_prompt_jacobians",
    "upstream_style_vjp_jacobian",
]
