"""Small, independently testable contract for the reference J-Lens estimator."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from jlens.hooks import ActivationRecorder  # type: ignore[import-untyped]
from jlens.lens import JacobianLens  # type: ignore[import-untyped]
from jlens.protocol import LensModel  # type: ignore[import-untyped]
from torch import Tensor, nn

TensorTransform = Callable[[Tensor], Tensor]


class JacobianContractError(ValueError):
    """Raised when tensors cannot represent the audited J-Lens quantity."""


@dataclass(frozen=True)
class ReadoutTensors:
    """Numerical outputs from one shared captured source state."""

    input_ids: Tensor
    logit_lens: Tensor
    jacobian_lens: Tensor
    model_logits: Tensor


def causal_toy_transform(source: Tensor, current: Tensor, future: Tensor) -> Tensor:
    """Apply ``current`` at each position and ``future`` from every prior position."""
    _validate_toy_inputs(source, current, future)
    causal = torch.ones(
        source.shape[0], source.shape[0], dtype=source.dtype, device=source.device
    ).tril(diagonal=-1)
    return source @ current.T + causal @ source @ future.T


def analytic_causal_jacobian(seq_len: int, current: Tensor, future: Tensor) -> Tensor:
    """Return ``[target_pos, target_dim, source_pos, source_dim]`` exactly."""
    if seq_len <= 0:
        raise JacobianContractError("sequence length must be positive")
    _validate_matrices(current, future)
    width = current.shape[0]
    result = current.new_zeros(seq_len, width, seq_len, width)
    for target_position in range(seq_len):
        result[target_position, :, target_position, :] = current
        for source_position in range(target_position):
            result[target_position, :, source_position, :] = future
    return result


def aggregate_full_jacobian(full_jacobian: Tensor, valid_positions: Tensor) -> Tensor:
    """Sum valid targets per source, then average valid source positions."""
    if full_jacobian.ndim != 4:
        raise JacobianContractError("full Jacobian must have four axes")
    target_length, target_width, source_length, source_width = full_jacobian.shape
    if target_length != source_length or target_width != source_width:
        raise JacobianContractError("source and target sequence/hidden shapes must match")
    mask = _position_mask(valid_positions, target_length, full_jacobian.device)
    result = full_jacobian[mask].sum(dim=0)[:, mask, :].mean(dim=1)
    _require_finite(result)
    return result


def explicit_autograd_jacobian(
    transform: TensorTransform, source: Tensor, valid_positions: Tensor
) -> Tensor:
    """Build the full autograd Jacobian, then apply the reference reduction."""
    _validate_source(source)
    full = torch.autograd.functional.jacobian(  # type: ignore[no-untyped-call]
        transform, source, create_graph=False
    )
    return aggregate_full_jacobian(full, valid_positions)


def upstream_style_vjp_jacobian(
    target: Tensor,
    source: Tensor,
    valid_positions: Tensor,
    *,
    dim_batch: int,
) -> Tensor:
    """Compute target-coordinate rows using batched one-hot VJP cotangents."""
    _validate_source(source)
    if target.shape != source.shape:
        raise JacobianContractError("source and target must have the same [sequence, hidden] shape")
    if not target.requires_grad:
        raise JacobianContractError("target is detached from the activation gradient graph")
    if dim_batch <= 0:
        raise JacobianContractError("dim_batch must be positive")
    mask = _position_mask(valid_positions, source.shape[0], target.device)
    width = source.shape[1]
    result = source.new_empty(width, width)
    starts = tuple(range(0, width, dim_batch))
    for pass_index, start in enumerate(starts):
        stop = min(start + dim_batch, width)
        dimensions = torch.arange(start, stop, device=target.device)
        cotangents = torch.zeros(
            stop - start, *target.shape, dtype=target.dtype, device=target.device
        )
        cotangents[
            torch.arange(stop - start, device=target.device)[:, None],
            mask.nonzero(as_tuple=True)[0][None, :],
            dimensions[:, None],
        ] = 1
        try:
            gradients = torch.autograd.grad(
                target,
                source,
                grad_outputs=cotangents,
                is_grads_batched=True,
                retain_graph=pass_index < len(starts) - 1,
            )[0]
        except RuntimeError as exc:
            raise JacobianContractError("source activation has no live gradient path") from exc
        rows = gradients[:, mask.to(gradients.device), :].mean(dim=1)
        _require_finite(rows)
        result[start:stop] = rows
    return result


def central_difference_jacobian(
    transform: TensorTransform,
    source: Tensor,
    valid_positions: Tensor,
    *,
    epsilon: float,
) -> Tensor:
    """Estimate the reference matrix with central finite differences."""
    _validate_source(source, require_grad=False)
    if epsilon <= 0:
        raise JacobianContractError("epsilon must be positive")
    mask = _position_mask(valid_positions, source.shape[0], source.device)
    width = source.shape[1]
    result = source.new_zeros(width, width)
    for source_position in mask.nonzero(as_tuple=True)[0].tolist():
        for source_dimension in range(width):
            perturbation = torch.zeros_like(source)
            perturbation[source_position, source_dimension] = epsilon
            forward = transform(source + perturbation)
            backward = transform(source - perturbation)
            if forward.shape != source.shape or backward.shape != source.shape:
                raise JacobianContractError("transform must preserve the [sequence, hidden] shape")
            derivative = (forward - backward) / (2 * epsilon)
            result[:, source_dimension] += derivative[mask].sum(dim=0)
    result /= int(mask.sum())
    _require_finite(result)
    return result


def mean_prompt_jacobians(jacobians: Sequence[Tensor]) -> Tensor:
    """Give every prompt one vote, independent of its number of valid positions."""
    if not jacobians:
        raise JacobianContractError("at least one prompt Jacobian is required")
    shape = jacobians[0].shape
    if len(shape) != 2 or shape[0] != shape[1] or any(item.shape != shape for item in jacobians):
        raise JacobianContractError("prompt Jacobians must share one square shape")
    result = torch.stack(tuple(jacobians)).mean(dim=0)
    _require_finite(result)
    return result


@torch.no_grad()
def reference_readouts(
    lens: JacobianLens,
    model: LensModel,
    prompt: str,
    *,
    layer: int,
    target_layer: int,
    position: int,
    max_seq_len: int,
) -> ReadoutTensors:
    """Apply ordinary and Jacobian lenses to the same captured residual."""
    if layer not in lens.source_layers:
        raise JacobianContractError(f"layer {layer} is absent from the fitted lens")
    if not 0 <= layer < model.n_layers - 1:
        raise JacobianContractError("readout layer must precede the final transformer block")

    final_layer = model.n_layers - 1
    if target_layer != final_layer:
        raise JacobianContractError(
            "reference readout requires the final pre-normalization target layer"
        )
    input_ids = model.encode(prompt, max_length=max_seq_len)
    sequence_length = input_ids.shape[1]
    if not -sequence_length <= position < sequence_length:
        raise JacobianContractError("readout position is outside the tokenized prompt")

    with capture_activations(model.layers, [layer, final_layer]) as recorder:
        model.forward(input_ids)
        source = recorder.activations[layer][0, position].detach().float().unsqueeze(0)
        target = recorder.activations[final_layer][0, position].detach().float().unsqueeze(0)

    logit_lens = model.unembed(source).float().cpu()
    jacobian_lens = model.unembed(lens.transport(source, layer)).float().cpu()
    model_logits = model.unembed(target).float().cpu()
    for value in (logit_lens, jacobian_lens, model_logits):
        _require_finite(value)
    return ReadoutTensors(
        input_ids=input_ids.detach().cpu(),
        logit_lens=logit_lens,
        jacobian_lens=jacobian_lens,
        model_logits=model_logits,
    )


@contextmanager
def capture_activations(
    blocks: Sequence[nn.Module],
    at: Sequence[int],
    *,
    start_graph_at: int | None = None,
) -> Iterator[ActivationRecorder]:
    """Use upstream post-block hooks and release both handles and captured graphs."""
    recorder = ActivationRecorder(blocks, at, start_graph_at=start_graph_at)
    try:
        with recorder:
            yield recorder
    finally:
        recorder.activations.clear()


def _validate_toy_inputs(source: Tensor, current: Tensor, future: Tensor) -> None:
    _validate_source(source, require_grad=False)
    _validate_matrices(current, future)
    if source.shape[1] != current.shape[0]:
        raise JacobianContractError("matrix width must match the source hidden dimension")


def _validate_matrices(current: Tensor, future: Tensor) -> None:
    if current.ndim != 2 or current.shape[0] != current.shape[1] or future.shape != current.shape:
        raise JacobianContractError("current and future transforms must share one square shape")
    if current.dtype != future.dtype or current.device != future.device:
        raise JacobianContractError("current and future transforms must share dtype and device")
    _require_finite(current)
    _require_finite(future)


def _validate_source(source: Tensor, *, require_grad: bool = True) -> None:
    if source.ndim != 2 or not source.is_floating_point():
        raise JacobianContractError("source must be a floating [sequence, hidden] tensor")
    if require_grad and not source.requires_grad:
        raise JacobianContractError("source activation must require gradients")
    _require_finite(source)


def _position_mask(mask: Tensor, seq_len: int, device: torch.device) -> Tensor:
    if mask.ndim != 1 or mask.shape[0] != seq_len or mask.dtype != torch.bool:
        raise JacobianContractError("valid_positions must be a boolean sequence mask")
    result = mask.to(device)
    if not bool(result.any()):
        raise JacobianContractError("at least one source/target position must be valid")
    return result


def _require_finite(tensor: Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise JacobianContractError("Jacobian inputs and gradients must be finite")
