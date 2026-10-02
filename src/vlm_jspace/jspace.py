"""Sparse J-Space decomposition and dtype-aware intervention utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor


class JSpaceError(ValueError):
    """Raised when a dictionary, decomposition, or intervention is unusable."""


@dataclass(frozen=True)
class SparseDecomposition:
    token_ids: tuple[int, ...]
    coefficients: tuple[float, ...]
    component: Tensor
    remainder: Tensor
    reconstruction_error_l2: float
    relative_error: float
    solver_diagnostics: dict[str, Any] | None = None


def eligible_token_ids(vocabulary_size: int, tokenizer_size: int, special_ids: set[int]) -> Tensor:
    """Return every decodable output token except tokenizer-declared specials."""
    if vocabulary_size <= 0 or tokenizer_size <= 0:
        raise JSpaceError("vocabulary sizes must be positive")
    if tokenizer_size > vocabulary_size:
        raise JSpaceError("tokenizer cannot be larger than the output vocabulary")
    return torch.tensor(
        [token_id for token_id in range(tokenizer_size) if token_id not in special_ids],
        dtype=torch.long,
    )


def build_token_dictionary(
    unembedding: Tensor,
    norm_weight: Tensor,
    eligible_ids: Tensor,
    *,
    jacobian: Tensor | None,
    device: torch.device | str,
    chunk_size: int = 4096,
) -> Tensor:
    """Build unit rows of ``(W_U * rms_gain) @ J``; ``J=None`` is the logit lens."""
    if unembedding.ndim != 2 or norm_weight.ndim != 1:
        raise JSpaceError("unembedding and RMSNorm weight must be rank two and one")
    vocabulary_size, hidden_size = unembedding.shape
    if norm_weight.shape[0] != hidden_size:
        raise JSpaceError("RMSNorm weight must match the unembedding width")
    if eligible_ids.ndim != 1 or eligible_ids.dtype != torch.long or not eligible_ids.numel():
        raise JSpaceError("eligible token IDs must be a non-empty integer vector")
    if int(eligible_ids.min()) < 0 or int(eligible_ids.max()) >= vocabulary_size:
        raise JSpaceError("eligible token ID is outside the output vocabulary")
    if jacobian is not None and jacobian.shape != (hidden_size, hidden_size):
        raise JSpaceError("Jacobian must be a square hidden-size matrix")
    if chunk_size <= 0:
        raise JSpaceError("dictionary chunk size must be positive")

    target = torch.device(device)
    ids = eligible_ids.to(unembedding.device)
    gain = norm_weight.detach().to(unembedding.device, torch.float32)
    transport = jacobian.detach().to(target, torch.float32) if jacobian is not None else None
    dictionary = torch.empty((ids.numel(), hidden_size), device=target, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, ids.numel(), chunk_size):
            stop = min(start + chunk_size, ids.numel())
            rows = unembedding.detach().index_select(0, ids[start:stop]).float() * gain
            rows = rows.to(target)
            if transport is not None:
                rows = rows @ transport
            norms = torch.linalg.vector_norm(rows, dim=1)
            if bool((~torch.isfinite(norms) | norms.le(0)).any()):
                raise JSpaceError("dictionary contains a zero or nonfinite token direction")
            dictionary[start:stop] = rows / norms[:, None]
    return dictionary


def nonnegative_gradient_pursuit(
    target: Tensor,
    dictionary: Tensor,
    token_ids: Tensor,
    *,
    k: int,
    scan_chunk_size: int = 8192,
    nnls_sweeps: int = 200,
    tolerance: float = 1e-7,
) -> SparseDecomposition:
    """Fully-corrective nonnegative gradient pursuit over a unit-row dictionary."""
    vector = target.detach().reshape(-1).to(dictionary.device, torch.float32)
    if dictionary.ndim != 2 or dictionary.shape[1] != vector.numel():
        raise JSpaceError("dictionary rows must match the target width")
    if token_ids.ndim != 1 or token_ids.shape[0] != dictionary.shape[0]:
        raise JSpaceError("one token ID is required for every dictionary row")
    if k <= 0 or scan_chunk_size <= 0 or nnls_sweeps <= 0:
        raise JSpaceError("pursuit sizes must be positive")
    if not dictionary.is_floating_point() or not bool(torch.isfinite(vector).all()):
        raise JSpaceError("pursuit inputs must be finite floating-point tensors")
    target_norm = float(torch.linalg.vector_norm(vector).item())
    if target_norm <= 0:
        raise JSpaceError("cannot decompose a zero target")

    selected: list[int] = []
    coefficients = torch.empty(0, device=vector.device, dtype=torch.float32)
    component = torch.zeros_like(vector)
    corrections = []
    for _ in range(min(k, dictionary.shape[0])):
        residual = vector - component
        best_index = -1
        best_score = -math.inf
        for start in range(0, dictionary.shape[0], scan_chunk_size):
            stop = min(start + scan_chunk_size, dictionary.shape[0])
            scores = dictionary[start:stop] @ residual
            if selected:
                local = [index - start for index in selected if start <= index < stop]
                if local:
                    scores[torch.tensor(local, device=scores.device)] = -torch.inf
            value, offset = scores.max(dim=0)
            score = float(value.item())
            if score > best_score:
                best_score, best_index = score, start + int(offset.item())
        if best_index < 0 or best_score <= tolerance:
            break
        selected.append(best_index)
        active = dictionary[selected]
        coefficients, diagnostic = _nnls_coordinate_descent(
            active, vector, coefficients, sweeps=nnls_sweeps, tolerance=tolerance
        )
        corrections.append(diagnostic)
        component = coefficients @ active

    keep = coefficients.gt(tolerance)
    if not bool(keep.any()):
        raise JSpaceError("pursuit found no positive dictionary coefficient")
    active_indices = torch.tensor(selected, device=keep.device)[keep]
    active = dictionary.index_select(0, active_indices)
    coefficients = coefficients[keep]
    component = coefficients @ active
    remainder = vector - component
    error = float(torch.linalg.vector_norm(remainder).item())
    ids = token_ids.to(active_indices.device).index_select(0, active_indices).cpu().tolist()
    return SparseDecomposition(
        token_ids=tuple(int(value) for value in ids),
        coefficients=tuple(float(value) for value in coefficients.cpu().tolist()),
        component=component.detach().cpu(),
        remainder=remainder.detach().cpu(),
        reconstruction_error_l2=error,
        relative_error=error / target_norm,
        solver_diagnostics={
            "algorithm": "fully_corrective_greedy_nonnegative_gradient_pursuit",
            "globally_optimal": False,
            "selected_before_pruning": len(selected),
            "corrections": corrections,
            "all_corrections_converged": all(item["converged"] for item in corrections),
        },
    )


def match_actual_norm(
    source: Tensor, candidate: Tensor, target_norm: float
) -> tuple[Tensor, float]:
    """Scale a candidate until its post-cast additive change matches ``target_norm``."""
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise JSpaceError("target actual norm must be positive and finite")
    source_row = _row(source)
    direction = _row(candidate).float()
    direction_norm = torch.linalg.vector_norm(direction)
    if not bool(torch.isfinite(direction_norm)) or float(direction_norm) <= 0:
        raise JSpaceError("candidate direction must be nonzero and finite")
    unit = direction / direction_norm
    scale = target_norm
    delta = (unit * scale).to(source_row.dtype)
    for _ in range(8):
        actual = actual_additive_norm(source_row, delta)
        if actual <= 0 or not math.isfinite(actual):
            raise JSpaceError("candidate rounded to an invalid model-dtype change")
        if math.isclose(actual, target_norm, rel_tol=0.01, abs_tol=1e-4):
            return delta, actual
        scale *= target_norm / actual
        delta = (unit * scale).to(source_row.dtype)
    actual = actual_additive_norm(source_row, delta)
    if not math.isclose(actual, target_norm, rel_tol=0.02, abs_tol=1e-4):
        raise JSpaceError("could not match the model-dtype intervention norm")
    return delta, actual


def seeded_random_matched_delta(
    source: Tensor, target_norm: float, seed: int
) -> tuple[Tensor, float]:
    if seed < 0:
        raise JSpaceError("random seed must be non-negative")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return match_actual_norm(
        source,
        torch.randn(_row(source).shape, generator=generator, dtype=torch.float32),
        target_norm,
    )


def actual_additive_norm(source: Tensor, delta: Tensor) -> float:
    source_row = _row(source)
    delta_row = _row(delta).to(source_row.dtype)
    return float(
        torch.linalg.vector_norm((source_row + delta_row).float() - source_row.float()).item()
    )


def degrade_image(image: Image.Image, factor: int) -> Image.Image:
    """Downsample by ``factor`` and restore the exact original pixel geometry."""
    if factor <= 1:
        raise JSpaceError("degradation factor must exceed one")
    rgb = image.convert("RGB")
    width, height = rgb.size
    reduced = (max(1, width // factor), max(1, height // factor))
    return rgb.resize(reduced, Image.Resampling.BOX).resize(rgb.size, Image.Resampling.BICUBIC)


def _nnls_coordinate_descent(
    dictionary: Tensor,
    target: Tensor,
    initial: Tensor,
    *,
    sweeps: int,
    tolerance: float,
) -> tuple[Tensor, dict[str, Any]]:
    count = dictionary.shape[0]
    # The active Gram is at most k-by-k. GPU coordinate kernels and a synchronization
    # every sweep cost more than this tiny CPU solve; the full vocabulary stays on GPU.
    gram = (dictionary @ dictionary.T).double().cpu().numpy()
    response = (dictionary @ target).double().cpu().numpy()
    values = np.zeros(count, dtype=np.float64)
    if initial.numel():
        values[: initial.numel()] = initial.double().cpu().numpy()
    converged = False
    change = math.inf
    iterations = 0
    for _ in range(sweeps):
        iterations += 1
        before = values.copy()
        for index in range(count):
            partial = response[index] - gram[index] @ values + gram[index, index] * values[index]
            values[index] = max(partial / gram[index, index], 0.0)
        change = float(np.max(np.abs(values - before)))
        if change <= tolerance:
            converged = True
            break
    gradient = gram @ values - response
    positive = values > tolerance
    kkt = max(
        float(np.max(np.abs(gradient[positive]))) if positive.any() else 0.0,
        float(np.max(np.maximum(-gradient[~positive], 0))) if (~positive).any() else 0.0,
    )
    return torch.from_numpy(values).to(target.device, torch.float32), {
        "sweeps": iterations,
        "converged": converged,
        "max_coefficient_change": change,
        "kkt_violation": kkt,
        "absolute_tolerance": tolerance,
    }


def _row(value: Tensor) -> Tensor:
    result = value.detach().cpu()
    if result.ndim not in {1, 2} or (result.ndim == 2 and result.shape[0] != 1):
        raise JSpaceError("activation must have shape [hidden] or [1, hidden]")
    result = result.reshape(1, -1)
    if not result.is_floating_point() or not bool(torch.isfinite(result).all()):
        raise JSpaceError("activation must be finite and floating point")
    return result


def decoded_tokens(tokenizer: Any, token_ids: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(
        str(tokenizer.decode([token_id], skip_special_tokens=False)) for token_id in token_ids
    )
