"""A6 signed group reconstruction; dictionary atoms are directions, not concepts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

import torch
from torch import Tensor

from .checkpoints import PINNED_QWEN_7B
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import PreparedQwenInput
from .models.restoration import prefix_token_groups

BUDGETS = (1, 5, 10, 25)
METHODS = ("svd", "ordinary", "jspace")


def matrix(value: Tensor) -> Tensor:
    if value.ndim != 2 or not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise ValueError("finite floating [positions, hidden] matrix required")
    if min(value.shape) == 0:
        raise ValueError("empty residual matrix")
    return value.detach().double().cpu()


def metrics(
    target: Tensor, reconstructed: Tensor, vectors: Tensor, coefficients: Tensor
) -> dict[str, Any]:
    a, b = matrix(target), matrix(reconstructed)
    if a.shape != b.shape or vectors.shape[1] != a.shape[1]:
        raise ValueError("reconstruction dimensions differ")
    norm, projected = float(a.norm()), float(b.norm())
    inner = float((a * b).sum())
    return {
        "relative_error": float((a - b).norm()) / norm if norm else 0.0,
        "cosine": inner / (norm * projected) if norm and projected else None,
        "retained_energy": projected**2 / norm**2 if norm else None,
        "effective_span_rank": int(torch.linalg.matrix_rank(vectors.double(), rtol=1e-6))
        if vectors.numel()
        else 0,
        "reconstruction_rank": int(torch.linalg.matrix_rank(b, rtol=1e-6)),
        "selected_components": len(vectors),
        "dense_coordinates": a.numel(),
        "coefficient_slots": coefficients.numel(),
        "coefficient_fraction": coefficients.numel() / a.numel(),
        "nonzero_coefficients": int(coefficients.abs().gt(1e-10).sum()),
        "coefficient_abs_mean": float(coefficients.abs().mean()) if coefficients.numel() else 0.0,
        "coefficient_abs_max": float(coefficients.abs().max()) if coefficients.numel() else 0.0,
        "delta_norm": norm,
        "reconstructed_norm": projected,
    }


def applied_quality(
    delta: Tensor, source: Tensor, masked: Tensor, positions: Sequence[int]
) -> dict[str, Any]:
    target = matrix(delta)
    edit = source[list(positions)].double().cpu() - masked[list(positions)].double().cpu()
    target_norm, actual_norm = float(target.norm()), float(edit.norm())
    return {
        "applied_matrix_rank": int(torch.linalg.matrix_rank(edit, rtol=1e-6)),
        "applied_relative_error": float((target - edit).norm()) / target_norm
        if target_norm
        else 0.0,
        "applied_cosine": float((target * edit).sum()) / (target_norm * actual_norm)
        if target_norm and actual_norm
        else None,
        "applied_retained_energy": actual_norm**2 / target_norm**2 if target_norm else None,
    }


def fit_svd(groups: Mapping[str, Sequence[Tensor]], *, k: int = 25, seed: int = 17) -> Tensor:
    """Uncentered randomized SVD, equal photo weight and equal prompts within photo."""
    if not groups or k <= 0 or any(not values for values in groups.values()):
        raise ValueError("nonempty image-grouped training deltas required")
    rows = [
        matrix(x).float() / math.sqrt(len(groups) * len(values) * len(x))
        for _, values in sorted(groups.items())
        for x in values
    ]
    data = torch.cat(rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        _, _, v = torch.svd_lowrank(data, q=min(k + 8, *data.shape), niter=4)
    q, _ = torch.linalg.qr(v[:, : min(k, *data.shape)].double())
    basis: Tensor = q.T.contiguous()
    return basis


def project(target: Tensor, basis: Tensor, k: int) -> dict[str, Any]:
    delta = matrix(target)
    if basis.ndim != 2 or basis.shape[1] != delta.shape[1] or k <= 0:
        raise ValueError("incompatible projection basis")
    vectors = basis[:k].double().cpu()
    if not torch.allclose(
        vectors @ vectors.T, torch.eye(len(vectors), dtype=torch.float64), atol=1e-6, rtol=0
    ):
        raise ValueError("projection basis must have orthonormal rows")
    coefficients = delta @ vectors.T
    return {"vectors": vectors, "coefficients": coefficients, "indices": list(range(len(vectors)))}


def reconstruct(payload: Mapping[str, Any]) -> Tensor:
    vectors, coefficients = payload["vectors"], payload["coefficients"]
    if vectors.ndim != 2 or coefficients.ndim != 2 or coefficients.shape[1] != len(vectors):
        raise ValueError("invalid component payload")
    result: Tensor = coefficients.double().cpu() @ vectors.double().cpu()
    return matrix(result)


def signed_pursuit(
    target: Tensor, dictionary: Tensor, *, budgets: Sequence[int] = BUDGETS
) -> dict[int, dict[str, Any]]:
    """Shared support across positions; signed, fully corrective group OMP, not NNLS."""
    delta = matrix(target)
    if dictionary.ndim != 2 or dictionary.shape[1] != delta.shape[1] or not len(dictionary):
        raise ValueError("dictionary width must match delta")
    if not budgets or min(budgets) <= 0 or list(budgets) != sorted(set(budgets)):
        raise ValueError("positive increasing component budgets required")
    support: list[int] = []
    residual = delta.clone()
    snapshots: dict[int, dict[str, Any]] = {}
    history = []
    payload: dict[str, Any] = {
        "vectors": delta.new_empty((0, delta.shape[1])),
        "coefficients": delta.new_empty((len(delta), 0)),
        "indices": [],
    }
    for step in range(1, min(max(budgets), len(dictionary)) + 1):
        best, index = -1.0, -1
        for start in range(0, len(dictionary), 4096):
            rows = dictionary[start : start + 4096].float()
            if not bool(torch.isfinite(rows).all()) or not torch.allclose(
                rows.norm(dim=1), torch.ones(len(rows), device=rows.device), atol=1e-5, rtol=0
            ):
                raise ValueError("dictionary must contain finite unit rows")
            scores = (rows @ residual.to(rows.device, torch.float32).T).square().sum(dim=1)
            for used in support:
                if start <= used < start + len(rows):
                    scores[used - start] = -1
            value, offset = scores.max(dim=0)
            if float(value) > best:
                best, index = float(value), start + int(offset)
        if best <= 1e-16:
            break
        support.append(index)
        vectors = dictionary[support].double().cpu()
        coefficients = torch.linalg.lstsq(vectors.T, delta.T, rcond=1e-6, driver="gelsd").solution.T
        payload = {"vectors": vectors, "coefficients": coefficients, "indices": list(support)}
        residual = delta - reconstruct(payload)
        history.append(
            {
                "step": step,
                "index": index,
                "group_correlation_squared": best,
                "residual_norm": float(residual.norm()),
            }
        )
        if step in budgets:
            snapshots[step] = {**payload, "selection_history": list(history)}
    for k in budgets:
        snapshots.setdefault(k, {**payload, "selection_history": list(history)})
    return snapshots


def random_basis(width: int, rank: int, seed: int) -> Tensor:
    if not 0 <= rank <= width:
        raise ValueError("random rank outside hidden width")
    if not rank:
        return torch.empty((0, width), dtype=torch.float64)
    q, _ = torch.linalg.qr(
        torch.randn(width, rank, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    )
    basis: Tensor = q.T.contiguous()
    return basis


def bf16_source(
    masked: Tensor, positions: Sequence[int], edit: Tensor, *, norm_target: float | None = None
) -> tuple[Tensor, dict[str, Any]]:
    if masked.dtype != torch.bfloat16:
        raise ValueError("native BF16 source required")
    matrix(masked)
    if (
        not positions
        or list(positions) != sorted(set(positions))
        or positions[0] < 0
        or positions[-1] >= len(masked)
    ):
        raise ValueError("invalid selected prefix positions")
    delta = matrix(edit)
    original = masked.cpu()[list(positions)].double()
    if original.shape != delta.shape:
        raise ValueError("edit must cover exactly selected coordinates")

    def cast(scale: float) -> tuple[Tensor, float]:
        value = (original + scale * delta).to(torch.bfloat16)
        if not bool(torch.isfinite(value).all()):
            raise ValueError("BF16 edit overflow")
        return value, float((value.double() - original).norm())

    scale = 1.0
    value, actual = cast(scale)
    if norm_target is not None:
        if not math.isfinite(norm_target) or norm_target < 0:
            raise ValueError("invalid target norm")
        if norm_target and not float(delta.norm()):
            raise ValueError("nonzero norm cannot be matched by zero direction")
        low, high = 0.0, 2 * norm_target / float(delta.norm()) if norm_target else 0.0
        value, actual = cast(high)
        scale = high
        for _ in range(32):
            middle = (low + high) / 2
            candidate, measured = cast(middle)
            if abs(measured - norm_target) < abs(actual - norm_target):
                value, actual, scale = candidate, measured, middle
            if measured < norm_target:
                low = middle
            else:
                high = middle
    source = masked.cpu().clone()
    source[list(positions)] = value
    mismatch = abs(actual - norm_target) / norm_target if norm_target else 0.0
    return source, {
        "applied_bf16_edit_norm": actual,
        "changed_token_positions": int(value.ne(masked.cpu()[list(positions)]).any(dim=1).sum()),
        "bf16_rounding_l2": float((value.double() - original - scale * delta).norm()),
        "scale": scale,
        "norm_target": norm_target,
        "norm_relative_error": mismatch,
        "norm_match_valid": mismatch <= 0.001,
        "source_sha256": tensor_material_sha256(source),
    }


def fit_reusable(
    groups: Mapping[str, Sequence[Tensor]], basis: Tensor, k: int = 25
) -> dict[str, Any]:
    """Training-only prototype; deliberately no evaluation values or outcome tuning."""
    if not groups or any(not values for values in groups.values()):
        raise ValueError("nonempty training photographs required")
    if basis.shape[1] != 3584:
        raise ValueError("A6 reusable prototype requires pinned 7B residual width")
    photo_means = torch.stack(
        [
            torch.stack([matrix(x).mean(dim=0) for x in values]).mean(dim=0)
            for values in groups.values()
        ]
    )
    direction = project(photo_means.mean(dim=0, keepdim=True), basis, k)
    magnitudes = [
        sum(float(matrix(x).norm()) / math.sqrt(len(x)) for x in values) / len(values)
        for values in groups.values()
    ]
    vector = reconstruct(direction)[0]
    return {
        "direction": vector,
        "direction_sha256": tensor_material_sha256(vector),
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "processor_revision": PINNED_QWEN_7B.processor_revision,
        "source_layer": 0,
        "training_norm_per_token": median(magnitudes),
        "training_images": sorted(groups),
        "k": k,
        "spatial_policy": "all_image_no_annotation_at_inference",
        "direction_source": "training_only_mean_delta_projected_svd",
        "deployment_validated": False,
    }


def reusable_source(
    masked: Tensor,
    prepared: PreparedQwenInput,
    *,
    prototype: Mapping[str, Any],
    evaluation_image: str,
) -> tuple[Tensor, dict[str, Any]]:
    """Donor-independent future arm: no evaluation clean state, label or delta argument."""
    if (
        prototype.get("model_id") != PINNED_QWEN_7B.model_id
        or prototype.get("model_revision") != PINNED_QWEN_7B.model_revision
        or prototype.get("processor_revision") != PINNED_QWEN_7B.processor_revision
        or prototype.get("source_layer") != 0
        or prototype.get("spatial_policy") != "all_image_no_annotation_at_inference"
    ):
        raise ValueError("reusable model/site provenance differs")
    direction, training_images = prototype["direction"], prototype["training_images"]
    training_norm_per_token = prototype["training_norm_per_token"]
    if tensor_material_sha256(direction) != prototype["direction_sha256"]:
        raise ValueError("training direction bytes differ")
    if not training_images or evaluation_image in training_images:
        raise ValueError("reusable fitting and evaluation photographs must be disjoint")
    if direction.ndim != 1 or direction.numel() != masked.shape[1] or float(direction.norm()) == 0:
        raise ValueError("finite nonzero training direction required")
    if not math.isfinite(training_norm_per_token) or training_norm_per_token <= 0:
        raise ValueError("positive training-only magnitude required")
    positions = prefix_token_groups(prepared)["image"]
    if len(masked) != prepared.model_inputs["input_ids"].shape[1]:
        raise ValueError("donor-independent states must match the original prefix")
    edit = direction.double().cpu().expand(len(positions), -1)
    source, applied = bf16_source(
        masked, positions, edit, norm_target=training_norm_per_token * math.sqrt(len(positions))
    )
    return source, {
        **applied,
        "model_revision": prototype["model_revision"],
        "source_layer": 0,
        "direction_source": prototype["direction_source"],
        "direction_sha256": prototype["direction_sha256"],
        "spatial_policy": prototype["spatial_policy"],
    }
