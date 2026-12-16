"""A8 bounded shared-support OLS: a separately named alternative to A6 group OMP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from .compact import matrix, reconstruct


def orthogonal_least_squares(
    target: Tensor, dictionary: Tensor, *, budgets: Sequence[int] = (10, 25)
) -> dict[int, dict[str, Any]]:
    """Select maximal fully corrective SSE drop, with signed per-position coefficients.

    A6 selects ||D_j R.T||². OLS divides this by the atom's squared norm after
    projecting out the current support. It keeps the same shared K and coefficient
    slots; it changes the selection objective, not the Jacobian estimator.
    """
    delta = matrix(target)
    if (
        dictionary.ndim != 2
        or dictionary.shape[1] != delta.shape[1]
        or not len(dictionary)
        or not budgets
        or min(budgets) <= 0
        or list(budgets) != sorted(set(budgets))
    ):
        raise ValueError("compatible unit dictionary and increasing positive budgets required")
    for start in range(0, len(dictionary), 4096):
        chunk = dictionary[start : start + 4096]
        if not bool(torch.isfinite(chunk).all()) or not torch.allclose(
            chunk.float().norm(dim=1),
            torch.ones(len(chunk), device=chunk.device),
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("dictionary must contain finite unit rows")
    residual = delta.clone()
    support: list[int] = []
    history: list[dict[str, Any]] = []
    snapshots: dict[int, dict[str, Any]] = {}
    payload: dict[str, Any] = {
        "vectors": delta.new_empty((0, delta.shape[1])),
        "coefficients": delta.new_empty((len(delta), 0)),
        "indices": [],
    }
    q = delta.new_empty((delta.shape[1], 0))
    for step in range(1, min(max(budgets), len(dictionary)) + 1):
        best, index = -1.0, -1
        for start in range(0, len(dictionary), 4096):
            rows = dictionary[start : start + 4096]
            # Match A6's FP32 correlation numerator; evaluate the new denominator in FP64.
            numerator = (rows.float() @ residual.to(rows.device, torch.float32).T).square().sum(1)
            dense = rows.double()
            norms = dense.square().sum(1)
            remaining = norms - (dense @ q.to(rows.device)).square().sum(1)
            scores = numerator.double() / remaining.clamp_min(1e-300)
            scores[remaining <= 1e-6 * norms] = -1
            for used in support:
                if start <= used < start + len(rows):
                    scores[used - start] = -1
            value, offset = scores.max(0)
            if float(value) > best:
                best, index = float(value), start + int(offset)
        if best <= 1e-16:
            break
        support.append(index)
        vectors = dictionary[support].double().cpu()
        coefficients = torch.linalg.lstsq(vectors.T, delta.T, rcond=1e-6, driver="gelsd").solution.T
        payload = {"vectors": vectors, "coefficients": coefficients, "indices": list(support)}
        next_residual = delta - reconstruct(payload)
        if float(next_residual.norm()) > float(residual.norm()) + 1e-9 * max(
            1, float(delta.norm())
        ):
            raise ValueError("fully corrective OLS increased residual error")
        residual = next_residual
        q, _ = torch.linalg.qr(vectors.T, mode="reduced")
        history.append(
            {
                "step": step,
                "index": index,
                "normalized_drop_score": best,
                "residual_norm": float(residual.norm()),
            }
        )
        if step in budgets:
            snapshots[step] = {
                **payload,
                "selection_history": list(history),
                "solver": "shared_signed_ols_v1",
                "residual_atom_norm2_floor": 1e-6,
            }
    for k in budgets:
        snapshots.setdefault(
            k,
            {
                **payload,
                "selection_history": list(history),
                "solver": "shared_signed_ols_v1",
                "residual_atom_norm2_floor": 1e-6,
            },
        )
    return snapshots


def support_geometry(payload: Mapping[str, Any], svd: Tensor) -> dict[str, Any]:
    vectors = payload["vectors"].double().cpu()
    if not len(vectors):
        return {
            "condition_number": None,
            "maximum_atom_coherence": None,
            "mean_svd25_atom_alignment": None,
        }
    singular = torch.linalg.svdvals(vectors)
    gram = vectors @ vectors.T
    gram.fill_diagonal_(0)
    return {
        "condition_number": float(singular.max() / singular.min())
        if float(singular.min()) > 0
        else None,
        "maximum_atom_coherence": float(gram.abs().max()),
        "mean_svd25_atom_alignment": float((vectors @ svd[:25].double().T).square().sum(1).mean()),
    }
