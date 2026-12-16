"""Frozen A9 position comparison and completion-driven execution rules."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .artifacts import stable_hash
from .experiments import PROMPTS, REVISION
from .position_policy import STUDY as STUDY
from .position_policy import VARIANTS as VARIANTS
from .position_policy import CompletionBudget as CompletionBudget
from .position_policy import public_file as public_file

METHODS = ("svd", "ordinary", "original_jspace", *VARIANTS)
CONDITIONS = (
    "clean",
    "masked",
    "sham",
    "native",
    "svd_k25",
    "ordinary_k25",
    "random_k25",
    "original_jspace_k25",
    *(v + "_k25" for v in VARIANTS),
)
CLASSES = ("lamp broken", "dent", "scratch")
FROZEN = {
    "study": STUDY,
    "schema_version": 1,
    "revision": REVISION,
    "seed": 17,
    "source_layer": 0,
    "target_layer": 27,
    "width": 3584,
    "k": 25,
    "variants": list(VARIANTS),
    "prompts": list(PROMPTS),
    "fit_photos": 3,
    "fit_contexts": 6,
    "pilot_photos": 24,
    "geometry_photos": 200,
    "behavior_photos": 60,
    "behavior_per_class": 20,
    "mask_fill": 128,
    "row_chunk_size": 64,
    "parity_atol": 1e-5,
    "gradient_probe_atol": 1e-6,
    "norm_relative_tolerance": 0.001,
    "bootstrap_resamples": 2000,
    "minimum_retained_energy": 0.2,
    "execution_budget_seconds": None,
    "max_service_units": None,
    "completion_driven": True,
    "reserve_disk_bytes": 16 * 1024**3,
    "test_split_used": False,
    "a8_producer": "4c9a380afa8cb437e4d928044880bfaf854d12de",
    "a8_archive_sha256": "8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d",
    "a8_prepared_sha256": "799c9c159fafe9d688662da6f083a0a2e3c60687784735512f10a36199f95b83",
    "a8_protocol_sha256": "2bc6b2d657c79d6f8d0056e885bdebbc04780bc90616d57a4ee6fe71a09585d4",
    "scientific_status": "exploratory reuse of previously exposed A8 photos; no final test",
}


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    if config != FROZEN:
        raise ValueError("A9 scientific design differs from its frozen configuration")
    return config


def select_behavior(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(entries) != 200 or len({e["base_image_id"] for e in entries}) != 200:
        raise ValueError("the original 200 distinct A8 photos are required")
    selected = []
    for label in CLASSES:
        pool = [e for e in entries if e["focal_class"] == label]
        if len(pool) != (80 if label == "lamp broken" else 60):
            raise ValueError("A8 focal allocations changed")
        selected.extend(
            sorted(pool, key=lambda e: stable_hash([STUDY, "behavior", e["base_image_id"]]))[:20]
        )
    if Counter(e["focal_class"] for e in selected) != Counter(dict.fromkeys(CLASSES, 20)):
        raise ValueError("behavior sampling failed")
    return selected


def position_sets(length: int, images: list[int], variant: str) -> tuple[list[int], list[int]]:
    if variant not in VARIANTS or length <= 17:
        raise ValueError("invalid variant or prefix")
    valid = list(range(16, length - 1))
    image_set = set(images)
    source = [i for i in valid if i in image_set] if variant.startswith("image_") else valid
    target = [length - 1] if variant.endswith("_prediction") else valid
    if (
        not source
        or not images
        or len(set(images)) != len(images)
        or min(images) < 0
        or max(images) >= length
    ):
        raise ValueError("invalid or empty image/source position set")
    return source, target


def reduce_gradient(
    source: torch.Tensor,
    target: torch.Tensor,
    positions: list[int],
    targets: list[int],
    dimensions: list[int],
) -> torch.Tensor:
    """Independent position sets: sum target cotangents, average declared source positions."""
    if source.shape != target.shape or source.ndim != 3 or source.shape[0] != 1:
        raise ValueError("matching single-prefix residuals required")
    if not positions or not targets or not dimensions or len(set(dimensions)) != len(dimensions):
        raise ValueError("nonempty unique dimensions and positions required")
    rows = []
    for i, dimension in enumerate(dimensions):
        derivative = torch.autograd.grad(
            target[0, targets, dimension].sum(), source, retain_graph=i + 1 < len(dimensions)
        )[0]
        rows.append(derivative[0, positions].double().mean(0).float().cpu())
    result = torch.stack(rows)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite positional Jacobian")
    return result
