"""A7 frozen rank-one broadcast operators; evaluation donors/labels are not inputs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .artifacts import sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import bf16_source, random_basis, reusable_source
from .data.cardd import CardDImage
from .experiments import PROMPTS, REVISION
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import PreparedQwenInput
from .models.restoration import RestorationSite

STUDY = "experiment-a7-donor-independent-v1-h100"
CONDITIONS = ("baseline", "sham", "prototype", "random_1", "random_2", "random_3")
FROZEN: dict[str, Any] = {
    "schema_version": 1,
    "study": STUDY,
    "revision": REVISION,
    "seed": 17,
    "layer": 0,
    "site": "all_prepared_image_tokens",
    "prototype_k": 25,
    "intended_broadcast_rank": 1,
    "control_seeds": [1, 2, 3],
    "prompts": list(PROMPTS),
    "positive_photographs": 8,
    "negative_photographs": 8,
    "conditions": list(CONDITIONS),
    "scientific_cells": 192,
    "engineering_cells": 18,
    "parity_atol": 1e-5,
    "norm_relative_tolerance": 0.001,
    "candidate_batch_size": 1,
    "test_split_used": False,
    "forecast_floor_seconds_per_cell": 5.0,
    "forecast_buffer": 1.25,
    "execution_budget_seconds": 14400,
    "reserve_disk_bytes": 2147483648,
    "bootstrap_resamples": 2000,
    "prototype_sha256": "ac0edb6fae97f40ed82a5862971b802c1c1f4101374fcc50dce16ae2fd6cb625",
    "prototype_direction_sha256": (
        "fb42401c1e09672f9942fce5a028947c7ffe36161c71377a42bae14d99121c80"
    ),
    "training_norm_per_token": 64.28855495523112,
    "exposure_content_sha256": "7f41fd03a689eeafe70b3e3832d10c063b1a7a624e61f0dfa0fbdec4890edeb5",
    "train_annotation_sha256": "175052757f0c85a5fe7bf3d0f3d3b27fcfd5e2d7ed0246309f5ea1864ee9637a",
    "primary": "lamp_positive_photo_mean_prototype_minus_mean_of_three_random_controls",
}


def load_config(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    if stable_hash(value) != stable_hash(FROZEN):
        raise ValueError("A7 design, seeds, magnitudes, endpoints and tolerances are frozen")
    return value


def validate_prototype(value: Mapping[str, Any]) -> None:
    fixed = {
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": REVISION,
        "processor_revision": REVISION,
        "source_layer": 0,
        "k": 25,
        "spatial_policy": "all_image_no_annotation_at_inference",
        "direction_source": "training_only_mean_delta_projected_svd",
        "deployment_validated": False,
    }
    if any(value.get(k) != v for k, v in fixed.items()):
        raise ValueError("prototype model, source, rank-space or fitting policy differs")
    v = value.get("direction")
    images = value.get("training_images", [])
    magnitude = value.get("training_norm_per_token", 0)
    if (
        not isinstance(v, Tensor)
        or v.shape != (3584,)
        or not v.is_floating_point()
        or not bool(torch.isfinite(v).all())
        or not float(v.norm())
        or tensor_material_sha256(v) != value.get("direction_sha256")
        or not math.isfinite(magnitude)
        or magnitude <= 0
        or len(images) != 16
        or len(set(images)) != 16
        or any(not isinstance(i, str) or not i.startswith("train:") for i in images)
    ):
        raise ValueError("invalid frozen training prototype")


def load_prototype(path: Path) -> dict[str, Any]:
    if sha256_file(path) != FROZEN["prototype_sha256"]:
        raise ValueError("frozen prototype file changed")
    value: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    validate_prototype(value)
    if (
        value["direction_sha256"] != FROZEN["prototype_direction_sha256"]
        or value["training_norm_per_token"] != FROZEN["training_norm_per_token"]
    ):
        raise ValueError("frozen direction or training magnitude differs")
    return value


def controls() -> dict[str, Tensor]:
    return {f"random_{s}": random_basis(3584, 1, s)[0] for s in FROZEN["control_seeds"]}


def application(
    baseline_state: Tensor,
    prepared: PreparedQwenInput,
    *,
    prototype: Mapping[str, Any],
    evaluation_image: str,
    control_direction: Tensor | None = None,
    norm_target: float | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    validate_prototype(prototype)
    if (
        not evaluation_image.startswith("train:")
        or evaluation_image in prototype["training_images"]
    ):
        raise ValueError("evaluation photograph must be disjoint training data")
    site = RestorationSite.from_prepared(prepared, 0, "image")
    if baseline_state.shape != (site.prefix_length, 3584):
        raise ValueError("baseline prefix width/length differs")
    if control_direction is None:
        if norm_target is not None:
            raise ValueError("prototype magnitude cannot be supplied by evaluation")
        source, measured = reusable_source(
            baseline_state, prepared, prototype=prototype, evaluation_image=evaluation_image
        )
    else:
        if (
            control_direction.shape != (3584,)
            or not bool(torch.isfinite(control_direction).all())
            or not torch.isclose(
                control_direction.double().norm(),
                torch.tensor(1.0, dtype=torch.float64),
                atol=1e-12,
                rtol=0,
            )
            or norm_target is None
            or not math.isfinite(norm_target)
            or norm_target < 0
        ):
            raise ValueError("unit frozen control and prototype's actual norm required")
        edit = control_direction.double().expand(len(site.positions), -1)
        source, measured = bf16_source(
            baseline_state, site.positions, edit, norm_target=norm_target
        )
    return source, {
        **measured,
        "intended_broadcast_rank": 1,
        "actual_bf16_rank": int(
            torch.linalg.matrix_rank(
                source[list(site.positions)].double()
                - baseline_state[list(site.positions)].double(),
                rtol=1e-6,
            )
        ),
    }


def verify_traces(row: Mapping[str, Any], norm: float) -> int:
    site = row["site"]
    if site["layer"] != 0 or site["scope"] != "image" or not math.isfinite(norm) or norm < 0:
        raise ValueError("source layer/scope/norm differs")
    collection = [
        row["prefill_trace"],
        row["generation"]["trace"],
        *(s["trace"] for s in row["scores"].values()),
    ]
    count = 0
    for trace in collection:
        calls = trace["calls"]
        if (
            trace["max_state_error"] != 0
            or trace["max_unselected_error"] != 0
            or trace["verified_calls"] != len(calls)
            or not calls
        ):
            raise ValueError("missing/failed native or protected-coordinate verification")
        for call in calls:
            if (
                call["layer"] != 0
                or call["positions"] != list(site["positions"])
                or call["sequence_length"] < site["prefix_length"]
                or call["generated_positions_checked"]
                != call["sequence_length"] - site["prefix_length"]
                or call["unselected_max_state_error"] != 0
                or call["dtype"] != "torch.bfloat16"
                or len(call["actual_edit_norms"]) != 1
            ):
                raise ValueError("wrong layer/image scope/generated-position protection")
            if any(
                not math.isfinite(n) or abs(n - norm) > 0.001 * norm + 1e-5
                for n in call["actual_edit_norms"]
            ):
                raise ValueError("actual per-forward norm differs from frozen BF16 edit")
        count += len(calls)
    return count


def select_cohort(images: Sequence[CardDImage], excluded: set[str]) -> list[CardDImage]:
    if any(a.split != "train" for a in images) or any(not x.startswith("train:") for x in excluded):
        raise ValueError("A7 only accepts training annotations/exposures")
    chosen = []
    for positive in (True, False):
        candidates = sorted(
            (
                a
                for a in images
                if a.eligible
                and a.identity not in excluded
                and ("lamp broken" in a.labels) == positive
            ),
            key=lambda a: stable_hash([17, STUDY, a.identity]),
        )
        if len(candidates) < 8:
            raise ValueError("insufficient unexposed training photographs; do not replace/relax")
        chosen.extend(candidates[:8])
    if len({a.identity for a in chosen}) != 16:
        raise ValueError("cohort is not image-disjoint")
    return chosen


def forecast(seconds_per_cell: float = 5.0) -> dict[str, Any]:
    if not math.isfinite(seconds_per_cell) or seconds_per_cell <= 0:
        raise ValueError("positive measured rate required")
    rate = max(5.0, seconds_per_cell)
    return {
        "scientific_cells": 192,
        "engineering_cells": 18,
        "seconds_per_cell": rate,
        "buffered_assessment_seconds": 210 * rate * 1.25,
        "setup_allowance_seconds": 600,
        "preservation_allowance_seconds": 900,
        "total_planning_seconds": 210 * rate * 1.25 + 1500,
        "measured_a7_gpu_runtime": False,
    }
