"""A11 frozen spatial supports and A7-strength donor-independent BF16 edits.

Geometry consumes annotations, never answers or activation-derived directions.
Private geometry/source records belong on approved execution storage, not in Git.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor

from .artifacts import stable_hash
from .compact import bf16_source
from .data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage
from .experiments import PROMPTS
from .followup_regions import annotation_masks
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import PreparedQwenInput
from .models.restoration import prefix_token_groups
from .models.spatial import OVERLAP, map_regions, mask_fractions, region_site, select_controls
from .reusable import FROZEN as A7_FROZEN
from .reusable import application as a7_application
from .reusable import controls, validate_prototype

STUDY = "experiment-a11-spatial-selectivity-v1"
STUDY_V2 = "experiment-a11-spatial-selectivity-v2"
EXACT_DIRECTIONS_FORMAT = "material-sha256-v1"
CONDITIONS = (
    "baseline",
    "sham",
    "all_image_prototype",
    "target_region_prototype",
    "wrong_region_prototype",
    "target_region_random",
)
FROZEN: dict[str, Any] = {
    **A7_FROZEN,
    "study": STUDY,
    "site": "annotation_guided_merged_image_token_supports",
    "conditions": list(CONDITIONS),
    "control_seeds": [1],
    "engineering_cells": 36,
    "execution_budget_seconds": 3600,
    "max_hours": 1,
    "max_project_service_units": 4,
    "primary": "positive_photo_mean_target_minus_equal_area_wrong_lamp_reporting",
    "a7_prepared_manifest_sha256": (
        "a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8"
    ),
    "overlap_threshold": OVERLAP,
    "negative_pairing": "frozen_cohort_stratum_order",
    "negative_shape": "unchanged_integer_offsets_from_positive_minimum_row_column",
    "negative_site_a": "minimum_annotation_overlap_then_seeded_hash",
    "wrong_region": "exact_shape_disjoint_translation_minimum_annotation_overlap_seeded_tie",
    "annotation_overlapping_controls": "retain_and_flag",
    "random_norm_target": "achieved_target_prototype_bf16_norm",
    "inference_dependent_selection": False,
    "exploratory": True,
}
FROZEN_V2 = {
    **FROZEN,
    "schema_version": 2,
    "study": STUDY_V2,
    "negative_pairing": "retain_feasible_a7_pairs_then_maximize_original_partners",
    "cohort_selection": "seeded_train_geometry_only_both_prompts",
}


def load_config(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    if stable_hash(value) not in (stable_hash(FROZEN), stable_hash(FROZEN_V2)):
        raise ValueError("A11 design, geometry, endpoints, seeds and tolerances are frozen")
    return value


def cohort_pairs(cohort: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Pair negative/positive entries by original A7 order without reselection."""
    entries = list(cohort["photographs"] if isinstance(cohort, Mapping) else cohort)
    if (
        len(entries) != 16
        or len({r["base_image_id"] for r in entries}) != 16
        or len({r["image_sha256"] for r in entries}) != 16
        or any(not r["base_image_id"].startswith("train:") for r in entries)
        or any(r["stratum"] not in ("positive", "negative") for r in entries)
        or any(("lamp broken" in r["labels"]) != (r["stratum"] == "positive") for r in entries)
    ):
        raise ValueError("A11 requires the unchanged unique 16-photo A7 TRAIN cohort")
    positives = [r["base_image_id"] for r in entries if r["stratum"] == "positive"]
    negatives = [r["base_image_id"] for r in entries if r["stratum"] == "negative"]
    if len(positives) != 8 or len(negatives) != 8:
        raise ValueError("A11 requires eight photos in each frozen stratum")
    return dict(zip(negatives, positives, strict=True))


def _grid(mapping: Mapping[str, Any]) -> tuple[int, int, list[int]]:
    if mapping.get("verified") is not True:
        raise ValueError("A11 requires verified A5 processor geometry")
    rows, cols = mapping["merged_grid_rc"]
    positions = list(mapping["image_positions"])
    if (
        type(rows) is not int
        or type(cols) is not int
        or min(rows, cols) < 1
        or len(positions) != rows * cols
        or positions != sorted(set(positions))
        or any(type(p) is not int or p < 0 for p in positions)
    ):
        raise ValueError("invalid verified merged grid/image positions")
    for key in ("target_overlap_fractions", "damage_overlap_fractions"):
        values = mapping[key]
        if len(values) != len(positions) or any(
            not math.isfinite(v) or not 0 <= v <= 1 for v in values
        ):
            raise ValueError("invalid spatial overlap fractions")
    return rows, cols, positions


def spatial_supports(
    mapping: Mapping[str, Any],
    *,
    stratum: str,
    identity: str,
    paired_positive: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze exact token areas from verified geometry, without any model outputs.

    Negative shape transfer preserves integer cell offsets, not normalized image
    coordinates. An oversized/unplaceable footprint is explicitly unavailable.
    """
    rows, cols, image_positions = _grid(mapping)
    if stratum not in ("positive", "negative"):
        raise ValueError("spatial stratum must be positive or negative")
    fractions = list(mapping["target_overlap_fractions"])
    damage = list(mapping["damage_overlap_fractions"])
    reason = "no_token_reaches_frozen_one_percent_overlap"
    paired_identity = None
    site_a_translation = None
    if stratum == "negative":
        if paired_positive is None or paired_positive.get("stratum") != "positive":
            raise ValueError("negative geometry requires its frozen paired positive support")
        paired_identity = paired_positive["base_image_id"]
        p_rows, p_cols, p_positions = _grid(paired_positive)
        del p_rows, p_positions
        indices = list(paired_positive["target_grid_indices"])
        if indices != sorted(set(indices)) or any(
            type(i) is not int or not 0 <= i < math.prod(paired_positive["merged_grid_rc"])
            for i in indices
        ):
            raise ValueError("invalid paired positive footprint")
        fractions = [0.0] * len(image_positions)
        reason = "paired_positive_has_no_target_footprint"
        if indices:
            coords = [divmod(i, p_cols) for i in indices]
            min_r, min_c = min(r for r, _ in coords), min(c for _, c in coords)
            negative_offsets = [(r - min_r, c - min_c) for r, c in coords]
            height = max(r for r, _ in negative_offsets) + 1
            width = max(c for _, c in negative_offsets) + 1
            choices = []
            for dr in range(rows - height + 1):
                for dc in range(cols - width + 1):
                    selected = sorted((r + dr) * cols + c + dc for r, c in negative_offsets)
                    tie = stable_hash([17, "a11-negative-site-a", identity, dr, dc])
                    choices.append((sum(damage[i] for i in selected), tie, dr, dc))
            reason = "paired_positive_footprint_does_not_fit_negative_grid"
            if choices:
                _, _, dr, dc = min(choices)
                selected = sorted((r + dr) * cols + c + dc for r, c in negative_offsets)
                for index in selected:
                    fractions[index] = 1.0
                site_a_translation = [dr, dc]
    chosen = select_controls(
        image_positions, rows, cols, fractions, damage, identity=identity, seed=17
    )
    target = chosen["positions"]["lamp_region"]
    wrong = chosen["positions"]["spatial_control"]
    indices_by_position = {p: i for i, p in enumerate(image_positions)}
    target_indices = [indices_by_position[p] for p in target]
    wrong_indices = [indices_by_position[p] for p in wrong]
    coords = [divmod(i, cols) for i in target_indices]
    offsets = (
        [[r - min(x for x, _ in coords), c - min(y for _, y in coords)] for r, c in coords]
        if coords
        else []
    )
    positions = {
        "baseline": [],
        "sham": image_positions,
        "all_image_prototype": image_positions,
        "target_region_prototype": target,
        "wrong_region_prototype": wrong,
        "target_region_random": target,
    }
    unavailable = {}
    if not target:
        unavailable.update({c: reason for c in ("target_region_prototype", "target_region_random")})
    if not wrong:
        unavailable["wrong_region_prototype"] = (
            "no_disjoint_in_bounds_shape_translation" if target else reason
        )
    class_fractions = mapping.get("annotation_overlap_fractions", {})
    for values in class_fractions.values():
        if len(values) != len(image_positions) or any(
            not math.isfinite(v) or not 0 <= v <= 1 for v in values
        ):
            raise ValueError("invalid per-class annotation overlap")
    overlaps = {}
    annotation_negative = {}
    for condition, support in positions.items():
        selected = [indices_by_position[p] for p in support]
        overlaps[condition] = {
            **{
                label: sum(values[i] for i in selected) for label, values in class_fractions.items()
            },
            "all_damage": sum(damage[i] for i in selected),
        }
        annotation_negative[condition] = bool(selected) and all(
            damage[i] <= 1e-12 for i in selected
        )
    result = {
        **mapping,
        "stratum": stratum,
        "selection_identity": identity,
        "paired_positive_base_image_id": paired_identity,
        "negative_site_a_translation_rc": site_a_translation,
        "negative_site_a_tie_prefix": [17, "a11-negative-site-a", identity],
        "target_grid_indices": target_indices,
        "wrong_grid_indices": wrong_indices,
        "target_footprint_offsets_rc": offsets,
        "positions": positions,
        "unavailable": unavailable,
        "condition_status": {
            c: "unavailable" if c in unavailable else "available" for c in CONDITIONS
        },
        "control_translation_rc": chosen["control_translation_rc"],
        "support_annotation_negative": annotation_negative,
        "wrong_region_annotation_negative": annotation_negative["wrong_region_prototype"],
        "overlap_by_condition": overlaps,
        "support_policy": (
            "exact integer-cell footprint; annotation-only deterministic translations"
        ),
        "frozen_without_outputs": True,
    }
    result["selection_sha256"] = stable_hash(result)
    return result


def annotation_mapping(
    annotation: CardDImage,
    prepared: PreparedQwenInput,
    processor: Any,
    image: Image.Image,
    *,
    image_sha256: str,
) -> dict[str, Any]:
    """Rasterize TRAIN annotations and verify actual A5 processor/token alignment."""
    if annotation.split != "train" or not annotation.eligible or not annotation.labels:
        raise ValueError("A11 geometry requires eligible TRAIN annotations only")
    if image.size != (annotation.width, annotation.height):
        raise ValueError("annotation dimensions disagree with original photograph")
    if (
        not image_sha256
        or len(image_sha256) != 64
        or any(char not in "0123456789abcdef" for char in image_sha256)
    ):
        raise ValueError("original image SHA256 required for frozen geometry")
    positive = "lamp broken" in annotation.labels
    target, all_damage, metadata = annotation_masks(
        annotation, "lamp broken" if positive else annotation.labels[0]
    )
    if not positive:
        target = Image.new("L", target.size, 0)
        metadata = {
            "base_image_id": annotation.identity,
            "focal_class": None,
            "target_is_prespecified_control": True,
            "rasterization": metadata["rasterization"],
            "all_damage_mask_sha256": metadata["all_damage_mask_sha256"],
            "all_damage_mask_area_pixels": metadata["all_damage_mask_area_pixels"],
            "original_size": metadata["original_size"],
        }
    mapped = map_regions(
        processor, prepared, image, target, all_damage, identity=image_sha256, seed=17
    )
    rows, cols = mapped["merged_grid_rc"]
    class_fractions = {}
    for label in EXPECTED_DAMAGE_CLASSES:
        if label in annotation.labels:
            mask, _, _ = annotation_masks(annotation, label)
            class_fractions[label] = mask_fractions(mask, rows, cols)
        else:
            class_fractions[label] = [0.0] * (rows * cols)
    mapped.update(
        base_image_id=annotation.identity,
        image_sha256=image_sha256,
        annotation_overlap_fractions=class_fractions,
        annotation_geometry=metadata,
    )
    return mapped


def annotation_geometry(
    annotation: CardDImage,
    prepared: PreparedQwenInput,
    processor: Any,
    image: Image.Image,
    *,
    image_sha256: str,
    paired_positive_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return spatial_supports(
        annotation_mapping(annotation, prepared, processor, image, image_sha256=image_sha256),
        stratum="positive" if "lamp broken" in annotation.labels else "negative",
        identity=image_sha256,
        paired_positive=paired_positive_support,
    )


def application(
    baseline_state: Tensor,
    prepared: PreparedQwenInput,
    *,
    prototype: Mapping[str, Any],
    evaluation_image: str,
    condition: str,
    positions: Sequence[int] | None = None,
    norm_target: float | None = None,
    geometry: Mapping[str, Any] | None = None,
    record_direction: Callable[[Tensor, str], None] | None = None,
    random_direction: Tensor | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Apply frozen A7 direction/strength to one immutable image-token support."""
    if condition not in CONDITIONS:
        raise ValueError("unknown frozen A11 condition")
    validate_prototype(prototype)
    if (
        not evaluation_image.startswith("train:")
        or evaluation_image in prototype["training_images"]
    ):
        raise ValueError("A11 evaluation must be disjoint TRAIN data")
    all_positions = list(prefix_token_groups(prepared)["image"])
    if (
        baseline_state.dtype != torch.bfloat16
        or baseline_state.shape != (prepared.model_inputs["input_ids"].shape[1], 3584)
        or not bool(torch.isfinite(baseline_state).all())
    ):
        raise ValueError("finite native BF16 original-prefix baseline state required")
    if geometry is not None:
        if (
            geometry.get("verified") is not True
            or list(geometry["image_positions"]) != all_positions
        ):
            raise ValueError("frozen geometry differs from prepared original image positions")
        if geometry.get("base_image_id") != evaluation_image:
            raise ValueError("frozen geometry belongs to another photograph")
        if condition in geometry["unavailable"]:
            raise ValueError(f"unavailable A11 support: {geometry['unavailable'][condition]}")
        frozen_positions = list(geometry["positions"][condition])
        if positions is not None and list(positions) != frozen_positions:
            raise ValueError("application differs from frozen spatial support")
        positions = frozen_positions
    if condition in ("baseline", "sham", "all_image_prototype"):
        selected = [] if condition == "baseline" else all_positions
        if positions is not None and list(positions) != selected:
            raise ValueError("reference support differs from A7 all-image path")
    else:
        if positions is None:
            raise ValueError("localized condition requires frozen image-token support")
        selected = list(region_site(prepared, positions).positions)
    if condition != "target_region_random" and norm_target is not None:
        raise ValueError("prototype magnitude cannot be supplied by evaluation")
    direction: Tensor = prototype["direction"]
    direction_norm = 0.0
    applied: dict[str, Any]
    if condition in ("baseline", "sham"):
        source = baseline_state.cpu().clone()
        applied = {
            "applied_bf16_edit_norm": 0.0,
            "changed_token_positions": 0,
            "bf16_rounding_l2": 0.0,
            "scale": 0.0,
            "norm_target": 0.0,
            "norm_relative_error": 0.0,
            "norm_match_valid": True,
            "source_sha256": tensor_material_sha256(source),
            "intended_broadcast_rank": 0,
            "actual_bf16_rank": 0,
        }
    elif condition == "all_image_prototype":
        source, applied = a7_application(
            baseline_state, prepared, prototype=prototype, evaluation_image=evaluation_image
        )
        direction_norm = float(direction.double().norm())
    else:
        if condition == "target_region_random":
            if norm_target is None or not math.isfinite(norm_target) or norm_target <= 0:
                raise ValueError("random arm requires positive achieved target-prototype norm")
            direction = controls()["random_1"] if random_direction is None else random_direction
        else:
            norm_target = prototype["training_norm_per_token"] * math.sqrt(len(selected))
        direction_norm = float(direction.double().norm())
        source, applied = bf16_source(
            baseline_state,
            selected,
            direction.double().expand(len(selected), -1),
            norm_target=norm_target,
        )
        applied.update(
            intended_broadcast_rank=1,
            actual_bf16_rank=int(
                torch.linalg.matrix_rank(
                    source[selected].double() - baseline_state.cpu()[selected].double(), rtol=1e-6
                )
            ),
        )
    selected_set = set(selected)
    outside = [i for i in range(len(source)) if i not in selected_set]
    if not torch.equal(source[outside], baseline_state.cpu()[outside]):
        raise ValueError("A11 source changed unselected prefix coordinates")
    direction_sha256 = prototype["direction_sha256"]
    if condition not in ("baseline", "sham"):
        direction_sha256 = tensor_material_sha256(direction)
        if record_direction is not None:
            record_direction(direction, direction_sha256)
    return source, {
        **applied,
        "condition": condition,
        "token_count": len(selected),
        "support_token_count": len(selected),
        "requested_norm": applied["norm_target"],
        "direction_norm": direction_norm,
        "pre_rounding_scaled_edit_norm": abs(applied["scale"])
        * direction_norm
        * math.sqrt(len(selected)),
        "baseline_state_sha256": tensor_material_sha256(baseline_state),
        "support_annotation_negative": geometry["support_annotation_negative"][condition]
        if geometry is not None
        else None,
        "wrong_region_annotation_negative": geometry["wrong_region_annotation_negative"]
        if geometry is not None
        else None,
        "spatial_policy": applied.get("spatial_policy", "a11_frozen_annotation_guided_support"),
        "a11_support_policy": "a11_frozen_annotation_guided_support",
        "source_layer": 0,
        "direction_source": prototype["direction_source"],
        "direction_sha256": direction_sha256,
        "random_control_seed": 1 if condition == "target_region_random" else None,
    }


def inventory(cohort: Mapping[str, Any]) -> list[dict[str, str]]:
    """All planned scientific cells, independently of support/output availability."""
    cohort_pairs(cohort)
    return [
        {"base_image_id": entry["base_image_id"], "prompt_id": prompt, "condition": condition}
        for entry in cohort["photographs"]
        for prompt in PROMPTS
        for condition in CONDITIONS
    ]
