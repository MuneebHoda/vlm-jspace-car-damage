"""Frozen A8 v2 design, leakage-aware cohort selection and image-level statistics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from .artifacts import stable_hash
from .experiments import PROMPTS, REVISION
from .reusable_report import interval

STUDY = "experiment-a8-jspace-v2-h100"
CLASSES = ("lamp broken", "dent", "scratch")
METHODS = ("svd", "ordinary", "jspace_omp", "jspace_ols")
BUDGETS = (10, 25)
CONDITIONS = (
    "clean",
    "masked",
    "sham",
    "native",
    "svd_k25",
    "ordinary_k25",
    "jspace_omp_k10",
    "jspace_omp_k25",
    "jspace_ols_k10",
    "jspace_ols_k25",
    "random_k25",
)
FROZEN: dict[str, Any] = {
    "schema_version": 2,
    "study": STUDY,
    "status": "frozen",
    "revision": REVISION,
    "source_layer": 0,
    "target_layer": 27,
    "seed": 17,
    "prompts": list(PROMPTS),
    "focal_classes": list(CLASSES),
    "budgets": list(BUDGETS),
    "methods": list(METHODS),
    "conditions": list(CONDITIONS),
    "pilot_photos_per_class": [8, 8, 8],
    "evaluation_photos_per_class": [80, 60, 60],
    "pilot_photographs": 24,
    "evaluation_photographs": 200,
    "minimum_primary_complete_photographs": 180,
    "minimum_conditional_lamp_photographs": 25,
    "maximum_screened_evaluation_photographs": 200,
    "site": "annotated_focal_region",
    "overlap_threshold": 0.01,
    "mask_fill": 128,
    "primary": "photo_mean_unscaled_relative_error_jspace_omp25_minus_jspace_ols25",
    "behavior_norm_target": "same_pair_svd25_actual_bf16_norm",
    "control_seed": 17,
    "control_rank": 25,
    "control_policy": "one_frozen_seed17_rank25_projection_basis_shared_across_photos",
    "control_rank_policy": "nominal_25; actual_method_ranks_reported_separately",
    "secondary_k10_control_limitation": "shared_norm_control_is_rank25; no_rank10_matched_claim",
    "sham_policy": "pilot_separate; evaluation_reuses_identical_passive_hook_masked_assessment",
    "pilot_assessments": 672,
    "evaluation_physical_assessments": 4000,
    "evaluation_logical_cells": 4400,
    "new_jacobian_fitting_seconds": 0,
    "new_svd_fitting": False,
    "svd_scope": "A6_lamp_training_basis; other_class_transfer_reference",
    "parity_atol": 1e-5,
    "norm_relative_tolerance": 0.001,
    "ols_residual_atom_norm2_floor": 1e-6,
    "candidate_batch_size": 1,
    "forecast_buffer": 1.25,
    "preservation_seconds": 1200,
    "execution_budget_seconds": 14400,
    "max_project_service_units": 16,
    "reserve_disk_bytes": 16 * 1024**3,
    "bootstrap_resamples": 2000,
    "bootstrap_seed": 17,
    "frozen_test_used": False,
    "train_annotation_sha256": "175052757f0c85a5fe7bf3d0f3d3b27fcfd5e2d7ed0246309f5ea1864ee9637a",
    "scientific_status": "exploratory_possible_historical_behavior_readout_and_criteria_exposure",
}


def load_config(path: Path) -> dict[str, Any]:
    import json

    value: dict[str, Any] = json.loads(path.read_text())
    if stable_hash(value) != stable_hash(FROZEN):
        raise ValueError("A8 frozen design/configuration differs")
    return value


def select_cohorts(entries: Sequence[Mapping[str, Any]], excluded: set[str]) -> dict[str, Any]:
    if any(not r["base_image_id"].startswith("train:") for r in entries):
        raise ValueError("A8 selection only accepts TRAIN photographs")
    if len({r["base_image_id"] for r in entries}) != len(entries):
        raise ValueError("duplicate photograph identity")
    blocked_hashes = {r["image_sha256"] for r in entries if r["base_image_id"] in excluded}
    candidates = [
        r
        for r in entries
        if r["base_image_id"] not in excluded
        and r["image_sha256"] not in blocked_hashes
        and r["eligible"]
    ]
    used_hashes: set[str] = set()
    result: dict[str, Any] = {}
    for stage, quotas in [("pilot", [8, 8, 8]), ("evaluation", [80, 60, 60])]:
        chosen = []
        for label, count in zip(CLASSES, quotas, strict=True):
            pool = sorted(
                (
                    r
                    for r in candidates
                    if label in r["labels"]
                    and label in r["valid_focal_masks"]
                    and (label == "lamp broken" or "lamp broken" not in r["labels"])
                ),
                key=lambda r: stable_hash([17, STUDY, stage, label, r["base_image_id"]]),
            )
            selected = []
            for row in pool:
                if row["image_sha256"] in used_hashes:
                    continue
                used_hashes.add(row["image_sha256"])
                selected.append({**row, "focal_class": label})
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise ValueError(f"insufficient eligible {label} photos for {stage}; do not shrink")
            chosen.extend(selected)
        result[stage] = chosen
    return result


def grouped(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            values[row["base_image_id"]].append(float(row[field]))
    return {key: mean(v) for key, v in values.items()}


def paired_interval(
    left: Mapping[str, float], right: Mapping[str, float], planned: int
) -> dict[str, Any]:
    ids = sorted(set(left) & set(right))
    values = [left[key] - right[key] for key in ids]
    result = interval(values)
    result.update(
        {
            "planned_photos": planned,
            "missing_photos": planned - len(ids),
            "full_cohort_estimate": len(ids) == planned,
        }
    )
    if len(ids) != planned:
        result["complete_case_mean"] = result["mean"]
        result["complete_case_ci95"] = result["ci95"]
        result["mean"] = None
        result["ci95"] = None
        result["worst_case_full_cohort_bounds"] = [
            (sum(values) - planned + len(ids)) / planned,
            (sum(values) + planned - len(ids)) / planned,
        ]
    return result


def wilson(success: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if not 0 <= success <= total:
        raise ValueError("invalid binomial counts")
    if not total:
        return None
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0, center - half), min(1, center + half)]


def precision_plan() -> dict[str, Any]:
    return {
        "independent_unit": "original_photo_or_exact_byte_duplicate_group",
        "binomial_worst_case_ci95_width": {
            str(n): (wilson(n // 2, n) or [0, 0])[1] - (wilson(n // 2, n) or [0, 0])[0]
            for n in [8, 24, 25, 60, 80, 100, 200]
        },
        "paired_binary_halfwidth_at_discordance_0_2": {
            str(n): 1.96 * math.sqrt(0.2 / n) for n in [25, 60, 80, 200]
        },
        "interpretation": (
            "planning approximations, not promised power; 200 geometric pairs, "
            "only 80 lamp photos; conditional omission N is observed separately"
        ),
    }
