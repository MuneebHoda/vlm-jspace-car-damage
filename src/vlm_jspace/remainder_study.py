"""Frozen, bounded block-0 component-versus-remainder comparison; no fitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STUDY = "experiment-a10-remainder-v1"
NEW_CONDITIONS = ("natural_j", "natural_remainder", "matched_remainder", "matched_full")
REUSED_CONDITIONS = ("jspace_ols_k25", "svd_k25", "ordinary_k25", "random_k25")
FROZEN: dict[str, Any] = {
    "study": STUDY,
    "schema_version": 1,
    "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "source_layer": 0,
    "target_layer": 27,
    "width": 3584,
    "k": 25,
    "component": "original_a8_jspace_ols_k25_unscaled",
    "remainder": "clean_minus_masked_minus_unscaled_component",
    "site": "saved_a8_annotation_overlapping_image_positions",
    "prompts": ["closed_v1", "closed_v2"],
    "pilot_photographs": 24,
    "evaluation_photographs": 200,
    "new_conditions": list(NEW_CONDITIONS),
    "reused_conditions": list(REUSED_CONDITIONS),
    "reference_replay": ["clean", "masked", "native"],
    "pilot_identity_controls": ["sham", "zero"],
    "max_physical_assessments": 3232,
    "norm_target": "same_pair_a8_svd25_actual_bf16_norm",
    "norm_relative_tolerance": 0.001,
    "parity_atol": 1e-5,
    "decomposition_identity_atol": 1e-12,
    "decomposition_identity_rtol": 1e-12,
    "primary": "all_photo_matched_j_minus_matched_remainder_focal_reporting",
    "bootstrap_resamples": 2000,
    "bootstrap_seed": 17,
    "minimum_primary_complete_photographs": 200,
    "new_dictionary_fitting": False,
    "test_split_used": False,
    "mask_fill": 128,
    "reserve_disk_bytes": 17179869184,
    "a8_producer": "4c9a380afa8cb437e4d928044880bfaf854d12de",
    "a8_archive_sha256": "8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d",
    "a8_prepared_sha256": "799c9c159fafe9d688662da6f083a0a2e3c60687784735512f10a36199f95b83",
    "a8_protocol_sha256": "2bc6b2d657c79d6f8d0056e885bdebbc04780bc90616d57a4ee6fe71a09585d4",
    "train_annotation_sha256": "175052757f0c85a5fe7bf3d0f3d3b27fcfd5e2d7ed0246309f5ea1864ee9637a",
}


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    if config != FROZEN:
        raise ValueError("A10 comparison, cohort, parent lineage and workload are frozen")
    return config


def planned_assessments() -> int:
    return (24 + 200) * 2 * (3 + len(NEW_CONDITIONS)) + 24 * 2 * 2
