from __future__ import annotations

import pytest

from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.followup_report import (
    holm_adjust,
    paired_bootstrap,
    region_analysis,
    restoration_analysis,
)


def row(image: int, prompt: str, condition: str, score: float) -> dict:
    return {
        "base_image_id": f"validation:{image}",
        "prompt_id": prompt,
        "condition": condition,
        "split": "validation",
        "cache": False,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "focal_class": "lamp broken",
        "status": "completed",
        "parse_success": True,
        "predicted_labels": ["lamp broken"],
        "prepared_input_sha256": "same_input",
        "continuations": {
            label: {"log_likelihood": score}
            for label in ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
        },
    }


def test_bootstrap_and_holm_keep_frozen_family_in_partial_results() -> None:
    result = paired_bootstrap([2, 4])
    assert result["mean"] == 3
    assert result["ci95"] == [2, 4]
    assert result["n_images"] == 2
    assert holm_adjust([0.01, None, 0.04, 0.03]) == [0.04, None, 0.09, 0.09]


def test_region_primary_requires_all_fills_and_prompts_per_image() -> None:
    rows = [
        row(image, prompt, condition, score)
        for image in (1, 2)
        for prompt in ("closed_v1", "closed_v2")
        for condition, score in (
            ("clean", 0),
            ("target_gray", -5),
            ("target_mean", -3),
            ("control_gray", -1),
            ("control_mean", -1),
        )
    ]
    result = region_analysis(rows, 2)
    assert result["primary"]["mean"] == -3
    assert result["primary"]["n_images"] == 2
    rows.pop()
    assert region_analysis(rows, 2)["primary"]["n_images"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        region_analysis(rows + [rows[0]], 2)


def test_restoration_averages_seeds_before_images_and_retains_norm_exclusions() -> None:
    rows = [
        row(image, prompt, condition, score)
        for image in (1, 2)
        for prompt in ("closed_v1", "closed_v2")
        for condition, score in (
            ("clean", 0),
            ("corrupted", 0),
            ("jspace", 4),
            ("ordinary", 2),
            ("remainder", 1),
            ("random_101", 1),
            ("random_202", 3),
            ("random_303", 5),
        )
    ]
    result = restoration_analysis(rows, 2)
    assert result["primary"]["jspace_minus_random_mean"]["mean"] == 1
    assert result["primary"]["jspace_minus_random_mean"]["n_images"] == 2
    for item in rows:
        if item["base_image_id"] == "validation:2" and item["condition"] == "jspace":
            item["norm_matching_eligible"] = False
    result = restoration_analysis(rows, 2)
    assert result["primary"]["jspace_minus_random_mean"]["n_images"] == 1
    assert result["cell_counts"]["jspace"]["norm_excluded_cells"] == 2
