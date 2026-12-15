from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from vlm_jspace.artifacts import sha256_file, stable_hash
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.followup_report import (
    holm_adjust,
    paired_bootstrap,
    region_analysis,
    restoration_analysis,
    training_qa_summary,
    validate_report_sources,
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
            ("full_clean_state", 0),
            ("jspace", 4),
            ("ordinary", 2),
            ("remainder", 1),
            ("wrong_image", 1),
            ("random_101", 1),
            ("random_202", 3),
            ("random_303", 5),
        )
    ]
    result = restoration_analysis(rows, 2)
    assert result["primary"]["jspace_minus_random_mean"]["mean"] == 1
    assert result["primary"]["jspace_minus_random_mean"]["n_images"] == 2
    assert result["arms"]["full_clean_state"]["privileged_reference"] is True
    assert result["arms"]["wrong_image"]["privileged_reference"] is False
    assert result["arms"]["wrong_image"]["privileged_wrong_image_donor"] is True
    assert result["arms"]["jspace"]["privileged_wrong_image_donor"] is False
    assert "only the uncapped full_clean_state comparator" in result["reference_provenance"]
    assert "components and matched norm calibration" in result["reference_provenance"]
    assert "privileged training donor" in result["reference_provenance"]
    for item in rows:
        if item["base_image_id"] == "validation:2" and item["condition"] == "jspace":
            item["norm_matching_eligible"] = False
    result = restoration_analysis(rows, 2)
    assert result["primary"]["jspace_minus_random_mean"]["n_images"] == 1
    assert result["cell_counts"]["jspace"]["norm_excluded_cells"] == 2


def test_region_geometry_counts_images_once_and_distinguishes_incomplete_pairs() -> None:
    conditions = (
        "clean",
        "target_gray",
        "target_mean",
        "control_gray",
        "control_mean",
        "brightness",
        "blur",
    )
    rows = [
        row(image, prompt, condition, 0)
        for image in (1, 2)
        for prompt in ("closed_v1", "closed_v2")
        for condition in conditions
    ]
    for item in rows:
        if item["base_image_id"] == "validation:2" and item["condition"].startswith("control"):
            item["status"] = "ineligible"
    rows.extend(row(3, "closed_v1", condition, 0) for condition in conditions)
    rows.append(row(3, "closed_v2", "clean", 0))
    metadata = [
        {
            "base_image_id": f"validation:{image}",
            "focal_class": "lamp broken",
            "control_matched": matched,
            "target_mask_fraction": fraction,
            "target_mask_area_pixels": 10,
            "control_mask_area_pixels": 10,
            "control_annotation_overlap_pixels": 0,
        }
        for image, matched, fraction in ((1, True, 0.1), (2, False, 0.6), (3, True, 0.2))
    ]
    result = region_analysis(rows, 4, metadata)
    geometry = result["mask_geometry"]
    assert geometry["recorded_images"] == 3 and geometry["missing_metadata_images"] == 1
    assert geometry["matched"]["n_images"] == 2 and geometry["unmatched"]["n_images"] == 1
    assert geometry["matched"]["target_mask_fraction"]["mean"] == pytest.approx(0.15)
    assert geometry["matched"]["target_mask_fraction"]["median"] == pytest.approx(0.15)
    assert geometry["matched"]["target_mask_fraction"]["min"] == 0.1
    assert geometry["matched"]["target_mask_fraction"]["max"] == 0.2
    assert geometry["unmatched"]["target_mask_fraction"]["mean"] == 0.6
    assert geometry["matched"]["focal_class_counts"] == {"lamp broken": 2}
    assert result["pair_counts"] == {
        "planned_image_prompt_pairs": 8,
        "recorded_image_prompt_pairs": 6,
        "all_seven_recorded_image_prompt_pairs": 5,
        "all_seven_eligible_image_prompt_pairs": 3,
        "primary_fills_eligible_image_prompt_pairs": 3,
        "primary_complete_base_images": 1,
        "primary_incomplete_or_ineligible_base_images": 3,
    }
    assert result["primary"]["n_images"] == 1
    with pytest.raises(ValueError, match="distinct validation"):
        region_analysis(rows, 4, [*metadata, metadata[0]])
    with pytest.raises(ValueError, match="changed area"):
        region_analysis(rows, 4, [{**metadata[0], "control_mask_area_pixels": 9}])


def test_training_qa_batch_difference_aggregate_keeps_signed_and_absolute_sensitivity() -> None:
    checks = [
        {
            "base_image_id": "train:1",
            "status": "passed",
            "no_op_parity": True,
            "zero_parity": True,
            "random_all_forwards_eligible": True,
            "full_clean_state_max_error": 0,
            "batch7_minus_batch1_log_likelihood": {"dent": -0.3, "scratch": 0.1},
        }
    ]
    qa = {
        "status": "passed",
        "model_revision": PINNED_QWEN_7B.model_revision,
        "test_split_used": False,
        "validation_split_used": False,
        "checks": checks,
    }
    result = training_qa_summary(qa)
    assert result["passed_image_prompt_pairs"] == 1 and result["full_clean_state_max_error"] == 0
    changes = result["batch7_minus_batch1_candidate_log_likelihood"]
    assert changes["signed"]["mean"] == pytest.approx(-0.1)
    assert changes["absolute"]["mean"] == pytest.approx(0.2)
    assert changes["absolute"]["max"] == 0.3
    assert "base_image_id" not in str(result)
    with pytest.raises(ValueError, match="forbids validation and test"):
        training_qa_summary({**qa, "checks": [{**checks[0], "base_image_id": "test:1"}]})


@pytest.mark.parametrize("stage", ["regions", "restoration"])
def test_report_rejects_different_protocol_even_for_identical_image_cohorts(
    tmp_path: Path, stage: str
) -> None:
    args = argparse.Namespace(config=tmp_path / "config.json")
    args.config.write_text('{"study":"frozen"}')
    protocol = {
        "cohorts": {"region": {"image_ids": ["validation:1"]}},
        "control_fill": "gray",
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    for name in ("probes", "sparse", "regions", "restoration"):
        directory = tmp_path / name
        directory.mkdir()
        setattr(args, name, directory)
        manifest = {"status": "running", "model_revision": PINNED_QWEN_7B.model_revision}
        if name == "probes":
            source = {"model_revision": PINNED_QWEN_7B.model_revision, "max_iter": 400}
            source["protocol_sha256"] = stable_hash(source)
            (directory / "protocol.json").write_text(json.dumps(source))
            manifest["protocol_sha256"] = source["protocol_sha256"]
        elif name == "sparse":
            manifest["config"] = {"test_split_used": False}
            manifest["config_hash"] = stable_hash(manifest["config"])
        else:
            manifest.update(
                test_split_used=False,
                cache=False,
                protocol_sha256=protocol["protocol_sha256"],
                config_sha256=sha256_file(args.config),
            )
        (directory / "manifest.json").write_text(json.dumps(manifest))
    validate_report_sources(args, protocol)
    different_protocol = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    different_protocol["control_fill"] = "mean"
    assert different_protocol["cohorts"] == protocol["cohorts"]
    manifest_path = getattr(args, stage) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["protocol_sha256"] = stable_hash(different_protocol)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"{stage} source does not match"):
        validate_report_sources(args, protocol)
