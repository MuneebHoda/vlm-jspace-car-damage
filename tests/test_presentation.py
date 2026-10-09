from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from vlm_jspace.presentation import build_presentation_metadata, select_presentation_cases

RESULTS = Path(__file__).resolve().parents[1] / "results/h100-followup-2026-10-02"


@pytest.fixture
def sources() -> dict:
    filenames = {
        "aggregate": "aggregate.json",
        "omitted_comparators": "probes-refined-omitted-lamp-comparators.json",
        "region_audit": "region-reporting-cohort-audit.json",
        "restoration_outcomes": "restoration-final-arm-outcomes.json",
    }
    return {key: json.loads((RESULTS / name).read_text()) for key, name in filenames.items()}


def test_canonical_metrics_keep_units_exact_values_and_distinct_denominators(sources: dict) -> None:
    metrics = build_presentation_metadata(**sources)["metrics"]
    assert all(metric["status"] == "measured" for metric in metrics.values())
    real, blank = metrics["read_real"], metrics["read_blank"]
    assert real["exact_value"] == 0.9688098786459441
    assert blank["exact_value"] == 0.4752235469448584
    assert (real["display"], blank["display"]) == ("0.97", "0.48")
    assert real["unit"] == "AUROC (0–1)"
    assert real["numerator"] is None and real["denominator"] is None
    assert real["details"]["n_omitted_positive"] == 112
    assert real["details"]["n_class_negative"] == 671
    assert real["details"]["n_images"] == 783
    assert "not J100" in real["details"]["reader"]
    assert [metrics[k]["display"] for k in ("hide_clean", "hide_control", "hide_target")] == [
        "66%",
        "63%",
        "41%",
    ]
    assert metrics["hide_target"]["exact_value"] == pytest.approx(41.23134328358209)
    difference = metrics["hide_difference"]
    assert difference["exact_value"] == pytest.approx(22.201492537313433)
    assert difference["exact_value"] != 63 - 41
    assert difference["details"]["exact_display"] == "22.20"
    for key in ("hide_clean", "hide_control", "hide_target", "hide_difference"):
        assert metrics[key]["details"]["n_images"] == 134
        assert metrics[key]["numerator"] is None and metrics[key]["denominator"] is None
    patch, full = metrics["restore_jspace"], metrics["restore_full"]
    assert (patch["numerator"], patch["denominator"], patch["display"]) == (0, 48, "0 of 48")
    assert (full["numerator"], full["denominator"], full["display"]) == (0, 51, "0 of 51")
    assert (patch["details"]["n_images"], full["details"]["n_images"]) == (34, 36)
    assert patch["unit"] == "eligible image–question pairs"
    assert "different eligible samples" in patch["comparison"]
    for metric in metrics.values():
        for field in (
            "name",
            "explanation",
            "unit",
            "counting_unit",
            "aggregation",
            "comparison",
            "scope",
            "limitation",
            "source",
        ):
            assert metric[field]
        assert metric["source"]["manifest_sha256"]
    json.dumps(metrics, allow_nan=False)


def test_missing_supplements_never_substitute_different_cohorts(sources: dict) -> None:
    metrics = build_presentation_metadata(sources["aggregate"])["metrics"]
    assert metrics["read_real"]["status"] == "measured"
    assert metrics["read_blank"]["display"] == "Not measured"
    assert all(
        metrics[key]["display"] == "Not measured"
        for key in ("hide_clean", "hide_control", "hide_target", "hide_difference")
    )
    assert metrics["restore_jspace"]["display"] == "0 of 48"
    empty = build_presentation_metadata({})
    assert all(row["display"] == "Not measured" for row in empty["metrics"].values())
    assert all(row["status"] == "schematic" for row in empty["cases"].values())


@pytest.mark.parametrize("change", ["wrong_blank_cohort", "wrong_setting", "nan", "wrong_source"])
def test_readability_rejects_incompatible_or_invalid_sources(sources: dict, change: str) -> None:
    supplement = sources["omitted_comparators"]
    if change == "wrong_blank_cohort":
        supplement["n_original_images"] = 810
    elif change == "wrong_setting":
        supplement["layer"] = 19
    elif change == "nan":
        supplement["methods"]["blank_probe"]["auroc"] = float("nan")
    else:
        supplement.pop("source_scores_sha256")
    assert (
        build_presentation_metadata(**sources)["metrics"]["read_blank"]["display"] == "Not measured"
    )


def test_region_never_subtracts_conditions_from_different_cohorts(sources: dict) -> None:
    cohort = sources["region_audit"]["cohorts"]["matched_validation_134"]
    cohort["reporting_rate_by_condition"]["target_gray"]["n_base_images"] = 240
    metrics = build_presentation_metadata(**sources)["metrics"]
    assert all(
        metrics[key]["display"] == "Not measured"
        for key in ("hide_clean", "hide_control", "hide_target", "hide_difference")
    )


def test_nonzero_image_averaged_rate_cannot_fabricate_integer_recovery_count(sources: dict) -> None:
    sources["aggregate"]["restoration"]["arms"]["jspace"]["recovery_rate"]["mean"] = 0.25
    sources.pop("restoration_outcomes")
    metric = build_presentation_metadata(**sources)["metrics"]["restore_jspace"]
    assert metric["display"] == "Not measured" and metric["numerator"] is None


@pytest.mark.parametrize("field", ["sources", "probes", "regions", "restoration"])
def test_malformed_measurement_sections_fail_closed(sources: dict, field: str) -> None:
    sources["aggregate"][field] = None
    metrics = build_presentation_metadata(**sources)["metrics"]
    affected = {
        "sources": tuple(metrics),
        "probes": ("read_real", "read_blank"),
        "regions": ("hide_clean", "hide_control", "hide_target", "hide_difference"),
        "restoration": ("restore_jspace", "restore_full"),
    }
    assert all(metrics[key]["display"] == "Not measured" for key in affected[field])


@pytest.mark.parametrize("field,value", [("test_split_used", True), ("model_revision", "3B")])
def test_other_models_or_test_results_are_not_presented_as_saved_7b_validation(
    sources: dict,
    field: str,
    value: object,
) -> None:
    sources["aggregate"][field] = value
    assert all(
        metric["display"] == "Not measured"
        for metric in build_presentation_metadata(**sources)["metrics"].values()
    )


def case(identity: str, *, completed: bool = True, reports: bool = False) -> dict:
    return {
        "identity": identity,
        "focal_class": "lamp broken",
        "images": {key: f"assets/{key}.jpg" for key in ("clean", "target_gray", "control_gray")},
        "cells": {
            f"{prompt}:{condition}": {
                "condition": condition,
                "prompt_id": prompt,
                "focal_class": "lamp broken",
                "status": "completed" if completed else "ineligible",
                "parse_success": True,
                "predicted_labels": ["lamp broken"] if reports else [],
            }
            for prompt in ("closed_v1", "closed_v2")
            for condition in (
                "clean",
                "target_gray",
                "control_gray",
                "corrupted",
                "jspace",
                "full_clean_state",
            )
        },
    }


def test_case_selection_uses_frozen_order_not_effect_and_keeps_cohort_separate(
    sources: dict,
) -> None:
    aggregate = sources["aggregate"]
    cases = [
        case("validation:0", completed=False),
        case("validation:9"),
        case("validation:1", reports=True),
    ]
    evidence = {"aggregate": aggregate, "regions": cases, "restoration": cases}
    result = build_presentation_metadata(**sources, evidence=evidence)
    for step in ("hide",):
        selected = result["cases"][step]
        assert selected["identity"] == "validation:1" and selected["frozen_index"] == 2
        assert selected["records"]["clean"]["predicted_labels"] == ["lamp broken"]
        assert "separately" in selected["scope"]
        assert "exact_value" not in selected and "denominator" not in selected
        assert selected["source"]["model_revision"] == aggregate["model_revision"]
    assert result["cases"]["read"]["status"] == "schematic"
    assert result["cases"]["restore"]["status"] == "schematic"
    assert "Per-image probe scores" in result["cases"]["read"]["reason"]
    evidence["aggregate"] = copy.deepcopy(aggregate)
    evidence["aggregate"]["model_revision"] = "different"
    assert all(
        row["status"] == "schematic"
        for row in select_presentation_cases(aggregate, evidence).values()
    )


def recovery_case(identity: str, *, patch_reports: bool = False) -> dict:
    row = case(identity)
    for prompt in ("closed_v1", "closed_v2"):
        row["cells"][f"{prompt}:clean"]["predicted_labels"] = ["lamp broken"]
        row["cells"][f"{prompt}:jspace"]["predicted_labels"] = (
            ["lamp broken"] if patch_reports else []
        )
    return row


def test_restoration_case_uses_baseline_recovery_eligibility_not_patch_outcome(
    sources: dict,
) -> None:
    excluded = recovery_case("validation:2")
    excluded["cells"]["closed_v2:jspace"]["norm_matching_eligible"] = False
    selected = recovery_case("validation:9")
    later_success = recovery_case("validation:1", patch_reports=True)
    evidence = {
        "aggregate": sources["aggregate"],
        "restoration": [
            case("validation:0"),
            excluded,
            selected,
            later_success,
        ],
    }
    actual = select_presentation_cases(sources["aggregate"], evidence)["restore"]
    assert (actual["identity"], actual["frozen_index"], actual["prompt_id"]) == (
        "validation:9",
        2,
        "closed_v1",
    )
    assert actual["records"]["clean"]["predicted_labels"] == ["lamp broken"]
    assert actual["records"]["corrupted"]["predicted_labels"] == []
    assert actual["records"]["jspace"]["predicted_labels"] == []
    selected["cells"]["closed_v1:jspace"]["predicted_labels"] = ["lamp broken"]
    assert select_presentation_cases(sources["aggregate"], evidence)["restore"]["identity"] == (
        "validation:9"
    )
    assert "Never select by patch outcome" in actual["selection_rule"]


def test_restoration_uses_first_eligible_question_and_keeps_exact_prompt_text(
    sources: dict,
) -> None:
    first = recovery_case("validation:9")
    first["cells"]["closed_v1:clean"]["predicted_labels"] = []
    evidence = {
        "aggregate": sources["aggregate"],
        "restoration": [first, recovery_case("validation:1")],
    }
    exact = 'Inspect the photograph. Return {"labels": []} if no damage is visible.'
    actual = select_presentation_cases(
        sources["aggregate"],
        evidence,
        prompts={"closed_v2": exact},
    )["restore"]
    assert actual["identity"] == "validation:9" and actual["prompt_id"] == "closed_v2"
    assert actual["prompt"]["text"] == exact and actual["prompt"]["is_excerpt"] is False
    assert actual["prompt"]["status"] == "recorded"
    missing = select_presentation_cases(sources["aggregate"], evidence)["restore"]
    assert missing["prompt"]["text"] is None and missing["prompt"]["status"] == "Not measured"


def original_record(aggregate: dict, identity: str, labels: list[str]) -> dict:
    return {
        "run_id": "baseline-20261001T212817Z-b3557c0e",
        "base_image_id": identity,
        "image_id": identity,
        "condition": "original",
        "prompt_id": "closed_v1",
        "split": "validation",
        "model_revision": aggregate["model_revision"],
        "processor_revision": aggregate["model_revision"],
        "parse_success": True,
        "true_labels": ["lamp broken"],
        "predicted_labels": labels,
        "generated_text": json.dumps({"labels": labels}),
        "prepared_input_sha256": f"{identity}-original-input",
        "image_sha256": "original-photo-hash",
    }


def test_read_case_shows_real_original_omission_with_paired_blank_not_per_photo_probe(
    sources: dict,
) -> None:
    aggregate = sources["aggregate"]
    first, omitted = case("validation:1"), case("validation:2")
    for row in (first, omitted):
        row["annotation_labels"] = ["lamp broken"]
        row["cells"]["closed_v1:clean"]["predicted_labels"] = ["scratch"]
    reports_lamp = original_record(aggregate, first["identity"], ["lamp broken"])
    original = original_record(aggregate, omitted["identity"], ["scratch"])
    grounding_original = {**original, "run_id": "grounding-20261001T225352Z-b018e02a"}
    blank = {
        **grounding_original,
        "condition": "blank",
        "reference_labels": ["lamp broken"],
        "true_labels": [],
        "predicted_labels": [],
        "generated_text": '{"labels": []}',
        "prepared_input_sha256": "paired-gray-input",
    }
    records = [reports_lamp, original, grounding_original, blank]
    evidence = {"aggregate": aggregate, "restoration": [first, omitted]}
    result = select_presentation_cases(aggregate, evidence, research_records=records)["read"]
    assert result["status"] == "recorded" and result["identity"] == "validation:2"
    assert result["frozen_index"] == 1 and result["prompt_id"] == "closed_v1"
    assert result["records"]["clean"]["generated_text"] == original["generated_text"]
    assert result["records"]["clean"]["predicted_labels"] == ["scratch"]
    assert result["records"]["blank"]["predicted_labels"] == []
    assert result["blank_control"]["status"] == "recorded"
    assert (
        result["source"]["stage"] == "baseline" and result["source"]["run_id"] == original["run_id"]
    )
    assert result["source"]["photo_stage"] == "restoration"
    assert result["per_image_probe"] == {
        "status": "Not measured",
        "value": None,
        "explanation": "No per-photo probe score is available in these saved viewers.",
    }
    assert "exact_value" not in result and "denominator" not in result
    blank["prompt_id"] = "closed_v2"
    missing = select_presentation_cases(aggregate, evidence, research_records=records)["read"]
    assert missing["status"] == "recorded" and "blank" not in missing["records"]
    assert missing["blank_control"]["status"] == "Not measured"
    blank["prompt_id"] = "closed_v1"
    grounding_original["prepared_input_sha256"] = "different-original-input"
    mismatch = select_presentation_cases(aggregate, evidence, research_records=records)["read"]
    assert "blank" not in mismatch["records"]
    original["model_revision"] = "other-model"
    assert (
        select_presentation_cases(aggregate, evidence, research_records=records)["read"]["status"]
        == "schematic"
    )


def test_hide_illustration_filters_clean_reporting_but_not_masked_outcomes(sources: dict) -> None:
    omitted = case("validation:0")
    unchanged = case("validation:9", reports=True)
    later_drop = case("validation:1", reports=True)
    later_drop["cells"]["closed_v1:target_gray"]["predicted_labels"] = []
    evidence = {"aggregate": sources["aggregate"], "regions": [omitted, unchanged, later_drop]}
    result = select_presentation_cases(sources["aggregate"], evidence)["hide"]
    assert result["identity"] == "validation:9"
    assert result["records"]["target_gray"]["predicted_labels"] == ["lamp broken"]
    unchanged["cells"]["closed_v1:target_gray"]["predicted_labels"] = []
    assert (
        select_presentation_cases(sources["aggregate"], evidence)["hide"]["identity"]
        == "validation:9"
    )


def test_unavailable_or_unsafe_case_references_are_skipped(sources: dict) -> None:
    bad = case("validation:1", reports=True)
    bad["images"]["target_gray"] = "../private/secret.jpg"
    evidence = {"aggregate": sources["aggregate"], "regions": [bad, case("test:2")]}
    assert (
        select_presentation_cases(sources["aggregate"], evidence)["hide"]["status"] == "schematic"
    )
    bad["images"]["target_gray"] = "https://example.com/remote.jpg"
    assert (
        select_presentation_cases(sources["aggregate"], evidence)["hide"]["status"] == "schematic"
    )
