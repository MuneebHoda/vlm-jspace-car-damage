"""Plain-language metadata for the saved 7B presentation; no inference or file discovery."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from .checkpoints import PINNED_QWEN_7B

CASE_SELECTION_RULE = (
    "Select each study independently in frozen image order. Readability: first frozen "
    "follow-up case with an original closed_v1 lamp omission and matching clean replay; "
    "use the canonical baseline answer, never a per-photo ranking score. Region: first available "
    "matched case whose clean closed_v1 answer reports its selected damage; never filter by "
    "masked outcomes. Restoration: both questions must have eligible clean, corrupted "
    "and J-Space records; choose the first clean-reported/corrupt-omitted question in "
    "closed_v1, closed_v2 order. This is the baseline-defined recovery sample. Never select "
    "by patch outcome, effect size or visual appeal. Cases illustrate their own records, "
    "never the cohort metric."
)
SCOPE = "Saved Qwen2.5-VL-7B validation experiments; exploratory; test images unused."
STUDY = "cardd-causal-followup-2026-10-02"


def _number(value: Any, *, rate: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("A finite recorded number is required.")
    result = float(value)
    if not math.isfinite(result) or (rate and not 0 <= result <= 1):
        raise ValueError("The recorded number is outside its measurement range.")
    return result


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("A positive recorded count is required.")
    return value


def _source(aggregate: Mapping[str, Any], stage: str) -> dict[str, Any]:
    source = aggregate.get("sources", {}).get(stage, {})
    if (
        aggregate.get("study") != STUDY
        or aggregate.get("model_revision") != PINNED_QWEN_7B.model_revision
        or aggregate.get("test_split_used") is not False
        or source.get("status") != "completed"
        or not source.get("manifest_sha256")
    ):
        raise ValueError("Completed, identified 7B validation evidence is unavailable.")
    return {
        "study": aggregate.get("study"),
        "model": PINNED_QWEN_7B.model_id,
        "model_revision": aggregate["model_revision"],
        "stage": stage,
        "manifest_sha256": source["manifest_sha256"],
    }


def _metric(
    identity: str,
    name: str,
    explanation: str,
    unit: str,
    counting_unit: str,
    aggregation: str,
    comparison: str,
    limitation: str,
) -> dict[str, Any]:
    return {
        "id": identity,
        "name": name,
        "explanation": explanation,
        "status": "not_measured",
        "exact_value": None,
        "display": "Not measured",
        "unit": unit,
        "numerator": None,
        "denominator": None,
        "counting_unit": counting_unit,
        "aggregation": aggregation,
        "comparison": comparison,
        "scope": SCOPE,
        "limitation": limitation,
        "source": {},
        "details": {},
    }


def _readability(
    aggregate: Mapping[str, Any],
    supplement: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    metrics = {
        name: _metric(
            name,
            "Ranking score" if name == "read_real" else "Ranking score with gray blank",
            "This measures whether lamp-positive states tend to rank above lamp-negative "
            "states. It is not Qwen's answer accuracy.",
            "AUROC (0–1)",
            "Omitted lamp-positive and lamp-negative photographs",
            "Rank discrimination across the same recorded subset; not a classified-image count.",
            "Separately trained reader on original versus paired uniform-gray captures; "
            "0.50 is the chance reference.",
            "Readability does not establish causal use. A gray blank is not a healthy-car photo.",
        )
        for name in ("read_real", "read_blank")
    }
    try:
        source = _source(aggregate, "probes")
        groups = [
            row
            for row in aggregate["probes"]["groups"]
            if all(
                row.get(key) == value
                for key, value in {
                    "class_name": "lamp broken",
                    "family": "closed_set",
                    "prompt_id": "closed_v1",
                    "layer": 22,
                    "position": "pre_generation",
                }.items()
            )
        ]
        if len(groups) != 1:
            raise ValueError("The exact-input probe setting is missing or ambiguous.")
        omitted = groups[0]["omitted_analysis"]
        n, positive = _count(omitted["n"]), _count(omitted["n_positive"])
        if positive >= n:
            raise ValueError("Both positive and negative images are required for AUROC.")
        score = _number(omitted["auroc"], rate=True)
        details = {
            "n_images": n,
            "n_omitted_positive": positive,
            "n_class_negative": n - positive,
            "class_name": "lamp broken",
            "family": "closed_set",
            "prompt_id": "closed_v1",
            "layer": 22,
            "position": "pre_generation",
            "chance_reference": 0.5,
            "reader": "Separately trained supervised probe, not J100",
            "linkage": "Omissions linked to the exact captured closed_v1 input.",
        }
        metrics["read_real"].update(
            status="measured",
            exact_value=score,
            display=f"{score:.2f}",
            details={**details, "exact_display": f"{score:.4f}"},
            source={
                **source,
                "artifact": "aggregate.json",
                "field": "probes.groups.omitted_analysis",
            },
        )
        if not supplement:
            raise ValueError("The same-subset blank comparison was not supplied.")
        for key in ("class_name", "family", "prompt_id", "layer", "position"):
            if supplement.get(key) != details[key]:
                raise ValueError("Blank comparison settings do not match the probe setting.")
        if (
            supplement.get("n_original_images") != n
            or supplement.get("n_omitted_positive") != positive
            or supplement.get("n_class_negative") != n - positive
            or supplement["methods"]["probe"]["auroc"] != score
            or not supplement.get("source_scores_sha256")
            or not supplement.get("source_metrics_sha256")
        ):
            raise ValueError("Blank comparison cohort or provenance does not match.")
        blank = _number(supplement["methods"]["blank_probe"]["auroc"], rate=True)
        metrics["read_blank"].update(
            status="measured",
            exact_value=blank,
            display=f"{blank:.2f}",
            details={
                **details,
                "exact_display": f"{blank:.4f}",
                "other_readers": supplement["methods"],
            },
            source={
                **source,
                "artifact": "probes-refined-omitted-lamp-comparators.json",
                "field": "methods.blank_probe.auroc",
                "source_scores_sha256": supplement["source_scores_sha256"],
                "source_metrics_sha256": supplement["source_metrics_sha256"],
            },
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        for metric in metrics.values():
            if metric["status"] == "not_measured":
                metric["details"] = {"unavailable_reason": str(error)}
    return metrics


def _regions(
    aggregate: Mapping[str, Any],
    audit: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    names = {
        "hide_clean": "Original image",
        "hide_control": "Cover matched other area",
        "hide_target": "Cover annotated damage",
        "hide_difference": "Lower than matched control",
    }
    metrics = {
        key: _metric(
            key,
            name,
            "How often was the selected damage label reported?",
            "percentage points" if key == "hide_difference" else "percent",
            "Averaged damage-label reporting, not an integer count of photographs",
            "Average the two question wordings and both mask fills within each photograph, "
            "then average the same matched photographs; clean has no mask fill.",
            "Same matched photographs; control avoids recorded damage annotations.",
            "The matched subset has smaller masks and a different class mix; the control "
            "is not known to be healthy or irrelevant.",
        )
        for key, name in names.items()
    }
    try:
        source = _source(aggregate, "regions")
        if (
            not audit
            or audit.get("status") != "passed"
            or audit.get("test_split_used") is not False
        ):
            raise ValueError("The matched-cohort reporting audit was not supplied.")
        cohort = audit["cohorts"]["matched_validation_134"]
        n = _count(cohort["n_base_images"])
        if n != aggregate["regions"]["pair_counts"]["primary_complete_base_images"]:
            raise ValueError("The region audit and aggregate have different matched cohorts.")
        rates = cohort["reporting_rate_by_condition"]
        values = {}
        for condition in ("clean", "control_gray", "control_mean", "target_gray", "target_mean"):
            row = rates[condition]
            if row["n_base_images"] != n or row["n_image_prompt_pairs"] != 2 * n:
                raise ValueError(
                    "Reporting conditions do not share the matched image/prompt cohort."
                )
            values[condition] = _number(row["mean"], rate=True)
        clean = values["clean"]
        control = (values["control_gray"] + values["control_mean"]) / 2
        target = (values["target_gray"] + values["target_mean"]) / 2
        paired = cohort["target_minus_control_averaged_fills_and_prompts"]
        if paired["n_images"] != n or not math.isclose(
            target - control,
            _number(paired["mean"]),
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError("The exact reporting rates do not reproduce the paired comparison.")
        if not audit.get("source_predictions_sha256"):
            raise ValueError("Region reporting source identity is unavailable.")
        exact = {
            "hide_clean": clean * 100,
            "hide_control": control * 100,
            "hide_target": target * 100,
            "hide_difference": (control - target) * 100,
        }
        for key, value in exact.items():
            metrics[key].update(
                status="measured",
                exact_value=value,
                display=f"{value:.0f}"
                + (" percentage points" if key == "hide_difference" else "%"),
                source={
                    **source,
                    "artifact": "region-reporting-cohort-audit.json",
                    "field": "cohorts.matched_validation_134",
                    "source_predictions_sha256": audit["source_predictions_sha256"],
                    "protocol_sha256": audit.get("protocol_sha256"),
                },
                details={
                    "n_images": n,
                    "n_question_wordings": 2,
                    "n_mask_fills": 2,
                    "exact_display": f"{value:.2f}",
                    "count_note": "Do not multiply an averaged percentage by the image count.",
                    "recorded_target_minus_control": paired,
                    "ci_note": "Recorded descriptive interval; no new interval was computed.",
                },
            )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        for metric in metrics.values():
            metric["details"] = {"unavailable_reason": str(error)}
    return metrics


def _restoration(
    aggregate: Mapping[str, Any],
    outcomes: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    metrics = {}
    for key, arm in (("restore_jspace", "jspace"), ("restore_full", "full_clean_state")):
        metric = _metric(
            key,
            "Lamp reports restored" if arm == "jspace" else "Full-state lamp reports restored",
            "These are cases where the original image produced a lamp report, masking "
            "removed it, and the patch passed the measurement checks.",
            "eligible image–question pairs",
            "Restored reports among eligible image–question pairs",
            "Require both question wordings to pass the arm's measurement checks; then count "
            "clean-reported, corrupt-omitted pairs. Recovery rates are averaged within images.",
            "J-Space patch and full-state replacement have different eligible samples.",
            "One layer and one token position were tested. This does not rule out other patch "
            "locations. Clean-image information was a privileged reference.",
        )
        metrics[key] = metric
        try:
            source = _source(aggregate, "restoration")
            row = aggregate["restoration"]["arms"][arm]
            denominator = _count(row["recovery_prompt_pairs"])
            rate = _number(row["recovery_rate"]["mean"], rate=True)
            n_images = _count(row["recovery_rate"]["n_images"])
            if not n_images <= denominator <= 2 * n_images:
                raise ValueError("Recovery image and question-pair counts are inconsistent.")
            if outcomes is not None:
                observed = outcomes["independent_image_averaged_arm_outcomes"][arm]
                if (
                    outcomes.get("matches_production_reporter") is not True
                    or outcomes.get("source_run_manifest_sha256") != source["manifest_sha256"]
                    or observed["recovery_eligible_prompt_pairs"] != denominator
                    or observed["recovery_eligible_images"] != n_images
                    or observed["mean_lamp_reporting_recovery_rate"] != rate
                ):
                    raise ValueError("The restoration audit does not match the recorded arm.")
            # A zero mean of nonnegative recovery indicators proves zero events. A nonzero
            # image-averaged rate cannot supply an integer pair numerator.
            if rate != 0:
                raise ValueError(
                    "A nonzero averaged rate does not identify an exact recovered-pair count."
                )
            metric.update(
                status="measured",
                exact_value=0,
                display=f"0 of {denominator}",
                numerator=0,
                denominator=denominator,
                source={**source, "artifact": "aggregate.json", "field": f"restoration.arms.{arm}"},
                details={
                    "n_images": n_images,
                    "arm": arm,
                    "layer": 22,
                    "position": "pre_generation",
                    "recorded_recovery_rate": row["recovery_rate"],
                    "zero_count_note": (
                        "Observed zero does not imply a zero population probability."
                    ),
                    "privileged_clean_reference": True,
                    "full_state_uncapped": arm == "full_clean_state",
                },
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            metric["details"] = {"unavailable_reason": str(error)}
    return metrics


def _case_cell_eligible(
    cell: Mapping[str, Any],
    prompt: str,
    condition: str,
    focal_class: str,
) -> bool:
    return bool(
        cell.get("status") == "completed"
        and cell.get("prompt_id") == prompt
        and cell.get("condition") == condition
        and cell.get("focal_class") == focal_class
        and cell.get("norm_matching_eligible", True)
        and cell.get("all_forward_norms_eligible", True)
    )


def _lamp_reported(cell: Mapping[str, Any]) -> bool:
    return bool(cell.get("parse_success") and "lamp broken" in cell.get("predicted_labels", []))


def _safe_image_reference(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and value
        and not PurePosixPath(value).is_absolute()
        and ".." not in PurePosixPath(value).parts
        and ":" not in value
        and "\\" not in value
    )


def _read_case(
    aggregate: Mapping[str, Any],
    evidence: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    prompts: Mapping[str, str] | None,
) -> dict[str, Any] | None:
    """Link a real omitted answer to its saved photograph, without inventing probe scores."""
    try:
        photo_source = _source(aggregate, "restoration")
        _source(aggregate, "probes")
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    baseline_run = "baseline-20261001T212817Z-b3557c0e"
    grounding_run = "grounding-20261001T225352Z-b018e02a"
    for index, case in enumerate(evidence.get("restoration", [])):
        identity = case.get("identity", "")
        clean = case.get("cells", {}).get("closed_v1:clean", {})
        image = case.get("images", {}).get("clean")
        if (
            not identity.startswith("validation:")
            or not _safe_image_reference(image)
            or "lamp broken" not in case.get("annotation_labels", [])
            or not _case_cell_eligible(clean, "closed_v1", "clean", "lamp broken")
            or clean.get("parse_success") is not True
        ):
            continue
        original = [
            row
            for row in records
            if row.get("run_id") == baseline_run
            and row.get("base_image_id") == identity
            and row.get("image_id") == identity
            and row.get("condition") == "original"
            and row.get("prompt_id") == "closed_v1"
            and row.get("split") == "validation"
            and row.get("model_revision") == PINNED_QWEN_7B.model_revision
            and row.get("processor_revision") == PINNED_QWEN_7B.processor_revision
        ]
        if len(original) != 1:
            continue
        row = original[0]
        if (
            row.get("parse_success") is not True
            or _lamp_reported(row)
            or "lamp broken" not in row.get("true_labels", [])
            or row.get("true_labels") != case.get("annotation_labels")
            or row.get("predicted_labels") != clean.get("predicted_labels")
            or not row.get("prepared_input_sha256")
            or not row.get("image_sha256")
            or not isinstance(row.get("generated_text"), str)
        ):
            continue

        def answer(saved: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "condition": saved["condition"],
                "status": "completed",
                "predicted_labels": saved["predicted_labels"],
                "parse_success": saved["parse_success"],
                "generated_text": saved["generated_text"],
                "source_run_id": saved["run_id"],
                "prepared_input_sha256": saved["prepared_input_sha256"],
            }

        selected = {"clean": answer(row)}
        paired_original = [
            control
            for control in records
            if control.get("run_id") == grounding_run
            and control.get("base_image_id") == identity
            and control.get("image_id") == identity
            and control.get("condition") == "original"
            and control.get("prompt_id") == "closed_v1"
            and control.get("model_revision") == row["model_revision"]
            and control.get("processor_revision") == row["processor_revision"]
            and control.get("prepared_input_sha256") == row["prepared_input_sha256"]
        ]
        blank = [
            control
            for control in records
            if control.get("run_id") == grounding_run
            and control.get("base_image_id") == identity
            and control.get("condition") == "blank"
            and control.get("prompt_id") == "closed_v1"
            and control.get("split") == "validation"
            and control.get("model_revision") == row["model_revision"]
            and control.get("processor_revision") == row["processor_revision"]
            and control.get("reference_labels") == row["true_labels"]
            and control.get("parse_success") is True
            and isinstance(control.get("generated_text"), str)
            and control.get("prepared_input_sha256")
        ]
        if len(blank) == 1 and len(paired_original) == 1:
            selected["blank"] = answer(blank[0])
        return {
            "status": "recorded",
            "identity": identity,
            "prompt_id": "closed_v1",
            "prompt": {
                "id": "closed_v1",
                "text": prompts.get("closed_v1") if prompts else None,
                "status": "recorded" if prompts and prompts.get("closed_v1") else "Not measured",
                "source": "Frozen exact prompt definitions supplied by caller",
                "is_excerpt": False,
            },
            "focal_class": "lamp broken",
            "frozen_index": index,
            "annotation_labels": row["true_labels"],
            "images": {"clean": image},
            "records": selected,
            "source": {
                "study": aggregate.get("study"),
                "stage": "baseline",
                "run_id": baseline_run,
                "model": PINNED_QWEN_7B.model_id,
                "model_revision": row["model_revision"],
                "processor_revision": row["processor_revision"],
                "image_sha256": row["image_sha256"],
                "photo_stage": "restoration",
                "photo_manifest_sha256": photo_source["manifest_sha256"],
            },
            "blank_control": {
                "status": "recorded" if "blank" in selected else "Not measured",
                "representation": "Uniform gray replacement; not a healthy-car photograph.",
                "rgb": [127, 127, 127],
            },
            "per_image_probe": {
                "status": "Not measured",
                "value": None,
                "explanation": "No per-photo probe score is available in these saved viewers.",
            },
            "selection_rule": CASE_SELECTION_RULE,
            "scope": (
                "Actual recorded omission example. Ranking scores describe the separate cohort, "
                "not this photograph. The clean-photo replay and original baseline answer agree."
            ),
        }
    return None


def select_presentation_cases(
    aggregate: Mapping[str, Any],
    evidence: Mapping[str, Any] | None,
    *,
    prompts: Mapping[str, str] | None = None,
    research_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Choose by frozen order and baseline eligibility, never by intervention outcomes."""
    result: dict[str, dict[str, Any]] = {
        step: {"status": "schematic", "reason": "Verified private case data unavailable."}
        for step in ("read", "hide", "restore")
    }
    result["read"]["reason"] = (
        "A verified omission photograph and original answer are unavailable. Per-image probe "
        "scores are not present in this payload; the ranking score describes the cohort."
    )
    if not evidence or evidence.get("aggregate") != aggregate:
        return result
    if research_records:
        read = _read_case(aggregate, evidence, research_records, prompts)
        if read:
            result["read"] = read
    for step, stage, conditions, image_conditions in (
        (
            "hide",
            "regions",
            ("clean", "control_gray", "target_gray"),
            ("clean", "control_gray", "target_gray"),
        ),
        (
            "restore",
            "restoration",
            ("clean", "corrupted", "jspace", "full_clean_state"),
            ("clean", "target_gray"),
        ),
    ):
        try:
            source = _source(aggregate, stage)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        for index, case in enumerate(evidence.get(stage, [])):
            if not str(case.get("identity", "")).startswith("validation:"):
                continue
            cells, images = case.get("cells", {}), case.get("images", {})
            focal_class = case.get("focal_class")
            prompt = "closed_v1"
            if step == "restore":
                if focal_class != "lamp broken" or not all(
                    _case_cell_eligible(
                        cells.get(f"{wording}:{condition}", {}), wording, condition, focal_class
                    )
                    for wording in ("closed_v1", "closed_v2")
                    for condition in ("clean", "corrupted", "jspace")
                ):
                    continue
                recovery_prompts = [
                    wording
                    for wording in ("closed_v1", "closed_v2")
                    if _lamp_reported(cells[f"{wording}:clean"])
                    and not _lamp_reported(cells[f"{wording}:corrupted"])
                ]
                if not recovery_prompts:
                    continue
                prompt = recovery_prompts[0]
            selected = {
                condition: cells.get(f"{prompt}:{condition}", {}) for condition in conditions
            }
            if step == "hide" and not (
                selected["clean"].get("parse_success") is True
                and focal_class in selected["clean"].get("predicted_labels", [])
            ):
                continue
            if not all(
                _case_cell_eligible(cell, prompt, condition, focal_class)
                for condition, cell in selected.items()
            ):
                continue
            if not all(
                _safe_image_reference(images.get(condition)) for condition in image_conditions
            ):
                continue
            result[step] = {
                "status": "recorded",
                "identity": case["identity"],
                "prompt_id": prompt,
                "prompt": {
                    "id": prompt,
                    "text": prompts.get(prompt) if prompts else None,
                    "status": "recorded" if prompts and prompts.get(prompt) else "Not measured",
                    "source": "Frozen exact prompt definitions supplied by caller",
                    "is_excerpt": False,
                },
                "focal_class": case["focal_class"],
                "frozen_index": index,
                "images": {key: images[key] for key in image_conditions},
                "records": {
                    key: {
                        field: cell.get(field)
                        for field in ("condition", "status", "predicted_labels", "parse_success")
                    }
                    for key, cell in selected.items()
                },
                "source": source,
                "selection_rule": CASE_SELECTION_RULE,
                "scope": "One recorded case, shown separately from the cohort summary.",
            }
            break
    return result


def build_presentation_metadata(
    aggregate: Mapping[str, Any],
    *,
    omitted_comparators: Mapping[str, Any] | None = None,
    region_audit: Mapping[str, Any] | None = None,
    restoration_outcomes: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    prompts: Mapping[str, str] | None = None,
    research_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build JSON-safe metadata from supplied saved artifacts; unavailable sources stay explicit.

    The same-subset blank and matched reporting figures require their supplemental audits.
    Never substitute the all-validation blank score or target-mask reporting cohort.
    """
    return {
        "schema_version": 1,
        "metrics": {
            **_readability(aggregate, omitted_comparators),
            **_regions(aggregate, region_audit),
            **_restoration(aggregate, restoration_outcomes),
        },
        "cases": select_presentation_cases(
            aggregate,
            evidence,
            prompts=prompts,
            research_records=research_records,
        ),
        "case_selection_rule": CASE_SELECTION_RULE,
    }
