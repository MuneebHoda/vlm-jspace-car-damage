"""Aggregate-only bootstrap analysis and figures for the frozen H100 follow-up."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import EXPECTED_DAMAGE_CLASSES

PROMPTS = ("closed_v1", "closed_v2")
RANDOM_ARMS = ("random_101", "random_202", "random_303")


def paired_bootstrap(
    values: Sequence[float], *, repetitions: int = 2000, seed: int = 17
) -> dict[str, Any]:
    """One row per original image; never resample prompts or random seeds independently."""
    vector = np.asarray(values, dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("bootstrap requires finite image-level values")
    if not len(vector):
        return {"n_images": 0, "mean": None, "ci95": None, "p_value": None}
    point = float(vector.mean())
    indices = np.random.default_rng(seed).integers(len(vector), size=(repetitions, len(vector)))
    bootstrap = vector[indices].mean(axis=1)
    centered = bootstrap - point
    return {
        "n_images": len(vector),
        "mean": point,
        "ci95": [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])],
        "p_value": float((1 + (np.abs(centered) >= abs(point)).sum()) / (repetitions + 1))
        if len(vector) >= 2
        else None,
    }


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Keep the full predeclared family size when a partial study lacks a contrast."""

    def sort_key(index: int) -> float:
        value = p_values[index]
        return value if value is not None else 1.0

    order = sorted(range(len(p_values)), key=sort_key)
    adjusted: list[float | None] = [None] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(order):
        value = p_values[index]
        if value is None:
            continue
        previous = max(previous, min(1.0, (len(p_values) - rank) * value))
        adjusted[index] = previous
    return adjusted


def _eligible(row: Mapping[str, Any]) -> bool:
    return (
        row.get("status") == "completed"
        and row.get("norm_matching_eligible", True)
        and row.get("all_forward_norms_eligible", True)
    )


def _reported(row: Mapping[str, Any], label: str) -> float:
    return float(bool(row["parse_success"]) and label in row["predicted_labels"])


def _likelihood(row: Mapping[str, Any], label: str) -> float:
    return float(row["continuations"][label]["log_likelihood"])


def _index(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    images: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        identity, prompt, condition = row["base_image_id"], row["prompt_id"], row["condition"]
        if not identity.startswith("validation:") or row.get("split") != "validation":
            raise ValueError("causal aggregates forbid test and unknown splits")
        if row.get("model_revision") != PINNED_QWEN_7B.model_revision:
            raise ValueError("causal aggregates require the pinned 7B model revision")
        if prompt not in PROMPTS or row.get("cache") is not False:
            raise ValueError("causal comparisons require both frozen closed prompts and cache off")
        if condition in images[identity][prompt]:
            raise ValueError("duplicate causal image/prompt/condition cell")
        images[identity][prompt][condition] = row
    return dict(images)


def _complete(image: Mapping[str, Any], conditions: Sequence[str]) -> bool:
    return all(
        prompt in image
        and all(
            condition in image[prompt] and _eligible(image[prompt][condition])
            for condition in conditions
        )
        for prompt in PROMPTS
    )


def _counts(
    rows: Sequence[dict[str, Any]], planned_images: int, conditions: Sequence[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        statuses = Counter(row.get("status", "unknown") for row in selected)
        result[condition] = {
            "planned_cells": planned_images * 2,
            "recorded_cells": len(selected),
            "missing_cells": planned_images * 2 - len(selected),
            "status_counts": dict(statuses),
            "eligible_cells": sum(_eligible(row) for row in selected),
            "parse_failure_cells": sum(
                _eligible(row) and not row["parse_success"] for row in selected
            ),
            "norm_excluded_cells": sum(
                not row.get("norm_matching_eligible", True)
                or not row.get("all_forward_norms_eligible", True)
                or "norm" in row.get("reason", "").lower()
                for row in selected
            ),
        }
    return result


def _numeric_summary(values: Sequence[float]) -> dict[str, Any]:
    vector = np.asarray(values, dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError("aggregate summaries require finite values")
    return {
        "n": len(vector),
        "mean": float(vector.mean()) if len(vector) else None,
        "median": float(np.median(vector)) if len(vector) else None,
        "min": float(vector.min()) if len(vector) else None,
        "max": float(vector.max()) if len(vector) else None,
    }


def region_mask_geometry(metadata: Sequence[dict[str, Any]], planned_images: int) -> dict[str, Any]:
    """Count each original image once, independently of its prompts and result cells."""
    identities: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = {"matched": [], "unmatched": []}
    for row in metadata:
        identity = row["base_image_id"]
        if not identity.startswith("validation:") or identity in identities:
            raise ValueError("region geometry requires distinct validation original images")
        identities.add(identity)
        if (
            not isinstance(row["control_matched"], bool)
            or not 0 <= row["target_mask_fraction"] <= 1
        ):
            raise ValueError("invalid region mask geometry metadata")
        if row["control_matched"] and (
            row["control_annotation_overlap_pixels"] != 0
            or row["control_mask_area_pixels"] != row["target_mask_area_pixels"]
        ):
            raise ValueError("matched control changed area or overlaps damage annotations")
        groups["matched" if row["control_matched"] else "unmatched"].append(row)
    if len(identities) > planned_images:
        raise ValueError("region metadata exceeds the frozen image count")
    return {
        "unit": "one original image; no prompt or condition duplication",
        "planned_images": planned_images,
        "recorded_images": len(identities),
        "missing_metadata_images": planned_images - len(identities),
        **{
            name: {
                "n_images": len(rows),
                "target_mask_fraction": _numeric_summary(
                    [row["target_mask_fraction"] for row in rows]
                ),
                "focal_class_counts": dict(Counter(row["focal_class"] for row in rows)),
            }
            for name, rows in groups.items()
        },
        "selection_limitation": (
            "Primary region effects describe feasible matched-mask images with complete "
            "prompt/fill pairs, not the entire frozen cohort. Large or widespread damage "
            "can prevent an equal-shape zero-overlap control; compare mask sizes and class mix."
        ),
    }


def region_analysis(
    rows: list[dict[str, Any]],
    planned_images: int,
    mask_metadata: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    images = _index(rows)
    conditions = (
        "clean",
        "target_gray",
        "target_mean",
        "control_gray",
        "control_mean",
        "brightness",
        "blur",
    )
    primary_values = []
    secondary_values: dict[str, list[float]] = defaultdict(list)
    for identity in sorted(images):
        image = images[identity]
        focal = {row["focal_class"] for prompt in image.values() for row in prompt.values()}
        if len(focal) != 1:
            raise ValueError("one original image has inconsistent focal classes")
        label = next(iter(focal))
        if _complete(image, ("target_gray", "target_mean", "control_gray", "control_mean")):
            primary_values.append(
                float(
                    np.mean(
                        [
                            _likelihood(image[prompt][f"target_{fill}"], label)
                            - _likelihood(image[prompt][f"control_{fill}"], label)
                            for prompt in PROMPTS
                            for fill in ("gray", "mean")
                        ]
                    )
                )
            )
        for condition in conditions[1:]:
            if not _complete(image, ("clean", condition)):
                continue
            for metric in ("focal_log_likelihood", "nonfocal_log_likelihood", "focal_reporting"):
                changes = []
                for prompt in PROMPTS:
                    clean, changed = image[prompt]["clean"], image[prompt][condition]
                    if metric == "focal_reporting":
                        value = _reported(changed, label) - _reported(clean, label)
                    else:
                        targets = (
                            [label]
                            if metric == "focal_log_likelihood"
                            else [item for item in EXPECTED_DAMAGE_CLASSES if item != label]
                        )
                        value = float(
                            np.mean(
                                [
                                    _likelihood(changed, item) - _likelihood(clean, item)
                                    for item in targets
                                ]
                            )
                        )
                    changes.append(value)
                secondary_values[f"{condition}:{metric}"].append(float(np.mean(changes)))
    return {
        "planned_images": planned_images,
        "recorded_images": len(images),
        "cell_counts": _counts(rows, planned_images, conditions),
        "mask_geometry": region_mask_geometry(mask_metadata, planned_images),
        "pair_counts": {
            "planned_image_prompt_pairs": planned_images * len(PROMPTS),
            "recorded_image_prompt_pairs": sum(len(image) for image in images.values()),
            "all_seven_recorded_image_prompt_pairs": sum(
                all(condition in pair for condition in conditions)
                for image in images.values()
                for pair in image.values()
            ),
            "all_seven_eligible_image_prompt_pairs": sum(
                all(condition in pair and _eligible(pair[condition]) for condition in conditions)
                for image in images.values()
                for pair in image.values()
            ),
            "primary_fills_eligible_image_prompt_pairs": sum(
                all(
                    condition in pair and _eligible(pair[condition])
                    for condition in ("target_gray", "target_mean", "control_gray", "control_mean")
                )
                for image in images.values()
                for pair in image.values()
            ),
            "primary_complete_base_images": len(primary_values),
            "primary_incomplete_or_ineligible_base_images": planned_images - len(primary_values),
        },
        "primary": paired_bootstrap(primary_values),
        "secondary": {key: paired_bootstrap(values) for key, values in secondary_values.items()},
        "primary_direction": (
            "target occlusion minus matched control; fills then prompts within image"
        ),
        "reporting_definition": (
            "Valid parsed focal label indicator; invalid JSON or out-of-taxonomy labels "
            "count as unreported"
        ),
        "secondary_inference": "Descriptive exploratory; no multiple-testing significance claim",
    }


def restoration_analysis(rows: list[dict[str, Any]], planned_images: int) -> dict[str, Any]:
    images = _index(rows)
    conditions = (
        "clean",
        "corrupted",
        "no_op",
        "zero",
        "full_clean_state",
        "jspace",
        "ordinary",
        "remainder",
        "wrong_image",
        *RANDOM_ARMS,
    )
    primary_values: dict[str, list[float]] = defaultdict(list)
    arm_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    strata_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    baseline_strata: Counter[str] = Counter()
    observed_identity_errors: list[float] = []
    for identity in sorted(images):
        image = images[identity]
        for prompt_rows in image.values():
            hashes = {
                row.get("prepared_input_sha256")
                for condition, row in prompt_rows.items()
                if condition != "clean" and _eligible(row)
            }
            if len(hashes) > 1:
                raise ValueError("restoration arms do not share the exact corrupted input")
            observed_identity_errors.extend(
                row["component_plus_remainder_error"]
                for row in prompt_rows.values()
                if "component_plus_remainder_error" in row
            )
        if not _complete(image, ("clean", "corrupted")):
            continue
        clean_report = [_reported(image[prompt]["clean"], "lamp broken") for prompt in PROMPTS]
        stratum = (
            "recognized" if all(clean_report) else "omitted" if not any(clean_report) else "mixed"
        )
        baseline_strata[stratum] += 1
        for contrast, controls in (
            ("jspace_minus_random_mean", RANDOM_ARMS),
            ("jspace_minus_ordinary", ("ordinary",)),
            ("jspace_minus_remainder", ("remainder",)),
        ):
            if not _complete(image, ("jspace", *controls)):
                continue
            values = [
                _likelihood(image[prompt]["jspace"], "lamp broken")
                - float(
                    np.mean(
                        [_likelihood(image[prompt][control], "lamp broken") for control in controls]
                    )
                )
                for prompt in PROMPTS
            ]
            value = float(np.mean(values))
            primary_values[contrast].append(value)
            strata_values[f"{contrast}:{stratum}"]["values"].append(value)
        for arm, controls in [(item, (item,)) for item in conditions if item != "corrupted"] + [
            ("random_mean", RANDOM_ARMS)
        ]:
            if not _complete(image, controls):
                continue
            likelihood_changes, report_changes, reports = [], [], []
            recovery_values = []
            recovery_prompt_pairs = 0
            for prompt in PROMPTS:
                baseline = image[prompt]["corrupted"]
                changed_likelihood = float(
                    np.mean(
                        [_likelihood(image[prompt][control], "lamp broken") for control in controls]
                    )
                )
                changed_report = float(
                    np.mean(
                        [_reported(image[prompt][control], "lamp broken") for control in controls]
                    )
                )
                likelihood_changes.append(changed_likelihood - _likelihood(baseline, "lamp broken"))
                report_changes.append(changed_report - _reported(baseline, "lamp broken"))
                reports.append(changed_report)
                if _reported(image[prompt]["clean"], "lamp broken") and not _reported(
                    baseline, "lamp broken"
                ):
                    recovery_values.append(changed_report)
                    recovery_prompt_pairs += 1
            arm_values[arm]["likelihood_change"].append(float(np.mean(likelihood_changes)))
            arm_values[arm]["reporting_change"].append(float(np.mean(report_changes)))
            arm_values[arm]["reporting_rate"].append(float(np.mean(reports)))
            if recovery_values:
                arm_values[arm]["recovery_rate"].append(float(np.mean(recovery_values)))
                arm_values[arm]["recovery_prompt_pairs"].append(float(recovery_prompt_pairs))
    arms: dict[str, Any] = {}
    for arm, metrics in arm_values.items():
        arms[arm] = {
            metric: paired_bootstrap(values)
            for metric, values in metrics.items()
            if metric != "recovery_prompt_pairs"
        }
        arms[arm]["recovery_prompt_pairs"] = int(sum(metrics["recovery_prompt_pairs"]))
        arms[arm]["privileged_reference"] = arm == "full_clean_state"
        arms[arm]["privileged_wrong_image_donor"] = arm == "wrong_image"
    return {
        "planned_images": planned_images,
        "recorded_images": len(images),
        "cell_counts": _counts(rows, planned_images, conditions),
        "baseline_image_strata": dict(baseline_strata),
        "baseline_strata_definition": "Both clean prompts report lamp / both omit / mixed",
        "primary": {
            contrast: paired_bootstrap(primary_values[contrast])
            for contrast in (
                "jspace_minus_random_mean",
                "jspace_minus_ordinary",
                "jspace_minus_remainder",
            )
        },
        "primary_strata_descriptive": {
            key: paired_bootstrap(values["values"]) for key, values in strata_values.items()
        },
        "arms": arms,
        "component_plus_remainder_max_abs_error": max(observed_identity_errors)
        if observed_identity_errors
        else None,
        "recovery_definition": "Lamp reported after patch among clean-recognized/corrupt-omitted "
        "prompt pairs; average seeds then eligible prompts within image",
        "reference_provenance": (
            "privileged_reference denotes only the uncapped full_clean_state comparator; "
            "J100, ordinary and remainder components and matched norm calibration rely on the "
            "privileged target clean state, and wrong_image additionally uses a privileged "
            "training donor, indicated by privileged_wrong_image_donor."
        ),
        "inference": "Clean references are privileged; remainder is not guaranteed orthogonal",
    }


def _rows(directory: Path | None, name: str = "predictions.jsonl") -> list[dict[str, Any]]:
    path = directory / name if directory else None
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path and path.exists()
        else []
    )


def _json(directory: Path | None, name: str) -> dict[str, Any]:
    path = directory / name if directory else None
    return json.loads(path.read_text()) if path and path.exists() else {}


def validate_report_sources(args: argparse.Namespace, protocol: Mapping[str, Any]) -> None:
    """Reject mixed run provenance while allowing honest partial-stage reports."""
    if protocol and protocol.get("protocol_sha256") != stable_hash(
        {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    ):
        raise ValueError("reporting requires the intact frozen cohort protocol")
    for stage in ("probes", "sparse", "regions", "restoration"):
        directory = getattr(args, stage)
        if directory is None:
            continue
        manifest = _json(directory, "manifest.json")
        if stage == "probes":
            source = _json(directory, "protocol.json")
            source_hash = source.get("protocol_sha256")
            metrics = _json(directory, "metrics.json")
            if (
                source.get("model_revision") != PINNED_QWEN_7B.model_revision
                or source_hash
                != stable_hash(
                    {key: value for key, value in source.items() if key != "protocol_sha256"}
                )
                or manifest.get("protocol_sha256") != source_hash
                or (metrics and metrics.get("protocol_sha256") != source_hash)
                or (manifest.get("status") == "completed" and not metrics)
            ):
                raise ValueError(
                    "probe source requires its intact pinned protocol and matching metrics"
                )
        elif stage == "sparse":
            configuration = manifest.get("config", {})
            if (
                manifest.get("model_revision") != PINNED_QWEN_7B.model_revision
                or manifest.get("config_hash") != stable_hash(configuration)
                or configuration.get("test_split_used") is not False
            ):
                raise ValueError(
                    "sparse source requires its intact pinned configuration with test unused"
                )
        elif (
            not protocol
            or manifest.get("model_revision") != PINNED_QWEN_7B.model_revision
            or manifest.get("test_split_used") is not False
            or manifest.get("cache") is not False
            or manifest.get("protocol_sha256") != protocol["protocol_sha256"]
            or manifest.get("config_sha256") != sha256_file(args.config)
        ):
            raise ValueError(
                f"{stage} source does not match the pinned frozen protocol/configuration"
            )


def training_qa_summary(qa: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve measured numerical sensitivity without publishing case-level data."""
    if not qa:
        return {}
    if qa.get("model_revision") != PINNED_QWEN_7B.model_revision or (
        qa.get("test_split_used") is not False or qa.get("validation_split_used") is not False
    ):
        raise ValueError("causal QA aggregate requires pinned7B training-only records")
    checks = qa["checks"]
    if any(not row.get("base_image_id", "").startswith("train:") for row in checks):
        raise ValueError("causal QA aggregate forbids validation and test cases")
    differences = [
        value
        for row in checks
        for value in row.get("batch7_minus_batch1_log_likelihood", {}).values()
    ]
    identity_errors = [
        row["full_clean_state_max_error"] for row in checks if "full_clean_state_max_error" in row
    ]
    return {
        "status": qa["status"],
        "recorded_image_prompt_pairs": len(checks),
        "passed_image_prompt_pairs": sum(row.get("status") == "passed" for row in checks),
        "no_op_parity_pairs": sum(row.get("no_op_parity") is True for row in checks),
        "zero_parity_pairs": sum(row.get("zero_parity") is True for row in checks),
        "random_norm_eligible_pairs": sum(
            row.get("random_all_forwards_eligible") is True for row in checks
        ),
        "full_clean_state_max_error": max(identity_errors) if identity_errors else None,
        "batch7_minus_batch1_candidate_log_likelihood": {
            "unit": "candidate continuation score; descriptive numerical diagnostic",
            "signed": _numeric_summary(differences),
            "absolute": _numeric_summary([abs(value) for value in differences]),
            "interpretation": (
                "Measured BF16 batch-kernel sensitivity, not causal evidence; paired causal "
                "comparisons keep the candidate batch size fixed."
            ),
        },
    }


def _save_figure(figure: Any, output: Path, name: str) -> None:
    for extension in ("png", "svg", "pdf"):
        figure.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")


def render_figures(result: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    probe_groups = result["probes"].get("groups", [])
    layers = (0, 4, 7, 11, 15, 19, 22, 26)
    for axis, (family, position) in zip(
        axes.flat,
        (
            ("closed_set", "image_pooled"),
            ("closed_set", "pre_generation"),
            ("label_free", "image_pooled"),
            ("label_free", "pre_generation"),
        ),
        strict=True,
    ):
        values = np.full((len(EXPECTED_DAMAGE_CLASSES), len(layers)), np.nan)
        for i, label in enumerate(EXPECTED_DAMAGE_CLASSES):
            for j, layer in enumerate(layers):
                scores = [
                    row["probe"]["auroc"]
                    for row in probe_groups
                    if row["family"] == family
                    and row["position"] == position
                    and row["class_name"] == label
                    and row["layer"] == layer
                    and row["probe"]["auroc"] is not None
                ]
                if scores:
                    values[i, j] = np.mean(scores)
        chart = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(layers)), layers)
        axis.set_yticks(range(len(EXPECTED_DAMAGE_CLASSES)), EXPECTED_DAMAGE_CLASSES)
        axis.set_title(f"{family} / {position}")
        axis.set_xlabel("Source layer")
        for i, j in zip(*np.where(np.isfinite(values)), strict=True):
            axis.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if values[i, j] < 0.65 else "black",
            )
        figure.colorbar(chart, ax=axis, label="Probe AUROC")
    figure.suptitle("Supervised readability · mean of two prompt AUROCs · exploratory")
    _save_figure(figure, output, "readability")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    sparse_groups = result["sparse"].get("groups", [])
    for method, style in (("ordinary", "--"), ("jacobian", "-")):
        for layer, color in zip((19, 22, 26), ("#0072B2", "#D55E00", "#009E73"), strict=True):
            groups = sorted(
                [row for row in sparse_groups if row["method"] == method and row["layer"] == layer],
                key=lambda row: row["k"],
            )
            for axis, metric in zip(
                axes,
                ("relative_error_l2_mean", "positive_damage_token_enrichment_mean"),
                strict=True,
            ):
                if groups:
                    axis.plot(
                        [row["k"] for row in groups],
                        [row[metric] for row in groups],
                        style,
                        color=color,
                        marker="o",
                        label=f"{method} L{layer}",
                    )
    axes[0].set_ylabel("Mean relative L2 reconstruction error")
    axes[1].set_ylabel("Mean frozen English-label token enrichment")
    for axis in axes:
        axis.set_xlabel("Sparsity k")
        axis.set_xticks((5, 10, 25))
        axis.grid(alpha=0.2)
        if sparse_groups:
            axis.legend(fontsize=8)
    figure.suptitle("Full eligible vocabulary · heuristic sparse reconstruction")
    _save_figure(figure, output, "sparse-reconstruction")
    plt.close(figure)

    def effects(
        axis: Any, entries: list[tuple[str, dict[str, Any]]], title: str, x_label: str
    ) -> None:
        observed = [(label, entry) for label, entry in entries if entry.get("mean") is not None]
        axis.axvline(0, color="gray", linewidth=1)
        if observed:
            centers = np.asarray([entry["mean"] for _, entry in observed])
            lower = np.asarray([entry["ci95"][0] for _, entry in observed])
            upper = np.asarray([entry["ci95"][1] for _, entry in observed])
            # Percentile intervals can miss their point estimate; display their actual endpoints.
            axis.hlines(range(len(observed)), lower, upper, color="#0072B2", linewidth=2)
            axis.scatter(centers, range(len(observed)), color="#0072B2", zorder=3)
            axis.set_yticks(
                range(len(observed)),
                [f"{label} (n={entry['n_images']})" for label, entry in observed],
            )
            axis.invert_yaxis()
        else:
            axis.text(
                0.5, 0.5, "No complete image pairs available", ha="center", transform=axis.transAxes
            )
            axis.set_yticks([])
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.grid(axis="x", alpha=0.2)

    region = result["regions"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    region_conditions = (
        "target_gray",
        "target_mean",
        "control_gray",
        "control_mean",
        "brightness",
        "blur",
    )
    for axis, metric, title in zip(
        axes,
        ("focal_log_likelihood", "nonfocal_log_likelihood"),
        ("Focal candidate", "Other damage candidates"),
        strict=True,
    ):
        effects(
            axis,
            [
                (condition, region["secondary"].get(f"{condition}:{metric}", {}))
                for condition in region_conditions
            ],
            title,
            "Change from clean (log likelihood)",
        )
    primary = region["primary"]
    figure.suptitle(
        "Region evidence sensitivity · target minus control = "
        + (
            f"{primary['mean']:.3f} (n={primary['n_images']})"
            if primary["mean"] is not None
            else "unavailable"
        )
        + " · paired image bootstrap 95% CI"
    )
    _save_figure(figure, output, "region-grounding")
    plt.close(figure)

    restoration = result["restoration"]
    arms = (
        "clean",
        "full_clean_state",
        "jspace",
        "ordinary",
        "remainder",
        "wrong_image",
        "random_mean",
        "no_op",
        "zero",
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    for axis, metric, metric_label in zip(
        axes,
        ("likelihood_change", "reporting_change"),
        ("Lamp continuation log likelihood", "Lamp reporting indicator"),
        strict=True,
    ):
        effects(
            axis,
            [
                (
                    arm
                    + {
                        "full_clean_state": " (privileged reference)",
                        "wrong_image": " (privileged donor)",
                    }.get(arm, ""),
                    restoration["arms"].get(arm, {}).get(metric, {}),
                )
                for arm in arms
            ],
            metric_label,
            "Change from corrupted",
        )
    figure.suptitle(
        "Clean-reference restoration · random seeds averaged within image · exploratory"
    )
    _save_figure(figure, output, "restoration")
    plt.close(figure)


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    configuration = json.loads(args.config.read_text())
    protocol = json.loads(args.protocol.read_text()) if args.protocol else {}
    validate_report_sources(args, protocol)
    output.mkdir(parents=True, exist_ok=False)
    planned_region = len(protocol.get("cohorts", {}).get("region", {}).get("image_ids", [])) or 240
    planned_restore = (
        len(protocol.get("cohorts", {}).get("restoration", {}).get("image_ids", [])) or 120
    )
    probes = _json(args.probes, "metrics.json")
    safe_probes = {
        key: probes[key]
        for key in (
            "status",
            "groups",
            "completed_settings",
            "planned_settings",
            "elapsed_seconds",
            "protocol_sha256",
            "interpretation",
            "descriptive_macro_bootstrap",
        )
        if key in probes
    }
    sparse = _json(args.sparse, "summary.json")
    safe_sparse = {
        key: sparse[key]
        for key in (
            "groups",
            "completed_cells",
            "failed_cells",
            "selected_images",
            "unique_source_states_expected",
            "expected_cells",
            "attempted_cells",
            "missing_cells",
            "elapsed_seconds",
            "stop_reason",
            "admission",
            "enrichment_caveat",
            "coherence_caveat",
            "remainder_caveat",
        )
        if key in sparse
    }
    region_rows, restoration_rows = _rows(args.regions), _rows(args.restoration)
    mask_metadata = _rows(args.regions, "mask-metadata.jsonl")
    if protocol:
        for stage, rows in (("region", region_rows), ("restoration", restoration_rows)):
            permitted = set(protocol["cohorts"][stage]["image_ids"])
            if any(row["base_image_id"] not in permitted for row in rows):
                raise ValueError("causal row is outside its frozen original-image cohort")
        region_ids = set(protocol["cohorts"]["region"]["image_ids"])
        if any(row["base_image_id"] not in region_ids for row in mask_metadata):
            raise ValueError("region geometry is outside its frozen original-image cohort")
    regions = region_analysis(region_rows, planned_region, mask_metadata)
    restoration = restoration_analysis(restoration_rows, planned_restore)
    qa_path = getattr(args, "training_qa", None)
    training_qa: dict[str, Any] = {}
    if qa_path:
        raw_qa = json.loads(qa_path.read_text())
        if protocol and raw_qa["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("training QA belongs to a different frozen region protocol")
        training_qa = training_qa_summary(raw_qa)
        training_qa["source_file_sha256"] = sha256_file(qa_path)
    primary = []
    for contrast in configuration["primary_contrasts"]:
        stats = (
            regions["primary"]
            if contrast["stage"] == "regions"
            else restoration["primary"][contrast["contrast"]]
        )
        primary.append({**contrast, **stats})
    adjusted = holm_adjust([row["p_value"] for row in primary])
    for row, value in zip(primary, adjusted, strict=True):
        row["holm_p_value"] = value
        row["holm_reject_at_0_05"] = value < 0.05 if value is not None else None
    sources = {}
    for stage in ("probes", "sparse", "regions", "restoration"):
        directory = getattr(args, stage)
        if directory:
            sources[stage] = {
                "manifest_sha256": sha256_file(directory / "manifest.json"),
                "status": _json(directory, "manifest.json").get("status", "unknown"),
            }
    result = {
        "study": configuration["study"],
        "model_revision": configuration["revision"],
        "test_split_used": False,
        "validation_scope": configuration["scope"],
        "configuration_sha256": sha256_file(args.config),
        "sources": sources,
        "probes": safe_probes,
        "sparse": safe_sparse,
        "regions": regions,
        "restoration": restoration,
        "training_qa": training_qa,
        "primary_contrasts": primary,
        "uncertainty": configuration["uncertainty"],
        "disclosures": [
            *configuration["disclosures"],
            regions["mask_geometry"]["selection_limitation"],
            "Canonical scores are complete single-label JSON continuation log likelihoods, "
            "not calibrated label probabilities or the total probability of every multilabel "
            "answer containing that label.",
        ],
    }
    atomic_write_json(output / "aggregate.json", result)
    render_figures(result, output)
    atomic_write_json(
        output / "file-sha256.json",
        {path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.is_file()},
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for stage in ("probes", "sparse", "regions", "restoration", "protocol"):
        parser.add_argument(f"--{stage}", type=Path)
    parser.add_argument("--training-qa", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/cardd-followup.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
