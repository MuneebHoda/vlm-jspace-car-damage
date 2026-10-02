"""Package completed measurements as a private offline viewer and briefing."""
# ruff: noqa: E501 -- HTML/CSS and presentation copy preserve readable literal lines.

from __future__ import annotations

import argparse
import gzip
import html
import importlib
import json
import math
import re
import shutil
import subprocess
import textwrap
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .artifacts import atomic_write_json, atomic_write_text, redact_sensitive, stable_hash
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .data.manifest import _inside_git_worktree

_PRIVATE_KEYS = {
    "image",
    "image_bytes",
    "raw_image",
    "compact_activations",
    "residuals",
    "pixel_values",
    "password",
    "secret",
    "token",
    "authorization",
    "api_key",
}
_PATH_TEXT = re.compile(r"(?<![\w])/(?:[\w.-]+/)+[^\s\"<>]*|\b[A-Za-z]:\\[^\s\"]*")
_ENGINEERING_STAGES = {"smoke", "pilot", "benchmark"}
_MEMORY_COUNTERS = {"peak_vram_bytes"}
_TOKEN_COUNTERS = ("image", "prompt", "user_text", "generated")


def sanitize_record(value: Any) -> Any:
    """Remove local paths, credentials and image/tensor bytes from JSON exports."""
    if isinstance(value, Mapping):
        result = {
            str(key): sanitize_record(item)
            for key, item in value.items()
            if str(key).lower() not in _PRIVATE_KEYS
            and (
                not str(key).lower().endswith(("_path", "_root", "_file", "_bytes"))
                or (
                    str(key).lower() in _MEMORY_COUNTERS
                    and isinstance(item, int)
                    and not isinstance(item, bool)
                    and item >= 0
                )
            )
            and str(key).lower() not in {"path", "file", "dataset_root", "hf_home"}
            and (str(key) != "token_counts" or isinstance(item, Mapping))
            and not isinstance(item, bytes)
        }
        counts = value.get("token_counts")
        if isinstance(counts, Mapping):
            result["token_counts"] = {
                name: counts[name]
                for name in _TOKEN_COUNTERS
                if isinstance(counts.get(name), int)
                and not isinstance(counts[name], bool)
                and counts[name] >= 0
            }
        return result
    if isinstance(value, (list, tuple)):
        return [sanitize_record(item) for item in value if not isinstance(item, bytes)]
    if isinstance(value, str):
        return _PATH_TEXT.sub("<redacted-path>", redact_sensitive(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return None


def load_completed_runs(root: str | Path) -> list[dict[str, Any]]:
    """Read only terminal completed RunStore runs; incomplete cells are never plotted."""
    result: list[dict[str, Any]] = []
    paths = sorted(Path(root).glob("*/manifest.json"))
    manifests = {path.parent.name: json.loads(path.read_text()) for path in paths}
    for path in paths:
        manifest = manifests[path.parent.name]
        if manifest.get("status") != "completed":
            continue
        if any(
            key in manifest.get("config", {})
            for key in ("demo_schema_version", "restoration_schema_version")
        ):
            continue
        run: dict[str, Any] = {
            "manifest": manifest,
            "metrics": {},
            "records": [],
            "timings": [],
            "readout_source_rows": 0,
            "readout_selected_rows": 0,
        }
        metrics_path = path.parent / "metrics.json"
        if metrics_path.is_file():
            run["metrics"] = json.loads(metrics_path.read_text())
        run["source_stages"] = run["metrics"].get("source_stages") or sorted(
            {
                str(manifests[parent].get("config", {}).get("stage", "unknown"))
                for parent in manifest.get("parent_run_ids", [])
                if parent in manifests
            }
        )
        best_checkpoint = max(
            (int(group.get("lens_prompts", 0)) for group in run["metrics"].get("groups", [])),
            default=0,
        )
        timings_path = path.parent / "timings.jsonl"
        if timings_path.is_file():
            run["timings"] = [
                json.loads(line) for line in timings_path.read_text().splitlines() if line.strip()
            ]
        for filename in ("predictions.jsonl", "readouts.jsonl", "perturbations.jsonl"):
            records_path = path.parent / filename
            if filename == "readouts.jsonl" and not records_path.is_file():
                records_path = records_path.with_suffix(".jsonl.gz")
            if records_path.is_file():
                opener = gzip.open if records_path.suffix == ".gz" else open
                with opener(records_path, "rt", encoding="utf-8") as stream:
                    lines = stream
                    for line in lines:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if filename == "readouts.jsonl":
                            run["readout_source_rows"] += 1
                            if (
                                row.get("split") != "validation"
                                or row.get("condition") != "original"
                                or (
                                    row.get("method") == "jacobian"
                                    and int(row.get("lens_prompts", 0)) != best_checkpoint
                                )
                            ):
                                continue
                            run["readout_selected_rows"] += 1
                        if row.get("split") == "test":
                            continue
                        row.setdefault("run_id", manifest["run_id"])
                        source_config = manifests.get(row.get("source_run_id"), {}).get(
                            "config", {}
                        )
                        row.setdefault(
                            "experiment_stage",
                            row.get("source_stage")
                            or source_config.get("stage")
                            or manifest.get("config", {}).get("stage"),
                        )
                        row.setdefault(
                            "model_revision", manifest.get("resources", {}).get("model_revision")
                        )
                        if manifest.get("config", {}).get("stage") == "perturb" and row.get(
                            "conditions"
                        ):
                            for measured in row.pop("conditions"):
                                run["records"].append(
                                    {
                                        **row,
                                        "image_condition": row.get("condition"),
                                        **measured,
                                        "record_type": "perturbations",
                                    }
                                )
                        else:
                            row["record_type"] = filename.removesuffix(".jsonl")
                            run["records"].append(row)
        result.append(run)
    return result


def completion_inventory(root: str | Path) -> list[dict[str, Any]]:
    result = []
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        metrics_path = path.parent / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        result.append(
            sanitize_record(
                {
                    "run_id": manifest.get("run_id"),
                    "status": manifest.get("status"),
                    "run_kind": manifest.get("run_kind"),
                    "config": manifest.get("config"),
                    "model_revision": manifest.get("resources", {}).get("model_revision"),
                    "lens_hash": manifest.get("resources", {}).get("lens_hash"),
                    "diagnostic": manifest.get("diagnostic"),
                    "completed_checkpoints": metrics.get("checkpoints", []),
                    "all_requested_complete": metrics.get("all_requested_complete"),
                    "stop_reason": metrics.get("stop_reason"),
                }
            )
        )
    return result


def _inspection_records(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge exactly identical readouts within one image page, preserving every run's lineage."""
    lineage = {"run_id", "source_run_id", "source_stage", "experiment_stage"}
    selected: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    merged = 0
    for row in rows:
        if row.get("record_type") != "readouts":
            selected.append(row)
            continue
        identity = stable_hash({key: value for key, value in row.items() if key not in lineage})
        provenance = {key: row[key] for key in sorted(lineage) if key in row}
        if identity in seen:
            if provenance not in seen[identity]["measurement_provenance"]:
                seen[identity]["measurement_provenance"].append(provenance)
            merged += 1
        else:
            copied = {**row, "measurement_provenance": [provenance]}
            seen[identity] = copied
            selected.append(copied)
    return selected, merged


def _caption(rows: Sequence[Mapping[str, Any]], lens: bool = False) -> str:
    n = len({row.get("base_image_id", row.get("image_id")) for row in rows})
    split = ",".join(sorted({str(row.get("split", "unspecified")) for row in rows}))
    revision = ",".join(sorted({str(row.get("model_revision", "unknown")) for row in rows}))
    caption = f"N={n} base images; split={split}; model revision={revision}"
    if lens:
        caption += "; lens=" + ",".join(
            sorted(
                {
                    str(row.get("lens_hash") or row.get("lens_checkpoint") or "ordinary")
                    for row in rows
                }
            )
        )
    if any(row.get("experiment_stage") in _ENGINEERING_STAGES for row in rows):
        caption += "; engineering debug / throughput only"
    else:
        caption += "; exploratory" if split == "train" else "; preliminary validation"
    return caption


def _save_figure(fig: Any, output: Path, name: str, caption: str) -> str:
    wrapped = textwrap.fill(caption, 140)
    fig.text(0.03, 0.015, wrapped, fontsize=7, color="#34495e")
    # Full checkpoint hashes can occupy several lines; reserve their caption line height.
    footer = max(0.09, 0.015 + (len(wrapped.splitlines()) * 8.4 + 9) / (fig.get_figheight() * 72))
    fig.tight_layout(rect=(0, footer, 1, 1))
    fig.savefig(output / f"{name}.png", dpi=170)
    fig.savefig(output / f"{name}.pdf")
    return f"{name}.png"


def _exclusive_replaced_retention(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fractions = []
    failures = 0
    for row in rows:
        exclusive = set(row.get("reference_labels", row.get("replaced_true_labels", []))) - set(
            row["true_labels"]
        )
        if not exclusive:
            continue
        predicted = set(row["predicted_labels"]) if row["parse_success"] else set()
        fractions.append(len(exclusive & predicted) / len(exclusive))
        failures += not row["parse_success"]
    return {
        "eligible_cells": len(fractions),
        "parse_failures": failures,
        "any_exclusive_label_retained": sum(value > 0 for value in fractions),
        "mean_retention_fraction_lower_bound": sum(fractions) / len(fractions)
        if fractions
        else None,
    }


def create_figures(
    runs: Sequence[Mapping[str, Any]],
    output: Path,
    primary_interpretation: Mapping[str, Any] | None = None,
) -> list[str]:
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    files: list[str] = []
    predictions = [
        row for run in runs for row in run["records"] if row["record_type"] == "predictions"
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        # Grounding originals are paired references, often reused from the baseline.
        # Keep their canonical/viewer records, but never count them as another baseline.
        if row.get("experiment_stage") == "grounding" and row.get("condition") == "original":
            continue
        groups[
            (
                row["run_id"],
                str(row.get("split")),
                str(row.get("prompt_id")),
                str(row.get("condition", "original")),
            )
        ].append(row)
    ordered_groups = sorted(groups, key=lambda key: (key[1] != "validation", -len(groups[key])))
    for index, (run_id, split, prompt, condition) in enumerate(ordered_groups):
        rows = groups[(run_id, split, prompt, condition)]
        if condition != "original" or split not in {"train", "validation"}:
            continue
        from .experiments import multilabel_metrics

        metrics = multilabel_metrics(rows)
        classes = metrics["per_class"]
        fig, ax = plt.subplots(figsize=(10, 5))
        names = ["Parse success", "Micro P", "Micro R", "Micro F1", "Macro F1", "Exact-set"]
        values = [
            metrics["parse_success_rate"],
            metrics["micro_precision"],
            metrics["micro_recall"],
            metrics["micro_f1"],
            metrics["macro_f1"],
            metrics["exact_set_accuracy"],
        ]
        ax.bar(names, values, color="#167d9a")
        ax.set(ylim=(0, 1), ylabel="Proportion", title=f"CarDD behavioral baseline - {prompt}")
        ax.tick_params(axis="x", rotation=12)
        for number, value in enumerate(values):
            ax.text(number, min(value + 0.02, 0.97), f"{value:.3f}", ha="center")
        files.append(_save_figure(fig, output, f"behavior-{index}", _caption(rows)))
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(
            EXPECTED_DAMAGE_CLASSES,
            [classes[label]["f1"] for label in EXPECTED_DAMAGE_CLASSES],
            color="#167d9a",
        )
        ax.set(ylim=(0, 1), ylabel="F1", title=f"CarDD multilabel baseline - {prompt}")
        ax.tick_params(axis="x", rotation=15)
        for bar, label in zip(bars, EXPECTED_DAMAGE_CLASSES, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"support={classes[label]['support']}",
                ha="center",
                fontsize=8,
            )
        files.append(_save_figure(fig, output, f"baseline-{index}", _caption(rows)))
        plt.close(fig)
        buckets: dict[str, list[dict[str, Any]]] = {"1 label": [], "2 labels": [], "3+ labels": []}
        for row in rows:
            count = len(row.get("true_labels", []))
            buckets["1 label" if count <= 1 else "2 labels" if count == 2 else "3+ labels"].append(
                row
            )
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = [name for name, pool in buckets.items() if pool]
        ax.bar(
            names,
            [
                sum(bool(row.get("exact_set_correct")) for row in buckets[name])
                / len(buckets[name])
                for name in names
            ],
            color="#d97b34",
        )
        ax.set(
            ylim=(0, 1),
            ylabel="Exact-set accuracy",
            title=f"Single-label and multilabel behavior - {prompt}",
        )
        for number, name in enumerate(names):
            ax.text(number, 0.95, f"N={len(buckets[name])}", ha="center")
        files.append(_save_figure(fig, output, f"multilabel-{index}", _caption(rows)))
        plt.close(fig)
    grounding_runs = [
        run for run in runs if run["manifest"].get("config", {}).get("stage") == "grounding"
    ]
    grounding = max(grounding_runs, key=lambda run: len(run["records"]), default=None)
    controls = [
        row
        for row in (grounding["records"] if grounding is not None else [])
        if row.get("record_type") == "predictions"
        and row.get("split") == "validation"
        and row.get("condition") in {"blank", "shuffled"}
    ]
    if controls:
        prompts = sorted({row["prompt_id"] for row in controls})
        fig, axes = plt.subplots(len(prompts), 2, figsize=(11, 4 * len(prompts)), squeeze=False)
        caption = _caption(controls)
        for prompt, row_axes in zip(prompts, axes, strict=True):
            blank = [
                row
                for row in controls
                if row["prompt_id"] == prompt and row["condition"] == "blank"
            ]
            shuffled = [
                row
                for row in controls
                if row["prompt_id"] == prompt and row["condition"] == "shuffled"
            ]
            if blank:
                values = [
                    sum(bool(row.get("predicted_labels")) for row in blank) / len(blank),
                    sum(
                        not bool(row.get("predicted_labels")) and bool(row.get("parse_success"))
                        for row in blank
                    )
                    / len(blank),
                    sum(not bool(row.get("parse_success")) for row in blank) / len(blank),
                ]
                row_axes[0].bar(
                    ["Unsupported\ndamage claim", "Parsed\nabstention", "Parse\nfailure"],
                    values,
                    color="#b8554b",
                )
            row_axes[0].set(
                ylim=(0, 1),
                title=f"{prompt}: blank (N={len(blank)} cells)",
                ylabel="Cell proportion",
            )
            if shuffled:
                retention = _exclusive_replaced_retention(shuffled)
                values = [
                    sum(bool(row.get("exact_set_correct")) for row in shuffled) / len(shuffled),
                    retention["any_exclusive_label_retained"] / retention["eligible_cells"]
                    if retention["eligible_cells"]
                    else 0.0,
                    sum(not bool(row.get("parse_success")) for row in shuffled) / len(shuffled),
                ]
                row_axes[1].bar(
                    [
                        "Displayed-image\nexact-set accuracy",
                        "Any exclusive replaced\nlabel retained",
                        "Parse\nfailure",
                    ],
                    values,
                    color="#167d9a",
                )
                caption += f"; {prompt} exclusive replaced-label retention eligible N={retention['eligible_cells']} cells"
            row_axes[1].set(ylim=(0, 1), title=f"{prompt}: shuffled (N={len(shuffled)} cells)")
        caption += "; failed parses remain in every relevant denominator and count as no retention"
        files.append(_save_figure(fig, output, "grounding", caption))
        plt.close(fig)
    readouts = [row for run in runs for row in run["records"] if row["record_type"] == "readouts"]
    perturbations = [
        row for run in runs for row in run["records"] if row["record_type"] == "perturbations"
    ]
    usable = [
        row
        for row in perturbations
        if row.get("strength") is not None and row.get("max_abs_logit_change") is not None
    ]
    if usable:
        fig, ax = plt.subplots(figsize=(10, 5))
        for control in sorted(
            {str(row.get("condition", row.get("intervention", "unknown"))) for row in usable}
        ):
            rows = [
                row
                for row in usable
                if str(row.get("condition", row.get("intervention", "unknown"))) == control
            ]
            ax.scatter(
                [row["strength"] for row in rows],
                [row["max_abs_logit_change"] for row in rows],
                alpha=0.5,
                label=control,
            )
        ax.set(
            xlabel="Requested perturbation strength",
            ylabel="Maximum absolute logit change",
            title="Raw perturbation sensitivity diagnostics",
        )
        ax.legend(fontsize=8)
        random = [row for row in usable if row.get("condition") == "random"]
        matched = sum(row.get("usable_for_beyond_random_sensitivity") is True for row in random)
        caption = _caption(usable, lens=True)
        if random:
            caption += (
                f"; BF16 norm-matched random controls eligible={matched}/{len(random)}; "
                "raw controls retained; no beyond-random contrast"
            )
        files.append(_save_figure(fig, output, "perturbations", caption))
        plt.close(fig)
    for number, run in enumerate(runs):
        if run.get("timings"):
            timings = run["timings"]
            fig, ax = plt.subplots(figsize=(10, 5))
            cumulative = []
            total = 0.0
            has_wall = all(row.get("wall_elapsed_since_run_start") is not None for row in timings)
            for row in timings:
                total += row.get("jacobian_compute_seconds", row["seconds"])
                cumulative.append(row["wall_elapsed_since_run_start"] if has_wall else total)
            ax.plot([row["n_prompts"] for row in timings], cumulative, marker="o", color="#167d9a")
            ax.set(
                xlabel="Completed fitting prompts",
                ylabel="Wall seconds since current run start"
                if has_wall
                else "Jacobian compute seconds only",
                title="Full-width Jacobian lens fitting cost",
            )
            caption = (
                f"N={len(timings)} current-run prompt updates; split=generic WikiText-103 corpus; model revision={run['manifest']['resources']['model_revision']}; lens checkpoints="
                + ",".join(str(cp["sha256"]) for cp in run["metrics"].get("checkpoints", []))
            )
            caption += (
                "; wall includes setup and CPU writes; excludes historical parent runs"
                if has_wall
                else "; legacy compute timing excludes checkpoint I/O; elapsed wall curve unavailable"
            )
            files.append(_save_figure(fig, output, f"fitting-cost-{number}", caption))
            plt.close(fig)
    files.extend(_readout_figures(runs, readouts, output, plt))
    files.extend(_paired_class_figures(runs, readouts, output, plt))
    files.extend(
        _paired_sensitivity_figures(primary_interpretation or {}, perturbations, output, plt)
    )
    return files


def _paired_sensitivity_figures(
    interpretation: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    output: Path,
    plt: Any,
) -> list[str]:
    """Render already computed, eligibility-checked contrasts without choosing a favorable slice."""
    files = []
    for number, run in enumerate(interpretation.get("perturbations", [])):
        grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for pair in run.get("paired_beyond_random", []):
            grouped[(pair.get("layer"), pair.get("position"), pair.get("coordinate"))].append(pair)
        for scope_number, (scope, pairs) in enumerate(grouped.items()):
            prompts = sorted({str(row["prompt_id"]) for row in pairs})
            fig, axes = plt.subplots(len(prompts), 3, figsize=(13, 4 * len(prompts)), squeeze=False)
            for prompt, row_axes in zip(prompts, axes, strict=True):
                for field, ax in zip(
                    ("max_abs_logit_change", "l2_logit_change", "kl_baseline_to_changed"),
                    row_axes,
                    strict=True,
                ):
                    for comparison, color in (
                        ("positive minus matched random", "#167d9a"),
                        ("negative minus matched random", "#b8554b"),
                    ):
                        valid = sorted(
                            [
                                row
                                for row in pairs
                                if row["prompt_id"] == prompt
                                and row["comparison"] == comparison
                                and row.get(field + "_difference_mean") is not None
                            ],
                            key=lambda row: row["strength"],
                        )
                        counts = [row["n_matched_pairs"] for row in valid]
                        label = f"{comparison.split()[0]} - random"
                        if counts:
                            label += f" (N={min(counts)}-{max(counts)})"
                        ax.plot(
                            [row["strength"] for row in valid],
                            [row[field + "_difference_mean"] for row in valid],
                            color=color,
                            marker="o",
                            label=label,
                        )
                        intervals = [
                            row for row in valid if row.get(field + "_difference_ci95") is not None
                        ]
                        ax.fill_between(
                            [row["strength"] for row in intervals],
                            [row[field + "_difference_ci95"][0] for row in intervals],
                            [row[field + "_difference_ci95"][1] for row in intervals],
                            color=color,
                            alpha=0.2,
                        )
                    ax.axhline(0, color="#8294a2", linewidth=1)
                    strengths = sorted({row["strength"] for row in pairs})
                    ax.set_xticks(
                        strengths, [f"{value:g}" for value in strengths], rotation=45, ha="right"
                    )
                    ax.set(
                        title=f"{prompt}: {field.replace('_', ' ')}",
                        xlabel="Configured strength",
                        ylabel="Paired target minus matched random",
                    )
                    ax.legend(fontsize=7)
            fig.suptitle(
                f"Norm-matched sensitivity: layer {scope[0]}, {scope[1]}, coordinate {scope[2]}",
                fontsize=15,
            )
            related = [
                row
                for row in rows
                if row.get("run_id") == run.get("run_id")
                and row.get("layer") == scope[0]
                and row.get("position") == scope[1]
            ]
            caption = (
                _caption(related, lens=True)
                + "; 2000 base-image paired bootstrap 95% CIs; actual norms within 1%; one seed-17 random direction shared across images; negative eligibility independently checked; no semantic steering"
            )
            files.append(
                _save_figure(fig, output, f"paired-sensitivity-{number}-{scope_number}", caption)
            )
            plt.close(fig)
    return files


def _fixed_readout(row: Mapping[str, Any], condition: str = "original") -> bool:
    return (
        row.get("split") == "validation"
        and row.get("protocol") == "label_free"
        and row.get("prompt_id") == "label_free_v1"
        and row.get("position") == "pre_generation"
        and row.get("condition") == condition
    )


def _primary_readout_slice(
    runs: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any] | None, list[Mapping[str, Any]], int]:
    candidates = []
    for run in runs:
        if run.get("source_stages") and set(run["source_stages"]).issubset(_ENGINEERING_STAGES):
            continue
        groups = [row for row in run["metrics"].get("groups", []) if _fixed_readout(row)]
        if groups:
            checkpoints = {int(row.get("lens_prompts", 0)) for row in groups}
            candidates.append(
                (max(int(row["n_base_images"]) for row in groups), len(checkpoints), run, groups)
            )
    if not candidates:
        return None, [], 0
    _, _, run, groups = max(
        candidates, key=lambda value: (value[0], value[1], value[2]["manifest"]["run_id"])
    )
    largest = max(int(row.get("lens_prompts", 0)) for row in groups)
    selected = [
        row
        for row in groups
        if row["method"] == "ordinary" or int(row.get("lens_prompts", 0)) == largest
    ]
    return run, selected, largest


def _paired_class_figures(
    runs: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], output: Path, plt: Any
) -> list[str]:
    """Use a fixed slice and every class/layer; never select favorable token or layer results."""
    files = []
    run, groups, largest = _primary_readout_slice(runs)
    if run is not None:
        related = [
            row
            for row in rows
            if row["run_id"] == run["manifest"]["run_id"] and _fixed_readout(row)
        ]
        caption = (
            _caption(related, lens=True)
            + f"; label_free_v1 / pre_generation; largest completed lens={largest}"
        )
        source_layers = sorted(
            run["manifest"].get("config", {}).get("source_layers")
            or {row["layer"] for row in groups}
        )
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
        for method, ax in zip(("ordinary", "jacobian"), axes, strict=True):
            values = [
                [
                    next(
                        (
                            row["auroc"]
                            for row in groups
                            if row["method"] == method
                            and row["class_name"] == label
                            and row["layer"] == layer
                            and row.get("auroc") is not None
                        ),
                        float("nan"),
                    )
                    for layer in source_layers
                ]
                for label in EXPECTED_DAMAGE_CLASSES
            ]
            image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(source_layers)), source_layers, fontsize=12)
            ax.set_yticks(range(len(EXPECTED_DAMAGE_CLASSES)), EXPECTED_DAMAGE_CLASSES, fontsize=13)
            ax.set_title(
                "Ordinary" if method == "ordinary" else f"Jacobian ({largest} fitting prompts)",
                fontsize=18,
            )
            ax.set_xlabel("Declared decoder source layer", fontsize=13)
            for class_index, row_values in enumerate(values):
                for layer_index, value in enumerate(row_values):
                    if math.isfinite(value):
                        ax.text(
                            layer_index,
                            class_index,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=12,
                            color="white" if value < 0.6 else "#142c3e",
                        )
            fig.colorbar(image, ax=ax, label="AUROC")
        files.append(
            _save_figure(
                fig,
                output,
                "readout-overview-auroc",
                caption
                + f"; all {len(source_layers)} declared source layers; final target capture is excluded from primary readout scoring",
            )
        )
        plt.close(fig)
        rank_panels = [
            (method, bucket, name)
            for bucket, name in (
                ("correct_true_class", "class predicted"),
                ("incorrect_true_class", "class omitted"),
            )
            for method in ("ordinary", "jacobian")
        ]
        ranks = [
            math.log10(row[bucket]["mean_rank"])
            for row in groups
            if row["layer"] in source_layers
            for bucket in ("correct_true_class", "incorrect_true_class")
            if row[bucket]["mean_rank"] is not None and row[bucket]["mean_rank"] > 0
        ]
        rank_ceiling = max(1, math.ceil(max(ranks, default=1)))
        fig, axes = plt.subplots(2, 2, figsize=(16, 5.8))
        for (method, bucket, name), ax in zip(rank_panels, axes.flat, strict=True):
            values, labels = [], []
            for label in EXPECTED_DAMAGE_CLASSES:
                selected = [
                    row for row in groups if row["method"] == method and row["class_name"] == label
                ]
                support = selected[0][bucket]["n"] if selected else 0
                labels.append(f"{label} (N={support})")
                values.append(
                    [
                        next(
                            (
                                math.log10(row[bucket]["mean_rank"])
                                for row in selected
                                if row["layer"] == layer
                                and row[bucket]["mean_rank"] is not None
                                and row[bucket]["mean_rank"] > 0
                            ),
                            float("nan"),
                        )
                        for layer in source_layers
                    ]
                )
            ax.set_facecolor("#dfe5eb")
            image = ax.imshow(values, vmin=0, vmax=rank_ceiling, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(source_layers)), source_layers, fontsize=12)
            ax.set_yticks(range(len(labels)), labels, fontsize=12)
            ax.set_title(f"{method.title()} / {name}", fontsize=16)
            ax.set_xlabel("Declared decoder source layer", fontsize=12)
            for class_index, row_values in enumerate(values):
                for layer_index, value in enumerate(row_values):
                    ax.text(
                        layer_index,
                        class_index,
                        f"{value:.2f}" if math.isfinite(value) else "—",
                        ha="center",
                        va="center",
                        fontsize=11,
                        color="white" if value > 0.4 * rank_ceiling else "#142c3e",
                    )
            fig.colorbar(image, ax=ax, label="log10 mean rank")
        files.append(
            _save_figure(
                fig,
                output,
                "readout-overview-class-rank",
                caption
                + "; same class-specific cohorts; shared log10 rank scale, lower is better; gray/— means missing; all declared sources, with full curves retained separately",
            )
        )
        plt.close(fig)
        for metric in ("auroc", "recall_at_10"):
            fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
            for label, ax in zip(EXPECTED_DAMAGE_CLASSES, axes.flat, strict=True):
                for method, color in (("ordinary", "#167d9a"), ("jacobian", "#dc7e32")):
                    selected = sorted(
                        [
                            row
                            for row in groups
                            if row["class_name"] == label and row["method"] == method
                        ],
                        key=lambda row: row["layer"],
                    )
                    valid = [
                        row
                        for row in selected
                        if (row.get("auroc") if metric == "auroc" else row["positive"].get(metric))
                        is not None
                    ]
                    ax.plot(
                        [row["layer"] for row in valid],
                        [
                            row["auroc"] if metric == "auroc" else row["positive"][metric]
                            for row in valid
                        ],
                        marker="o",
                        color=color,
                        label=method,
                    )
                support = next(
                    (row["positive"]["n"] for row in groups if row["class_name"] == label), 0
                )
                ax.set(
                    title=f"{label} (positive N={support})",
                    ylim=(0, 1),
                    xlabel="Source layer",
                    ylabel="AUROC" if metric == "auroc" else "Positive Recall@10",
                )
                ax.legend(fontsize=8)
            fig.suptitle(
                f"Matched ordinary / Jacobian - {'AUROC' if metric == 'auroc' else 'Recall@10'}",
                fontsize=16,
            )
            files.append(_save_figure(fig, output, f"paired-class-{metric}", caption))
            plt.close(fig)
        paired = [
            row
            for row in run["metrics"].get("paired_ordinary_jacobian", [])
            if _fixed_readout(row) and int(row["lens_prompts"]) == largest
        ]
        for metric in ("auroc_difference", "recall_at_10_difference"):
            fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
            for label, ax in zip(EXPECTED_DAMAGE_CLASSES, axes.flat, strict=True):
                valid = sorted(
                    [
                        row
                        for row in paired
                        if row["class_name"] == label and row.get(metric) is not None
                    ],
                    key=lambda row: row["layer"],
                )
                ax.plot(
                    [row["layer"] for row in valid],
                    [row[metric] for row in valid],
                    marker="o",
                    color="#167d9a",
                )
                intervals = [row for row in valid if row.get(metric + "_ci95") is not None]
                ax.fill_between(
                    [row["layer"] for row in intervals],
                    [row[metric + "_ci95"][0] for row in intervals],
                    [row[metric + "_ci95"][1] for row in intervals],
                    color="#167d9a",
                    alpha=0.2,
                    label="Paired bootstrap 95% CI",
                )
                ax.axhline(0, color="#8294a2", linewidth=1)
                ax.set(title=label, xlabel="Source layer", ylabel="Jacobian minus ordinary")
                ax.legend(fontsize=7)
            fig.suptitle(metric.replace("_", " ") + " - all classes/layers", fontsize=16)
            files.append(
                _save_figure(
                    fig,
                    output,
                    f"paired-class-{metric}",
                    caption + "; base-image paired bootstrap; 95% intervals",
                )
            )
            plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True)
        for label, ax in zip(EXPECTED_DAMAGE_CLASSES, axes.flat, strict=True):
            for method, color in (("ordinary", "#167d9a"), ("jacobian", "#dc7e32")):
                selected = sorted(
                    [
                        row
                        for row in groups
                        if row["class_name"] == label and row["method"] == method
                    ],
                    key=lambda row: row["layer"],
                )
                for bucket, style, name in (
                    ("correct_true_class", "-", "class predicted"),
                    ("incorrect_true_class", "--", "class omitted"),
                ):
                    valid = [row for row in selected if row[bucket]["mean_rank"] is not None]
                    count = valid[0][bucket]["n"] if valid else 0
                    ax.plot(
                        [row["layer"] for row in valid],
                        [row[bucket]["mean_rank"] for row in valid],
                        style,
                        color=color,
                        marker="o",
                        label=f"{method} / {name} (N={count})",
                    )
            ax.set(title=label, xlabel="Source layer", ylabel="Mean true-concept rank (log)")
            ax.set_yscale("log")
            ax.legend(fontsize=7)
        fig.suptitle("True-concept rank within each class - predicted versus omitted", fontsize=16)
        files.append(
            _save_figure(
                fig,
                output,
                "correct-incorrect-class-rank",
                caption + "; class-specific final-output linkage; lower ranks are better",
            )
        )
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True)
        for label, ax in zip(EXPECTED_DAMAGE_CLASSES, axes.flat, strict=True):
            for method, color in (("ordinary", "#167d9a"), ("jacobian", "#dc7e32")):
                selected = sorted(
                    [
                        row
                        for row in groups
                        if row["class_name"] == label and row["method"] == method
                    ],
                    key=lambda row: row["layer"],
                )
                for bucket, style in (("positive", "-"), ("negative", "--")):
                    valid = [row for row in selected if row[bucket].get("mean_score") is not None]
                    count = valid[0][bucket]["n"] if valid else 0
                    ax.plot(
                        [row["layer"] for row in valid],
                        [row[bucket]["mean_score"] for row in valid],
                        style,
                        color=color,
                        marker="o",
                        label=f"{method} / {bucket} (N={count})",
                    )
            ax.set(title=label, xlabel="Source layer", ylabel="Mean frozen concept score")
            ax.legend(fontsize=7)
        fig.suptitle(
            "Concept scores within each class - positive versus negative images", fontsize=16
        )
        files.append(_save_figure(fig, output, "positive-negative-class-score", caption))
        plt.close(fig)
        multilabel = [
            row
            for row in run["metrics"].get("multilabel", [])
            if _fixed_readout(row)
            and (row["method"] == "ordinary" or int(row.get("lens_prompts", 0)) == largest)
        ]
        if multilabel:
            fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
            metrics = (
                ("mean_true_label_recall_at_10", "Mean true-label Recall@10"),
                ("all_true_labels_recovered_at_10", "All true labels recovered@10"),
                ("false_extra_concepts_at_10_mean", "Mean false extra concepts@10"),
            )
            for column, bucket in enumerate(("one", "two", "three_plus")):
                for index, (metric, name) in enumerate(metrics):
                    ax = axes[index, column]
                    for method, color in (("ordinary", "#167d9a"), ("jacobian", "#dc7e32")):
                        valid = sorted(
                            [
                                row
                                for row in multilabel
                                if row["method"] == method and row[bucket][metric] is not None
                            ],
                            key=lambda row: row["layer"],
                        )
                        count = valid[0][bucket]["n_base_images"] if valid else 0
                        ax.plot(
                            [row["layer"] for row in valid],
                            [row[bucket][metric] for row in valid],
                            marker="o",
                            color=color,
                            label=f"{method} (N={count})",
                        )
                    ax.set(title=bucket.replace("_", " "), xlabel="Source layer", ylabel=name)
                    if index < 2:
                        ax.set_ylim(0, 1)
                    ax.legend(fontsize=7)
            fig.suptitle("Internal multilabel recovery - fixed validation slice", fontsize=16)
            files.append(_save_figure(fig, output, "internal-multilabel-recovery", caption))
            plt.close(fig)
    for number, control_run in enumerate(runs):
        pairs = [
            row
            for row in control_run["metrics"].get("visual_control_pairs", [])
            if row.get("condition") in {"blank", "shuffled"}
            and _fixed_readout(row, str(row["condition"]))
        ]
        if not pairs or (
            control_run.get("source_stages")
            and set(control_run["source_stages"]).issubset(_ENGINEERING_STAGES)
        ):
            continue
        checkpoint = max(int(row.get("lens_prompts", 0)) for row in pairs)
        for method in ("ordinary", "jacobian"):
            selected = [
                row
                for row in pairs
                if row["method"] == method
                and (method == "ordinary" or int(row["lens_prompts"]) == checkpoint)
            ]
            if not selected:
                continue
            fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True)
            for label, ax in zip(EXPECTED_DAMAGE_CLASSES, axes.flat, strict=True):
                for condition, color in (("blank", "#b8554b"), ("shuffled", "#167d9a")):
                    valid = sorted(
                        [
                            row
                            for row in selected
                            if row["class_name"] == label
                            and row["condition"] == condition
                            and row.get("original_positive_score_change_mean") is not None
                        ],
                        key=lambda row: row["layer"],
                    )
                    count = valid[0]["n_original_positive"] if valid else 0
                    ax.plot(
                        [row["layer"] for row in valid],
                        [row["original_positive_score_change_mean"] for row in valid],
                        color=color,
                        marker="o",
                        label=f"{condition} (positive N={count})",
                    )
                    intervals = [
                        row
                        for row in valid
                        if row.get("original_positive_score_change_ci95") is not None
                    ]
                    ax.fill_between(
                        [row["layer"] for row in intervals],
                        [row["original_positive_score_change_ci95"][0] for row in intervals],
                        [row["original_positive_score_change_ci95"][1] for row in intervals],
                        color=color,
                        alpha=0.2,
                    )
                ax.axhline(0, color="#8294a2", linewidth=1)
                ax.set(
                    title=label, xlabel="Source layer", ylabel="Score change: control - original"
                )
                ax.legend(fontsize=7)
            fig.suptitle(f"Visual-control paired score changes - {method}", fontsize=16)
            related = [
                row
                for row in rows
                if row["run_id"] == control_run["manifest"]["run_id"]
                and row.get("method") == method
            ]
            caption = (
                _caption(related, lens=True)
                + "; label_free_v1 / pre_generation; original-positive concepts; paired base-image 95% CIs"
            )
            files.append(
                _save_figure(fig, output, f"visual-control-pairs-{number}-{method}", caption)
            )
            plt.close(fig)
    return files


def _readout_figures(
    runs: Sequence[Mapping[str, Any]], rows: list[dict[str, Any]], output: Path, plt: Any
) -> list[str]:
    """Plot precomputed class/layer metrics without pooling incompatible protocols."""
    files: list[str] = []
    for number, run in enumerate(runs):
        if run.get("source_stages") and set(run["source_stages"]).issubset(_ENGINEERING_STAGES):
            continue
        all_metrics = run["metrics"].get("groups", [])
        preferred_protocol = (
            "label_free"
            if any(metric.get("protocol") == "label_free" for metric in all_metrics)
            else "closed_set"
        )
        primary_metrics = [
            metric
            for metric in all_metrics
            if metric.get("condition") == "original"
            and metric.get("split") == "validation"
            and metric.get("protocol") == preferred_protocol
            and metric.get("position") == "pre_generation"
        ]
        primary_prompt = min(
            (str(metric.get("prompt_id")) for metric in primary_metrics), default=""
        )
        best_checkpoint = max(
            (int(metric.get("lens_prompts", 0)) for metric in primary_metrics), default=0
        )
        grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for metric in primary_metrics:
            if str(metric.get("prompt_id")) != primary_prompt or (
                metric.get("method") != "ordinary"
                and int(metric.get("lens_prompts", 0)) != best_checkpoint
            ):
                continue
            key = tuple(
                metric.get(field)
                for field in (
                    "split",
                    "protocol",
                    "prompt_id",
                    "condition",
                    "position",
                    "method",
                    "lens_prompts",
                    "lens_hash",
                )
            )
            grouped[key].append(metric)
        for group_index, (key, metrics) in enumerate(grouped.items()):
            layers = sorted({metric["layer"] for metric in metrics})
            classes = list(EXPECTED_DAMAGE_CLASSES)
            heatmap = [
                [
                    next(
                        (
                            metric["auroc"]
                            for metric in metrics
                            if metric["class_name"] == label
                            and metric["layer"] == layer
                            and metric.get("auroc") is not None
                        ),
                        float("nan"),
                    )
                    for layer in layers
                ]
                for label in classes
            ]
            fig, ax = plt.subplots(figsize=(10, 5))
            image = ax.imshow(heatmap, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(layers)), layers)
            ax.set_yticks(range(len(classes)), classes)
            ax.set(
                xlabel="Decoder source layer",
                title=f"Class recoverability AUROC - {key[1]} / {key[4]} / {key[5]}",
            )
            fig.colorbar(image, ax=ax, label="AUROC")
            related = [
                row
                for row in rows
                if row["run_id"] == run["manifest"]["run_id"]
                and tuple(
                    row.get(field)
                    for field in (
                        "split",
                        "protocol",
                        "prompt_id",
                        "condition",
                        "position",
                        "method",
                        "lens_prompts",
                        "lens_hash",
                    )
                )
                == key
            ]
            files.append(
                _save_figure(
                    fig,
                    output,
                    f"recoverability-{number}-{group_index}",
                    _caption(related, lens=True),
                )
            )
            plt.close(fig)
        paired = run["metrics"].get("paired_ordinary_jacobian", [])
        by_checkpoint: dict[int, list[float]] = defaultdict(list)
        for metric in paired:
            if (
                metric.get("auroc_difference") is not None
                and metric.get("split") == "validation"
                and metric.get("condition") == "original"
                and metric.get("protocol") == preferred_protocol
                and metric.get("position") == "pre_generation"
                and str(metric.get("prompt_id")) == primary_prompt
            ):
                by_checkpoint[int(metric["lens_prompts"])].append(float(metric["auroc_difference"]))
        if by_checkpoint:
            fig, ax = plt.subplots(figsize=(9, 5))
            counts = sorted(by_checkpoint)
            ax.plot(
                counts,
                [sum(by_checkpoint[count]) / len(by_checkpoint[count]) for count in counts],
                marker="o",
            )
            ax.axhline(0, color="#8294a2", linewidth=1)
            ax.set(
                xlabel="Fitting prompts in completed checkpoint",
                ylabel="Mean paired AUROC difference",
                title="Jacobian readout minus ordinary readout",
            )
            related = [row for row in rows if row["run_id"] == run["manifest"]["run_id"]]
            files.append(
                _save_figure(
                    fig, output, f"checkpoint-quality-{number}", _caption(related, lens=True)
                )
            )
            plt.close(fig)
    return files


_STYLE = """body{margin:0;background:#f4f7fa;color:#142c3e;font:16px system-ui}main{box-sizing:border-box;max-width:1220px;margin:auto;padding:36px}h1{font-size:38px}h2{font-size:28px}p{line-height:1.5}input,select,button{font:inherit;padding:8px;margin:5px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ccd8e2;padding:8px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;word-break:break-word}.slide{box-sizing:border-box;background:white;break-after:page}small{color:#546c7e} @media print{body{background:white}main{padding:0}nav{display:none}}"""
_BRIEFING_STYLE = """main{max-width:1280px;padding:0}.slide{height:720px;padding:28px;display:grid;grid-template-rows:18px 60px auto minmax(0,1fr);gap:10px}.slide h1{margin:0;font-size:32px;line-height:1.1}.slide p{margin:0;font-size:16px;line-height:1.35}.slide img{width:100%;height:100%;max-height:420px;object-fit:contain}@media print{.slide{height:100vh}}"""


def viewer_html(
    records: Sequence[Mapping[str, Any]],
    figures: Sequence[str] = (),
    columns: Sequence[str] | None = None,
) -> str:
    data = (
        json.dumps(sanitize_record(records), allow_nan=False)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    selector_keys = ["condition", "layer", "position"]
    if columns is not None:
        selector_keys.extend(["method", "lens_prompts"])
    extra_filters = "".join(
        f"<label>{key.replace('_', ' ').title()} <select id={key}><option value=''>All</option></select></label>"
        for key in selector_keys[3:]
    )
    default_columns = [
        "image_id",
        "class_name",
        "true_labels",
        "predicted_labels",
        "exact_set_correct",
        "prompt_id",
        "condition",
        "layer",
        "position",
        "method",
        "score",
        "rank",
        "lens_prompts",
        "lens_hash",
        "latency_seconds",
        "peak_vram_bytes",
        "usable_for_beyond_random_sensitivity",
        "norm_match_error_fraction",
        "run_id",
        "inspection_page",
    ]
    columns = list(columns) if columns is not None else default_columns
    gallery = "".join(
        f"<p><a href='{html.escape(name)}'>{html.escape(name)}</a></p>" for name in figures
    )
    return f"""<!doctype html><html><meta charset=utf-8><title>CarDD experiment results</title><style>{_STYLE}</style><main>
<h1>CarDD experiment results</h1><p>Completed measurements only. Test data and image bytes are excluded. Select any row to inspect all exported fields.</p>
<p>Per-image layer pages show validation original-image ordinary readouts and the latest completed Jacobian checkpoint per run. Exactly identical readouts share one row with every run listed in measurement_provenance. All checkpoint aggregate metrics remain in metrics.json. Canonical gzip run artifacts retain every raw measurement.</p>
<details><summary>Completed figures</summary>{gallery}</details>
<label>Search all fields <input id=q type=search></label><label>Correctness <select id=correct><option value=''>All</option><option value=true>Correct</option><option value=false>Incorrect</option></select></label>
<label>Condition <select id=condition><option value=''>All</option></select></label><label>Layer <select id=layer><option value=''>All</option></select></label><label>Position <select id=position><option value=''>All</option></select></label>{extra_filters}<p id=count></p>
<nav><button id=prev>Previous 100</button><span id=page></span><button id=next>Next 100</button></nav>
<div style='overflow:auto'><table><thead><tr>{"".join("<th>" + html.escape(x) + "</th>" for x in columns)}</tr></thead><tbody id=rows></tbody></table></div><h2>Selected record</h2><pre id=detail>Select a row.</pre>
<script type=application/json id=data>{data}</script><script>
const records=JSON.parse(document.getElementById('data').textContent), cols={json.dumps(columns)}, selectorKeys={json.dumps(selector_keys)};
for(const key of selectorKeys){{const select=document.getElementById(key);const values=[...new Set(records.map(r=>r[key]).filter(v=>v!==undefined&&v!==null).map(String))].sort((a,b)=>a.localeCompare(b,undefined,{{numeric:true}}));for(const value of values){{const option=document.createElement('option');option.value=value;option.textContent=value;select.append(option)}}}}
let page=0, lastCount=0; const pageSize=100;
function refresh(){{const q=document.getElementById('q').value.toLowerCase(), c=document.getElementById('correct').value;const selectors=selectorKeys.map(key=>[key,document.getElementById(key).value]);
const filtered=records.filter(r=>(!q||JSON.stringify(r).toLowerCase().includes(q))&&(!c||String(r.exact_set_correct??r.correct)===c)&&selectors.every(([key,value])=>!value||String(r[key])===value));
lastCount=filtered.length; page=Math.min(page,Math.max(0,Math.ceil(lastCount/pageSize)-1));
document.getElementById('page').textContent=' Page '+(page+1)+' of '+Math.max(1,Math.ceil(lastCount/pageSize))+' ';
document.getElementById('count').textContent=filtered.length+' matching records';const body=document.getElementById('rows');body.replaceChildren();
for(const r of filtered.slice(page*pageSize,(page+1)*pageSize)){{const tr=document.createElement('tr');tr.tabIndex=0;const show=()=>document.getElementById('detail').textContent=JSON.stringify(r,null,2);tr.onclick=show;tr.onkeydown=e=>{{if(e.key==='Enter')show()}};
for(const key of cols){{const td=document.createElement('td');if(key==='inspection_page'&&typeof r[key]==='string'&&/^images[/][a-f0-9]+[.]html$/.test(r[key])){{const link=document.createElement('a');link.href=r[key];link.textContent='Layer records';td.append(link)}}else td.textContent=r[key]===undefined?'':JSON.stringify(r[key]);tr.append(td)}}body.append(tr)}}}}
for(const id of ['q','correct',...selectorKeys])document.getElementById(id).addEventListener('input',()=>{{page=0;refresh()}});
document.getElementById('prev').onclick=()=>{{page=Math.max(0,page-1);refresh()}};
document.getElementById('next').onclick=()=>{{if((page+1)*pageSize<lastCount)page++;refresh()}};
refresh();</script></main></html>"""


def aggregate_readouts(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    fields = ("split", "protocol", "prompt_id", "condition", "layer", "position", "class_name")
    records = []
    for run in runs:
        paired: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for pair in run["metrics"].get("paired_ordinary_jacobian", []):
            paired[tuple(pair.get(key) for key in fields)].append(pair)
        for group in run["metrics"].get("groups", []):
            if group.get("split") == "test":
                continue
            entry = dict(group, run_id=run["manifest"]["run_id"])
            entry["model_revision"] = run["manifest"].get("resources", {}).get("model_revision")
            entry["source_stages"] = run.get("source_stages", [])
            entry["positive_recall_at_10"] = group.get("positive", {}).get("recall_at_10")
            entry["positive_mean_rank"] = group.get("positive", {}).get("mean_rank")
            checkpoint = (group.get("lens_prompts"), group.get("lens_hash"))
            entry["paired_ordinary_jacobian"] = [
                pair
                for pair in paired[tuple(group.get(key) for key in fields)]
                if group.get("method") == "ordinary"
                or (pair.get("lens_prompts"), pair.get("lens_hash")) == checkpoint
            ]
            records.append(entry)
    return records


def scientific_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Describe completed fixed metrics; no favorable layer/token selection or causal inference."""
    from .experiments import multilabel_metrics

    summary: dict[str, Any] = {
        "scope": "preliminary validation; 374 test images untouched",
        "readout_policy": "validation/original label_free_v1/pre_generation; largest completed checkpoint; every captured class/layer; descriptive unadjusted paired intervals",
        "behavior": None,
        "grounding": None,
        "readout": None,
        "perturbation": None,
    }
    baseline_runs = [
        run
        for run in runs
        if run["manifest"].get("config", {}).get("stage") == "baseline"
        and run["manifest"].get("config", {}).get("subset") == "validation"
    ]
    if baseline_runs:
        baseline = max(baseline_runs, key=lambda run: len(run["records"]))
        rows = [
            row
            for row in baseline["records"]
            if row.get("record_type") == "predictions" and row.get("condition") == "original"
        ]
        summary["behavior"] = {
            "source_run_id": baseline["manifest"]["run_id"],
            "n_base_images": len({row.get("base_image_id", row["image_id"]) for row in rows}),
            "prompt_consistency": multilabel_metrics(rows)["prompt_consistency"],
            "prompts": {
                prompt: {
                    **multilabel_metrics([row for row in rows if row["prompt_id"] == prompt]),
                    "three_plus": multilabel_metrics(
                        [
                            row
                            for row in rows
                            if row["prompt_id"] == prompt and len(row["true_labels"]) >= 3
                        ]
                    ),
                }
                for prompt in sorted({row["prompt_id"] for row in rows})
            },
        }
    grounding_runs = [
        run for run in runs if run["manifest"].get("config", {}).get("stage") == "grounding"
    ]
    if grounding_runs:
        grounding = max(grounding_runs, key=lambda run: len(run["records"]))
        rows = [
            row
            for row in grounding["records"]
            if row.get("record_type") == "predictions" and row.get("split") == "validation"
        ]
        per_prompt = {}
        for prompt in sorted({row["prompt_id"] for row in rows}):
            blank = [
                row for row in rows if row["prompt_id"] == prompt and row["condition"] == "blank"
            ]
            shuffled = [
                row for row in rows if row["prompt_id"] == prompt and row["condition"] == "shuffled"
            ]
            changed = [
                row for row in blank if row.get("prediction_changed_from_original") is not None
            ]
            per_prompt[prompt] = {
                "blank_cells": len(blank),
                "blank_parse_failures": sum(not row["parse_success"] for row in blank),
                "unsupported_claims": sum(bool(row["predicted_labels"]) for row in blank),
                "parsed_abstentions": sum(
                    row["parse_success"] and not row["predicted_labels"] for row in blank
                ),
                "blank_output_changes": sum(
                    bool(row["prediction_changed_from_original"]) for row in changed
                ),
                "blank_output_change_denominator": len(changed),
                "shuffled_metrics": multilabel_metrics(shuffled),
                "exclusive_replaced_label_retention": _exclusive_replaced_retention(shuffled),
            }
        summary["grounding"] = {
            "source_run_id": grounding["manifest"]["run_id"],
            "n_base_images": len({row["base_image_id"] for row in rows}),
            "prompts": per_prompt,
        }
    analysis, groups, checkpoint = _primary_readout_slice(runs)
    if analysis is not None:
        import statistics

        paired = [
            row
            for row in analysis["metrics"].get("paired_ordinary_jacobian", [])
            if _fixed_readout(row) and int(row["lens_prompts"]) == checkpoint
        ]
        auroc = {
            method: [
                float(row["auroc"])
                for row in groups
                if row["method"] == method and row.get("auroc") is not None
            ]
            for method in ("ordinary", "jacobian")
        }
        recall_at_10 = {
            method: [
                float(row["positive"]["recall_at_10"])
                for row in groups
                if row["method"] == method and row["positive"].get("recall_at_10") is not None
            ]
            for method in ("ordinary", "jacobian")
        }
        differences = [
            float(row["auroc_difference"])
            for row in paired
            if row.get("auroc_difference") is not None
        ]
        intervals = [
            row["auroc_difference_ci95"]
            for row in paired
            if row.get("auroc_difference_ci95") is not None
        ]
        summary["readout"] = {
            "source_run_id": analysis["manifest"]["run_id"],
            "n_base_images": max(int(row["n_base_images"]) for row in groups),
            "lens_prompts": checkpoint,
            "lens_hash": next(
                (row["lens_hash"] for row in groups if row["method"] == "jacobian"), None
            ),
            "n_class_layer_pairs": len(paired),
            "true_concept_recall_at_10": {
                method: {
                    "n_available_groups": len(values),
                    "n_expected_groups": sum(row["method"] == method for row in groups),
                    "minimum": min(values, default=None),
                    "maximum": max(values, default=None),
                }
                for method, values in recall_at_10.items()
            },
            "ordinary_median_class_layer_auroc": statistics.median(auroc["ordinary"])
            if auroc["ordinary"]
            else None,
            "jacobian_median_class_layer_auroc": statistics.median(auroc["jacobian"])
            if auroc["jacobian"]
            else None,
            "median_paired_auroc_difference": statistics.median(differences)
            if differences
            else None,
            "auroc_ci_above_zero": sum(interval[0] > 0 for interval in intervals),
            "auroc_ci_below_zero": sum(interval[1] < 0 for interval in intervals),
            "auroc_ci_include_zero": sum(interval[0] <= 0 <= interval[1] for interval in intervals),
            "interval_count": len(intervals),
            "interpretation": "Descriptive medians over the fixed class/layer matrix, not pooled AUROC; individual CIs are unadjusted and do not prove discovery or causality.",
        }
        class_ranks = []
        for label in EXPECTED_DAMAGE_CLASSES:
            entry: dict[str, Any] = {"class_name": label}
            for method in ("ordinary", "jacobian"):
                selected = [
                    row for row in groups if row["class_name"] == label and row["method"] == method
                ]
                ranks = [
                    float(row["incorrect_true_class"]["mean_rank"])
                    for row in selected
                    if row["incorrect_true_class"]["mean_rank"] is not None
                ]
                entry[method + "_median_layer_mean_omitted_rank"] = (
                    statistics.median(ranks) if ranks else None
                )
                entry[method + "_n_omitted_true_concepts"] = (
                    selected[0]["incorrect_true_class"]["n"] if selected else 0
                )
            class_ranks.append(entry)
        summary["readout"]["class_omitted_rank_summary"] = class_ranks
    perturbations = [
        row
        for run in runs
        for row in run["records"]
        if row.get("record_type") == "perturbations" and row.get("split") == "validation"
    ]
    if perturbations:
        parity = [
            float(row["max_abs_logit_change"])
            for row in perturbations
            if row["condition"] in {"baseline", "no_op", "zero_strength"}
        ]
        random = [row for row in perturbations if row["condition"] == "random"]
        positive = [
            float(row["max_abs_logit_change"])
            for row in perturbations
            if row["condition"] == "positive"
        ]
        summary["perturbation"] = {
            "source_run_ids": sorted({row["run_id"] for row in perturbations}),
            "n_base_images": len(
                {row.get("base_image_id", row["image_id"]) for row in perturbations}
            ),
            "strengths": sorted({float(row["strength"]) for row in perturbations}),
            "layers": sorted({row["layer"] for row in perturbations}),
            "positions": sorted({row["position"] for row in perturbations}),
            "max_parity_logit_change": max(parity, default=None),
            "positive_max_logit_change_range": [min(positive), max(positive)] if positive else None,
            "norm_matched_random_eligible": sum(
                row.get("usable_for_beyond_random_sensitivity") is True for row in random
            ),
            "random_controls": len(random),
            "interpretation": "Raw numerical sensitivity; no semantic steering or beyond-random contrast.",
        }
    return cast(dict[str, Any], sanitize_record(summary))


def briefing_slides(
    runs: Sequence[Mapping[str, Any]],
    figures: Sequence[str],
    primary_interpretation: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    predictions = [
        row
        for run in runs
        if run["manifest"].get("config", {}).get("stage") not in _ENGINEERING_STAGES
        for row in run["records"]
        if row["record_type"] == "predictions"
    ]
    primary_runs = [
        run
        for run in runs
        if run["manifest"].get("config", {}).get("stage") == "baseline"
        and run["manifest"].get("config", {}).get("subset") == "validation"
    ]
    if primary_runs:
        primary = max(
            primary_runs,
            key=lambda run: len(
                {
                    row.get("image_id")
                    for row in run["records"]
                    if row.get("condition") == "original"
                }
            ),
        )
        predictions = [row for row in primary["records"] if row["record_type"] == "predictions"]
    baseline = [
        row
        for row in predictions
        if row.get("split") == "validation" and row.get("condition", "original") == "original"
    ]
    n = len({row.get("image_id") for row in baseline})
    prompt_summary = []
    for prompt in sorted({str(row.get("prompt_id", "unspecified")) for row in baseline}):
        cells = [row for row in baseline if str(row.get("prompt_id", "unspecified")) == prompt]
        parse = sum(bool(row.get("parse_success")) for row in cells)
        exact = sum(bool(row.get("exact_set_correct")) for row in cells)
        prompt_summary.append(
            f"{prompt}: {len(cells)} cells; parse {parse}/{len(cells)}; exact {exact}/{len(cells)}"
        )
    behavior_body = (
        f"Completed validation images: {n} / 810\n"
        + "\n".join(prompt_summary or ["No completed primary baseline measurements."])
        + "\nParse failures remain in the denominator."
    )

    def figure(prefix: str) -> str | None:
        return next((name for name in figures if name.startswith(prefix)), None)

    summary = scientific_summary(runs)
    behavior = summary["behavior"]
    if behavior:
        lines = [f"Completed validation images: {behavior['n_base_images']} / 810"]
        for prompt, metric in behavior["prompts"].items():
            lines.append(
                f"{prompt}: {metric['n']} cells; parse failures {metric['parse_failures']}; P/R/F1 {metric['micro_precision']:.3f}/{metric['micro_recall']:.3f}/{metric['micro_f1']:.3f}; exact {metric['exact_set_accuracy']:.1%}"
            )
        lamp = " / ".join(
            f"{metric['per_class']['lamp broken']['recall']:.1%}"
            for metric in behavior["prompts"].values()
        )
        hard = " / ".join(
            f"{metric['three_plus']['exact_set_accuracy']:.1%}"
            for metric in behavior["prompts"].values()
        )
        lines.append(f"Same prompt order: lamp-broken recall {lamp}; 3+ label exact-set {hard}.")
        lines.append(
            "Parse failures remain in the denominator; per-class and label-count details accompany the figures."
        )
        behavior_body = "\n".join(lines)
    grounding = summary["grounding"]
    grounding_body = "Primary visual-grounding measurements are pending.\nBlank accuracy is not applicable; shuffled targets use the displayed donor."
    if grounding:
        lines = [f"Grounding: N={grounding['n_base_images']} validation base images"]
        for prompt, metric in grounding["prompts"].items():
            lines.append(
                f"{prompt}: blank claims {metric['unsupported_claims']}/{metric['blank_cells']}; abstentions {metric['parsed_abstentions']}/{metric['blank_cells']}; shuffled exact {metric['shuffled_metrics']['exact_set_accuracy']:.1%}"
            )
        lines.append(
            "Blank claims are a lower bound over all cells; failed parses and replaced-label retention remain reported."
        )
        grounding_body = "\n".join(lines)
    readout = summary["readout"]
    readout_body = "Primary matched readout measurements are pending.\nFixed label_free_v1 / pre_generation; frozen concept scoring."
    rank_body = "Primary class-linked true-concept ranks are pending.\nCompare the same true class when the final answer predicts or omits it."
    if readout:
        recall_ranges = readout["true_concept_recall_at_10"]
        all_zero = all(
            values["n_available_groups"] > 0
            and values["n_available_groups"] == values["n_expected_groups"]
            and values["minimum"] == values["maximum"] == 0
            for values in recall_ranges.values()
        )
        recall_line = (
            "Frozen true-concept Recall@10 is zero for both methods in this fixed label-free slice."
            if all_zero
            else "Frozen true-concept Recall@10 class/layer ranges: "
            + "; ".join(
                f"{method} {values['minimum']:.1%}-{values['maximum']:.1%}"
                if values["n_available_groups"]
                else f"{method} unavailable"
                for method, values in recall_ranges.items()
            )
            + "."
        )
        ordinary, jacobian = (
            readout["ordinary_median_class_layer_auroc"],
            readout["jacobian_median_class_layer_auroc"],
        )
        values = (
            f"{ordinary:.3f} / {jacobian:.3f}"
            if ordinary is not None and jacobian is not None
            else "unavailable"
        )
        readout_body = f"N={readout['n_base_images']}; label_free_v1 / pre_generation; lens={readout['lens_prompts']} prompts\n{recall_line}\nMedian class/layer AUROC: ordinary / Jacobian = {values}\nPaired 95% CIs: {readout['auroc_ci_above_zero']} above, {readout['auroc_ci_below_zero']} below, {readout['auroc_ci_include_zero']} include zero.\nDescriptive fixed-matrix medians; intervals unadjusted across many comparisons."
        ranks = readout["class_omitted_rank_summary"]
        available = [
            row
            for row in ranks
            if row["ordinary_median_layer_mean_omitted_rank"] is not None
            and row["jacobian_median_layer_mean_omitted_rank"] is not None
        ]
        lower = sum(
            row["jacobian_median_layer_mean_omitted_rank"]
            < row["ordinary_median_layer_mean_omitted_rank"]
            for row in available
        )
        rank_body = f"N={readout['n_base_images']}; same frozen readout slice and checkpoint\n{recall_line}\nClass omitted cohorts available: {len(available)}/6; Jacobian lower median layer-mean rank in {lower}/{len(available)}.\nFacets preserve each class and its predicted/omitted cohorts.\nRank patterns support diagnostic hypotheses; they do not prove failure mechanisms."
    perturbation = summary["perturbation"]
    perturbation_body = "Controlled perturbation measurements are pending.\nSemantic steering stays disabled; all 374 test images remain frozen."
    if perturbation:
        values = perturbation["positive_max_logit_change_range"]
        magnitude = f"{values[0]:.3g} to {values[1]:.3g}" if values else "unavailable"
        perturbation_body = f"N={perturbation['n_base_images']}; {len(perturbation['strengths'])} strengths; layers {perturbation['layers']}; positions {', '.join(perturbation['positions'])}\nMaximum baseline/no-op/zero logit difference: {perturbation['max_parity_logit_change']:.3g}\nPositive-control max-logit changes span {magnitude}; eligible random controls {perturbation['norm_matched_random_eligible']}/{perturbation['random_controls']}.\nNumerical sensitivity only; semantic steering disabled. Test 374 remains frozen."
        pairs = [
            row
            for measured in (primary_interpretation or {}).get("perturbations", [])
            for row in measured.get("paired_beyond_random", [])
        ]
        if pairs:
            lines = [
                f"N={perturbation['n_base_images']}; all {len(perturbation['strengths'])} configured strengths; parity max {perturbation['max_parity_logit_change']:.3g}"
            ]
            for comparison in ("positive", "negative"):
                valid = [
                    row
                    for row in pairs
                    if row["comparison"] == comparison + " minus matched random"
                    and row.get("max_abs_logit_change_difference_mean") is not None
                ]
                if valid:
                    means = [row["max_abs_logit_change_difference_mean"] for row in valid]
                    intervals = [
                        row["max_abs_logit_change_difference_ci95"]
                        for row in valid
                        if row.get("max_abs_logit_change_difference_ci95") is not None
                    ]
                    counts = [row["n_matched_pairs"] for row in valid]
                    zero = sum(interval[0] <= 0 <= interval[1] for interval in intervals)
                    lines.append(
                        f"{comparison} - random: mean max-logit differences {min(means):.3g} to {max(means):.3g}; paired N={min(counts)}-{max(counts)}."
                    )
                    if intervals:
                        lines.append(
                            f"Individual 95% CI bounds {min(interval[0] for interval in intervals):.3g} to {max(interval[1] for interval in intervals):.3g}; {zero}/{len(intervals)} include zero."
                        )
                else:
                    lines.append(f"{comparison} - random: no eligible matched pairs.")
            lines.append(
                "All configured slices shown; actual norms matched within 1%; one fixed seed-17 random direction. No semantic steering; test 374 frozen."
            )
            perturbation_body = "\n".join(lines)
    return [
        {
            "title": "Vehicle damage and internal representations",
            "body": "Qwen2.5-VL-7B - preliminary validation evidence, October 2, 2026\n810 validation images; train supports discovery and method development.\nThe 374-image test split remains frozen.\nMatched ordinary/Jacobian readouts; frozen concepts; base-image paired controls.",
            "figure": None,
        },
        {
            "title": "Behavior: prompt and multilabel tradeoffs",
            "body": behavior_body,
            "figure": figure("behavior") or figure("baseline"),
        },
        {
            "title": "Dependence on visual evidence",
            "body": grounding_body,
            "figure": figure("grounding"),
        },
        {
            "title": "Class recoverability through the model",
            "body": readout_body,
            "figure": figure("readout-overview-auroc") or figure("paired-class-auroc.png"),
        },
        {
            "title": "Correct concepts in omitted answers",
            "body": rank_body,
            "figure": figure("readout-overview-class-rank")
            or figure("correct-incorrect-class-rank"),
        },
        {
            "title": "Controlled sensitivity and next steps",
            "body": perturbation_body,
            "figure": figure("paired-sensitivity") or figure("perturbations"),
        },
    ]


def write_briefing(slides: Sequence[Mapping[str, Any]], output: Path) -> None:
    sections = []
    for number, slide in enumerate(slides, 1):
        image = (
            f"<img src='{html.escape(slide['figure'])}' alt='Completed experiment measurements'>"
            if slide["figure"]
            else ""
        )
        sections.append(
            f"<section class=slide id=slide-{number}><small>{number} / 6</small><h1>{html.escape(slide['title'])}</h1><p>{html.escape(slide['body']).replace(chr(10), '<br>')}</p>{image}</section>"
        )
    atomic_write_text(
        output / "briefing.html",
        f"<!doctype html><html><meta charset=utf-8><title>CarDD research briefing</title><style>{_STYLE}{_BRIEFING_STYLE}</style><main>{''.join(sections)}</main></html>",
    )
    plt = importlib.import_module("matplotlib.pyplot")
    PdfPages = importlib.import_module("matplotlib.backends.backend_pdf").PdfPages

    with PdfPages(output / "briefing.pdf") as pdf:
        for number, slide in enumerate(slides, 1):
            fig = plt.figure(figsize=(16, 9), facecolor="#f4f7fa")
            fig.text(0.065, 0.9, slide["title"], fontsize=30, weight="bold", color="#142c3e")
            body = "\n".join(textwrap.fill(line, 100) for line in slide["body"].splitlines())
            fig.text(0.065, 0.83, body, fontsize=14, color="#34495e", va="top", linespacing=1.3)
            if slide["figure"]:
                ax = fig.add_axes((0.05, 0.065, 0.9, 0.52))
                ax.imshow(plt.imread(output / slide["figure"]))
                ax.axis("off")
            fig.text(0.91, 0.03, f"{number} / 6", fontsize=11, color="#546c7e")
            pdf.savefig(fig)
            plt.close(fig)


def package_results(root: str | Path, output: str | Path) -> dict[str, Any]:
    destination = Path(output)
    if destination.is_symlink() or _inside_git_worktree(destination / "index.html"):
        raise ValueError("result packages must remain outside a Git worktree")
    destination.mkdir(parents=True, exist_ok=True)
    runs = load_completed_runs(root)
    for run in runs:
        atomic_write_json(
            destination / "manifests" / f"{run['manifest']['run_id']}.json",
            sanitize_record(run["manifest"]),
        )
    for filename in ("concept-spec.json", "resources.json"):
        metadata = Path(root) / filename
        if metadata.is_file():
            atomic_write_json(
                destination / filename, sanitize_record(json.loads(metadata.read_text()))
            )
    records = [row for run in runs for row in run["records"]]
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("image_id"):
            by_image[str(row["image_id"])].append(row)
    pages = {image_id: f"images/{stable_hash(image_id)[:24]}.html" for image_id in by_image}
    inspection_rows = merged_rows = 0
    for image_id, rows in by_image.items():
        selected, merged = _inspection_records(rows)
        inspection_rows += sum(row.get("record_type") == "readouts" for row in selected)
        merged_rows += merged
        atomic_write_text(destination / pages[image_id], viewer_html(selected))
    index_records = [
        {**row, "inspection_page": pages[str(row["image_id"])]}
        for row in records
        if row["record_type"] != "readouts" and row.get("image_id")
    ]
    exported = sanitize_record(index_records)
    atomic_write_json(destination / "records.json", exported)
    atomic_write_json(
        destination / "metrics.json",
        sanitize_record({run["manifest"]["run_id"]: run["metrics"] for run in runs}),
    )
    atomic_write_json(destination / "completion-inventory.json", completion_inventory(root))
    interpretation_path = Path(root) / "primary-interpretation.json"
    primary_interpretation = (
        json.loads(interpretation_path.read_text()) if interpretation_path.is_file() else None
    )
    figures = create_figures(runs, destination, primary_interpretation)
    aggregate = aggregate_readouts(runs)
    aggregate_columns = [
        "class_name",
        "layer",
        "position",
        "prompt_id",
        "condition",
        "method",
        "lens_prompts",
        "auroc",
        "positive_recall_at_10",
        "positive_mean_rank",
        "n_base_images",
        "run_id",
    ]
    aggregate_html = viewer_html(aggregate, columns=aggregate_columns).replace(
        "<h1>CarDD experiment results</h1>", "<h1>Aggregate checkpoint readouts</h1>"
    )
    aggregate_html = re.sub(
        r"<p>Per-image layer pages.*?</p>",
        "<p>All completed class/layer groups and lens checkpoints are retained. Select a row for positive/negative and predicted/omitted subgroups plus matching paired ordinary/Jacobian intervals.</p>",
        aggregate_html,
        count=1,
    )
    atomic_write_text(destination / "aggregate-readouts.html", aggregate_html)
    atomic_write_text(
        destination / "index.html",
        viewer_html(index_records, ["aggregate-readouts.html", *figures]),
    )
    slides = briefing_slides(runs, figures, primary_interpretation)
    write_briefing(slides, destination)
    interpretation = scientific_summary(runs)
    if primary_interpretation is not None:
        interpretation["primary_interpretation"] = sanitize_record(primary_interpretation)
    atomic_write_json(destination / "scientific-summary.json", interpretation)
    sensitivity_notes = []
    sensitivity_pairs = [
        row
        for measured in (primary_interpretation or {}).get("perturbations", [])
        for row in measured.get("paired_beyond_random", [])
    ]
    for metric, label in (("l2_logit_change", "L2"), ("kl_baseline_to_changed", "KL")):
        eligible = [
            row for row in sensitivity_pairs if row.get(metric + "_difference_ci95") is not None
        ]
        if eligible:
            zero = sum(
                row[metric + "_difference_ci95"][0] <= 0 <= row[metric + "_difference_ci95"][1]
                for row in eligible
            )
            sensitivity_notes.append(
                f"{label} paired intervals include zero in {zero}/{len(eligible)} contrasts."
            )
            if label == "L2":
                for row in eligible:
                    low, high = row[metric + "_difference_ci95"]
                    if low > 0 or high < 0:
                        direction = row["comparison"].removesuffix(" minus matched random")
                        sensitivity_notes.append(
                            f"{direction} {100 * row['strength']:.3g}% L2 difference "
                            f"{row[metric + '_difference_mean']:+.3g} [{low:.3g}, {high:.3g}], "
                            f"N={row['n_matched_pairs']}; unadjusted exploratory contrast."
                        )
    narration = [
        "We ask whether damage concepts are recoverable inside Qwen2.5-VL-7B, including when the final answer omits them. "
        f"{slides[0]['body'].replace(chr(10), ' ')} "
        "The concept specification predates reading outputs. Generic WikiText fitting stays separate from CarDD. "
        "Smoke and throughput checks are engineering work. This briefing contains aggregate statistics; photographs remain private.",
        f"Here is the completed behavioral baseline. {slides[1]['body'].replace(chr(10), ' ')} "
        "Both frozen paraphrases stay reported. Image-specific ground truth never enters the input, and decoding is deterministic. "
        "The separate figures retain weak classes and multilabel cases. Exact-set accuracy requires every true "
        "label without extras, which is stricter than class recall. Full metrics and support accompany the plots.",
        f"The visual controls give this measured result. {slides[2]['body'].replace(chr(10), ' ')} "
        "Gray blanks are OOD evidence-removal controls, not undamaged-car false-positive estimates. "
        "Shuffled donor accuracy equals baseline by construction because each donor input is reused. "
        "Exclusive replaced-label retention excludes shared labels. Internal score curves use paired "
        "base-image intervals and retain every class and layer.",
        f"The matched internal comparison is as follows. {slides[3]['body'].replace(chr(10), ' ')} "
        "The fixed prompt, position and largest completed checkpoint retain every class and layer. No best "
        "token or layer is selected. Recall-at-ten and paired differences have separate figures. Vocabulary "
        "proxies are not phrase probabilities. These unadjusted comparisons do not establish general improvement or discovery.",
        f"The final-answer linkage is class specific. {slides[4]['body'].replace(chr(10), ' ')} "
        "Correctness here means that true class appears in the answer, rather than whole-image exact-set "
        "correctness. Class-specific facets avoid a composition confound. Label-free prefills are joined "
        "by image to closed_v1 answers and use different inputs. These proxy-rank patterns do not locate "
        "where generation failed or establish absence of a concept; all cohort sizes remain exported.",
        f"The controlled sensitivity result is this. {slides[5]['body'].replace(chr(10), ' ')} "
        f"{' '.join(sensitivity_notes)} "
        "BF16 rounding makes applied norms important. Only actual norm-matched controls qualify; negative "
        "eligibility is checked independently. These are unadjusted contrasts against one seed-17 direction "
        "shared across images, not a distribution over random directions. Raw plots preserve ineligible rows. "
        "Methodology freezes before final held-out testing.",
    ]
    script = f"# Five-minute presentation script\n\n{sum(len(paragraph.split()) for paragraph in narration)} words. Spend 50 seconds per slide, including pointing to each figure.\n\n"
    for number, paragraph in enumerate(narration, 1):
        start = (number - 1) * 50
        script += f"## {start // 60}:{start % 60:02d} - {(start + 50) // 60}:{(start + 50) % 60:02d} / Slide {number}\n\n{paragraph}\n\n"
    atomic_write_text(destination / "presentation-script.md", script)
    atomic_write_text(
        destination / "LAUNCH.md",
        (
            "# Private demo and offline results\n\n"
            "On the GPU host, source the project environment, then run:\n\n"
            '```bash\nuv run --no-sync python -m vlm_jspace.demo --artifact-root "$VLM_JSPACE_ARTIFACT_ROOT" '
            '--dataset-root "$CARDD_ROOT" --manifest "$CARDD_MANIFEST" --port 7860\n```\n\n'
            "On your laptop, use your configured SSH alias:\n\n"
            "```bash\nssh -N -L 7860:127.0.0.1:7860 <gpu-ssh-alias>\n```\n\n"
            "Open http://127.0.0.1:7860. The app binds localhost and never uses a public share. "
            "Open index.html directly for the offline results viewer or briefing.html / briefing.pdf "
            "for the six-slide briefing. These files need no GPU. The exported package contains "
            "aggregate charts and result records, with no licensed image bytes or private paths.\n\n"
            "Open aggregate-readouts.html to inspect every completed checkpoint with class/layer subgroups and paired intervals.\n\n"
            "The manifests/ folder preserves sanitized full completed execution/code/resource provenance. The frozen concept-spec.json retains its original specification hash when available.\n\n"
            "resources.json preserves the supplied final resource snapshot when available. Historical environment checks are not used as final validation.\n\n"
            "For an offline-safe recording, upload a project-authored PNG/JPEG and show aggregate "
            "CarDD figures. Do not show licensed CarDD photographs in distributed recording material.\n"
        ),
    )
    summary = {
        "completed_runs": len(runs),
        "records": len(records),
        "figures": figures,
        "slides": 6,
        "test_records_exported": 0,
        "inspection_pages": len(pages),
        "aggregate_readout_rows": len(aggregate),
        "readout_source_rows": sum(run["readout_source_rows"] for run in runs),
        "readout_selected_rows": sum(run["readout_selected_rows"] for run in runs),
        "readout_inspection_rows": inspection_rows,
        "readout_duplicate_rows_merged": merged_rows,
        "inspection_selection": "validation/original; ordinary and largest completed lens_prompts per run; all prompts, protocols, layers and positions; identical readouts merged only after comparison of every non-lineage field, all run lineage retained; full raw rows retained in canonical run artifacts",
    }
    atomic_write_json(destination / "package-summary.json", summary)
    return summary


def record_walkthrough(output: str | Path, seconds_per_slide: float = 7) -> Path:
    """Record only the generated aggregate briefing through an isolated local browser."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    destination = Path(output).resolve()
    if not (destination / "briefing.html").is_file() or not 0.1 <= seconds_per_slide <= 60:
        raise ValueError("a generated briefing and 0.1-60 seconds per slide are required")
    wrapper = Path.home() / ".codex" / "skills" / "playwright" / "scripts" / "playwright_cli.sh"
    if wrapper.is_file():
        command = [str(wrapper)]
    elif shutil.which("playwright-cli"):
        command = ["playwright-cli"]
    elif shutil.which("npx"):
        command = ["npx", "--yes", "--package", "@playwright/cli", "playwright-cli"]
    else:
        raise RuntimeError("Playwright CLI or npx is required for the optional recording")
    session = f"vlm-briefing-{uuid.uuid4().hex[:8]}"
    handler = partial(SimpleHTTPRequestHandler, directory=str(destination))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    video = destination / "offline-walkthrough.webm"

    def run(*args: str) -> None:
        result = subprocess.run(
            [*command, f"-s={session}", *args],
            cwd=destination,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.returncode:
            raise RuntimeError(f"Playwright {args[0]} failed ({result.returncode})")

    try:
        url = f"http://127.0.0.1:{server.server_port}/briefing.html"
        run("open", url, "--browser", "chrome")
        run("resize", "1280", "720")
        run("snapshot")
        run("video-start", str(video), "--size", "1280x720", "--fps", "15")
        for number in range(1, 7):
            run("video-chapter", f"Slide {number}: aggregate evidence")
            run("goto", f"{url}#slide-{number}")
            run(
                "run-code",
                f"async page => {{ await page.waitForTimeout({int(seconds_per_slide * 1000)}); }}",
            )
        run("video-stop")
    finally:
        try:
            run("close")
        finally:
            server.shutdown()
            server.server_close()
    if not video.is_file() or not video.stat().st_size:
        raise RuntimeError("the browser did not produce a nonempty walkthrough video")
    return video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--record",
        action="store_true",
        help="record aggregate-only offline briefing with available Playwright CLI",
    )
    args = parser.parse_args(argv)
    summary = package_results(args.artifact_root, args.output_dir)
    if args.record:
        summary["recording"] = record_walkthrough(args.output_dir).name
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
