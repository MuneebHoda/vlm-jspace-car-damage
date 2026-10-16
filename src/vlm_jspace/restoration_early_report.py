"""Safe image-aware A2 reporting; individual photographs and outputs stay private."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from .artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash
from .restoration_sites_report import summarize


def image_values(rows: Sequence[Mapping[str, Any]], field: str) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["base_image_id"]].append(float(row[field]))
    return [mean(values) for values in groups.values()]


def statistics(values: Sequence[float]) -> dict[str, float | None]:
    return {"mean": mean(values) if values else None, "median": median(values) if values else None}


def aggregate(
    rows: Sequence[Mapping[str, Any]], cohorts: Mapping[str, Any], decision: Mapping[str, Any]
) -> list[dict[str, Any]]:
    legacy = {row["condition"]: row for row in summarize(rows)}
    plans = [("D", [0, 7, 11, 19], cohorts.get("development", []))]
    if "selected_early_layer" in decision:
        plans.append(("R", [decision["selected_early_layer"], 19], cohorts.get("replication", [])))
    table = []
    for stage, layers, pairs in plans:
        if not pairs:
            continue
        for layer in layers:
            condition = f"{stage}:{layer}:prefix"
            attempts = [r for r in rows if r.get("condition") == condition]
            complete = [r for r in attempts if r["status"] == "completed"]
            eligible_images = {r["base_image_id"] for r in pairs}
            expected = {(r["base_image_id"], r["prompt_id"]) for r in pairs}
            actual = {(r["base_image_id"], r["prompt_id"]) for r in complete}
            if not actual.issubset(expected) or len(actual) != len(complete):
                raise ValueError("unexpected or duplicated A2 image-prompt measurement")
            all_completed = actual == expected
            recovery = image_values(complete, "lamp_reported")
            row = {
                **legacy.get(condition, {}),
                "condition": condition,
                "stage": stage,
                "layer": layer,
                "scope": "prefix",
                "eligible_pairs": len(pairs),
                "original_images": len(eligible_images),
                "attempted_pairs": len(attempts),
                "completed_pairs": len(complete),
                "incomplete_pairs": len(expected - actual),
                "restored_pairs": sum(bool(r["lamp_reported"]) for r in complete),
                "restored_images": len(
                    {r["base_image_id"] for r in complete if r["lamp_reported"]}
                ),
                "recovery_fraction": statistics(recovery)
                if all_completed
                else {"mean": None, "median": None},
                "parse_failures": sum(not r["generation"]["parse_success"] for r in complete),
                "collateral_label_comparison_pairs": sum(
                    r["generation"]["parse_success"] for r in complete
                ),
                "all_eligible_pairs_completed": all_completed,
                "other_labels_added": dict(
                    Counter(label for r in complete for label in r["other_labels_added"])
                ),
                "other_labels_removed": dict(
                    Counter(label for r in complete for label in r["other_labels_removed"])
                ),
            }
            for field in (
                "margin_gain",
                "annotated_ll_gain",
                "clean_report_margin_gain",
                "clean_report_ll_gain",
            ):
                row[field] = statistics(image_values(complete, field))
            norms = [
                {
                    "base_image_id": r["base_image_id"],
                    "norm": r["prefill_trace"]["calls"][0]["actual_edit_norms"][0],
                }
                for r in complete
            ]
            row["prefill_edit_norm"] = statistics(image_values(norms, "norm"))
            row["token_diagnostics"] = {}
            for family in (
                "annotated",
                "annotated_without_lamp",
                "clean_report",
                "clean_report_without_lamp",
            ):
                available = [r for r in complete if r["token_diagnostics"][family]["available"]]
                row["token_diagnostics"][family] = {"available_pairs": len(available)}
                for region in ("damage_label", "formatting", "mixed"):
                    values = [
                        {
                            "base_image_id": r["base_image_id"],
                            "gain": r["token_diagnostics"][family]["gain_nats"][region],
                        }
                        for r in available
                    ]
                    row["token_diagnostics"][family][region] = statistics(
                        image_values(values, "gain")
                    )
            table.append(row)
    return table


def render(table: Sequence[Mapping[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    for kind in ("recovery", "scores"):
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
        for ax, stage, title in zip(
            axes,
            ("D", "R"),
            ("Exposed development images", "Fresh replication images"),
            strict=True,
        ):
            subset = [r for r in table if r["stage"] == stage]
            if not subset:
                ax.text(0.5, 0.5, "Not yet measured", transform=ax.transAxes, ha="center")
                ax.set_title(title)
                continue
            x = np.arange(len(subset))
            if kind == "recovery":
                values = [r["restored_pairs"] for r in subset]
                ax.bar(x, values, color="#087f8c", width=0.6)
                ax.set_ylim(0, max(r["eligible_pairs"] for r in subset) * 1.22)
                for i, r in enumerate(subset):
                    ax.text(
                        i,
                        values[i] + ax.get_ylim()[1] * 0.035,
                        f"{r['restored_pairs']}/{r['eligible_pairs']}"
                        + ("*" if r["incomplete_pairs"] else ""),
                        ha="center",
                        fontsize=11,
                    )
                ax.set_ylabel("Eligible image-prompt reports recovered")
            else:
                for offset, field, label, color in (
                    (-0.2, "margin_gain", "Annotated answer margin", "#087f8c"),
                    (0.2, "clean_report_margin_gain", "Clean-report answer margin", "#8ba5c1"),
                ):
                    values = [
                        r[field]["mean"] if r[field]["mean"] is not None else np.nan for r in subset
                    ]
                    ax.bar(x + offset, values, width=0.36, label=label, color=color)
                ax.axhline(0, linewidth=0.7, color="#667085")
                ax.set_ylabel("Image-averaged margin change (nats)")
                ax.legend(fontsize=8)
                ax.margins(y=0.35)
            ax.set_xticks(
                x,
                [
                    f"Block {r['layer']}" + ("\n(reference)" if r["layer"] == 19 else "")
                    for r in subset
                ],
            )
            ax.set_title(
                f"{title}\n{max(r['original_images'] for r in subset)} distinct photographs",
                fontsize=11,
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.18)
        fig.suptitle(
            "A2: generated lamp-report recovery"
            if kind == "recovery"
            else "A2: complete-answer scores, separate from generated recovery",
            fontsize=13,
        )
        fig.supxlabel(
            "Full clean original-prefix copying; masked image held fixed. "
            "Block 19 is a patched reference.",
            fontsize=9,
        )
        for suffix in ("png", "svg"):
            path = output / f"earlier-prefix-{kind}.{suffix}"
            fig.savefig(path, dpi=190)
            if suffix == "svg":
                path.write_text(
                    "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
                )
        plt.close(fig)


def build_report(run: Path, output: Path) -> dict[str, Any]:
    protocol = json.loads((run / "protocol.json").read_text())

    def load(name: str) -> dict[str, Any]:
        return json.loads((run / name).read_text()) if (run / name).exists() else {}

    rows = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
    screens = [json.loads(p.read_text()) for p in sorted((run / "screen").glob("*.json"))]
    cohorts, decision = load("selected.json"), load("selection.json")
    table = aggregate(rows, cohorts, decision)
    files = sorted(p for p in run.rglob("*") if p.is_file())
    qa = load("engineering.json")
    qa.pop("base_image_id", None)
    resources, execution = load("resources.json"), load("execution.json")
    changes = cohorts.get("development_recheck", [])
    result = {
        "schema_version": 1,
        "study": protocol["config"]["study"],
        "run_completed": (run / "completed.json").exists(),
        "test_images_used": 0,
        "protocol_sha256": sha256_file(run / "protocol.json"),
        "private_inventory_sha256": stable_hash(
            {str(p.relative_to(run)): sha256_file(p) for p in files}
        ),
        "private_file_count": len(files),
        "producer_code": protocol["code"],
        "config_sha256": protocol["config_sha256"],
        "predecessor_source_sha256": protocol["predecessor_source_sha256"],
        "development": {
            "historical_pairs": 16,
            "rechecked_pairs": len(changes),
            "retained_pairs": len(cohorts.get("development", [])),
            "eligibility_lost_pairs": sum(not r["eligible_now"] for r in changes),
            "clean_token_changes": sum(not r["clean_tokens_equal"] for r in changes),
            "masked_token_changes": sum(not r["masked_tokens_equal"] for r in changes),
        },
        "replication": {
            "screened_pairs": len(screens),
            "screened_images": len({r["base_image_id"] for r in screens}),
            "qualifying_images": cohorts.get("replication_images", 0),
            "eligible_pairs": len(cohorts.get("replication", [])),
            "previous_and_engineering_images_excluded": len(protocol["excluded_original_images"]),
            "both_prompts_recorded_per_screened_image": all(
                sum(x["base_image_id"] == r["base_image_id"] for x in screens) == 2 for r in screens
            ),
            "pair_exclusions": dict(
                Counter(
                    redact_sensitive(
                        r.get("exclusion_reason") or r.get("failure_reason", "unknown")
                    )
                    for r in screens
                    if not r.get("eligible")
                )
            ),
            "frozen_before_new_patch_outcomes": cohorts.get(
                "frozen_before_new_patch_outcomes", False
            ),
        },
        "selection": decision,
        "table": table,
        "engineering": qa,
        "resources": resources,
        "cell_status_counts": dict(Counter(r["status"] for r in rows)),
        "failure_reasons": dict(
            Counter(
                redact_sensitive(r["failure_reason"]) for r in rows if r["status"] != "completed"
            )
        ),
        "charged_execution_seconds": sum(
            s["elapsed_seconds"] for s in execution.get("sessions", [])
        ),
        "peak_scientific_vram_bytes": max((r.get("peak_vram_bytes", 0) for r in rows), default=0),
        "aggregation": (
            "Means/medians average prompts within original images first. "
            "Sequence scores are not calibrated probabilities. No p-value claim."
        ),
        "limitations": [
            "Exploratory training-only, behavior-selected sample; development was already exposed.",
            "Clean-state copying is privileged and patches original prefix coordinates only.",
            "Generated positions remain unpatched. A score gain does not establish recovery.",
            "Zero observed recoveries do not imply zero possible population recovery.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "aggregate.json", result)
    fields = [
        "stage",
        "layer",
        "recovered_pairs",
        "eligible_pairs",
        "original_images",
        "completed_pairs",
        "incomplete_pairs",
        "mean_image_recovery_fraction",
        "median_image_recovery_fraction",
        "mean_annotation_margin_gain_nats",
        "median_annotation_margin_gain_nats",
        "mean_clean_report_margin_gain_nats",
        "mean_annotation_ll_gain_nats",
        "parse_failures",
    ]
    with (output / "earlier-prefix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in table:
            writer.writerow(
                {
                    "stage": r["stage"],
                    "layer": r["layer"],
                    "recovered_pairs": r["restored_pairs"],
                    "eligible_pairs": r["eligible_pairs"],
                    "original_images": r["original_images"],
                    "completed_pairs": r["completed_pairs"],
                    "incomplete_pairs": r["incomplete_pairs"],
                    "mean_image_recovery_fraction": r["recovery_fraction"]["mean"],
                    "median_image_recovery_fraction": r["recovery_fraction"]["median"],
                    "mean_annotation_margin_gain_nats": r["margin_gain"]["mean"],
                    "median_annotation_margin_gain_nats": r["margin_gain"]["median"],
                    "mean_clean_report_margin_gain_nats": r["clean_report_margin_gain"]["mean"],
                    "mean_annotation_ll_gain_nats": r["annotated_ll_gain"]["mean"],
                    "parse_failures": r["parse_failures"],
                }
            )
    lines = [
        "# Experiment A2: earlier clean-prefix restoration",
        "",
        f"Completed: **{result['run_completed']}**. Test images used: **0**.",
        "",
        (
            "D = already-exposed development; R = fresh training-image replication. "
            "Block 19 is a patched reference."
        ),
        "",
        "| Cohort | Block | Recovered / eligible pairs | Photos | Mean / median image recovery | "
        "Mean / median lamp-margin gain (nats) | Incomplete |",
        "|---|---:|---:|---:|---|---|---:|",
    ]

    def fmt(value: Any) -> str:
        return "unmeasured" if value is None else f"{value:.4f}"

    for r in table:
        lines.append(
            f"| {r['stage']} | {r['layer']} | {r['restored_pairs']}/{r['eligible_pairs']} | "
            f"{r['original_images']} | "
            f"{fmt(r['recovery_fraction']['mean'])} / {fmt(r['recovery_fraction']['median'])} | "
            f"{fmt(r['margin_gain']['mean'])} / {fmt(r['margin_gain']['median'])} | "
            f"{r['incomplete_pairs']} |"
        )
    lines += [
        "",
        "![Generated recovery](earlier-prefix-recovery.png)",
        "",
        "![Separate answer-score panel](earlier-prefix-scores.png)",
        "",
        result["aggregation"],
        "",
        "All attempted/failed cells and exclusions remain in the private archive. "
        "Incomplete measurements are unmeasured, not negative recovery outcomes. "
        "Invalid generated JSON is unsuccessful recovery and a format failure.",
        "",
        "The aggregate retains both answer families, likelihoods, token-boundary diagnostics, "
        "collateral label changes, numerical controls and resources.",
        "",
    ]
    lines.extend(f"- {item}" for item in result["limitations"])
    (output / "README.md").write_text("\n".join(lines) + "\n")
    render(table, output)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    build_report(args.run, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
