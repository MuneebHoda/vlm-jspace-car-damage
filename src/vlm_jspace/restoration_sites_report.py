"""Safe aggregate evidence for Experiment A; individual records stay private."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if "stage" in row:
            groups[row["condition"]].append(row)
    result = []
    for condition, attempts in sorted(groups.items()):
        completed = [row for row in attempts if row["status"] == "completed"]
        if not completed:
            first = attempts[0]
            result.append(
                {
                    "condition": condition,
                    "stage": first["stage"],
                    "layer": first["site"]["layer"],
                    "scope": first["site"]["scope"],
                    "attempted_pairs": len(attempts),
                    "completed_pairs": 0,
                    "independent_images": 0,
                    "restored_pairs": 0,
                    "mean_annotated_ll_gain_nats": None,
                    "mean_paired_margin_gain_nats": None,
                    "interpretation": "failed_without_measurement",
                    "privileged_reference": True,
                }
            )
            continue
        by_image: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in completed:
            by_image[row["base_image_id"]].append(row)

        def image_mean(
            field: str, images: Mapping[str, list[Mapping[str, Any]]] = by_image
        ) -> float:
            return float(
                sum(sum(row[field] for row in group) / len(group) for group in images.values())
                / len(images)
            )

        first = completed[0]
        result.append(
            {
                "condition": condition,
                "stage": first["stage"],
                "layer": first["site"]["layer"],
                "scope": first["site"]["scope"],
                "attempted_pairs": len(attempts),
                "completed_pairs": len(completed),
                "independent_images": len(by_image),
                "restored_pairs": sum(bool(row["lamp_reported"]) for row in completed),
                "mean_annotated_ll_gain_nats": image_mean("annotated_ll_gain"),
                "mean_paired_margin_gain_nats": image_mean("margin_gain"),
                "mean_next_token_kl_reduction": image_mean("next_token_kl_gain"),
                "clean_next_token_reproduced_pairs": sum(
                    row["next_token"]["max_abs_logit_error"] <= 1e-5 for row in completed
                ),
                "max_verified_state_error": max(
                    row["prefill_trace"]["max_state_error"] for row in completed
                ),
                "interpretation": (
                    "behavioral_restoration"
                    if any(row["lamp_reported"] for row in completed)
                    else "score_improvement_without_generation"
                    if image_mean("margin_gain") >= 0.5
                    else "next_token_only"
                    if all(row["next_token"]["max_abs_logit_error"] <= 1e-5 for row in completed)
                    else "no_prespecified_meaningful_effect"
                ),
                "privileged_reference": True,
            }
        )
    return result


def build_report(run: Path, output: Path) -> dict[str, Any]:
    protocol = json.loads((run / "protocol.json").read_text())
    rows = [json.loads(path.read_text()) for path in sorted((run / "cells").glob("*.json"))]
    screens = [json.loads(path.read_text()) for path in sorted((run / "screen").glob("*.json"))]
    selected_path = run / "selected.json"
    selected = json.loads(selected_path.read_text())["pairs"] if selected_path.exists() else []
    selected_keys = {(row["base_image_id"], row["prompt_id"]) for row in selected}
    table = summarize(rows)
    files = sorted(path for path in run.rglob("*") if path.is_file())
    inventory = {str(path.relative_to(run)): sha256_file(path) for path in files}
    result = {
        "schema_version": 1,
        "study": protocol["config"]["study"],
        "protocol_sha256": sha256_file(run / "protocol.json"),
        "private_inventory_sha256": stable_hash(inventory),
        "private_file_count": len(files),
        "run_completed": (run / "completed.json").exists(),
        "test_split_used": False,
        "screening": {
            "screened_pairs": len(screens),
            "screened_images": len({row["cell_key"][0] for row in screens}),
            "eligible_pairs": sum(bool(row.get("eligible")) for row in screens),
            "selected_pairs": len(selected),
            "eligible_not_selected_pairs": sum(
                bool(row.get("eligible")) and tuple(row["cell_key"]) not in selected_keys
                for row in screens
            ),
            "eligible_not_selected_rule": (
                "Confirmation excludes original images in the pilot; see private selected.json"
            ),
            "exclusions": dict(
                Counter(
                    redact_sensitive(
                        row.get("exclusion_reason") or row.get("failure_reason", "unknown_failure")
                    )
                    for row in screens
                    if not row.get("eligible")
                )
            ),
        },
        "cell_status_counts": dict(Counter(row["status"] for row in rows)),
        "failure_reasons": dict(
            Counter(
                redact_sensitive(row["failure_reason"])
                for row in rows
                if row["status"] != "completed"
            )
        ),
        "table": table,
        "aggregation": (
            "Recovery counts are image-prompt pairs. Score gains average prompts within "
            "original image, then images. No calibrated probabilities or confirmatory p-values."
        ),
        "limitations": [
            "Exploratory training-only sample selected on baseline omission behavior.",
            "All clean-state patches use privileged reference information.",
            "Broad prefix/image replacement does not identify a localized damage concept.",
            "Next-token syntax restoration is separate from full-answer scoring and generation.",
            "Untested sites and ineligible conditions provide no negative evidence.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "aggregate.json", result)
    lines = [
        "# Experiment A: where clean internal states restore lamp reporting",
        "",
        f"Hardware protocol: **{result['study']}**.",
        "",
        f"Run completed: **{result['run_completed']}**. Screened {len(screens)} pairs; "
        f"{result['screening']['eligible_pairs']} met baseline eligibility. "
        "Test images used: **0**.",
        "",
        "| Stage | Block (zero based) | Scope | Restored / completed pairs | "
        "Images | Δ answer LL | Δ lamp margin | Interpretation |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in table:
        answer_gain = (
            f"{row['mean_annotated_ll_gain_nats']:.4f}" if row["completed_pairs"] else "unmeasured"
        )
        margin_gain = (
            f"{row['mean_paired_margin_gain_nats']:.4f}" if row["completed_pairs"] else "unmeasured"
        )
        lines.append(
            f"| {row['stage']} | {row['layer']} | {row['scope']} | "
            f"{row['restored_pairs']}/{row['completed_pairs']} | {row['independent_images']} | "
            f"{answer_gain} | {margin_gain} | {row['interpretation']} |"
        )
    lines += [
        "",
        result["aggregation"],
        "",
        "All patches use the same masked photograph as the corrupted baseline. "
        "A full-state patch is a privileged causal diagnostic. "
        "The old layer-22 null result only describes that one site.",
        "",
    ]
    lines.extend(f"- {item}" for item in result["limitations"])
    (output / "README.md").write_text("\n".join(lines) + "\n")
    if any(row["stage"] in ("A", "B") for row in table):
        render_heatmap(table, output)
    return result


def render_heatmap(table: Sequence[Mapping[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pilot = [row for row in table if row["stage"] in ("A", "B")]
    layers = sorted({row["layer"] for row in pilot})
    scopes = ["pre_generation", "final_user", "image", "prefix"]
    values = np.full((len(layers), len(scopes)), np.nan)
    labels: dict[tuple[int, int], str] = {}
    for row in pilot:
        i, j = layers.index(row["layer"]), scopes.index(row["scope"])
        if row["completed_pairs"]:
            values[i, j] = row["restored_pairs"] / row["completed_pairs"]
            labels[i, j] = f"{row['restored_pairs']}/{row['completed_pairs']}"
        else:
            labels[i, j] = "failed"
    fig, ax = plt.subplots(figsize=(8, max(3.3, len(layers) * 0.65)))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#e5e7eb")
    plotted = ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    for i in range(len(layers)):
        for j in range(len(scopes)):
            ax.text(
                j,
                i,
                labels.get((i, j), "not tested"),
                ha="center",
                va="center",
                color="white" if values[i, j] > 0.5 else "black",
            )
    ax.set_xticks(
        range(len(scopes)),
        ["Last prompt token", "Last user token", "All image tokens", "Full prefix"],
    )
    ax.set_yticks(range(len(layers)), [f"Block {layer}" for layer in layers])
    ax.set_title("Generated lamp-report recovery · privileged clean-state patches")
    fig.colorbar(plotted, ax=ax, label="Recovered / eligible image–prompt pairs")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"restoration-sites.{suffix}", dpi=180)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    build_report(args.run, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
