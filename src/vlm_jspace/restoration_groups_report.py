"""A4 paired, photograph-weighted results; export aggregate records only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash
from .experiments import parse_prediction
from .restoration_early_report import image_values, statistics
from .restoration_groups_run import BASES, MATCHED, SCOPES, STUDIES, matched_state
from .restoration_scope_report import aggregate as scope_aggregate
from .restoration_scope_report import numerical_audit, save
from .restoration_scope_run import label_metrics

LABELS = {
    "masked": "Masked baseline",
    "image": "Image only",
    "non_image": "Non-image only",
    "prefix": "Full prefix",
    "image_question": "Image + question",
    "image_assistant_prefix": "Image + assistant",
    "image_template": "Image + template",
    "prefix_without_question": "Full − question",
    "prefix_without_assistant": "Full − assistant",
    "prefix_without_template": "Full − template",
}
PLANS = [("P", s) for s in ("masked", *SCOPES)] + [("M", s) for s in MATCHED]


def aggregate(rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]) -> list[dict[str, Any]]:
    table = scope_aggregate(rows, cohort, {}, plans=PLANS)
    for row in table:
        complete = [
            r for r in rows if r.get("condition") == row["condition"] and r["status"] == "completed"
        ]
        for field in ("kl_clean_to_changed", "rms_logit_error", "argmax_equal"):
            values = [
                {"base_image_id": r["base_image_id"], "value": r["next_token"][field]}
                for r in complete
            ]
            row["initial_" + field] = (
                statistics(image_values(values, "value"))
                if not row["incomplete_pairs"]
                else {"mean": None, "median": None}
            )
        for field, family in (
            ("full_annotation_log_likelihood", "annotated"),
            ("full_clean_report_log_likelihood", "clean_report"),
        ):
            values = [
                {
                    "base_image_id": r["base_image_id"],
                    "value": r["scores"][family]["log_likelihood"],
                }
                for r in complete
            ]
            row[field] = (
                statistics(image_values(values, "value"))
                if not row["incomplete_pairs"]
                else {"mean": None, "median": None}
            )
        for field in ("paired_annotation_margin", "paired_clean_report_margin"):
            row[field] = (
                statistics(image_values(complete, field))
                if not row["incomplete_pairs"]
                else {"mean": None, "median": None}
            )
        if row["stage"] == "M":
            diagnostics = [r["magnitude_matching"] for r in complete]
            row["magnitude_matched_pairs"] = sum(d["match_valid"] for d in diagnostics)
            row["magnitude_unmatched_pairs"] = len(diagnostics) - row["magnitude_matched_pairs"]
            row["rounded_source_equals_native_clean_pairs"] = sum(
                d["changed_from_native_clean_positions"] == 0 for d in diagnostics
            )
            row["maximum_magnitude_relative_error"] = max(
                (d["relative_error"] for d in diagnostics), default=None
            )
    return table


def paired_comparisons(
    rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> dict[str, Any]:
    pairs = cohort.get("pairs", [])
    lookup = {
        (r["base_image_id"], r["prompt_id"], r["condition"]): r
        for r in rows
        if r["status"] == "completed"
    }
    plans = [(s, "image") for s in SCOPES[3:6]] + [(s, "prefix") for s in SCOPES[6:]]
    plans += [("image", "prefix"), ("image_assistant_prefix", "prefix")]
    rescue = [
        p
        for p in pairs
        if all(
            (p["base_image_id"], p["prompt_id"], "P:0:" + s) in lookup for s in ("image", "prefix")
        )
        and not lookup[(p["base_image_id"], p["prompt_id"], "P:0:image")]["lamp_reported"]
        and lookup[(p["base_image_id"], p["prompt_id"], "P:0:prefix")]["lamp_reported"]
    ]
    comparisons = []
    for scope, reference in plans:
        counts: Counter[str] = Counter()
        differences = []
        collateral = []
        for p in pairs:
            a = lookup.get((p["base_image_id"], p["prompt_id"], "P:0:" + scope))
            b = lookup.get((p["base_image_id"], p["prompt_id"], "P:0:" + reference))
            if a is None or b is None:
                continue
            recovered, ref = bool(a["lamp_reported"]), bool(b["lamp_reported"])
            counts[
                "both_recovered"
                if recovered and ref
                else "scope_only"
                if recovered
                else "reference_only"
                if ref
                else "neither"
            ] += 1
            differences.append(
                {"base_image_id": p["base_image_id"], "difference": int(recovered) - int(ref)}
            )
            am, bm = a["label_metrics"], b["label_metrics"]
            if am["parse_valid"] and bm["parse_valid"]:
                collateral.append(
                    {
                        "base_image_id": p["base_image_id"],
                        "difference": am["nonlamp_annotation_disagreements"]
                        - bm["nonlamp_annotation_disagreements"],
                    }
                )
        complete = len(differences) == len(pairs)
        comparisons.append(
            {
                "scope": scope,
                "reference": reference,
                "eligible_pairs": len(pairs),
                "observed_pairs": len(differences),
                "outcomes": dict(counts),
                "recovery_difference": statistics(image_values(differences, "difference"))
                if complete
                else {"mean": None, "median": None},
                "collateral_valid_pairs": len(collateral),
                "nonlamp_disagreement_difference": statistics(
                    image_values(collateral, "difference")
                )
                if complete
                else {"mean": None, "median": None},
            }
        )
    rescue_results = []
    for scope in SCOPES:
        subset = [
            lookup[(p["base_image_id"], p["prompt_id"], "P:0:" + scope)]
            for p in rescue
            if (p["base_image_id"], p["prompt_id"], "P:0:" + scope) in lookup
        ]
        rescue_results.append(
            {
                "scope": scope,
                "eligible_rescue_pairs": len(rescue),
                "observed_pairs": len(subset),
                "recovered_pairs": sum(bool(r["lamp_reported"]) for r in subset),
                "recovered_photographs": len(
                    {r["base_image_id"] for r in subset if r["lamp_reported"]}
                ),
            }
        )
    return {
        "comparisons": comparisons,
        "image_fails_prefix_succeeds": {
            "eligible_pairs": len(rescue),
            "original_images": len({p["base_image_id"] for p in rescue}),
            "image_prefix_comparison_complete": all(
                (p["base_image_id"], p["prompt_id"], "P:0:" + s) in lookup
                for p in pairs
                for s in ("image", "prefix")
            ),
            "scope_results": rescue_results,
            "prior_a3_pairs_for_context_only": 4,
            "fresh_image_replication": True,
        },
    }


def audit_records(
    run: Path, rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> dict[str, Any]:
    audit = numerical_audit(run, rows, cohort)
    protocol_path = run / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    source_hashes = protocol.get("source_sha256", {})
    for name, expected in source_hashes.items():
        producer = protocol["code"]["git_commit"]
        if protocol["code"]["git_dirty"] is not False:
            raise ValueError("GPU producer was not clean")
        content = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[2]),
                "show",
                f"{producer}:src/vlm_jspace/{name}",
            ]
        )
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("producer source hash mismatch")
    selected = {(r["base_image_id"], r["prompt_id"]): r for r in cohort.get("pairs", [])}
    allowed = {"clean", "corrupted", *[f"P:0:{s}" for s in SCOPES], *[f"M:0:{s}" for s in MATCHED]}
    keys = [(r.get("base_image_id"), r.get("prompt_id"), r.get("condition")) for r in rows]
    if len(keys) != len(set(keys)) or any(
        (i, p) not in selected or c not in allowed for i, p, c in keys
    ):
        raise ValueError("unexpected or duplicate A4 cell")
    verified = 0
    for (identity, prompt), p in selected.items():
        patches = [
            r
            for r in rows
            if r["status"] == "completed"
            and r.get("site")
            and (r["base_image_id"], r["prompt_id"]) == (identity, prompt)
        ]
        if not patches:
            continue
        path = run / "states" / (stable_hash([identity, prompt, 0]) + ".pt")
        native = torch.load(path, map_location="cpu", weights_only=True)
        clean, masked = native["clean"][0], native["corrupted"][0]
        meta = json.loads(path.with_suffix(".json").read_text())
        if (
            meta["clean_input_sha256"] != p["clean"]["prepared_input_sha256"]
            or meta["corrupted_input_sha256"] != p["corrupted"]["prepared_input_sha256"]
        ):
            raise ValueError("native-state input lineage mismatch")
        for r in patches:
            if r["site"]["layer"] != 0:
                raise ValueError("A4 scientific block must be zero")
            if r["condition"] != f"{r['stage']}:0:{r['site']['scope']}":
                raise ValueError("condition and actual restoration scope disagree")
            source = clean
            if r["stage"] == "M":
                source, diagnostic = matched_state(
                    clean, masked, p["token_groups"], r["site"]["scope"]
                )
                saved = r["magnitude_matching"]
                if saved.keys() != diagnostic.keys():
                    raise ValueError("magnitude metadata differs from native-state reconstruction")
                for key, expected in diagnostic.items():
                    recorded = saved[key]
                    # Float64 CPU reductions vary slightly across architectures.
                    equal = (
                        isinstance(recorded, float)
                        and math.isclose(recorded, expected, rel_tol=1e-12, abs_tol=1e-12)
                        if isinstance(expected, float)
                        else recorded == expected
                    )
                    if not equal:
                        raise ValueError(
                            "magnitude metadata differs from native-state reconstruction"
                        )
            indices = list(r["site"]["positions"])
            delta = source[indices].double() - masked[indices].double()
            norm, changed = float(delta.norm()), int(delta.ne(0).any(-1).sum())
            call = r["prefill_trace"]["calls"][0]
            if not math.isclose(
                norm, call["actual_edit_norms"][0], rel_tol=1e-5, abs_tol=1e-5
            ) or call["changed_token_counts"] != [changed]:
                raise ValueError("native-state edit norm or changed-position count mismatch")
            verified += 1
    for r in rows:
        if r["status"] != "completed":
            continue
        p = selected[(r["base_image_id"], r["prompt_id"])]
        labels, valid, _ = parse_prediction(r["generation"]["generated_text"])
        if (
            valid != r["generation"]["parse_success"]
            or labels != r["generation"]["predicted_labels"]
            or bool(valid and "lamp broken" in labels) != bool(r["lamp_reported"])
        ):
            raise ValueError("generated behavior does not match the raw answer")
        expected = label_metrics(
            r["generation"],
            p["true_labels"],
            p["clean"]["predicted_labels"],
            p["corrupted"]["predicted_labels"],
        )
        if r["label_metrics"] != expected:
            raise ValueError("saved collateral metrics differ from generated labels")
    return {
        **audit,
        "native_prefill_edits_recomputed": verified,
        "label_metrics_recomputed": True,
        "source_modules_verified": len(source_hashes),
    }


def render(table: Sequence[Mapping[str, Any]], examples: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    labels = [
        LABELS[r["scope"]] + (" (scaled diagnostic)" if r["stage"] == "M" else "") for r in table
    ]
    x = np.arange(len(table))

    def values(field: str) -> list[float]:
        return [r[field]["mean"] if r[field]["mean"] is not None else np.nan for r in table]

    def style(ax: Any) -> None:
        ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)

    note = (
        "Training-only privileged copying; prompts averaged within photograph. "
        "Group edit magnitudes differ."
    )
    fig, ax = plt.subplots(figsize=(13, 5.5), layout="constrained")
    v = values("recovery_fraction")
    ax.bar(x, v, color=["#7057ad" if r["stage"] == "M" else "#087f8c" for r in table])
    for i, r in enumerate(table):
        ax.text(
            i,
            (v[i] if np.isfinite(v[i]) else 0) + 0.025,
            f"{r['restored_pairs']}/{r['eligible_pairs']}" + ("*" if r["incomplete_pairs"] else ""),
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean within-photo recovery fraction")
    ax.set_title("A4 · actual generated lamp recovery (* incomplete)")
    style(ax)
    fig.supxlabel(note, fontsize=9)
    save(fig, output / "lamp-recovery")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), layout="constrained")
    for ax, fields, title, legend in zip(
        axes,
        (
            ("nonlamp_clean_true_retained_count", "nonlamp_clean_true_lost_count"),
            (
                "nonlamp_unannotated_reported_count",
                "nonlamp_unannotated_introduced_vs_masked_count",
            ),
        ),
        (
            "Correct clean non-lamp labels: retained / lost",
            "Unannotated non-lamp labels: reported / newly introduced",
        ),
        (("Retained", "Lost"), ("Reported", "New vs masked")),
        strict=True,
    ):
        for offset, field, label, color in zip(
            (-0.19, 0.19), fields, legend, ("#087f8c", "#d77845"), strict=True
        ):
            ax.bar(x + offset, values(field), width=0.36, label=label, color=color)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Count per answer, averaged within photo")
        style(ax)
        ax.legend(fontsize=8)
    fig.suptitle("A4 · other-label preservation and collateral changes (valid JSON only)")
    fig.supxlabel(note + " Unannotated does not establish visual absence.", fontsize=9)
    save(fig, output / "other-labels")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for ax, fields, title in zip(
        axes,
        (
            ("annotated_ll_gain", "clean_report_ll_gain"),
            ("margin_gain", "clean_report_margin_gain"),
        ),
        ("Full-answer log likelihood", "Paired lamp-answer margin"),
        strict=True,
    ):
        for offset, field, label in zip(
            (-0.19, 0.19), fields, ("Annotation answer", "Clean-generated answer"), strict=True
        ):
            ax.bar(x + offset, values(field), width=0.36, label=label)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_title(title)
        ax.set_ylabel("Mean gain vs masked baseline (nats)")
        style(ax)
        ax.legend(fontsize=8)
    fig.supxlabel(
        "Numerical scores are separate from generated recovery; "
        "these are not calibrated probabilities.",
        fontsize=9,
    )
    save(fig, output / "answer-scores")
    if not examples:
        return
    fig, axes = plt.subplots(
        len(examples), 1, figsize=(13, 4.5 * len(examples)), layout="constrained", squeeze=False
    )
    colors = dict(zip(BASES, ("#087f8c", "#7057ad", "#e79b3c", "#7e8796"), strict=True))
    for ax, (prompt, example) in zip(axes[:, 0], examples.items(), strict=True):
        groups = example["groups"]
        length = len(groups["prefix"])
        for y, scope in enumerate(("masked", *SCOPES)):
            ax.broken_barh([(0, length)], (y - 0.35, 0.7), facecolors="#f2f4f7")
            chosen = set(groups[scope]) if scope != "masked" else set()
            for base, color in colors.items():
                spans: list[tuple[int, int]] = []
                for pos in sorted(chosen & set(groups[base])):
                    if spans and sum(spans[-1]) == pos:
                        spans[-1] = (spans[-1][0], spans[-1][1] + 1)
                    else:
                        spans.append((pos, 1))
                ax.broken_barh(spans, (y - 0.35, 0.7), facecolors=color)
        ax.set_yticks(range(10), [LABELS[s] for s in ("masked", *SCOPES)], fontsize=9)
        ax.set_xlim(0, length)
        ax.invert_yaxis()
        ax.set_xlabel("Original prefix-token index")
        ax.set_title(prompt + ": exact excluded engineering prefix")
    fig.legend(
        handles=[Patch(color=c, label=b.replace("_", " ")) for b, c in colors.items()],
        loc="outside lower center",
        ncols=4,
    )
    save(fig, output / "token-groups")


def build_report(run: Path, output: Path) -> dict[str, Any]:
    def read(name: str) -> dict[str, Any]:
        path = run / name
        return json.loads(path.read_text()) if path.exists() else {}

    protocol, cohort = read("protocol.json"), read("selected.json")
    if protocol["config"]["study"] not in STUDIES:
        raise ValueError("not an A4 run")
    rows = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
    screens = [json.loads(p.read_text()) for p in sorted((run / "screen").glob("*.json"))]
    for record in [*rows, *screens]:
        # Failed baseline/screen cells retain identity in their immutable key.
        if record["status"] != "completed" and len(record.get("cell_key", [])) in (2, 3):
            record.setdefault("base_image_id", record["cell_key"][0])
            record.setdefault("prompt_id", record["cell_key"][1])
            if len(record["cell_key"]) == 3:
                record.setdefault("condition", record["cell_key"][2])
    table = aggregate(rows, cohort)
    audit = audit_records(run, rows, cohort)
    paired = paired_comparisons(rows, cohort)
    qa = read("engineering.json")
    qa.pop("base_image_id", None)
    files = sorted(p for p in run.rglob("*") if p.is_file())
    result = {
        "schema_version": 1,
        "study": protocol["config"]["study"],
        "run_completed": bool(
            (run / "completed.json").exists()
            and all(not r["incomplete_pairs"] for r in table)
            and table
        ),
        "producer_code": protocol["code"],
        "config_sha256": protocol["config_sha256"],
        "protocol_sha256": sha256_file(run / "protocol.json"),
        "exposure_source_sha256": protocol["exposure_source_sha256"],
        "test_images_used": 0,
        "cohort": {
            "screened_images": len({r["base_image_id"] for r in screens}),
            "screened_pairs": len(screens),
            "eligible_pairs": len(cohort.get("pairs", [])),
            "original_images": cohort.get("original_images", 0),
            "prior_and_engineering_images_excluded": len(protocol["excluded_original_images"]),
            "frozen_before_scientific_patches": cohort.get(
                "frozen_before_scientific_patches", False
            ),
            "both_prompts_recorded": all(
                {r["prompt_id"] for r in screens if r["base_image_id"] == i}
                == set(protocol["config"]["prompts"])
                for i in {r["base_image_id"] for r in screens}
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
        },
        "table": table,
        "paired_outcomes": paired,
        "engineering": qa,
        "numerical_audit": audit,
        "cell_status_counts": dict(Counter(r["status"] for r in rows)),
        "failure_reasons": dict(
            Counter(
                redact_sensitive(r["failure_reason"]) for r in rows if r["status"] != "completed"
            )
        ),
        "charged_execution_seconds": sum(
            s["elapsed_seconds"] for s in read("execution.json").get("sessions", [])
        ),
        "resources": read("resources.json"),
        "private_file_count": len(files),
        "private_inventory_sha256": stable_hash(
            {str(p.relative_to(run)): sha256_file(p) for p in files}
        ),
        "limitations": [
            "Fresh training-only eligibility-selected cohort; "
            "repeated prompts are not independent images.",
            "Privileged clean-state copying; no universal necessity, "
            "localized region or selective J-Space claim.",
            "Primary scopes have unequal token counts and edit magnitudes.",
            "Fixed norm diagnostics use BF16-rounded interpolation. "
            "Nonzero-target matches within 0.1% are labeled; "
            "rounding can leave the source unchanged from native clean.",
            "Matching total L2 does not match group size, direction, "
            "local norms or semantic information.",
            "Invalid JSON is unrecovered; collateral labels are unknown. "
            "Incomplete summaries are null.",
            "Unannotated labels are annotation disagreements; "
            "scores are not calibrated probabilities.",
        ],
        "next_study": (
            "Await complete generated-behavior, collateral, matched-pair and magnitude "
            "evidence before choosing image-region tokens or a controlled J-Space component study."
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "aggregate.json", result)
    atomic_write_json(output / "numerical-audit.json", audit)
    atomic_write_json(output / "paired-outcomes.json", paired)
    fields = [
        "stage",
        "scope",
        "restored_pairs",
        "eligible_pairs",
        "restored_images",
        "original_images",
        "parse_failures",
        "incomplete_pairs",
        "clean_answer_exact_pairs",
        "annotated_answer_exact_pairs",
        "collateral_valid_pairs",
    ]
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in table)
    lines = [
        "# A4 token-group restoration",
        "",
        "Status: "
        + (
            "completed; scientific cross-review pending"
            if result["run_completed"]
            else "partial; no completed-study claim"
        ),
        "",
        "| Condition | Recovered / eligible pairs | Photos with recovery / eligible | "
        "Image mean / median | Clean / annotation exact pairs | Invalid / missing |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def fmt(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "missing"

    for r in table:
        lines.append(
            f"| {r['stage']} {LABELS[r['scope']]} | {r['restored_pairs']}/{r['eligible_pairs']} | "
            f"{r['restored_images']}/{r['original_images']} | "
            f"{fmt(r['recovery_fraction']['mean'])} / {fmt(r['recovery_fraction']['median'])} | "
            f"{r['clean_answer_exact_pairs']} / {r['annotated_answer_exact_pairs']} | "
            f"{r['parse_failures']} / {r['incomplete_pairs']} |"
        )
    lines += [
        "",
        "![Actual generated lamp recovery](lamp-recovery.png)",
        "",
        "![Other-label preservation and collateral changes](other-labels.png)",
        "",
        "Numerical scores are separate:",
        "",
        "![Answer scores](answer-scores.png)",
        "",
        "![Exact token groups](token-groups.png)",
        "",
        *["- " + x for x in result["limitations"]],
        "",
        result["next_study"],
        "",
    ]
    (output / "README.md").write_text("\n".join(lines))
    render(table, qa.get("examples", {}), output)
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
