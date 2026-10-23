"""A3 image-weighted safe aggregates, collateral effects and exact token-group diagrams."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash
from .models.restoration import RestorationSite
from .restoration_early_report import image_values, statistics
from .restoration_scope_run import PRIMARY, SECONDARY, verify_scope_result

LABELS = {
    "masked": "Masked\nno patch",
    "image": "Image\nonly",
    "non_image": "Non-image\nonly",
    "prefix": "Full prefix\nprivileged",
    "user_text": "User\nquestion",
    "assistant_prefix": "Assistant\nprefix",
    "image_assistant_prefix": "Image +\nassistant",
}


def aggregate(
    rows: Sequence[Mapping[str, Any]],
    cohort: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    plans: Sequence[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    pairs = cohort.get("pairs", [])
    if not pairs:
        return []
    expected = {(r["base_image_id"], r["prompt_id"]) for r in pairs}
    if len(expected) != len(pairs):
        raise ValueError("duplicate eligible cohort pair")
    if plans is None:
        plans = [("P", scope) for scope in ("masked", *PRIMARY)]
        if decision.get("run_secondary"):
            plans.extend(("S", scope) for scope in SECONDARY)
    table = []
    for stage, scope in plans:
        condition = "corrupted" if scope == "masked" else f"{stage}:0:{scope}"
        attempts = [r for r in rows if r.get("condition") == condition]
        complete = [r for r in attempts if r["status"] == "completed"]
        actual = {(r["base_image_id"], r["prompt_id"]) for r in complete}
        if not actual.issubset(expected) or len(actual) != len(complete):
            raise ValueError("unexpected or duplicate measured cohort pair")
        all_complete = actual == expected
        valid = [r for r in complete if r["generation"]["parse_success"]]
        normalized = [{**r, **r["label_metrics"]} for r in complete]
        valid_metrics = [{**r, **r["label_metrics"]} for r in valid]

        def metric(
            source: Sequence[Mapping[str, Any]],
            field: str,
            complete: bool = all_complete,
        ) -> dict[str, float | None]:
            return (
                statistics(image_values(source, field))
                if complete
                else {"mean": None, "median": None}
            )

        norms = []
        for r in complete:
            call = r["prefill_trace"]["calls"][0] if scope != "masked" else None
            norms.append(
                {
                    "base_image_id": r["base_image_id"],
                    "copied_positions": call["copied_position_count"] if call else 0,
                    "changed_positions": call["changed_token_counts"][0] if call else 0,
                    "edit_norm": call["actual_edit_norms"][0] if call else 0,
                }
            )
        scores = [
            {
                **r,
                **{
                    k: r.get(k, 0.0)
                    for k in (
                        "annotated_ll_gain",
                        "margin_gain",
                        "clean_report_ll_gain",
                        "clean_report_margin_gain",
                    )
                },
            }
            for r in complete
        ]
        row = {
            "stage": stage,
            "scope": scope,
            "condition": condition,
            "eligible_pairs": len(pairs),
            "original_images": len({r["base_image_id"] for r in pairs}),
            "attempted_pairs": len(attempts),
            "completed_pairs": len(complete),
            "incomplete_pairs": len(expected - actual),
            "restored_pairs": sum(bool(r["lamp_reported"]) for r in complete),
            "restored_images": len({r["base_image_id"] for r in complete if r["lamp_reported"]}),
            "parse_failures": len(complete) - len(valid),
            "collateral_valid_pairs": len(valid),
            "collateral_valid_images": len({r["base_image_id"] for r in valid}),
            "recovery_fraction": metric(complete, "lamp_reported"),
            "clean_answer_exact_pairs": sum(r["clean_answer_exact"] for r in normalized),
            "clean_answer_exact_fraction": metric(normalized, "clean_answer_exact"),
            "annotated_answer_exact_pairs": sum(r["annotated_answer_exact"] for r in normalized),
            "annotated_answer_exact_fraction": metric(normalized, "annotated_answer_exact"),
            "nonlamp_annotation_disagreements": metric(
                valid_metrics, "nonlamp_annotation_disagreements"
            ),
            "prefill_edit_norm": metric(norms, "edit_norm"),
            "copied_position_count": metric(norms, "copied_positions"),
            "changed_position_count": metric(norms, "changed_positions"),
            "minimum_copied_positions": min((r["copied_positions"] for r in norms), default=None),
            "maximum_copied_positions": max((r["copied_positions"] for r in norms), default=None),
            "clean_next_logit_matched_pairs": sum(
                r["next_token"]["max_abs_logit_error"] <= 1e-5 for r in complete
            ),
            "maximum_clean_next_logit_error": max(
                (r["next_token"]["max_abs_logit_error"] for r in complete), default=None
            ),
            "privileged_reference": scope != "masked",
        }
        for key in (
            "nonlamp_true_reported",
            "nonlamp_true_missing",
            "nonlamp_clean_true_retained",
            "nonlamp_clean_true_lost",
            "nonlamp_true_added_vs_masked",
            "nonlamp_unannotated_reported",
            "nonlamp_unannotated_introduced_vs_masked",
        ):
            counted = [
                {"base_image_id": r["base_image_id"], "value": len(r["label_metrics"][key])}
                for r in valid
            ]
            row[key + "_count"] = metric(counted, "value")
            row[key + "_by_label"] = dict(
                Counter(label for r in valid for label in r["label_metrics"][key])
            )
        for key in (
            "annotated_ll_gain",
            "margin_gain",
            "clean_report_ll_gain",
            "clean_report_margin_gain",
        ):
            row[key] = metric(scores, key)
        table.append(row)
    return table


def numerical_audit(
    run: Path, rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> dict[str, Any]:
    selected = {(r["base_image_id"], r["prompt_id"]): r for r in cohort.get("pairs", [])}
    calls = generated = 0
    copied_errors = unselected_errors = 0.0
    for r in rows:
        if r["status"] != "completed" or not r.get("site"):
            continue
        site = RestorationSite(**{**r["site"], "positions": tuple(r["site"]["positions"])})
        verify_scope_result(r, site)
        frozen = selected[(r["base_image_id"], r["prompt_id"])]
        if (
            list(site.positions) != frozen["token_groups"][site.scope]
            or r["generation"]["prepared_input_sha256"]
            != frozen["corrupted"]["prepared_input_sha256"]
        ):
            raise ValueError("saved patch differs from frozen groups or masked input")
        traces = [r["prefill_trace"], r["generation"]["trace"]]
        traces.extend(v["trace"] for v in {s["text"]: s for s in r["scores"].values()}.values())
        for trace in traces:
            copied_errors = max(copied_errors, trace["max_state_error"])
            unselected_errors = max(unselected_errors, trace["max_unselected_error"])
            calls += len(trace["calls"])
            generated += sum(c["generated_positions_checked"] for c in trace["calls"])
    native = []
    for directory in ("states", "engineering-states"):
        for path in (run / directory).glob("*.pt"):
            metadata = json.loads(path.with_suffix(".json").read_text())
            if sha256_file(path) != metadata["sha256"]:
                raise ValueError("native state file checksum mismatch")
            native.append(path)
    return {
        "audited_completed_scientific_patches": sum(
            r["status"] == "completed" and bool(r.get("site")) for r in rows
        ),
        "saved_hook_call_records_checked": calls,
        "generated_coordinate_comparisons": generated,
        "maximum_native_copy_error": copied_errors,
        "maximum_unselected_error": unselected_errors,
        "masked_input_and_frozen_scope_checks_passed": True,
        "native_state_file_hashes_verified": len(native),
        "native_state_bytes": sum(p.stat().st_size for p in native),
    }


def render(table: Sequence[Mapping[str, Any]], output: Path, examples: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    for kind in ("behavior", "scores"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
        x = np.arange(len(table))
        labels = [
            LABELS[r["scope"]] + ("\n(exploratory)" if r["stage"] == "S" else "") for r in table
        ]
        if kind == "behavior":
            for ax, field, title in zip(
                axes,
                ("recovery_fraction", "nonlamp_annotation_disagreements"),
                ("Generated lamp recovery", "Non-lamp annotation disagreements"),
                strict=True,
            ):
                values = [
                    r[field]["mean"] if r[field]["mean"] is not None else np.nan for r in table
                ]
                ax.bar(
                    x, values, color=["#087f8c" if r["stage"] == "P" else "#e79b3c" for r in table]
                )
                if field == "recovery_fraction":
                    ax.set_ylim(0, 1.3)
                    for i, r in enumerate(table):
                        ax.text(
                            i,
                            (values[i] if np.isfinite(values[i]) else 0) + 0.04,
                            f"{r['restored_pairs']}/{r['eligible_pairs']}"
                            + ("*" if r["incomplete_pairs"] else ""),
                            ha="center",
                            fontsize=9,
                        )
                ax.set_ylabel(
                    "Within-photo fraction"
                    if field == "recovery_fraction"
                    else "Count per answer, averaged within photo"
                )
                ax.set_title(title)
        else:
            for ax, fields, title in zip(
                axes,
                (
                    ("annotated_ll_gain", "clean_report_ll_gain"),
                    ("margin_gain", "clean_report_margin_gain"),
                ),
                ("Complete-answer LL gain", "Paired lamp-answer margin gain"),
                strict=True,
            ):
                for offset, field, label, color in zip(
                    (-0.2, 0.2),
                    fields,
                    ("Annotation answer", "Clean-report answer"),
                    ("#087f8c", "#8ba5c1"),
                    strict=True,
                ):
                    ax.bar(
                        x + offset,
                        [
                            r[field]["mean"] if r[field]["mean"] is not None else np.nan
                            for r in table
                        ],
                        width=0.36,
                        label=label,
                        color=color,
                    )
                ax.axhline(0, color="#667085", linewidth=0.7)
                ax.set_title(title)
                ax.set_ylabel("Gain vs masked baseline (nats)")
                ax.legend(fontsize=8)
                ax.margins(y=0.35)
                if all(r[field]["mean"] in (None, 0) for r in table for field in fields):
                    ax.set_ylim(-0.1, 1.0)
        for ax in axes:
            ax.set_xticks(x, labels, fontsize=8)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
        images = max((r["original_images"] for r in table), default=0)
        fig.suptitle(
            f"A3 block 0: {'generated behavior' if kind == 'behavior' else 'numerical scores'}"
            f" — {images} fresh photographs",
            fontsize=13,
        )
        fig.supxlabel(
            (
                "Masked image held fixed; privileged clean-state copying. Promp"
                "ts averaged within photographs.\nCollateral counts use valid JS"
                "ON only; * marks incomplete conditions. Group edit sizes diffe"
                "r."
            ),
            fontsize=9,
        )
        save(fig, output / f"token-scope-{kind}")
    if not examples:
        return
    fig, axes = plt.subplots(
        len(examples),
        1,
        figsize=(12, 3.1 * len(examples) + 0.9),
        layout="constrained",
        squeeze=False,
    )
    colors = {
        "image": "#087f8c",
        "user_text": "#7057ad",
        "assistant_prefix": "#e79b3c",
        "template_remainder": "#7e8796",
    }
    for ax, (prompt, example) in zip(axes[:, 0], examples.items(), strict=True):
        groups = example["groups"]
        length = len(groups["prefix"])
        scopes = ["masked", *PRIMARY, *SECONDARY]
        for i, scope in enumerate(scopes):
            ax.broken_barh([(0, length)], (i - 0.35, 0.7), facecolors="#f2f4f7")
            chosen = set(groups[scope]) if scope != "masked" else set()
            for base, color in colors.items():
                selected = sorted(chosen & set(groups[base]))
                spans: list[tuple[int, int]] = []
                for pos in selected:
                    if spans and spans[-1][0] + spans[-1][1] == pos:
                        spans[-1] = (spans[-1][0], spans[-1][1] + 1)
                    else:
                        spans.append((pos, 1))
                if spans:
                    ax.broken_barh(spans, (i - 0.35, 0.7), facecolors=color)
        ax.set_yticks(
            range(len(scopes)), [LABELS[s].replace("\n", " ") for s in scopes], fontsize=9
        )
        ax.invert_yaxis()
        ax.set_xlim(0, length)
        ax.set_title(
            f"{prompt}: exact representative engineering prefix ({length} tokens)", fontsize=11
        )
        ax.set_xlabel("Original input-token index; unselected positions are pale gray")
    fig.suptitle(
        "A3 token scopes: copied positions by verified processor/template masks\n"
        "Whole-image tokens, not lamp regions; secondary comparisons are predeclared.",
        fontsize=13,
    )
    fig.legend(
        handles=[Patch(color=c, label=n.replace("_", " ")) for n, c in colors.items()],
        loc="outside lower center",
        ncols=4,
        fontsize=9,
    )
    save(fig, output / "token-scope-map")


def save(fig: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    for suffix in ("png", "svg"):
        dest = path.with_suffix("." + suffix)
        fig.savefig(dest, dpi=180)
        if suffix == "svg":
            dest.write_text("\n".join(s.rstrip() for s in dest.read_text().splitlines()) + "\n")
    plt.close(fig)


def build_report(run: Path, output: Path) -> dict[str, Any]:
    def read(name: str) -> dict[str, Any]:
        return json.loads((run / name).read_text()) if (run / name).exists() else {}

    protocol, cohort, decision = (
        read("protocol.json"),
        read("selected.json"),
        read("secondary-decision.json"),
    )
    rows = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
    screens = [json.loads(p.read_text()) for p in sorted((run / "screen").glob("*.json"))]
    table = aggregate(rows, cohort, decision)
    qa = read("engineering.json")
    qa.pop("base_image_id", None)
    files = sorted(p for p in run.rglob("*") if p.is_file())
    audit = numerical_audit(run, rows, cohort)
    result = {
        "schema_version": 1,
        "study": protocol["config"]["study"],
        "run_completed": (run / "completed.json").exists(),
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
                {r["prompt_id"] for r in screens if r["base_image_id"] == identity}
                == set(protocol["config"]["prompts"])
                for identity in {r["base_image_id"] for r in screens}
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
        "secondary_decision": decision,
        "table": table,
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
        "peak_scientific_vram_bytes": max((r.get("peak_vram_bytes") or 0 for r in rows), default=0),
        "resources": read("resources.json"),
        "private_file_count": len(files),
        "private_inventory_sha256": stable_hash(
            {str(p.relative_to(run)): sha256_file(p) for p in files}
        ),
        "aggregation": (
            "Prompts averaged within original photographs before means/medi"
            "ans. Invalid JSON is unrecovered and not an exact match; colla"
            "teral labels are unknown and excluded only from collateral sum"
            "maries with explicit valid denominators. Incomplete conditions"
            " have null image-level summary endpoints."
        ),
        "limitations": [
            "Exploratory training-only eligibility-selected sample; not final-test evaluation.",
            (
                "Privileged clean-state copying of whole token groups; no local"
                "ized lamp or J-Space feature claim."
            ),
            (
                "Image groups are processor modality positions, not pixel regio"
                "ns. Non-image includes structural/template positions."
            ),
            (
                "Scopes have different copied/changed-token counts and actual n"
                "orms; no magnitude-matched causal contrast."
            ),
            (
                "Secondary conditions are conditional exploration on the same c"
                "ohort, not independent confirmation."
            ),
            (
                "Unannotated labels are annotation disagreements, not proof tha"
                "t the damage is visually absent. Scores are not calibrated pro"
                "babilities."
            ),
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "aggregate.json", result)
    atomic_write_json(output / "numerical-audit.json", audit)
    fields = [
        "stage",
        "scope",
        "restored_pairs",
        "eligible_pairs",
        "restored_images",
        "original_images",
        "clean_answer_exact_pairs",
        "annotated_answer_exact_pairs",
        "parse_failures",
        "incomplete_pairs",
        "collateral_valid_pairs",
        "mean_image_recovery",
        "median_image_recovery",
        "mean_nonlamp_annotation_disagreements",
        "mean_copied_positions",
        "mean_changed_positions",
        "mean_prefill_edit_norm",
    ]
    with (output / "token-scope.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for r in table:
            writer.writerow(
                {
                    **{k: r[k] for k in fields[:11]},
                    "mean_image_recovery": r["recovery_fraction"]["mean"],
                    "median_image_recovery": r["recovery_fraction"]["median"],
                    "mean_nonlamp_annotation_disagreements": r["nonlamp_annotation_disagreements"][
                        "mean"
                    ],
                    "mean_copied_positions": r["copied_position_count"]["mean"],
                    "mean_changed_positions": r["changed_position_count"]["mean"],
                    "mean_prefill_edit_norm": r["prefill_edit_norm"]["mean"],
                }
            )

    def fmt(v: float | None) -> str:
        return "incomplete" if v is None else f"{v:.3f}"

    lines = [
        "# Experiment A3: exact token-scope restoration",
        "",
        f"Completed: **{result['run_completed']}**. "
        f"Fresh photos: **{result['cohort']['original_images']}**. Test images: **0**.",
        "",
        (
            "| Patch scope | Lamp recovery | Clean-answer agreement | Other"
            "-label errors vs annotations |"
        ),
        "|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['scope']} ({r['stage']}) | {r['restored_pairs']}/{r['eligible_pairs']} pairs; "
            f"{r['restored_images']}/{r['original_images']} photos; mean/median "
            f"{fmt(r['recovery_fraction']['mean'])}/{fmt(r['recovery_fraction']['median'])} | "
            f"{r['clean_answer_exact_pairs']}/{r['eligible_pairs']} pairs | mean/median "
            f"{fmt(r['nonlamp_annotation_disagreements']['mean'])}/"
            f"{fmt(r['nonlamp_annotation_disagreements']['median'])}; "
            f"{r['collateral_valid_pairs']} valid pairs |"
        )
    lines.extend(
        [
            "",
            (
                "P = primary; S = separately declared conditional exploration o"
                "n the same cohort. Recovery photo counts mean at least one eli"
                "gible prompt recovered. All fractions use eligible pairs; mean"
                "s/medians average prompts within original photographs first. C"
                "lean-answer agreement compares parsed label sets, not exact JS"
                "ON bytes. Other-label errors mean non-lamp annotated labels mi"
                "ssing plus non-lamp unannotated labels reported; they do not a"
                "ssert visual absence. Invalid JSON counts as unsuccessful reco"
                "very and failed exact agreement; its collateral labels remain "
                "unknown. Incomplete conditions retain all eligible denominator"
                "s and have null summary endpoints."
            ),
            "",
            f"Secondary decision: `{json.dumps(decision, sort_keys=True)}`.",
            "",
            "![Generated recovery and collateral effects](token-scope-behavior.png)",
            "",
            "![Complete-answer scores, separate from generated behavior](token-scope-scores.png)",
            "",
            "![Exact representative copied-token masks](token-scope-map.png)",
            "",
            (
                "The full masked baseline, image, non-image and full-prefix com"
                "parison is primary. Non-image is the exact complement of proce"
                "ssor modality image positions in the original prefix, includin"
                "g user text, assistant-prefix and remaining template/structura"
                "l tokens. Image boundary markers belong to the non-image templ"
                "ate remainder. Generated and teacher-forced response positions"
                " are never copied. All copied clean states are privileged diag"
                "nostic information."
            ),
            "",
            (
                "The aggregate JSON keeps annotation- and clean-answer exact ag"
                "reement, clean-reference true-label retention/loss, absolute a"
                "nnotation omissions/unannotated reports, newly introduced labe"
                "ls relative to masked generation, parse validity, both complet"
                "e-answer score families, initial next-logit agreement, actual "
                "edit norms and copied/changed-token counts separate. Scopes ar"
                "e not norm matched. All exclusions, attempted and invalid reco"
                "rds remain preserved privately."
            ),
            "",
            result["aggregation"],
            "",
            (
                "Numerical audit: `numerical-audit.json`. Complete source/confi"
                "g/model provenance and resource records: `aggregate.json`; nat"
                "ive captures and input lineage remain private. All tested cond"
                "itions are included. No confidence interval or p-value claim."
            ),
            "",
            *result["limitations"],
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(lines))
    render(table, output, qa.get("examples", {}))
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
