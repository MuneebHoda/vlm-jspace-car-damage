"""A5 independent saved-state/geometry audits and measurement-derived figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import PROMPTS, parse_prediction, prepared_input_hash
from .followup_regions import annotation_masks
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .models.restoration import verify_alignment
from .models.spatial import CONDITIONS, MATCHED, map_regions, matched_region_source, region_site
from .restoration_early_report import image_values, statistics
from .restoration_scope_report import aggregate as scope_aggregate
from .restoration_scope_report import save
from .restoration_scope_run import label_metrics, verify_scope_result
from .restoration_spatial_run import STUDY, load_exposure, selected_positions

PLANS = [("P", s) for s in ("masked", *CONDITIONS)] + [("M", s) for s in MATCHED]


def aggregate(rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]) -> list[dict[str, Any]]:
    table = scope_aggregate(rows, cohort, {}, plans=PLANS)
    for summary in table:
        attempted = [r for r in rows if r.get("condition") == summary["condition"]]
        completed = [r for r in attempted if r["status"] == "completed"]
        summary["unavailable_pairs"] = sum(r["status"] == "unavailable" for r in attempted)
        summary["failed_pairs"] = sum(r["status"] == "failed" for r in attempted)
        summary["unavailable_reasons"] = dict(
            Counter(r["reason"] for r in attempted if r["status"] == "unavailable")
        )
        for field in ("copied_visual_token_count", "copied_visual_token_fraction"):
            values = [
                {"base_image_id": r["base_image_id"], "value": r.get(field, 0)} for r in completed
            ]
            summary[field] = (
                statistics(image_values(values, "value"))
                if not summary["incomplete_pairs"]
                else {"mean": None, "median": None}
            )
        if summary["stage"] == "M":
            diagnostics = [r["magnitude_matching"] for r in completed]
            summary["magnitude_matched_pairs"] = sum(d["match_valid"] for d in diagnostics)
            summary["magnitude_unmatched_pairs"] = sum(not d["match_valid"] for d in diagnostics)
            summary["maximum_magnitude_relative_error"] = max(
                (d["relative_error"] for d in diagnostics), default=None
            )
        for family in ("annotated", "clean_report"):
            values = [
                {
                    "base_image_id": r["base_image_id"],
                    "value": r["scores"][family]["log_likelihood"],
                }
                for r in completed
            ]
            summary[family + "_full_answer_ll"] = (
                statistics(image_values(values, "value"))
                if not summary["incomplete_pairs"]
                else {"mean": None, "median": None}
            )
    return table


def _metadata_equal(saved: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return saved.keys() == expected.keys() and all(
        isinstance(saved[k], float) and math.isclose(saved[k], v, rel_tol=1e-12, abs_tol=1e-12)
        if isinstance(v, float)
        else saved[k] == v
        for k, v in expected.items()
    )


def audit_records(
    run: Path, rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any], dataset_root: Path
) -> dict[str, Any]:
    """Recompute spatial origin maps from licensed originals without loading model weights."""
    from transformers import AutoConfig

    protocol = json.loads((run / "protocol.json").read_text())
    config = protocol["config"]
    producer = protocol["code"]["git_commit"]
    if config["study"] != STUDY or protocol["code"]["git_dirty"] is not False:
        raise ValueError("immutable A5 producer required")
    repo = Path(__file__).resolve().parents[2]
    for name, expected in protocol["source_sha256"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("invalid source inventory")
        content = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{producer}:src/vlm_jspace/{name}"]
        )
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("GPU producer source mismatch")
    frozen_config = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{producer}:configs/experiment-a5-v1-h100.json"]
    )
    if (
        hashlib.sha256(frozen_config).hexdigest() != protocol["config_sha256"]
        or json.loads(frozen_config) != config
    ):
        raise ValueError("GPU config differs from frozen producer")
    lock = subprocess.check_output(["git", "-C", str(repo), "show", f"{producer}:uv.lock"])
    if hashlib.sha256(lock).hexdigest() != protocol["code"]["dependency_lock_hash"]:
        raise ValueError("dependency lock lineage mismatch")
    exposure = load_exposure(run / "exposure-source.json", config)
    if sha256_file(run / "exposure-source.json") != protocol["exposure_source_sha256"]:
        raise ValueError("exposure source lineage mismatch")
    if json.loads((run / "checkpoint.json").read_text()) != exposure["checkpoint"]:
        raise ValueError("checkpoint differs from verified A4 bytes")
    split = load_cardd_split(dataset_root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotation hash changed")
    annotations = {a.identity: a for a in split.images}
    pairs = cohort["pairs"]
    selected = {(p["base_image_id"], p["prompt_id"]): p for p in pairs}
    ids = {key[0] for key in selected}
    if (
        len(ids) != cohort["original_images"]
        or len(ids) > config["cohort_images"]
        or not cohort["frozen_before_scientific_patches"]
    ):
        raise ValueError("cohort size or before-patch freeze invalid")
    if len(selected) != len(pairs) or ids & set(exposure["excluded_original_images"]):
        raise ValueError("duplicate or previously exposed scientific pair")
    screens = [json.loads(p.read_text()) for p in (run / "screen").glob("*.json")]
    screen_ids = {r.get("base_image_id", r["cell_key"][0]) for r in screens}
    if screen_ids & set(exposure["excluded_original_images"]):
        raise ValueError("screened a prior exposed image")
    if len(screen_ids) > config["max_screen_images"] or len(screens) != 2 * len(screen_ids):
        raise ValueError("screen cap or complete prompt pairs violated")
    ordered = sorted(
        (
            a
            for a in split.images
            if a.eligible
            and "lamp broken" in a.labels
            and a.identity not in exposure["excluded_original_images"]
        ),
        key=lambda a: stable_hash([config["seed"], a.identity]),
    )
    if screen_ids != {a.identity for a in ordered[: len(screen_ids)]}:
        raise ValueError("fresh screen order drift")
    lookup_screen = {
        (r.get("base_image_id", r["cell_key"][0]), r.get("prompt_id", r["cell_key"][1])): r
        for r in screens
    }
    expected_pairs = [
        lookup_screen[a.identity, p]
        for a in ordered[: len(screen_ids)]
        for p in config["prompts"]
        if lookup_screen[a.identity, p].get("eligible")
    ]
    if [(p["base_image_id"], p["prompt_id"]) for p in pairs] != [
        (p["base_image_id"], p["prompt_id"]) for p in expected_pairs
    ]:
        raise ValueError("cohort replaced geometry failures or changed selection")
    if len(ids) < config["cohort_images"] and len(screen_ids) != min(
        config["max_screen_images"], len(ordered)
    ):
        raise ValueError("premature recruitment stop")
    processor = load_qwen_processor(PINNED_QWEN_7B)
    model_config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision
    )
    native_files = {}
    for directory in ("states", "engineering-states"):
        for path in (run / directory).glob("*.pt"):
            meta = json.loads(path.with_suffix(".json").read_text())
            if sha256_file(path) != meta["sha256"]:
                raise ValueError("native-state checksum mismatch")
            native_files[path] = meta
    calls = generated = patches = norms = unmeasured = 0
    by_key = {tuple(r["cell_key"]): r for r in rows}
    expected_keys = {
        (p["base_image_id"], p["prompt_id"], c)
        for p in pairs
        for c in (
            "clean",
            "corrupted",
            *[f"P:0:{s}" for s in CONDITIONS],
            *[f"M:0:{s}" for s in MATCHED],
        )
    }
    if len(by_key) != len(rows) or not set(by_key).issubset(expected_keys):
        raise ValueError("duplicate or unexpected cell")
    if (run / "completed.json").exists() and set(by_key) != expected_keys:
        raise ValueError("completed run omits planned cells")
    qa_rows = [
        json.loads(p.read_text())
        for directory in ("engineering", "spatial-engineering")
        for p in (run / directory).glob("*.json")
    ]
    if len(qa_rows) != 64 or any(r["status"] != "completed" for r in qa_rows):
        raise ValueError("engineering record inventory incomplete")
    qa = json.loads((run / "engineering.json").read_text())
    parity = [*qa["parity"], *qa["spatial_parity"]]
    if not qa["passed"] or qa["measured_cells"] != 64 or len(parity) != 40:
        raise ValueError("incomplete A5 engineering gate")
    if any(
        not p["tokens_equal"] or max(p["max_answer_ll_error"], p["next_token_max_abs_error"]) > 1e-5
        for p in parity
    ) or any(p["max_abs_logit_error"] > 1e-5 for p in qa["final_next_token"]):
        raise ValueError("identity or final-block parity failed")
    for key, p in selected.items():
        annotation = annotations[key[0]]
        if p["true_labels"] != list(annotation.labels):
            raise ValueError("saved labels disagree with annotations")
        image_path = dataset_root / annotation.relative_path
        if sha256_file(image_path) != p["image_sha256"]:
            raise ValueError("original photograph hash mismatch")
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        target, damage, _ = annotation_masks(annotation, "lamp broken")
        masked = image.copy()
        masked.paste((128, 128, 128), mask=target)
        clean_p = prepare_qwen_input(processor, model_config, PROMPTS[key[1]], image=image)
        masked_p = prepare_qwen_input(processor, model_config, PROMPTS[key[1]], image=masked)
        verify_alignment(clean_p, masked_p, spatial_merge_size=2)
        for prepared, condition in ((clean_p, "clean"), (masked_p, "corrupted")):
            labels, valid, _ = parse_prediction(p[condition]["generated_text"])
            if (
                not valid
                or labels != p[condition]["predicted_labels"]
                or ("lamp broken" in labels) != (condition == "clean")
            ):
                raise ValueError("original eligibility differs from raw clean/masked generations")
            if prepared_input_hash(prepared) != p[condition]["prepared_input_sha256"]:
                raise ValueError("actual processed input lineage mismatch")
        mapping = map_regions(processor, clean_p, image, target, damage, identity=key[0])
        changed = (
            clean_p.model_inputs["pixel_values"]
            .ne(masked_p.model_inputs["pixel_values"])
            .reshape(len(mapping["image_positions"]), -1)
            .any(-1)
        )
        mapping["processed_pixel_change_positions"] = [
            mapping["image_positions"][i] for i in changed.nonzero(as_tuple=True)[0].tolist()
        ]
        if mapping != p["mapping"]:
            raise ValueError("independent original-pixel map differs from frozen map")
        if not p["alignment"]["passed"] or not p["alignment"]["rope_position_ids_equal"]:
            raise ValueError("original input/RoPE alignment was not verified")
        path = run / "states" / (stable_hash([*key, 0]) + ".pt")
        if path not in native_files:
            pair_rows = [r for r in rows if (r.get("base_image_id"), r.get("prompt_id")) == key]
            if (run / "completed.json").exists() or any(
                r["status"] == "completed" for r in pair_rows
            ):
                raise ValueError("missing native source lineage")
            unmeasured += 1
            continue
        meta = native_files[path]
        if (
            meta["clean_input_sha256"] != p["clean"]["prepared_input_sha256"]
            or meta["corrupted_input_sha256"] != p["corrupted"]["prepared_input_sha256"]
        ):
            raise ValueError("native states came from different processor inputs")
        native = torch.load(path, map_location="cpu", weights_only=True)
        clean, corrupt = native["clean"][0], native["corrupted"][0]
        if (
            clean.dtype != torch.bfloat16
            or corrupt.dtype != clean.dtype
            or clean.shape != corrupt.shape
            or clean.shape != (clean_p.model_inputs["input_ids"].shape[1], 3584)
            or not bool(torch.isfinite(clean).all() & torch.isfinite(corrupt).all())
        ):
            raise ValueError("invalid native BF16 dimensions")
        for r in (row for row in rows if (row.get("base_image_id"), row.get("prompt_id")) == key):
            if r["status"] == "unavailable":
                stage, _, condition = r["condition"].split(":")
                reason = p["mapping"]["unavailable"].get(condition)
                if stage == "M" and not selected_positions(p, "lamp_region"):
                    reason = "no_native_lamp_region_norm_target"
                if r["reason"] != reason or not reason:
                    raise ValueError("unavailable condition is not justified by geometry")
                continue
            if r["status"] != "completed":
                continue
            labels, valid, _ = parse_prediction(r["generation"]["generated_text"])
            if (
                labels != r["generation"]["predicted_labels"]
                or valid != r["generation"]["parse_success"]
                or r["lamp_reported"] != bool(valid and "lamp broken" in labels)
            ):
                raise ValueError("generated label/validity mismatch")
            metrics = label_metrics(
                r["generation"],
                p["true_labels"],
                p["clean"]["predicted_labels"],
                p["corrupted"]["predicted_labels"],
            )
            if metrics != r["label_metrics"]:
                raise ValueError("collateral labels disagree with actual answer")
            if not r.get("site"):
                if (
                    r["generation"]["generated_token_ids"]
                    != p[r["condition"]]["generated_token_ids"]
                ):
                    raise ValueError("baseline differs from frozen generation")
                continue
            stage, layer, condition = r["condition"].split(":")
            positions = selected_positions(p, condition)
            if condition == "prefix":
                from .models.restoration import RestorationSite

                site = RestorationSite.from_prepared(masked_p, 0, "prefix")
            else:
                site = region_site(masked_p, positions)
            if layer != "0" or r["site"] != {
                "layer": 0,
                "scope": site.scope,
                "positions": positions,
                "prefix_length": site.prefix_length,
            }:
                raise ValueError("wrong patch block/scope/positions")
            verify_scope_result(r, site)
            if r["generation"]["prepared_input_sha256"] != p["corrupted"]["prepared_input_sha256"]:
                raise ValueError("patched input was not masked")
            baseline = by_key[(*key, "corrupted")]
            for family, margin, gain in (
                ("annotated", "margin_gain", "annotated_ll_gain"),
                ("clean_report", "clean_report_margin_gain", "clean_report_ll_gain"),
            ):
                changed_ll = r["scores"][family]["log_likelihood"]
                base_ll = baseline["scores"][family]["log_likelihood"]
                changed_without = r["scores"][family + "_without_lamp"]["log_likelihood"]
                base_without = baseline["scores"][family + "_without_lamp"]["log_likelihood"]
                if not math.isclose(r[gain], changed_ll - base_ll, abs_tol=1e-12):
                    raise ValueError("complete-answer LL gain mismatch")
                if not math.isclose(
                    r[margin],
                    (changed_ll - changed_without) - (base_ll - base_without),
                    abs_tol=1e-12,
                ):
                    raise ValueError("paired lamp margin gain mismatch")
            source = clean
            if stage == "M":
                source, diagnostic = matched_region_source(
                    clean, corrupt, selected_positions(p, "lamp_region"), positions
                )
                if not _metadata_equal(r["magnitude_matching"], diagnostic):
                    raise ValueError("magnitude metadata reconstruction differs")
            delta = source[positions].double() - corrupt[positions].double()
            call = r["prefill_trace"]["calls"][0]
            if not math.isclose(
                float(delta.norm()), call["actual_edit_norms"][0], rel_tol=1e-5, abs_tol=1e-5
            ) or call["changed_token_counts"] != [int(delta.ne(0).any(-1).sum())]:
                raise ValueError("native prefill norm/count reconstruction differs")
            expected_count = len(set(positions) & set(mapping["image_positions"]))
            if r["copied_visual_token_count"] != expected_count or r[
                "copied_visual_token_fraction"
            ] != expected_count / len(mapping["image_positions"]):
                raise ValueError("reported visual fraction differs from actual hook")
            for trace in [
                r["prefill_trace"],
                r["generation"]["trace"],
                *[v["trace"] for v in {s["text"]: s for s in r["scores"].values()}.values()],
            ]:
                calls += len(trace["calls"])
                generated += sum(c["generated_positions_checked"] for c in trace["calls"])
            patches += 1
            norms += 1
    return {
        "independent_audit_passed": True,
        "unmeasured_pairs_without_native_states": unmeasured,
        "original_photo_hashes_verified": len(ids),
        "geometry_and_actual_processor_inputs_reconstructed": len(pairs),
        "source_modules_verified": len(protocol["source_sha256"]),
        "native_state_hashes_verified": len(native_files),
        "patch_cells_audited": patches,
        "native_norms_and_changed_counts_recomputed": norms,
        "hook_call_records_checked": calls,
        "generated_coordinate_comparisons": generated,
        "maximum_native_or_unselected_error": 0,
        "test_images_accessed": 0,
        "audit_source_sha256": sha256_file(Path(__file__)),
    }


def private_mapping_figures(
    image: Image.Image,
    target: Image.Image,
    mapping: Mapping[str, Any],
    prefix_length: int,
    output: Path,
) -> None:
    """Licensed photo panels are private-only; exact token-position schematic is separate."""
    if _inside_git_worktree(output.resolve()):
        raise ValueError("licensed mapping figures must remain outside Git")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for ax, title in zip(
        axes,
        ["Original photograph", "Annotated lamp raster union", "Mapped merged-patch origins"],
        strict=True,
    ):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    axes[1].contour(np.array(target), levels=[127], colors=["#ff5d73"], linewidths=1)
    rows, cols = mapping["merged_grid_rc"]
    positions = mapping["image_positions"]
    selected = set(mapping["positions"]["lamp_region"])
    for i, position in enumerate(positions):
        if position in selected:
            row, col = divmod(i, cols)
            axes[2].add_patch(
                Rectangle(
                    (col * image.width / cols, row * image.height / rows),
                    image.width / cols,
                    image.height / rows,
                    facecolor="#00b8d4",
                    edgecolor="white",
                    alpha=0.4,
                    lw=0.5,
                )
            )
    fig.supxlabel(
        "Nominal spatial origins under actual resize; bicubic and attention can mix regions."
    )
    save(fig, output / "figure-1-private-mapping")
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    for i, condition in enumerate(CONDITIONS):
        selected_indices = (
            range(prefix_length) if condition == "prefix" else mapping["positions"][condition]
        )
        ax.broken_barh([(p, 1) for p in selected_indices], (i - 0.3, 0.6), facecolors="#087f8c")
    ax.set_yticks(range(len(CONDITIONS)), CONDITIONS)
    ax.set_xlabel("Absolute original-prefix token position")
    ax.set_xlim(0, prefix_length)
    ax.invert_yaxis()
    ax.set_title("Figure 2 · exact positions replaced; unavailable selections stay empty")
    save(fig, output / "figure-2-token-positions")


def render(table: Sequence[Mapping[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [r["scope"] + (" (norm diagnostic)" if r["stage"] == "M" else "") for r in table]
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    y = [
        r["recovery_fraction"]["mean"] if r["recovery_fraction"]["mean"] is not None else np.nan
        for r in table
    ]
    ax.bar(
        range(len(table)), y, color=["#087f8c" if r["stage"] == "P" else "#7757a8" for r in table]
    )
    for i, r in enumerate(table):
        ax.text(
            i,
            (y[i] if np.isfinite(y[i]) else 0) + 0.025,
            f"{r['restored_pairs']}/{r['eligible_pairs']}" + ("*" if r["incomplete_pairs"] else ""),
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(range(len(table)), labels, rotation=32, ha="right")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Mean within-photo generated recovery")
    ax.set_title("Figure 3 · actual lamp recovery (* incomplete/unavailable)")
    save(fig, output / "figure-3-recovery")
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for i, r in enumerate(table):
        x, y = r["copied_visual_token_count"]["mean"], r["recovery_fraction"]["mean"]
        if x is not None and y is not None:
            ax.scatter(x, y, marker="o" if r["stage"] == "P" else "x")
            ax.annotate(labels[i], (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set(
        xlabel="Mean copied visual positions per photo (prefix may also copy text)",
        ylabel="Mean within-photo generated recovery",
        title="Figure 4 · recovery versus visual-token count",
    )
    save(fig, output / "figure-4-token-count")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, field, title in zip(
        axes,
        ["nonlamp_clean_true_lost_count", "nonlamp_unannotated_introduced_vs_masked_count"],
        ["Annotated clean non-lamp labels lost", "Unannotated non-lamp labels newly introduced"],
        strict=True,
    ):
        ax.bar(
            range(len(table)),
            [r[field]["mean"] if r[field]["mean"] is not None else np.nan for r in table],
            color="#e39145",
        )
        ax.set_xticks(range(len(table)), labels, rotation=35, ha="right")
        ax.set_ylabel("Mean count within original photo")
        ax.set_title(title)
    fig.suptitle("Figure 5 · collateral label changes (valid JSON only)")
    save(fig, output / "figure-5-collateral")


def build_report(run: Path, output: Path, dataset_root: Path) -> dict[str, Any]:
    def read(name: str) -> dict[str, Any]:
        return json.loads((run / name).read_text()) if (run / name).exists() else {}

    protocol, cohort = read("protocol.json"), read("selected.json")
    if protocol["config"]["study"] != STUDY:
        raise ValueError("not an A5 run")
    rows = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
    for r in rows:
        if r["status"] != "completed" and len(r.get("cell_key", [])) == 3:
            r.setdefault("base_image_id", r["cell_key"][0])
            r.setdefault("prompt_id", r["cell_key"][1])
            r.setdefault("condition", r["cell_key"][2])
    table = aggregate(rows, cohort)
    audit = audit_records(run, rows, cohort, dataset_root)
    screens = [json.loads(p.read_text()) for p in (run / "screen").glob("*.json")]
    result = {
        "schema_version": 1,
        "study": STUDY,
        "run_completed": (run / "completed.json").exists(),
        "all_conditions_measured": bool(table) and all(not r["incomplete_pairs"] for r in table),
        "producer_code": protocol["code"],
        "config_sha256": protocol["config_sha256"],
        "protocol_sha256": sha256_file(run / "protocol.json"),
        "table": table,
        "independent_audit": audit,
        "cohort": {
            "original_images": cohort.get("original_images", 0),
            "eligible_pairs": len(cohort.get("pairs", [])),
            "screened_images": len({r.get("base_image_id", r["cell_key"][0]) for r in screens}),
            "screened_pairs": len(screens),
            "prior_exposed_photographs_excluded": 291,
            "eligibility_exclusions": dict(
                Counter(
                    r.get("exclusion_reason", "failed") for r in screens if not r.get("eligible")
                )
            ),
            "geometry_unavailable_by_condition": dict(
                Counter(c for p in cohort.get("pairs", []) for c in p["mapping"]["unavailable"])
            ),
        },
        "cell_status_counts": dict(Counter(r["status"] for r in rows)),
        "resources": read("resources.json"),
        "test_images_used": 0,
        "limitations": [
            "Privileged clean-reference copying on eligibility-selected fresh training photos.",
            "Repeated prompts are averaged within photos before means/medians.",
            "Patch origins are geometric; bicubic preprocessing, vision attention and "
            "block-0 attention mix information.",
            "Spatial control avoids annotations where possible; residual overlap and "
            "unavailable controls are explicit.",
            "Primary edits differ in norm; BF16-scaled diagnostics are not exact native copies.",
            "Invalid JSON is unrecovered; collateral labels are unknown. Unavailable "
            "conditions retain the cohort denominator.",
            "No population necessity, held-out success, exclusive locality or selective "
            "J-Space claim.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "aggregate.json", result)
    atomic_write_json(output / "independent-audit.json", audit)
    lines = [
        "# A5 spatially localized restoration",
        "",
        "Status: "
        + (
            "completed; human scientific cross-review pending"
            if result["run_completed"]
            else "partial; no completed-study claim"
        ),
        "",
        "| Condition | Recovered / eligible pairs | Photos with recovery | Photo "
        "mean | Unavailable | Invalid JSON | Copied visual fraction |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def value(row: Mapping[str, Any], key: str) -> str:
        return "unavailable" if row[key]["mean"] is None else f"{row[key]['mean']:.4f}"

    for r in table:
        lines.append(
            f"| {r['stage']}:{r['scope']} | {r['restored_pairs']}/{r['eligible_pairs']} | "
            f"{r['restored_images']}/{r['original_images']} | "
            f"{value(r, 'recovery_fraction')} | {r['unavailable_pairs']} | "
            f"{r['parse_failures']} | {value(r, 'copied_visual_token_fraction')} |"
        )
    lines += [
        "",
        "Numerical LL/margin scores are separate from generated behavior; all fields "
        "and both score families are in aggregate.json.",
        "",
        *result["limitations"],
        "",
        "Figure 1 contains licensed photographs and stays in the private "
        "mapping-review directory. Figure 2 derives from its exact recorded map. "
        "Figures 3–5 below derive only from these recorded measurements.",
        "",
        "![Recovery](figure-3-recovery.png)",
        "",
        "![Recovery versus copied tokens](figure-4-token-count.png)",
        "",
        "![Collateral](figure-5-collateral.png)",
    ]
    if cohort.get("pairs") and audit.get("independent_audit_passed"):
        # Samples follow frozen cohort order, never recovery success.
        annotations = {a.identity: a for a in load_cardd_split(dataset_root, "train").images}
        seen: set[str] = set()
        for selected in cohort["pairs"]:
            identity = selected["base_image_id"]
            if identity in seen:
                continue
            annotation = annotations[identity]
            with Image.open(dataset_root / annotation.relative_path) as opened:
                image = opened.convert("RGB")
            target, _, _ = annotation_masks(annotation, "lamp broken")
            private = run.parent / "mapping-review" / stable_hash([identity, selected["prompt_id"]])
            private_mapping_figures(
                image,
                target,
                selected["mapping"],
                selected["alignment"]["sequence_length"],
                private,
            )
            if not seen:
                for suffix in ("png", "svg"):
                    shutil.copyfile(
                        private / ("figure-2-token-positions." + suffix),
                        output / ("figure-2-token-positions." + suffix),
                    )
            seen.add(identity)
            if len(seen) == 2:
                break
    (output / "README.md").write_text("\n".join(lines) + "\n")
    render(table, output)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "output", "dataset-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    build_report(args.run, args.output, args.dataset_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
