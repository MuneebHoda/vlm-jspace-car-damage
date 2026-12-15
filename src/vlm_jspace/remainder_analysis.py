"""Join saved restoration records; no images, model forward passes or fitting."""

from __future__ import annotations

import argparse
import html
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .compact import project, reconstruct
from .compact_report import load_artifact, replay_bf16
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .experiments import DECODING, PROMPTS
from .followup_sparse import tensor_material_sha256
from .position_prepare import remote_only
from .position_prepare import verify as verify_a9
from .position_study import CONDITIONS as A9_CONDITIONS
from .reusable_report import interval
from .reusable_run import private
from .scaled_prepare import verify_preparation
from .scaled_study import CONDITIONS as A8_CONDITIONS
from .scaled_study import paired_interval

A8_PROTOCOL = "2bc6b2d657c79d6f8d0056e885bdebbc04780bc90616d57a4ee6fe71a09585d4"
A8_PRODUCER = "4c9a380afa8cb437e4d928044880bfaf854d12de"
A9_PREPARED = "12ebbe01fdea0cc2dc5e25ae872ed2e53481359586e6f4f450a8f5b249365376"
A9_PRODUCER = "56f0e30e9fdbb046fe8e286626423977ad8c68ab"


def read(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))


def valid(row: dict[str, Any]) -> bool:
    return bool(row.get("status") == "completed" and row.get("generation", {}).get("parse_success"))


def labels(row: dict[str, Any]) -> set[str]:
    return set(row["generation"]["predicted_labels"]) if valid(row) else set()


def compatible_pair(left: dict[str, Any], right: dict[str, Any]) -> None:
    """Require the same photograph, processor input, mask, token map and native state."""
    fields = (
        "base_image_id",
        "prompt_id",
        "image_sha256",
        "labels",
        "focal_class",
        "mapping",
        "alignment",
        "site",
        "clean_input_sha256",
        "masked_input_sha256",
    )
    state_field = (
        "native_material_sha256"
        if "native_material_sha256" in left and "native_material_sha256" in right
        else "state_sha256"
    )
    if any(left.get(field) != right.get(field) for field in (*fields, state_field)):
        raise ValueError("saved photo/prompt inputs, mask/token map or state differ")


def joined_pair(
    pair: dict[str, Any], records: dict[str, dict[str, Any]], conditions: Sequence[str]
) -> dict[str, Any]:
    """Keep all reporting strata and all failures, including unsuccessful native controls."""
    clean, masked, native = (records.get(c, {}) for c in ("clean", "masked", "native"))
    focal, truth = pair["focal_class"], set(pair["labels"])
    clean_labels, masked_labels = labels(clean), labels(masked)
    baseline_valid = valid(clean) and valid(masked)
    clean_focal, masked_focal = focal in clean_labels, focal in masked_labels
    stratum = (
        ("clean_positive" if clean_focal else "clean_negative")
        + ("_masked_positive" if masked_focal else "_masked_negative")
        if baseline_valid
        else "invalid_baseline"
    )
    eligible = baseline_valid and clean_focal and not masked_focal
    correct = (clean_labels & truth) - {focal}
    clean_disagree, masked_disagree = (
        clean_labels - truth - {focal},
        masked_labels - truth - {focal},
    )
    methods = {}
    for condition in conditions:
        row = records.get(condition, {})
        ok, pred = valid(row), labels(row)
        lost = correct - pred if ok and valid(clean) else None
        disagree = pred - truth - {focal} if ok else None
        target = int(ok and focal in pred)
        application = row.get("application", {})
        methods[condition] = {
            "status": row.get("status", "missing"),
            "parse_valid": ok,
            "target_report": target,
            "predicted_labels": sorted(pred) if ok else None,
            "margin": row.get("margin"),
            "correct_non_target_lost": sorted(lost) if lost is not None else None,
            "unannotated_non_target": sorted(disagree) if disagree is not None else None,
            "new_unannotated_vs_clean": sorted(disagree - clean_disagree)
            if disagree is not None and valid(clean)
            else None,
            "new_unannotated_vs_masked": sorted(disagree - masked_disagree)
            if disagree is not None and valid(masked)
            else None,
            "already_clean_unannotated": sorted(disagree & clean_disagree)
            if disagree is not None and valid(clean)
            else None,
            "already_masked_unannotated": sorted(disagree & masked_disagree)
            if disagree is not None and valid(masked)
            else None,
            "eligible_recovery": target if eligible else None,
            "eligible_recovery_without_loss": int(bool(target and lost == set()))
            if eligible
            else None,
            "eligible_recovery_with_loss": int(bool(target and lost)) if eligible else None,
            "eligible_recovery_without_loss_or_new_disagreement": int(
                bool(
                    target
                    and lost == set()
                    and disagree is not None
                    and not (disagree - clean_disagree)
                )
            )
            if eligible
            else None,
            "any_correct_non_target_loss": int(bool(lost)) if lost is not None else None,
            "correct_non_target_loss_count": len(lost) if lost is not None else None,
            "new_unannotated_vs_clean_count": len(disagree - clean_disagree)
            if disagree is not None and valid(clean)
            else None,
            "new_unannotated_vs_masked_count": len(disagree - masked_disagree)
            if disagree is not None and valid(masked)
            else None,
            "already_clean_unannotated_count": len(disagree & clean_disagree)
            if disagree is not None and valid(clean)
            else None,
            "already_masked_unannotated_count": len(disagree & masked_disagree)
            if disagree is not None and valid(masked)
            else None,
            "application": application,
            "natural": row.get("natural", {}),
        }
    return {
        "base_image_id": pair["base_image_id"],
        "prompt_id": pair["prompt_id"],
        "focal_class": focal,
        "true_labels": sorted(truth),
        "baseline_stratum": stratum,
        "conditional_eligible": eligible,
        "native_stratum": "native_success"
        if valid(native) and focal in labels(native)
        else ("native_failure" if valid(native) else "native_invalid_or_missing"),
        "references": {
            "clean": {"parse_valid": valid(clean), "predicted_labels": sorted(clean_labels)},
            "masked": {"parse_valid": valid(masked), "predicted_labels": sorted(masked_labels)},
        },
        "methods": methods,
    }


def photo_interval(rows: Sequence[dict[str, Any]], condition: str, field: str) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row["methods"][condition].get(field)
        if value is not None:
            groups[row["base_image_id"]].append(float(value))
    return interval([mean(values) for _, values in sorted(groups.items())])


def label_transitions(
    rows: Sequence[dict[str, Any]], conditions: Sequence[str]
) -> list[dict[str, Any]]:
    result = []
    for focal in ("all", "lamp broken", "dent", "scratch"):
        selected = [r for r in rows if focal == "all" or r["focal_class"] == focal]
        if not selected:
            continue
        for condition, reference, label in itertools.product(
            conditions, ("clean", "masked"), EXPECTED_DAMAGE_CLASSES
        ):
            counts: Counter[str] = Counter()
            for row in selected:
                actual, baseline = row["methods"][condition], row["references"][reference]
                if not actual["parse_valid"] or not baseline["parse_valid"]:
                    counts["invalid_or_missing"] += 1
                    continue
                before = int(label in baseline["predicted_labels"])
                after = int(label in actual["predicted_labels"])
                annotated = "annotated" if label in row["true_labels"] else "unannotated"
                counts[f"{annotated}:{before}_to_{after}"] += 1
            result.append(
                {
                    "class": focal,
                    "condition": condition,
                    "reference": reference,
                    "label": label,
                    "pairs": len(selected),
                    "transitions": dict(counts),
                }
            )
    return result


def aggregate(rows: list[dict[str, Any]], conditions: Sequence[str]) -> dict[str, Any]:
    """Safe tables retain denominators; prompts never become independent photos."""
    strata = [
        "all",
        *sorted({r["baseline_stratum"] for r in rows}),
        "conditional_eligible",
        "native_success",
        "native_failure",
        "native_invalid_or_missing",
    ]
    tables, overlaps = [], []
    fields = (
        "target_report",
        "eligible_recovery",
        "eligible_recovery_without_loss",
        "eligible_recovery_with_loss",
        "eligible_recovery_without_loss_or_new_disagreement",
        "any_correct_non_target_loss",
        "correct_non_target_loss_count",
        "new_unannotated_vs_clean_count",
        "new_unannotated_vs_masked_count",
        "already_clean_unannotated_count",
        "already_masked_unannotated_count",
        "margin",
    )
    for focal in ("all", "lamp broken", "dent", "scratch"):
        for stratum in strata:
            selected = [
                r
                for r in rows
                if (focal == "all" or r["focal_class"] == focal)
                and (
                    stratum == "all"
                    or r["baseline_stratum"] == stratum
                    or r["native_stratum"] == stratum
                    or stratum == "conditional_eligible"
                    and r["conditional_eligible"]
                )
            ]
            if not selected:
                continue
            denominator = {
                "class": focal,
                "stratum": stratum,
                "pairs": len(selected),
                "photos": len({r["base_image_id"] for r in selected}),
            }
            for condition in conditions:
                methods = [r["methods"][condition] for r in selected]
                table = {
                    **denominator,
                    "condition": condition,
                    "statuses": dict(Counter(m["status"] for m in methods)),
                    "invalid_or_missing_pairs": sum(not m["parse_valid"] for m in methods),
                    "target_reports": sum(m["target_report"] for m in methods),
                    "metrics": {
                        field: photo_interval(selected, condition, field) for field in fields
                    },
                }
                for section, names in (
                    (
                        "application",
                        (
                            "scale",
                            "applied_bf16_edit_norm",
                            "bf16_rounding_l2",
                            "norm_target",
                            "norm_relative_error",
                        ),
                    ),
                    ("natural", ("delta_norm", "reconstructed_norm", "unscaled_bf16_edit_norm")),
                ):
                    table[section] = {}
                    for name in names:
                        flat = [
                            {
                                **r,
                                "methods": {
                                    condition: {name: r["methods"][condition][section].get(name)}
                                },
                            }
                            for r in selected
                        ]
                        table[section][name] = photo_interval(flat, condition, name)
                tables.append(table)
            if stratum not in ("all", "conditional_eligible"):
                continue
            for left, right in itertools.combinations(conditions, 2):
                counts: Counter[str] = Counter()
                profiles: dict[str, list[tuple[int, int]]] = defaultdict(list)
                incomplete_photos = set()
                differences = []
                for row in selected:
                    a, b = row["methods"][left], row["methods"][right]
                    if not a["parse_valid"] or not b["parse_valid"]:
                        counts["invalid_or_missing"] += 1
                        incomplete_photos.add(row["base_image_id"])
                    else:
                        profiles[row["base_image_id"]].append(
                            (a["target_report"], b["target_report"])
                        )
                        counts[
                            (
                                "both"
                                if a["target_report"] and b["target_report"]
                                else "left_only"
                                if a["target_report"]
                                else "right_only"
                                if b["target_report"]
                                else "neither"
                            )
                        ] += 1
                    differences.append(
                        {
                            **row,
                            "methods": {
                                "difference": {
                                    "target_report": a["target_report"] - b["target_report"]
                                }
                            },
                        }
                    )
                overlaps.append(
                    {
                        **denominator,
                        "left": left,
                        "right": right,
                        "pair_outcomes": dict(counts),
                        "photo_mean_outcome_profiles": dict(
                            Counter(
                                f"left={mean(a for a, _ in values):g},"
                                f"right={mean(b for _, b in values):g}"
                                for identity, values in profiles.items()
                                if identity not in incomplete_photos
                            )
                        ),
                        "photos_with_invalid_or_missing": len(incomplete_photos),
                        "photo_mean_left_minus_right": photo_interval(
                            differences, "difference", "target_report"
                        ),
                    }
                )
    primary = None
    if "matched_j" in conditions and "matched_remainder" in conditions:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[row["base_image_id"]].append(row)
        complete = {
            identity: group
            for identity, group in groups.items()
            if len(group) == len(PROMPTS)
            and all(
                r["methods"][c]["parse_valid"]
                for r in group
                for c in ("matched_j", "matched_remainder")
            )
        }
        primary = paired_interval(
            {
                identity: mean(r["methods"]["matched_j"]["target_report"] for r in group)
                for identity, group in complete.items()
            },
            {
                identity: mean(r["methods"]["matched_remainder"]["target_report"] for r in group)
                for identity, group in complete.items()
            },
            len(groups),
        )
        primary["contrast"] = "matched_j_minus_matched_remainder_all_photo_focal_reporting"
    return {
        "tables": tables,
        "pairwise_overlaps": overlaps,
        "label_transitions": label_transitions(rows, conditions),
        "primary": primary,
        "conditional_denominators": {
            focal: {
                "pairs": sum(r["conditional_eligible"] for r in rows if r["focal_class"] == focal),
                "photos": len(
                    {
                        r["base_image_id"]
                        for r in rows
                        if r["focal_class"] == focal and r["conditional_eligible"]
                    }
                ),
            }
            for focal in ("lamp broken", "dent", "scratch")
        },
        "uncertainty_unit": (
            "photo; prompts averaged within photo; 2000 bootstrap resamples, seed17"
        ),
        "missing_policy": (
            "all expected cells retained; descriptive tables count invalid/missing as zero; "
            "primary null unless all planned photos complete; available-case continuous metrics"
        ),
        "measurement_status": "derived_from_saved_records; no inference performed by this command",
        "interpretation": (
            "exploratory donor-oracle restoration; "
            "no population certainty from degenerate intervals"
        ),
    }


def verify_protocol(run: Path, materials: Path, *, a9: bool) -> list[dict[str, Any]]:
    if a9:
        remote_only()
        cohorts = verify_a9(run / "prepared", run / "prepared/config.json", materials)
        cohort = cohorts["behavior"]
    else:
        cohorts, lineage = verify_preparation(
            run / "prepared", run / "prepared/config.json", materials
        )
        if read(run / "checkpoint.json") != lineage["checkpoint"]:
            raise ValueError("saved model checkpoint bytes differ from materials")
        cohort = cohorts["evaluation"]
    protocol = read(run / "protocol.json")
    if protocol["code"]["git_commit"] != (A9_PRODUCER if a9 else A8_PRODUCER) or (
        sha256_file(run / "prepared/manifest.json") != A9_PREPARED
        if a9
        else sha256_file(run / "protocol.json") != A8_PROTOCOL
    ):
        raise ValueError("saved run is not the audited immutable producer/preparation")
    if (
        protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
        or protocol["code"]["git_dirty"]
        or protocol["prepared_manifest_sha256"] != sha256_file(run / "prepared/manifest.json")
        or protocol["config"].get("source_layer") != 0
        or protocol["config"].get("target_layer") != 27
    ):
        raise ValueError("saved model/site/prompt/decoding lineage differs")
    if any(not e["base_image_id"].startswith("train:") for e in cohort):
        raise ValueError("only saved TRAIN records may be analyzed")
    if len({e["base_image_id"] for e in cohort}) != len(cohort):
        raise ValueError("duplicate photograph in cohort")
    return list(cohort)


def vectors(
    run: Path, materials: Path, method: str, indices: list[int], cache: dict[str, Any]
) -> torch.Tensor:
    if method == "svd":
        path, field = materials / "basis.pt", "vectors"
    elif method in ("ordinary", "jspace_omp", "jspace_ols", "original_jspace"):
        name = "ordinary" if method == "ordinary" else "jspace"
        path, field = materials / "dictionaries" / (name + ".pt"), "dictionary"
    else:
        path, field = run / "dictionaries" / (method + ".pt"), "dictionary"
    key = str(path)
    if key not in cache:
        if sha256_file(path) != read(path.with_suffix(".json"))["sha256"]:
            raise ValueError("saved dictionary checksum differs")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if path.is_relative_to(run / "dictionaries"):
            transport = load_artifact(run / "transports" / (method + ".pt"))
            original = torch.load(
                materials / "dictionaries/jspace.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )["eligible_ids"]
            if (
                payload["variant"] != method
                or payload["dictionary"].shape != (151651, 3584)
                or not torch.equal(payload["eligible_ids"], original)
                or transport["variant"] != method
                or transport["context_count"] != 6
                or payload["transport_material_sha256"]
                != tensor_material_sha256(transport["matrix"])
            ):
                raise ValueError("A9 dictionary/transport lineage differs")
        cache[key] = payload[field]
    result: torch.Tensor = cache[key][indices].double().cpu()
    return result


def saved_records(
    run: Path,
    cohort: list[dict[str, Any]],
    conditions: Sequence[str],
    *,
    stage: str,
    materials: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    folder, rows, pairs = run / stage, [], {}
    expected = {(e["base_image_id"], p, c) for e in cohort for p in PROMPTS for c in conditions}
    lookup = {}
    for path in (folder / "cells").glob("*.json"):
        row = read(path)
        key = (row["base_image_id"], row["prompt_id"], row["condition"])
        if (
            key not in expected
            or key in lookup
            or list(key) != row["cell_key"]
            or path.name != stable_hash(list(key)) + ".json"
            or row["status"] not in ("completed", "failed", "unavailable")
        ):
            raise ValueError("duplicate/unexpected saved scientific cell")
        lookup[key] = row
    random = load_artifact(run / "prepared/random-basis.pt")["vectors"]
    dictionary_cache: dict[str, Any] = {}
    for entry in cohort:
        for prompt in PROMPTS:
            identity = entry["base_image_id"]
            pair = read(folder / "pairs" / (stable_hash([identity, prompt]) + ".json"))
            if any(
                pair.get(k) != entry[k]
                for k in ("base_image_id", "image_sha256", "labels", "focal_class")
            ):
                raise ValueError("saved pair differs from frozen photograph")
            site = pair["site"]
            positions = pair["mapping"]["positions"]["lamp_region"]
            if site["layer"] != 0 or site["scope"] != "image" or site["positions"] != positions:
                raise ValueError("saved early visual-token site/map differs")
            state_path = folder / "states" / (stable_hash([identity, prompt]) + ".pt")
            if sha256_file(state_path) != pair["state_sha256"]:
                raise ValueError("saved native state bytes changed")
            states = load_artifact(state_path)
            pair["native_material_sha256"] = {
                name: tensor_material_sha256(states[name]) for name in ("clean", "masked")
            }
            base = states["masked"]
            delta = states["clean"][positions].double() - base[positions].double()
            delta_norm = float(delta.norm())
            records = {}
            for condition in conditions:
                edit = None
                key = (identity, prompt, condition)
                row = lookup.get(key, {"status": "missing"})
                if key in lookup and (
                    row["input_state_sha256"] != pair["state_sha256"]
                    or row["focal_class"] != entry["focal_class"]
                    or row["true_labels"] != entry["labels"]
                    or row["site"] != (None if condition == "clean" else site)
                ):
                    raise ValueError("cell input state/site/labels differ from pair")
                if condition == "native":
                    edit = delta
                    row["natural"] = {
                        "delta_norm": delta_norm,
                        "reconstructed_norm": delta_norm,
                        "unscaled_bf16_edit_norm": delta_norm,
                    }
                elif "_k" in condition:
                    method, k_text = condition.rsplit("_k", 1)
                    if method == "random":
                        edit = reconstruct(project(delta, random, int(k_text)))
                        natural_rows = (base[positions].double() + edit).to(torch.bfloat16)
                        quality = {
                            "delta_norm": delta_norm,
                            "reconstructed_norm": float(edit.norm()),
                        }
                        natural_norm = float(
                            (natural_rows.double() - base[positions].double()).norm()
                        )
                    else:
                        artifact = (
                            folder
                            / "components"
                            / (stable_hash([identity, prompt, method, int(k_text)]) + ".pt")
                        )
                        payload = load_artifact(artifact)
                        if (
                            payload["base_image_id"],
                            payload["prompt_id"],
                            payload["method"],
                            payload["k"],
                        ) != (identity, prompt, method, int(k_text)):
                            raise ValueError("component identity differs")
                        quality = payload["quality"]
                        if materials is None:
                            raise ValueError("frozen compatible materials required for edit replay")
                        edit = reconstruct(
                            {
                                **payload,
                                "vectors": vectors(
                                    run, materials, method, payload["indices"], dictionary_cache
                                ),
                            }
                        )
                        natural_rows = (base[positions].double() + edit).to(torch.bfloat16)
                        natural_norm = float(
                            (natural_rows.double() - base[positions].double()).norm()
                        )
                        if not math.isclose(
                            float(edit.norm()),
                            quality["reconstructed_norm"],
                            rel_tol=1e-9,
                            abs_tol=1e-9,
                        ):
                            raise ValueError("saved coefficients/dictionary reconstruction differs")
                    if not math.isclose(
                        quality["delta_norm"], delta_norm, rel_tol=1e-9, abs_tol=1e-9
                    ):
                        raise ValueError("component uses different native delta")
                    row["natural"] = {**quality, "unscaled_bf16_edit_norm": natural_norm}
                app = row.get("application", {})
                if "artifact_sha256" in app:
                    path = folder / "edits" / (stable_hash(list(key)) + ".pt")
                    if sha256_file(path) != app["artifact_sha256"]:
                        raise ValueError("saved applied BF16 rows changed")
                    values = load_artifact(path)["applied_rows"]
                    actual = float((values.double() - base[positions].double()).norm())
                    if values.dtype != torch.bfloat16 or not math.isclose(
                        actual, app["applied_bf16_edit_norm"], rel_tol=1e-9, abs_tol=1e-9
                    ):
                        raise ValueError("actual applied BF16 norm differs")
                    if edit is not None and "scale" in app:
                        _, replay = replay_bf16(
                            base, positions, edit, values, app["scale"], app["norm_target"]
                        )
                        for name, expected_value in replay.items():
                            actual_value = app[name]
                            if isinstance(expected_value, float):
                                if not math.isclose(
                                    actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-9
                                ):
                                    raise ValueError("applied scaling/rounding replay differs")
                            elif actual_value != expected_value:
                                raise ValueError("applied scaling/rounding replay differs")
                records[condition] = row
            pairs[identity, prompt] = pair
            rows.append(joined_pair(pair, records, conditions))
    return rows, pairs


def render(result: dict[str, Any], path: Path) -> None:
    table = [r for r in result["tables"] if r["class"] == "all" and r["stratum"] == "all"]
    height = 65 + 32 * len(table)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" '
        f'height="{height}" viewBox="0 0 840 {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="16" y="25" font-family="sans-serif" font-size="16">'
        "All-photo focal reporting; photo-bootstrap 95% intervals</text>",
    ]
    for index, row in enumerate(table):
        metric, y = row["metrics"]["target_report"], 58 + 32 * index
        value, ci = metric["mean"], metric["ci95"]
        if value is None:
            continue
        svg.extend(
            [
                f'<text x="16" y="{y}" font-family="sans-serif" font-size="13">'
                f"{html.escape(row['condition'])}</text>",
                f'<rect x="230" y="{y - 12}" width="{500 * value:.3f}" '
                'height="16" fill="#2563eb"/>',
                f'<path d="M{230 + 500 * ci[0]:.3f},{y - 4} H{230 + 500 * ci[1]:.3f}" '
                'stroke="black" stroke-width="2"/>',
                f'<text x="750" y="{y}" font-family="sans-serif" font-size="13">{value:.1%}</text>',
            ]
        )
    path.write_text("\n".join([*svg, "</svg>"]))


def write_report(
    output: Path, name: str, rows: list[dict[str, Any]], conditions: Sequence[str]
) -> None:
    by_photo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_photo[row["base_image_id"]].append(row)
    with (output / (name + "-perphoto-private.jsonl")).open("x") as handle:
        for identity, prompts in sorted(by_photo.items()):
            handle.write(
                json.dumps({"base_image_id": identity, "prompts": prompts}, allow_nan=False) + "\n"
            )
    summary = aggregate(rows, conditions)
    atomic_write_json(output / (name + "-aggregate.json"), summary)
    render(summary, output / (name + "-aggregate.svg"))


def cross_study(
    output: Path, a8: list[dict[str, Any]], a9: list[dict[str, Any]], compatible_pairs: int
) -> None:
    """Compare identical photo/prompts only, retaining both baseline eligibility flags."""
    names = {
        "clean": "clean",
        "masked": "masked",
        "native": "native",
        "svd_k25": "svd_k25",
        "ordinary_k25": "ordinary_k25",
        "random_k25": "random_k25",
        "jspace_ols_k25": "original_jspace_k25",
    }
    lookup = {(row["base_image_id"], row["prompt_id"]): row for row in a9}
    conditions = tuple(f"{study}:{name}" for name in names for study in ("a8", "a9"))
    joined = []
    baseline_counts: Counter[str] = Counter()
    for row in a8:
        key = row["base_image_id"], row["prompt_id"]
        other = lookup[key]
        records = {}
        for name, a9name in names.items():
            for study, source in (("a8", row["methods"][name]), ("a9", other["methods"][a9name])):
                records[f"{study}:{name}"] = {
                    "status": source["status"],
                    "generation": {
                        "parse_success": source["parse_valid"],
                        "predicted_labels": source["predicted_labels"] or [],
                    },
                    "application": source["application"],
                    "natural": source["natural"],
                    "margin": source["margin"],
                }
        records.update({name: records["a8:" + name] for name in ("clean", "masked", "native")})
        result = joined_pair({**row, "labels": row["true_labels"]}, records, conditions)
        result["a9_baseline_stratum"] = other["baseline_stratum"]
        result["a9_conditional_eligible"] = other["conditional_eligible"]
        baseline_counts[f"a8:{row['baseline_stratum']}|a9:{other['baseline_stratum']}"] += 1
        joined.append(result)
    write_report(output, "a8-a9-matched", joined, conditions)
    summary_path = output / "a8-a9-matched-aggregate.json"
    summary = read(summary_path)
    summary["pairwise_overlaps"] = [
        o
        for o in summary["pairwise_overlaps"]
        if o["left"].startswith("a8:") and o["right"] == "a9:" + o["left"][3:]
    ]
    summary["cross_study"] = {
        "compatible_pairs": compatible_pairs,
        "compatible_photos": len({r["base_image_id"] for r in joined}),
        "baseline_reporting_cross_tab_pairs": dict(baseline_counts),
        "a8_eligible_pairs": sum(r["conditional_eligible"] for r in joined),
        "a9_eligible_pairs": sum(r["a9_conditional_eligible"] for r in joined),
        "both_eligible_pairs": sum(
            r["conditional_eligible"] and r["a9_conditional_eligible"] for r in joined
        ),
        "conditioning_reference": "A8 baseline in joined tables; both flags preserved privately",
    }
    atomic_write_json(summary_path, summary)


def analyze(args: argparse.Namespace) -> None:
    if args.a9_run is not None:
        remote_only()
    if args.remainder_run is not None:
        from .remainder_run import remote_only as remainder_remote_only

        remainder_remote_only()
    paths = [args.a8_run, args.materials]
    paths += [p for p in (args.a9_run, args.remainder_run) if p is not None]
    private(*paths, args.output)
    if args.output.exists() or any(
        args.output.resolve().is_relative_to(p.resolve()) for p in paths
    ):
        raise ValueError("use a new output directory separate from immutable inputs")
    cohort = verify_protocol(args.a8_run, args.materials, a9=False)
    rows, pairs = saved_records(
        args.a8_run, cohort, A8_CONDITIONS, stage="evaluation", materials=args.materials
    )
    os.umask(0o077)
    args.output.mkdir(parents=True, mode=0o700)
    write_report(args.output, "a8", rows, A8_CONDITIONS)
    if args.a9_run is not None:
        other = verify_protocol(args.a9_run, args.materials, a9=True)
        for name in ("checkpoint.json", "processor.json"):
            if read(args.a8_run / name) != read(args.a9_run / name):
                raise ValueError("cross-study model/processor bytes differ")
        a9rows, a9pairs = saved_records(
            args.a9_run, other, A9_CONDITIONS, stage="behavior", materials=args.materials
        )
        for key, pair in a9pairs.items():
            compatible_pair(pairs[key], pair)
        write_report(args.output, "a9", a9rows, A9_CONDITIONS)
        common = [row for row in rows if (row["base_image_id"], row["prompt_id"]) in a9pairs]
        write_report(args.output, "a8-on-a9-cohort", common, A8_CONDITIONS)
        cross_study(args.output, common, a9rows, len(a9pairs))
    if args.remainder_run is not None:
        analyze_remainder(args.remainder_run, args.a8_run, args.materials, args.output, rows, pairs)


def analyze_remainder(
    run: Path,
    parent: Path,
    materials: Path,
    output: Path,
    parent_rows: list[dict[str, Any]],
    pairs: dict[tuple[str, str], dict[str, Any]],
) -> None:
    from . import remainder_run
    from .remainder_study import NEW_CONDITIONS
    from .restoration_sites import parity_check

    config_path = (
        Path(remainder_run.__file__).resolve().parents[2]
        / "configs/experiment-a10-remainder-v1.json"
    )
    # The manifest hashes the original file and separately checks the prepared copy.
    remainder_run.validate_preparation(run / "prepared", parent, materials, config_path)
    protocol = read(run / "protocol.json")
    if (
        protocol["parent_protocol_sha256"] != sha256_file(parent / "protocol.json")
        or protocol["prepared_manifest_sha256"] != sha256_file(run / "prepared/manifest.json")
        or protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
        or protocol["config"] != read(run / "prepared/config.json")
        or protocol["code"]["source_sha256"] != stable_hash(remainder_run.source_inventory())
    ):
        raise ValueError("remainder result uses different A8 parent")
    conditions = (
        "matched_j",
        "matched_remainder",
        "natural_j",
        "natural_remainder",
        "matched_full",
        "native",
        "clean",
        "masked",
    )
    records = {}
    dictionary_cache: dict[str, Any] = {}
    planned = {
        (identity, prompt, condition)
        for identity, prompt in pairs
        for condition in (*NEW_CONDITIONS, "clean", "masked", "native")
    }
    for path in (run / "evaluation/cells").glob("*.json"):
        row = read(path)
        key = (row["base_image_id"], row["prompt_id"], row["condition"])
        if key in records or key not in planned or row["cell_key"] != list(key):
            raise ValueError("duplicate/unexpected remainder cell")
        pair = pairs[key[:2]]
        if (
            row["input_state_sha256"] != pair["state_sha256"]
            or row["site"] != (None if key[2] == "clean" else pair["site"])
            or row["true_labels"] != pair["labels"]
            or row["focal_class"] != pair["focal_class"]
        ):
            raise ValueError("remainder cell uses different saved native state")
        application = row.get("application", {})
        if "artifact_sha256" in application:
            state_path = parent / "evaluation/states" / (stable_hash(list(key[:2])) + ".pt")
            states = load_artifact(state_path)
            positions = pair["site"]["positions"]
            base = states["masked"]
            delta = states["clean"][positions].double() - base[positions].double()
            payload = load_artifact(
                parent
                / "evaluation/components"
                / (stable_hash([*key[:2], "jspace_ols", 25]) + ".pt")
            )
            component = reconstruct(
                {
                    **payload,
                    "vectors": vectors(
                        parent, materials, "jspace_ols", payload["indices"], dictionary_cache
                    ),
                }
            )
            edit = (
                component
                if key[2] == "natural_j"
                else delta - component
                if key[2] in ("natural_remainder", "matched_remainder")
                else delta
            )
            edit_path = run / "evaluation/edits" / (stable_hash(list(key)) + ".pt")
            if sha256_file(edit_path) != application["artifact_sha256"]:
                raise ValueError("remainder applied edit hash differs")
            values = load_artifact(edit_path)["applied_rows"]
            _, replay = replay_bf16(
                base, positions, edit, values, application["scale"], application["norm_target"]
            )
            for name, expected_value in replay.items():
                actual_value = application[name]
                if isinstance(expected_value, float):
                    if not math.isclose(actual_value, expected_value, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError("remainder scaling/rounding replay differs")
                elif actual_value != expected_value:
                    raise ValueError("remainder scaling/rounding replay differs")
            row["natural"] = {
                "delta_norm": float(delta.norm()),
                "reconstructed_norm": float(edit.norm()),
                "unscaled_bf16_edit_norm": application.get("unscaled_bf16_edit_norm"),
            }
        records[key] = row
    joined = []
    for row in parent_rows:
        pair_key = row["base_image_id"], row["prompt_id"]
        inherited = {}
        for name, source in (
            ("matched_j", "jspace_ols_k25"),
            ("native", "native"),
            ("clean", "clean"),
            ("masked", "masked"),
        ):
            path = parent / "evaluation/cells" / (stable_hash([*pair_key, source]) + ".json")
            old = read(path)
            if name == "matched_j":
                old["natural"] = row["methods"][source]["natural"]
                inherited[name] = old
            else:
                fresh = records.get((*pair_key, name), {"status": "missing"})
                if valid(fresh):
                    parity_check(old, fresh, 1e-5)
                inherited[name] = fresh
        for condition in conditions:
            if condition not in inherited:
                inherited[condition] = records.get((*pair_key, condition), {"status": "missing"})
        joined.append(joined_pair(pairs[pair_key], inherited, conditions))
    write_report(output, "remainder", joined, conditions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a8-run", "materials", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("a9-run", "remainder-run"):
        parser.add_argument("--" + name, type=Path)
    analyze(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
