"""A11 saved-record analysis and CPU edit replay; public outputs contain aggregates only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .compact_report import load_artifact, replay_bf16, statistics
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .experiments import DECODING, PROMPTS, parse_prediction
from .followup_sparse import tensor_material_sha256
from .restoration_sites import parity_check
from .reusable_report import interval, traces
from .reusable_run import candidates, private
from .spatial_steering import CONDITIONS, EXACT_DIRECTIONS_FORMAT, STUDY, STUDY_V2
from .spatial_steering_run import prepared_material

LAMP = "lamp broken"
TARGET = "target_region_prototype"
WRONG = "wrong_region_prototype"
RANDOM = "target_region_random"
STATUSES = ("completed", "failed", "unavailable")
NORM_FIELDS = (
    "token_count",
    "direction_norm",
    "requested_norm",
    "norm_target",
    "pre_rounding_scaled_edit_norm",
    "scale",
    "applied_bf16_edit_norm",
    "norm_relative_error",
    "bf16_rounding_l2",
    "changed_token_positions",
)


def completed(row: Mapping[str, Any] | None) -> bool:
    return row is not None and row["status"] == "completed"


def parsed(row: Mapping[str, Any] | None) -> bool:
    return bool(completed(row) and row is not None and row["generation"]["parse_success"])


def reports(row: Mapping[str, Any], label: str = LAMP) -> float:
    """A completed invalid output reports no label, matching A7's convention."""
    return float(parsed(row) and label in row["generation"]["predicted_labels"])


def transition(truth: set[str], baseline: set[str], changed: set[str]) -> dict[str, Any]:
    """Exact paired label accounting; only call for two valid parsed answers."""
    added, removed = changed - baseline, baseline - changed
    lost = ((baseline & truth) - {LAMP}) - changed
    introduced = (changed - truth) - baseline
    already = (changed - truth) & baseline
    recovery = LAMP in truth and LAMP not in baseline and LAMP in changed
    induction = LAMP not in truth and LAMP not in baseline and LAMP in changed
    return {
        "added": sorted(added),
        "removed": sorted(removed),
        "correct_nonlamp_lost": sorted(lost),
        "new_unannotated": sorted(introduced),
        "unannotated_already_baseline": sorted(already),
        "target_recovery": recovery,
        "negative_lamp_induction": induction,
        "correct_lamp_lost": LAMP in truth and LAMP in baseline and LAMP not in changed,
        "recovery_without_correct_nonlamp_loss": recovery and not lost,
        "recovery_with_correct_nonlamp_loss": recovery and bool(lost),
        "recovery_without_new_unannotated": recovery and not introduced,
        "recovery_with_new_unannotated": recovery and bool(introduced),
        "recovery_without_either_collateral": recovery and not lost and not introduced,
        "recovery_with_both_collateral": recovery and bool(lost) and bool(introduced),
    }


def measured(values: Sequence[float], planned: int) -> dict[str, Any]:
    """Never present complete-case estimates as full-cohort estimates."""
    descriptive = interval(values)
    return {
        **(descriptive if len(values) == planned else {"mean": None, "ci95": None}),
        "complete_photos": len(values),
        "planned_photos": planned,
        "complete_photo_descriptive": descriptive,
    }


def inventory(
    rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> tuple[dict[tuple[str, str, str], Mapping[str, Any]], list[Mapping[str, Any]]]:
    photos = list(cohort["photographs"])
    ids = [p["base_image_id"] for p in photos]
    if (
        len(photos) != 16
        or len(set(ids)) != 16
        or any(not p.startswith("train:") for p in ids)
        or any(sum(p["stratum"] == s for p in photos) != 8 for s in ("positive", "negative"))
        or any((LAMP in p["labels"]) != (p["stratum"] == "positive") for p in photos)
        or any(set(p["labels"]) - set(EXPECTED_DAMAGE_CLASSES) for p in photos)
    ):
        raise ValueError("A11 requires the exact 8+8 TRAIN cohort")
    expected = {(p, q, c) for p in ids for q in PROMPTS for c in CONDITIONS}
    lookup = {tuple(r["cell_key"]): r for r in rows}
    if len(lookup) != len(rows) or not set(lookup).issubset(expected):
        raise ValueError("duplicate or unexpected A11 cells")
    by_id = {p["base_image_id"]: p for p in photos}
    for key, row in lookup.items():
        entry = by_id[key[0]]
        if row["status"] not in STATUSES:
            raise ValueError("unknown A11 cell status")
        for field, value in (
            ("base_image_id", key[0]),
            ("prompt_id", key[1]),
            ("condition", key[2]),
            ("stratum", entry["stratum"]),
            ("true_labels", entry["labels"]),
        ):
            if field in row and row[field] != value:
                raise ValueError("cell identity/annotation differs from frozen cohort")
        if completed(row):
            generation = row["generation"]
            if type(generation["parse_success"]) is not bool or set(
                generation["predicted_labels"]
            ) - set(EXPECTED_DAMAGE_CLASSES):
                raise ValueError("invalid saved parse/label inventory")
    return lookup, photos


def contrast(
    lookup: Mapping[tuple[str, str, str], Mapping[str, Any]],
    photos: Sequence[Mapping[str, Any]],
    left: str,
    right: str,
) -> dict[str, Any]:
    values: list[float] = []
    lower, upper = 0.0, 0.0
    paired = 0
    for photo in photos:
        within = []
        for prompt in PROMPTS:
            a = lookup.get((photo["base_image_id"], prompt, left))
            b = lookup.get((photo["base_image_id"], prompt, right))
            av = reports(a) if completed(a) and a is not None else None
            bv = reports(b) if completed(b) and b is not None else None
            lower += (av if av is not None else 0) - (bv if bv is not None else 1)
            upper += (av if av is not None else 1) - (bv if bv is not None else 0)
            if av is not None and bv is not None:
                within.append(av - bv)
                paired += 1
        if len(within) == len(PROMPTS):
            values.append(mean(within))
    denominator = len(photos) * len(PROMPTS)
    return {
        "left": left,
        "right": right,
        **measured(values, len(photos)),
        "completed_prompt_pairs": paired,
        "planned_prompt_pairs": denominator,
        "worst_best_case_bounds": [lower / denominator, upper / denominator]
        if denominator
        else [None, None],
    }


def overlaps(
    lookup: Mapping[tuple[str, str, str], Mapping[str, Any]],
    photos: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    table = []
    for left, right in itertools.combinations(CONDITIONS, 2):
        lamp: Counter[str] = Counter()
        agreement: Counter[str] = Counter()
        for photo in photos:
            for prompt in PROMPTS:
                a = lookup.get((photo["base_image_id"], prompt, left))
                b = lookup.get((photo["base_image_id"], prompt, right))
                if not completed(a) or not completed(b):
                    lamp["unavailable_pair"] += 1
                    agreement["unavailable_pair"] += 1
                    continue
                assert a is not None and b is not None
                x, y = bool(reports(a)), bool(reports(b))
                lamp[
                    ("both" if y else "left_only") if x else ("right_only" if y else "neither")
                ] += 1
                truth = photo["stratum"] == "positive"
                x, y = parsed(a) and x == truth, parsed(b) and y == truth
                agreement[
                    ("both" if y else "left_only") if x else ("right_only" if y else "neither")
                ] += 1
        table.append(
            {
                "left": left,
                "right": right,
                "planned_prompt_pairs": len(photos) * len(PROMPTS),
                "lamp_report_overlap": dict(lamp),
                "annotation_lamp_agreement_overlap": dict(agreement),
            }
        )
    return table


def aggregate(
    rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any], *, study: str = STUDY
) -> dict[str, Any]:
    """Return only aggregate safe fields; no photograph identities or model answers."""
    lookup, photos = inventory(rows, cohort)
    status = Counter(
        lookup[key]["status"] if key in lookup else "missing"
        for key in ((p["base_image_id"], q, c) for p in photos for q in PROMPTS for c in CONDITIONS)
    )
    table = []
    pairwise = []
    comparisons = []
    for stratum in ("positive", "negative"):
        selected = [p for p in photos if p["stratum"] == stratum]
        pairwise.append({"stratum": stratum, "comparisons": overlaps(lookup, selected)})
        for left, right in ((TARGET, WRONG), (TARGET, RANDOM), (TARGET, "baseline")):
            comparisons.append({"stratum": stratum, **contrast(lookup, selected, left, right)})
        for condition in CONDITIONS:
            rates: list[float] = []
            metrics: dict[str, list[float]] = {}
            counts: Counter[str] = Counter()
            transitions: Counter[str] = Counter()
            by_label: dict[str, Counter[str]] = {
                label: Counter() for label in EXPECTED_DAMAGE_CLASSES
            }
            norm_values: dict[str, list[float]] = {field: [] for field in NORM_FIELDS}
            for entry in selected:
                within: list[float] = []
                sub: dict[str, list[float]] = {}
                truth = set(entry["labels"])
                for prompt in PROMPTS:
                    row = lookup.get((entry["base_image_id"], prompt, condition))
                    base = lookup.get((entry["base_image_id"], prompt, "baseline"))
                    counts[row["status"] if row else "missing"] += 1
                    if row is not None:
                        app = row.get("application", {})
                        for field in NORM_FIELDS:
                            v = app.get(field)
                            if v is not None:
                                if isinstance(v, bool) or not isinstance(v, (int, float)):
                                    raise ValueError("nonnumeric norm accounting")
                                if not math.isfinite(v):
                                    raise ValueError("nonfinite norm accounting")
                                norm_values[field].append(float(v))
                        if app.get("norm_match_valid") is False:
                            counts["unrepresentable_norm_match"] += 1
                        if app.get("support_annotation_negative") is False:
                            counts["region_overlaps_annotation"] += 1
                    if not completed(row):
                        continue
                    assert row is not None
                    counts["invalid_json"] += not parsed(row)
                    y = reports(row)
                    within.append(y)
                    counts["lamp_reports"] += int(y)
                    prediction = set(row["generation"]["predicted_labels"])
                    sub.setdefault("annotation_exact", []).append(
                        float(parsed(row) and prediction == truth)
                    )
                    for label in EXPECTED_DAMAGE_CLASSES:
                        sub.setdefault("reporting:" + label, []).append(reports(row, label))
                    if completed(base) and base is not None:
                        sub.setdefault("lamp_change_vs_baseline", []).append(y - reports(base))
                        for label in EXPECTED_DAMAGE_CLASSES:
                            sub.setdefault("delta_reporting:" + label, []).append(
                                reports(row, label) - reports(base, label)
                            )
                    if not parsed(base) or not parsed(row):
                        counts["collateral_pair_undefined"] += 1
                        continue
                    assert base is not None
                    counts["valid_collateral_pairs"] += 1
                    change = transition(
                        truth, set(base["generation"]["predicted_labels"]), prediction
                    )
                    for field in (
                        "added",
                        "removed",
                        "correct_nonlamp_lost",
                        "new_unannotated",
                        "unannotated_already_baseline",
                    ):
                        for label in change[field]:
                            by_label[label][field] += 1
                        nonlamp = set(change[field]) - {LAMP}
                        sub.setdefault(field + "_nonlamp_count", []).append(float(len(nonlamp)))
                    for field, value in change.items():
                        if isinstance(value, bool):
                            transitions[field] += value
                            sub.setdefault(field, []).append(float(value))
                if len(within) == len(PROMPTS):
                    rates.append(mean(within))
                for field, v in sub.items():
                    if len(v) == len(PROMPTS):
                        metrics.setdefault(field, []).append(mean(v))
            denominator = len(selected) * len(PROMPTS)
            table.append(
                {
                    "stratum": stratum,
                    "condition": condition,
                    "planned_photos": len(selected),
                    "planned_prompt_pairs": denominator,
                    "counts": dict(counts),
                    "lamp_reporting": measured(rates, len(selected)),
                    "lamp_reporting_bounds": [
                        counts["lamp_reports"] / denominator,
                        (counts["lamp_reports"] + denominator - counts["completed"]) / denominator,
                    ],
                    "photo_metrics": {k: measured(v, len(selected)) for k, v in metrics.items()},
                    "label_transitions": {label: dict(v) for label, v in by_label.items()},
                    "joint_outcomes": dict(transitions),
                    "norm_accounting": {
                        field: {**statistics(v), "recorded_cells": len(v)}
                        for field, v in norm_values.items()
                    },
                }
            )
    primary = next(c for c in comparisons if c["stratum"] == "positive" and c["right"] == WRONG)
    sensitivity_photos = [
        p
        for p in photos
        if p["stratum"] == "positive"
        and all(
            lookup.get((p["base_image_id"], q, WRONG), {})
            .get("application", {})
            .get("support_annotation_negative")
            is True
            for q in PROMPTS
        )
    ]
    return {
        "study": study,
        "scientific_status": "exploratory",
        "scientific_cells_planned": len(photos) * len(PROMPTS) * len(CONDITIONS),
        "status_counts": dict(status),
        "primary": primary,
        "comparisons": comparisons,
        "annotation_free_wrong_control_sensitivity": contrast(
            lookup, sensitivity_photos, TARGET, WRONG
        ),
        "table": table,
        "pairwise": pairwise,
        "uncertainty": {"unit": "photograph", "resamples": 2000, "seed": 17, "confidence": 0.95},
        "interpretation": (
            (
                "The exploratory estimate applies to TRAIN pairs with feasible controls under both "
                "prompts. Retained A7 photographs may have prior criteria exposure. "
                if study == STUDY_V2
                else "Exploratory reuse of A7's cohort; possible prior criteria exposure. "
            )
            + "Target/wrong controls have equal token footprint and requested per-token strength. "
            "All-image comparisons differ in edited area. "
            "Negative sites are prespecified controls, "
            "not lamp anatomy; annotation disagreement is not verified false detection. "
            "Completed invalid outputs report no label; unavailable measurements are not failures. "
            "Full-cohort estimates are null when required photographs/prompts are incomplete."
        ),
    }


def _score_audit(row: Mapping[str, Any], labels: list[str]) -> None:
    generation = row["generation"]
    if parse_prediction(generation["generated_text"]) != (
        generation["predicted_labels"],
        generation["parse_success"],
        generation["parse_error"],
    ):
        raise ValueError("saved generated answer parsing differs")
    for name, text in candidates(labels).items():
        score = row["scores"][name]
        values = score["token_log_likelihoods"]
        if (
            score["text"] != text
            or len(values) != len(score["token_ids"])
            or not math.isfinite(score["log_likelihood"])
            or any(not math.isfinite(v) for v in values)
            or abs(float(torch.tensor(values, dtype=torch.float32).sum()) - score["log_likelihood"])
            > 1e-5
        ):
            raise ValueError("complete-answer likelihood accounting differs")
    if (
        not math.isfinite(row["margin"])
        or abs(
            row["margin"]
            - (
                row["scores"]["with_lamp"]["log_likelihood"]
                - row["scores"]["without_lamp"]["log_likelihood"]
            )
        )
        > 1e-5
    ):
        raise ValueError("target margin differs")


def _input_digest(inputs: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(k for k in inputs if k.startswith("input__")):
        value = inputs[name]
        key = name.removeprefix("input__")
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _cell_failure(key: Sequence[str], check: str) -> ValueError:
    return ValueError(f"condition={key[-1]} private_cell_key={list(key)!r} check={check}")


def _load_replay_artifact(
    path: Path, check: str, *, expected_sha256: str | None = None
) -> dict[str, Any]:
    try:
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            raise ValueError("artifact_sha256 differs from cell")
        return load_artifact(path)
    except Exception as exc:
        raise ValueError(f"{check} ({exc})") from exc


def _replay_edit(
    directions: Path,
    condition: str,
    state: torch.Tensor,
    positions: list[int],
    app: Mapping[str, Any],
    saved: Mapping[str, Any],
    prototype: Mapping[str, Any],
    frozen_random: torch.Tensor,
    target_norm: float | None,
    *,
    exact_random: bool = False,
) -> dict[str, Any]:
    if app.get("baseline_state_sha256") != tensor_material_sha256(state):
        raise ValueError("baseline_state_sha256 differs from native input")
    digest = app.get("direction_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("direction_sha256 reference missing or invalid")
    direction = _load_replay_artifact(directions / f"{digest}.pt", "direction artifact").get(
        "direction"
    )
    if (
        not isinstance(direction, torch.Tensor)
        or direction.shape != (3584,)
        or not direction.is_floating_point()
        or not bool(torch.isfinite(direction).all())
    ):
        raise ValueError("direction tensor shape, dtype or finiteness differs")
    if tensor_material_sha256(direction) != digest:
        raise ValueError("direction_sha256 material digest differs")
    if saved["application"].get("direction_sha256") != digest:
        raise ValueError("direction_sha256 binding differs from applied edit artifact")
    if app.get("direction_source") != prototype["direction_source"]:
        raise ValueError("direction_source differs from frozen provenance")
    direction_norm = float(direction.double().norm())
    if condition == RANDOM:
        seed = app.get("random_control_seed")
        if type(seed) is not int or seed != 1:
            raise ValueError("random_control_seed differs from frozen seed 1")
        matches = (
            digest == tensor_material_sha256(frozen_random)
            if exact_random
            else direction.dtype == frozen_random.dtype
            and torch.allclose(direction, frozen_random, atol=1e-12, rtol=0)
        )
        if not matches:
            raise ValueError("direction differs from frozen seeded control")
        if abs(direction_norm - 1.0) > 1e-12:
            raise ValueError("direction_norm differs from frozen unit control")
        if target_norm is None:
            raise ValueError("random norm_target lacks a replayed target prototype")
        target = target_norm
    else:
        if digest != prototype["direction_sha256"]:
            raise ValueError("direction_sha256 differs from frozen prototype identity")
        target = prototype["training_norm_per_token"] * math.sqrt(len(positions))
    if not math.isfinite(app["norm_target"]) or abs(target - app["norm_target"]) > 1e-5:
        raise ValueError("norm_target differs from frozen magnitude or replayed target norm")
    if not math.isfinite(app["scale"]):
        raise ValueError("scale is nonfinite")
    edit = direction.double().expand(len(positions), -1)
    try:
        _, replay = replay_bf16(
            state, positions, edit, saved["applied_rows"], app["scale"], app["norm_target"]
        )
    except ValueError as exc:
        raise ValueError(f"BF16 applied_rows replay ({exc})") from exc
    if replay["source_sha256"] != app.get("source_sha256"):
        raise ValueError("source_sha256 differs from replayed BF16 source")
    if app.get("norm_match_valid") is not replay["norm_match_valid"]:
        raise ValueError("norm_match_valid differs from replayed BF16 norm match")
    accounting = {
        "applied_bf16_edit_norm": replay["applied_bf16_edit_norm"],
        "bf16_rounding_l2": replay["bf16_rounding_l2"],
        "norm_relative_error": replay["norm_relative_error"],
        "token_count": len(positions),
        "support_token_count": len(positions),
        "requested_norm": app["norm_target"],
        "direction_norm": direction_norm,
        "pre_rounding_scaled_edit_norm": abs(app["scale"]) * float(edit.norm()),
        "changed_token_positions": replay["changed_token_positions"],
    }
    for field, value in accounting.items():
        if not math.isfinite(app[field]) or abs(value - app[field]) > 1e-5:
            raise ValueError(f"{field} differs from replayed edit accounting")
    return replay


def _replay_collection(
    run: Path,
    photos: Sequence[Mapping[str, Any]],
    geometry: Mapping[str, Any],
    prototype: Mapping[str, Any],
    frozen_random: torch.Tensor,
    *,
    engineering: bool = False,
    require_complete: bool = False,
    exact_random: bool = False,
) -> dict[str, int]:
    conditions = (*CONDITIONS, "zero", "native_copy") if engineering else CONDITIONS
    collection = run / "engineering" if engineering else run
    rows = [json.loads(p.read_text()) for p in sorted((collection / "cells").glob("*.json"))]
    lookup = {tuple(r["cell_key"]): r for r in rows}
    expected = {(p["base_image_id"], q, c) for p in photos for q in PROMPTS for c in conditions}
    if len(lookup) != len(rows) or not set(lookup).issubset(expected):
        raise ValueError("duplicate/unexpected replay cells")
    if require_complete and (set(lookup) != expected or any(not completed(r) for r in rows)):
        raise ValueError("engineering gate does not contain 32 completed assessments")
    edits, calls, final_checks = 0, 0, 0
    for entry in photos:
        for prompt in PROMPTS:
            pair = [entry["base_image_id"], prompt]
            active = [lookup.get((*pair, c)) for c in conditions]
            input_row = next(
                (
                    r
                    for r in active
                    if r is not None
                    and (
                        completed(r)
                        or (
                            r["status"] == "unavailable"
                            and r.get("application", {}).get("artifact_sha256")
                        )
                    )
                ),
                None,
            )
            try:
                mapping = geometry[pair[0]][prompt]
                selection = {
                    key: value
                    for key, value in mapping.items()
                    if key not in ("selection_sha256", "prepared_input_sha256")
                }
                if stable_hash(selection) != mapping["selection_sha256"]:
                    raise ValueError("frozen geometry selection_sha256 differs")
                path = collection / "inputs" / (stable_hash(pair) + ".pt")
                if not path.exists() and input_row is None:
                    continue
                inputs = _load_replay_artifact(path, "native input artifact")
                input_artifact_sha = sha256_file(path)
                state, image_positions = inputs["baseline_state"], inputs["positions"]
                input_hash = _input_digest(inputs)
                if (
                    state.dtype != torch.bfloat16
                    or state.shape != (inputs["prefix_length"], 3584)
                    or not bool(torch.isfinite(state).all())
                ):
                    raise ValueError("saved baseline_state shape, dtype or finiteness differs")
                if mapping["positions"]["all_image_prototype"] != image_positions:
                    raise ValueError("native input image scope differs from frozen geometry")
                if mapping["prepared_input_sha256"] != input_hash:
                    raise ValueError("native prepared_input_sha256 differs from frozen geometry")
            except Exception as exc:
                key = input_row["cell_key"] if input_row is not None else [*pair, "baseline"]
                raise _cell_failure(key, str(exc)) from exc
            base = lookup.get((*pair, "baseline"))
            target_row = lookup.get((*pair, TARGET))
            target_norm: float | None = None
            for condition, row in zip(conditions, active, strict=True):
                if row is None or row["status"] == "failed":
                    continue
                try:
                    positions = (
                        image_positions
                        if condition in ("baseline", "zero", "native_copy")
                        else mapping["positions"][condition]
                    )
                    for field, expected_hash in (
                        ("input_artifact_sha256", input_artifact_sha),
                        ("prepared_input_sha256", input_hash),
                        ("selection_sha256", mapping["selection_sha256"]),
                    ):
                        if row.get(field) != expected_hash:
                            raise ValueError(f"{field} differs")
                    app = row["application"]
                    if row["status"] == "unavailable" and not app.get("artifact_sha256"):
                        dependent_random = (
                            condition == RANDOM
                            and row.get("reason")
                            == "target_prototype_unavailable_for_norm_matching"
                            and target_row is not None
                            and not completed(target_row)
                        )
                        if condition not in mapping["unavailable"] and not dependent_random:
                            raise ValueError("unavailable geometry lacks frozen reason")
                        continue
                    if (
                        row["site"]["positions"] != positions
                        or row["site"]["prefix_length"] != inputs["prefix_length"]
                        or not set(positions).issubset(image_positions)
                    ):
                        raise ValueError("cell selected scope differs from frozen geometry")
                    norm = 0.0
                    if condition not in ("baseline", "sham", "zero"):
                        artifact = collection / "edits" / (stable_hash(row["cell_key"]) + ".pt")
                        if not app.get("artifact_sha256"):
                            raise ValueError("applied edit artifact_sha256 missing from cell")
                        saved = _load_replay_artifact(
                            artifact,
                            "applied edit artifact",
                            expected_sha256=app["artifact_sha256"],
                        )
                        if condition == "native_copy":
                            if not torch.equal(saved["applied_rows"], state[positions]):
                                raise ValueError("native-copy applied_rows differ from baseline")
                        else:
                            replay = _replay_edit(
                                run / "directions",
                                condition,
                                state,
                                positions,
                                app,
                                saved,
                                prototype,
                                frozen_random,
                                target_norm,
                                exact_random=exact_random,
                            )
                            if row["status"] == "unavailable":
                                if replay["norm_match_valid"]:
                                    raise ValueError("representable edit labeled unavailable")
                                continue
                            if not replay["norm_match_valid"]:
                                raise ValueError("unmatched BF16 edit was measured")
                            norm = replay["applied_bf16_edit_norm"]
                            if condition == TARGET:
                                target_norm = norm
                            edits += 1
                    if row["status"] != "completed":
                        raise ValueError("unexpected replay status")
                    _score_audit(row, entry["labels"])
                    if condition != "baseline":
                        calls += traces(row, norm)
                    if condition in ("sham", "zero", "native_copy") and completed(base):
                        assert base is not None
                        parity_check(base, row, 1e-5)
                        if row["next_token"]["max_abs_logit_error"] > 1e-5:
                            raise ValueError("identity changed initial logits")
                except Exception as exc:
                    raise _cell_failure(row["cell_key"], str(exc)) from exc
            if engineering:
                logits_path = collection / "final-logits" / (stable_hash(pair) + ".pt")
                if logits_path.exists():
                    saved_logits = load_artifact(logits_path)
                    if (
                        float((saved_logits["reference"] - saved_logits["changed"]).abs().max())
                        > 1e-5
                    ):
                        raise ValueError("saved final-block identity check differs")
                    final_checks += 1
                elif require_complete:
                    raise ValueError("missing final-block identity check")
    return {
        "edits_reconstructed": edits,
        "protected_hook_calls_checked": calls,
        "final_block_identity_checks": final_checks,
    }


def audit(run: Path) -> dict[str, Any]:
    """Independent numerical replay of saved edits; no model or dataset is loaded."""
    private(run)
    protocol = json.loads((run / "protocol.json").read_text())
    if protocol.get("exact_directions_format") != EXACT_DIRECTIONS_FORMAT:
        raise ValueError(
            "unsupported exact_directions_format "
            "(legacy A11 lacks saved exact inference directions)"
        )
    prep = run / "prepared"
    prototype, cohort, _, geometry, pilots = prepared_material(prep, prep / "config.json")
    config = json.loads((prep / "config.json").read_text())
    study = config.get("study", STUDY)
    version_two = study == STUDY_V2
    if (
        protocol.get("study") != study
        or protocol.get("prepared_manifest_sha256") != sha256_file(prep / "manifest.json")
        or protocol.get("prompts") != PROMPTS
        or protocol.get("decoding") != DECODING
        or protocol.get("config") != config
        or (version_two and protocol.get("config_sha256") != sha256_file(prep / "config.json"))
        or protocol.get("test_split_used") is not False
        or protocol.get("code", {}).get("git_dirty") is not False
    ):
        raise ValueError("run protocol/frozen preparation differs")
    modules = protocol.get("source_modules", {})
    if not modules:
        raise ValueError("missing frozen producer source inventory")
    for name, digest in modules.items():
        module = Path(name)
        if (
            module.is_absolute()
            or ".." in module.parts
            or sha256_file(Path(__file__).parent / module) != digest
        ):
            raise ValueError("report must replay the frozen producer source bytes")
    rows = [json.loads(p.read_text()) for p in sorted((run / "cells").glob("*.json"))]
    inventory(rows, cohort)
    qa_path = run / "engineering.json"
    qa = json.loads(qa_path.read_text()) if qa_path.exists() else {}
    passed = qa.get("passed") is True and qa.get("measured_work_units") == 36
    if any(completed(row) for row in rows) and not passed:
        raise ValueError("scientific measurements exist without a passed engineering gate")
    frozen_random = load_artifact(prep / "a7/controls.pt")["random_1"]
    science = _replay_collection(
        run,
        cohort["photographs"],
        geometry["photographs"],
        prototype,
        frozen_random,
        exact_random=version_two,
    )
    engineering = _replay_collection(
        run,
        pilots["photographs"],
        geometry["engineering"],
        prototype,
        frozen_random,
        engineering=True,
        require_complete=passed,
        exact_random=version_two,
    )
    return {
        "independent_saved_edit_replay_passed": True,
        **science,
        "engineering_replay": engineering,
        "engineering_gate_passed": passed,
        "scientific_completed_cells_replayed": sum(completed(row) for row in rows),
        "geometry_source": "hash_verified_frozen_before_inference_private_manifest",
        "processor_alignment_replayed": False,
        "tokenizer_decode_replayed": False,
        "new_model_inference": False,
        "test_data_accessed": False,
    }


def render(result: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Baseline", "Sham", "All image", "Target", "Wrong region", "Target random"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, stratum in zip(axes[0], ("positive", "negative"), strict=True):
        selected = [r for r in result["table"] if r["stratum"] == stratum]
        for i, row in enumerate(selected):
            measured_rate = row["lamp_reporting"]
            v = measured_rate["mean"]
            if v is None:
                ax.text(i, 0.03, "NA", ha="center")
                continue
            color = "#087f8c" if row["condition"] == TARGET else "#536574"
            ax.bar(i, v, color=color)
            lo, hi = measured_rate["ci95"]
            ax.errorbar(
                i,
                v,
                yerr=[[max(0, v - lo)], [max(0, hi - v)]],
                fmt="none",
                color="black",
                capsize=3,
            )
        ax.set(
            title=f"Annotation-lamp-{stratum}: 8 photographs",
            ylim=(0, 1.08),
            ylabel="Lamp reporting",
        )
        ax.set_xticks(range(6), names, rotation=25, ha="right")
    ax = axes[1, 0]
    for i, stratum in enumerate(("positive", "negative")):
        item = next(
            c for c in result["comparisons"] if c["stratum"] == stratum and c["right"] == WRONG
        )
        v = item["mean"]
        if v is None:
            ax.text(i, 0, "NA", ha="center")
            continue
        lo, hi = item["ci95"]
        ax.errorbar(
            i, v, yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="o", color="#087f8c", capsize=4
        )
    ax.axhline(0, color="#8a949c", linewidth=1)
    ax.set(
        title="Location contrast: target − wrong region",
        ylabel="Paired lamp-report difference",
        ylim=(-1.08, 1.08),
    )
    ax.set_xticks([0, 1], ["Positive", "Negative control sites"])
    ax = axes[1, 1]
    target = next(
        r for r in result["table"] if r["stratum"] == "positive" and r["condition"] == TARGET
    )
    joint = target["joint_outcomes"]
    values = [
        joint.get(k, 0)
        for k in (
            "recovery_without_either_collateral",
            "recovery_with_correct_nonlamp_loss",
            "recovery_with_new_unannotated",
        )
    ]
    valid_pairs = target["counts"].get("valid_collateral_pairs", 0)
    if valid_pairs:
        ax.bar(range(3), values, color=["#087f8c", "#bb8649", "#a25d60"])
    else:
        ax.text(1, 8, "NA: no valid paired answers", ha="center")
    ax.set_xticks(
        range(3),
        ["No collateral", "Correct label lost", "New unannotated"],
        rotation=20,
        ha="right",
    )
    ax.set(
        title=f"Recovery / collateral: {valid_pairs}/16 valid pairs (last two overlap)",
        ylabel="Valid prompt pairs",
        ylim=(0, 16),
    )
    name = "A11-v2" if result.get("study") == STUDY_V2 else "A11"
    fig.suptitle(f"{name} exploratory — photograph-level uncertainty; null/failed cases retained")
    status = result["status_counts"]
    invalid = sum(row["counts"].get("invalid_json", 0) for row in result["table"])
    fig.text(
        0.5,
        0.01,
        f"192 planned cells: completed {status.get('completed', 0)}, "
        f"failed {status.get('failed', 0)}, unavailable {status.get('unavailable', 0)}, "
        f"missing {status.get('missing', 0)}. Invalid outputs: {invalid} (score no lamp report).",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(output / "comparative.png", dpi=180)
    fig.savefig(output / "comparative.svg")
    plt.close(fig)


def report_text(result: Mapping[str, Any]) -> str:
    version_two = result.get("study") == STUDY_V2
    name = "A11-v2" if version_two else "A11"
    scope = (
        "The estimate applies to TRAIN pairs with feasible geometry under both prompts. "
        "Retained A7 photographs may have prior criteria exposure. "
        if version_two
        else "The reused cohort may have prior criteria exposure; "
    )
    primary = result["primary"]
    point = primary["mean"]
    estimate = (
        "unavailable for the full cohort"
        if point is None
        else f"{point:+.3f} (95% photo-bootstrap interval {primary['ci95']})"
    )
    stage = (
        "The engineering gate is incomplete or did not pass; "
        "the scientific study has not started.\n\n"
        if result.get("audit", {}).get("engineering_gate_passed") is False
        else ""
    )
    return (
        f"# {name}: Spatial Selectivity of Donor-Independent Steering\n\n"
        "Exploratory saved-record analysis. A10 is not an input.\n\n"
        f"{stage}"
        f"The primary target-minus-wrong-region lamp-report difference is {estimate}. "
        f"Complete photographs: {primary['complete_photos']}/{primary['planned_photos']}. "
        f"Cell inventory: {result['status_counts']}.\n\n"
        "Both prompts are averaged within each photograph before uncertainty is computed. "
        "Equal-area target and wrong-region edits preserve A7's requested strength per token; "
        "actual BF16 scales and achieved norms are reported in aggregate.json. "
        "The all-image reference edits more tokens and is not the location-controlled contrast.\n\n"
        "A positive contrast supports location sensitivity of this fixed prototype at this site "
        "on these photographs. Null and negative contrasts remain reported. The experiment "
        "does not establish annotation-free localization or independent test-set generalization. "
        "Negative-site lamp introduction is annotation disagreement, not recovery. "
        f"{scope}"
        f"{'One' if version_two else 'only one'} random direction is tested.\n\n"
        "See comparative.png for six-arm reporting, paired location contrasts "
        "and recovery/collateral "
        "outcomes. aggregate.json includes every method overlap, class-specific label changes, "
        "invalid/unavailable counts, incomplete-cohort bounds "
        "and descriptive complete-photo results.\n"
    )


def photo_outcomes(
    rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Private paired ledger; this function's output must never be publicly exported."""
    lookup, photos = inventory(rows, cohort)
    records = []
    for photo in photos:
        prompts: dict[str, Any] = {}
        differences = []
        for prompt in PROMPTS:
            base = lookup.get((photo["base_image_id"], prompt, "baseline"))
            outcomes: dict[str, dict[str, Any]] = {}
            for condition in CONDITIONS:
                row = lookup.get((photo["base_image_id"], prompt, condition))
                outcomes[condition] = {
                    "status": row["status"] if row is not None else "missing",
                    "valid_output": parsed(row),
                    "lamp_reported": reports(row) if completed(row) and row is not None else None,
                    "collateral": transition(
                        set(photo["labels"]),
                        set(base["generation"]["predicted_labels"]),
                        set(row["generation"]["predicted_labels"]),
                    )
                    if parsed(base) and parsed(row) and base is not None and row is not None
                    else None,
                }
            left = outcomes[TARGET]["lamp_reported"]
            right = outcomes[WRONG]["lamp_reported"]
            if left is not None and right is not None:
                differences.append(left - right)
            prompts[prompt] = outcomes
        records.append(
            {
                "base_image_id": photo["base_image_id"],
                "stratum": photo["stratum"],
                "prompts": prompts,
                "target_minus_wrong_photo_mean": mean(differences)
                if len(differences) == 2
                else None,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    private(args.run, args.output)
    if args.output.exists() or (args.public_output is not None and args.public_output.exists()):
        raise ValueError("report directories must be new")
    verified = audit(args.run)
    cohort = json.loads((args.run / "prepared/cohort.json").read_text())
    config = json.loads((args.run / "prepared/config.json").read_text())
    study = config.get("study", STUDY)
    rows = [json.loads(p.read_text()) for p in sorted((args.run / "cells").glob("*.json"))]
    result = {**aggregate(rows, cohort, study=study), "audit": verified}
    if (args.run / "completed.json").exists() and result["status_counts"].get("missing", 0):
        raise ValueError("completed run has missing cells")
    protocol = json.loads((args.run / "protocol.json").read_text())
    completion_path = args.run / "completed.json"
    completion = json.loads(completion_path.read_text()) if completion_path.exists() else {}
    reproducibility = {
        "study": study,
        "prepared_manifest_sha256": sha256_file(args.run / "prepared/manifest.json"),
        "config_sha256": sha256_file(args.run / "prepared/config.json"),
        "geometry_sha256": sha256_file(args.run / "prepared/geometry.json"),
        "a7_prepared_manifest_sha256": sha256_file(args.run / "prepared/a7/manifest.json"),
        "protocol_sha256": sha256_file(args.run / "protocol.json"),
        "producer_commit": protocol["code"]["git_commit"],
        "dependency_lock_sha256": protocol["code"]["dependency_lock_hash"],
        "source_modules_sha256": stable_hash(protocol["source_modules"]),
        "model_revision": config["revision"],
        "prototype_sha256": config["prototype_sha256"],
        "prototype_direction_sha256": config["prototype_direction_sha256"],
        "training_norm_per_token": config["training_norm_per_token"],
        "decoding": DECODING,
        "prompts_sha256": stable_hash(PROMPTS),
        "resources": {
            key: completion.get("resources", {}).get(key)
            for key in ("torch", "cuda", "device", "total_vram_bytes")
        },
        "uncertainty": result["uncertainty"],
        "test_split_accessed": False,
        "new_model_inference_for_report": False,
    }
    if study == STUDY_V2:
        path = args.run / "prepared/selection.json"
        selection = json.loads(path.read_text())
        result["cohort_selection"] = {
            "unchanged_pairs": sum(p["original"] == p["selected"] for p in selection["pairs"]),
            "replaced_photographs": sum(
                a != b
                for p in selection["pairs"]
                for a, b in zip(p["original"], p["selected"], strict=True)
            ),
        }
        reproducibility["selection_sha256"] = sha256_file(path)
        reproducibility["random_direction_sha256"] = selection["random_direction_sha256"]
    for directory in [
        args.output,
        *([args.public_output] if args.public_output is not None else []),
    ]:
        directory.mkdir(parents=True)
        atomic_write_json(directory / "aggregate.json", result)
        atomic_write_json(directory / "reproducibility.json", reproducibility)
        atomic_write_json(directory / "independent-audit.json", verified)
        (directory / "report.md").write_text(report_text(result))
        render(result, directory)
    atomic_write_json(args.output / "private-photo-outcomes.json", photo_outcomes(rows, cohort))
    print(json.dumps({"status_counts": result["status_counts"], "audit": verified}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
