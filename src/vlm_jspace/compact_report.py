"""A6 saved-data reconstruction audit and aggregate-only scientific figures."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch
from PIL import Image

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import (
    BUDGETS,
    METHODS,
    applied_quality,
    bf16_source,
    metrics,
    project,
    random_basis,
    reconstruct,
)
from .compact_run import FOLLOWUP_STUDY, conditions, name
from .compact_transport import compatible
from .data.cardd import load_cardd_split
from .experiments import DECODING, PROMPTS, parse_prediction, prepared_input_hash
from .followup_regions import annotation_masks
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .models.restoration import verify_alignment
from .models.spatial import map_regions, region_site
from .restoration_scope_report import save
from .restoration_scope_run import label_metrics, verify_scope_result
from .restoration_sites import parity_check


def statistics(values: Sequence[float]) -> dict[str, Any]:
    return (
        {
            "mean": mean(values),
            "median": median(values),
            "minimum": min(values),
            "maximum": max(values),
        }
        if values
        else {"mean": None, "median": None, "minimum": None, "maximum": None}
    )


def photo_summary(rows: Sequence[Mapping[str, Any]], field: str, eligible: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    if len(rows) != eligible or any(r.get(field) is None for r in rows):
        return statistics([])
    for row in rows:
        groups[row["base_image_id"]].append(float(row[field]))
    return statistics([mean(x) for x in groups.values()])


def aggregate(rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for method, k in [("corrupted", 0), *conditions()]:
        selected = [
            r
            for r in rows
            if r.get("condition")
            == ("corrupted" if method == "corrupted" else "C:0:" + name(method, k))
        ]
        completed = [r for r in selected if r["status"] == "completed"]
        values = []
        for row in completed:
            lm = row["label_metrics"]
            cm, app = row.get("component") or {}, row.get("application") or {}
            values.append(
                {
                    "base_image_id": row["base_image_id"],
                    "recovery": float(
                        bool(
                            row["generation"]["parse_success"]
                            and "lamp broken" in row["generation"]["predicted_labels"]
                        )
                    ),
                    "nonlamp_lost": len(lm["nonlamp_clean_true_lost"])
                    if lm["parse_valid"]
                    else None,
                    "unannotated_added": len(lm["nonlamp_unannotated_introduced_vs_masked"])
                    if lm["parse_valid"]
                    else None,
                    "missing_annotated_nonlamp": len(lm["nonlamp_true_missing"])
                    if lm["parse_valid"]
                    else None,
                    "clean_exact": float(lm["clean_answer_exact"]),
                    "annotation_exact": float(lm["annotated_answer_exact"]),
                    **cm,
                    **app,
                    **{
                        field: row.get(field)
                        for field in (
                            "annotated_ll_gain",
                            "clean_report_ll_gain",
                            "margin_gain",
                            "clean_report_margin_gain",
                        )
                    },
                }
            )
        item: dict[str, Any] = {
            "method": method,
            "k": k,
            "eligible_pairs": len(cohort["pairs"]),
            "measured_pairs": len(completed),
            "unavailable_pairs": sum(r["status"] == "unavailable" for r in selected),
            "failed_pairs": sum(r["status"] == "failed" for r in selected),
            "unavailable_reasons": dict(
                Counter(r["reason"] for r in selected if r["status"] == "unavailable")
            ),
            "invalid_json": sum(not r["generation"]["parse_success"] for r in completed),
            "recovered_pairs": sum(v["recovery"] for v in values),
        }
        for field in (
            "recovery",
            "nonlamp_lost",
            "unannotated_added",
            "missing_annotated_nonlamp",
            "clean_exact",
            "annotation_exact",
            "relative_error",
            "cosine",
            "retained_energy",
            "effective_span_rank",
            "reconstruction_rank",
            "selected_components",
            "nonzero_coefficients",
            "coefficient_slots",
            "coefficient_fraction",
            "coefficient_abs_mean",
            "coefficient_abs_max",
            "applied_bf16_edit_norm",
            "applied_matrix_rank",
            "changed_token_positions",
            "bf16_rounding_l2",
            "applied_relative_error",
            "applied_cosine",
            "applied_retained_energy",
            "annotated_ll_gain",
            "clean_report_ll_gain",
            "margin_gain",
            "clean_report_margin_gain",
        ):
            item[field] = photo_summary(values, field, len(cohort["pairs"]))
        result.append(item)
    return result


def load_artifact(path: Path) -> dict[str, Any]:
    if sha256_file(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("saved numerical artifact hash differs")
    result: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return result


def paired_outcomes(
    rows: Sequence[Mapping[str, Any]], cohort: Mapping[str, Any]
) -> list[dict[str, Any]]:
    lookup = {tuple(r["cell_key"]): r for r in rows}
    result = []
    for method, k in conditions():
        differences = []
        for pair in cohort["pairs"]:
            prefix = (pair["base_image_id"], pair["prompt_id"])
            reference = lookup.get((*prefix, "C:0:native"))
            candidate = lookup.get((*prefix, "C:0:" + name(method, k)))
            if (
                reference is None
                or candidate is None
                or reference["status"] != "completed"
                or candidate["status"] != "completed"
            ):
                continue

            def recovered(row: Mapping[str, Any]) -> bool:
                return bool(
                    row["generation"]["parse_success"]
                    and "lamp broken" in row["generation"]["predicted_labels"]
                )

            differences.append(
                {
                    "base_image_id": prefix[0],
                    "difference": float(recovered(candidate)) - float(recovered(reference)),
                }
            )
        result.append(
            {
                "method": method,
                "k": k,
                "observed_pairs": len(differences),
                "eligible_pairs": len(cohort["pairs"]),
                "recovery_difference_vs_native": photo_summary(
                    differences, "difference", len(cohort["pairs"])
                ),
            }
        )
    return result


def audit_greedy(delta: torch.Tensor, dictionary: torch.Tensor, payload: Mapping[str, Any]) -> None:
    """Independent signed least-squares and exhaustive per-step winner certificate."""
    target, support = delta.double().cpu(), payload["indices"]
    if len(set(support)) != len(support) or any(not 0 <= i < len(dictionary) for i in support):
        raise ValueError("invalid greedy support")
    residual = target.clone()
    for step, selected in enumerate(support):
        maximum, chosen = -1.0, -1.0
        for start in range(0, len(dictionary), 4096):
            scores = (
                (dictionary[start : start + 4096].float() @ residual.float().T).square().sum(dim=1)
            )
            for used in support[:step]:
                if start <= used < start + len(scores):
                    scores[used - start] = -1
            maximum = max(maximum, float(scores.max()))
            if start <= selected < start + len(scores):
                chosen = float(scores[selected - start])
        if maximum - chosen > max(1e-12, abs(maximum) * 1e-5):
            raise ValueError("saved component is not a valid greedy winner")
        vectors = dictionary[support[: step + 1]].double()
        coefficients = torch.linalg.lstsq(
            vectors.T, target.T, rcond=1e-6, driver="gelsd"
        ).solution.T
        residual = target - coefficients @ vectors
    if support:
        if not torch.equal(payload["vectors"], dictionary[support].double()) or not torch.allclose(
            payload["coefficients"], coefficients, rtol=1e-5, atol=1e-5
        ):
            raise ValueError("signed least-squares coefficients/atoms do not reconstruct")


def close(saved: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    return saved.keys() == actual.keys() and all(
        math.isclose(v, actual[k], rel_tol=1e-12, abs_tol=1e-12)
        if isinstance(v, float)
        else v == actual[k]
        for k, v in saved.items()
    )


def replay_bf16(
    masked: torch.Tensor,
    positions: Sequence[int],
    edit: torch.Tensor,
    values: torch.Tensor,
    scale: float,
    norm_target: float | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Replay actual saved rows; verify rounding intervals without rerunning norm search."""
    original = masked[list(positions)].double()
    if (
        values.dtype != torch.bfloat16
        or values.shape != original.shape
        or not bool(torch.isfinite(values).all())
        or not math.isfinite(scale)
    ):
        raise ValueError("invalid saved applied BF16 rows")
    if norm_target is None and scale != 1:
        raise ValueError("primary projection was rescaled")
    if norm_target is not None:
        if not math.isfinite(norm_target) or norm_target < 0:
            raise ValueError("invalid recorded norm target")
        bound = 2 * norm_target / float(edit.norm()) if float(edit.norm()) else 0
        if not 0 <= scale <= bound + 1e-12:
            raise ValueError("random scaling is outside the frozen search interval")
    real = values.double()
    previous = torch.nextafter(values, torch.full_like(values, -torch.inf)).double()
    following = torch.nextafter(values, torch.full_like(values, torch.inf)).double()
    lower = torch.where(
        torch.isfinite(previous), (previous + real) / 2, real - (following - real) / 2
    )
    upper = torch.where(
        torch.isfinite(following), (following + real) / 2, real + (real - previous) / 2
    )
    unrounded = original + scale * edit
    if not bool(torch.isfinite(unrounded).all()):
        raise ValueError("nonfinite recorded reconstruction")
    tolerance = 1e-12 * unrounded.abs().clamp_min(1)
    outside = (unrounded < lower - tolerance) | (unrounded > upper + tolerance)
    # CPU casts may round through float32; require its exact BF16 result at midpoint ties.
    if bool(outside.any()) and not torch.equal(values, unrounded.float().to(torch.bfloat16)):
        raise ValueError("saved BF16 values do not round the recorded components")
    source = masked.clone()
    source[list(positions)] = values
    actual = float((real - original).norm())
    mismatch = abs(actual - norm_target) / norm_target if norm_target else 0.0
    return source, {
        "applied_bf16_edit_norm": actual,
        "changed_token_positions": int(values.ne(masked[list(positions)]).any(dim=1).sum()),
        "bf16_rounding_l2": float((real - original - scale * edit).norm()),
        "scale": scale,
        "norm_target": norm_target,
        "norm_relative_error": mismatch,
        "norm_match_valid": mismatch <= 0.001,
        "source_sha256": tensor_material_sha256(source),
    }


def audit_full_transport(run: Path, dictionaries: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    transport = load_artifact(run / "transport.pt")["matrix"]
    context_mean = torch.zeros_like(transport)
    for index in range(4):
        context = load_artifact(run / f"transport-contexts/{index}.pt")["matrix"]
        if context.shape != transport.shape or not bool(torch.isfinite(context).all()):
            raise ValueError("incomplete full-context transport")
        context_mean += context / 4
    if not torch.equal(context_mean, transport):
        raise ValueError("transport does not equal its four full-context mean")
    probes = load_artifact(run / "transport-probes.pt")["rows"]
    expected_shape = (2, 4, min(4, transport.shape[0]), transport.shape[1])
    if tuple(probes.shape) != expected_shape or not bool(torch.isfinite(probes).all()):
        raise ValueError("incomplete independent transport probes")
    probe_mean = torch.zeros_like(transport[:4])
    for probe in probes[0]:
        probe_mean += probe / 4
    immediate_error = float((probes[0] - probes[1]).abs().max())
    full_error = float((transport[:4] - probe_mean).abs().max())
    if not torch.allclose(probes[0], probes[1], rtol=0, atol=1e-6) or not torch.allclose(
        transport[:4], probe_mean, rtol=0, atol=1e-6
    ):
        raise ValueError("independent transport probe replay differs")
    saved_audit = load_artifact(run / "dictionary-audit.pt")
    indices = torch.randperm(
        len(dictionaries["jspace"]), generator=torch.Generator().manual_seed(17)
    )[:96]
    if not torch.equal(indices, saved_audit["indices"]):
        raise ValueError("dictionary verification sample changed")
    ordinary = saved_audit["unembedding_rows"].float() * saved_audit["final_norm_gain"].float()
    maximum = 0.0
    for method, rows in (("ordinary", ordinary), ("jspace", ordinary @ transport)):
        expected_rows = rows / rows.norm(dim=1, keepdim=True)
        if not torch.allclose(dictionaries[method][indices], expected_rows, rtol=1e-5, atol=1e-6):
            raise ValueError("independent dictionary orientation/normalization differs")
        maximum = max(maximum, float((dictionaries[method][indices] - expected_rows).abs().max()))
    return {
        "immediate_probe_replay_max_abs_error": immediate_error,
        "full_probe_replay_max_abs_error": full_error,
        "full_context_matrices_verified": 4,
        "full_transport_equal_context_mean_verified": True,
        "dictionary_sample_rows_verified_per_method": len(indices),
        "maximum_dictionary_sample_error": maximum,
    }


def audit_records(
    run: Path, dataset_root: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    from transformers import AutoConfig

    protocol = json.loads((run / "protocol.json").read_text())
    config, source = protocol["config"], protocol["source"]
    repo = Path(__file__).resolve().parents[2]
    producer = protocol["code"]["git_commit"]
    if (
        protocol["code"]["git_dirty"]
        or protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
        or sha256_file(run / "training-source.json") != config["source_sha256"]
        or json.loads((run / "training-source.json").read_text()) != source
    ):
        raise ValueError("immutable source/exposure lineage invalid")
    for module, expected in protocol["source_modules"].items():
        if Path(module).is_absolute() or ".." in Path(module).parts:
            raise ValueError("invalid source inventory path")
        if (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "-C", str(repo), "show", f"{producer}:src/vlm_jspace/{module}"]
                )
            ).hexdigest()
            != expected
        ):
            raise ValueError("producer source differs")
    config_name = (
        "experiment-a6-jspace-v1-h100.json"
        if config["study"] == FOLLOWUP_STUDY
        else "experiment-a6-v1-h100.json"
    )
    frozen_config = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{producer}:configs/{config_name}"]
    )
    if (
        hashlib.sha256(frozen_config).hexdigest() != protocol["config_sha256"]
        or json.loads(frozen_config) != config
        or hashlib.sha256(
            subprocess.check_output(["git", "-C", str(repo), "show", f"{producer}:uv.lock"])
        ).hexdigest()
        != protocol["code"]["dependency_lock_hash"]
    ):
        raise ValueError("frozen configuration/lock differs")
    cohort = json.loads((run / "selected.json").read_text())
    if config["study"] == FOLLOWUP_STUDY:
        parent = json.loads((run / "followup-parent.json").read_text())
        if (
            sha256_file(run / "followup-parent.json") != config["parent_manifest_sha256"]
            or parent["parent_archive_sha256"] != config["parent_archive_sha256"]
            or parent["parent_outcomes_known"] is not True
            or parent["new_blind_confirmation"] is not False
            or len(parent["files"]) != 25
        ):
            raise ValueError("follow-up parent lineage differs")
        for file, expected_hash in parent["files"].items():
            if Path(file).is_absolute() or ".." in Path(file).parts:
                raise ValueError("invalid follow-up parent path")
            if sha256_file(run / file) != expected_hash:
                raise ValueError("follow-up replaced its frozen parent cohort/screen")
    rows = [json.loads(p.read_text()) for p in (run / "cells").glob("*.json")]
    lookup = {tuple(r["cell_key"]): r for r in rows}
    expected = {
        (p["base_image_id"], p["prompt_id"], c)
        for p in cohort["pairs"]
        for c in ("clean", "corrupted", *("C:0:" + name(m, k) for m, k in conditions()))
    }
    if (
        len(lookup) != len(rows)
        or not set(lookup).issubset(expected)
        or (run / "completed.json").exists()
        and set(lookup) != expected
    ):
        raise ValueError("duplicate, unexpected or missing result slots")
    ids = {p["base_image_id"] for p in cohort["pairs"]}
    fit, dev = source["partition"]["fit"], source["partition"]["development"]
    if (
        ids & set(source["excluded_original_images"])
        or set(fit) & set(dev)
        or len(fit) != 16
        or len(dev) != 8
        or not cohort["frozen_before_compact_outcomes"]
        or len(ids) != cohort["original_images"]
        or len(ids) > 8
    ):
        raise ValueError("fitting/development/confirmation separation invalid")
    split = load_cardd_split(dataset_root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("annotation hash differs")
    annotations = {a.identity: a for a in split.images}
    screens = [json.loads(p.read_text()) for p in (run / "screen").glob("*.json")]
    screen_ids = {p["base_image_id"] for p in screens}
    ordered = sorted(
        (
            a
            for a in split.images
            if a.eligible
            and "lamp broken" in a.labels
            and a.identity not in source["excluded_original_images"]
        ),
        key=lambda a: stable_hash([17, a.identity]),
    )
    if (
        len(screens) != 2 * len(screen_ids)
        or len(screen_ids) > 60
        or screen_ids != {a.identity for a in ordered[: len(screen_ids)]}
    ):
        raise ValueError("fresh screen ordering or cap differs")
    screened = {(p["base_image_id"], p["prompt_id"]): p for p in screens}
    selection = [
        (a.identity, prompt)
        for a in ordered[: len(screen_ids)]
        for prompt in PROMPTS
        if screened[a.identity, prompt]["eligible"]
    ]
    if (
        selection != [(p["base_image_id"], p["prompt_id"]) for p in cohort["pairs"]]
        or len(ids) < 8
        and len(screen_ids) != min(60, len(ordered))
    ):
        raise ValueError("confirmation cohort replaced failures or stopped early")
    qa = json.loads((run / "engineering.json").read_text())
    qa_rows = [
        json.loads(p.read_text())
        for d in ("engineering", "spatial-engineering", "compact-engineering")
        for p in (run / d).glob("*.json")
    ]
    comparisons = [*qa["parity"], *qa["spatial_parity"], *qa["compact_identity"]]
    if (
        not qa["passed"]
        or qa["measured_cells"] != 70
        or len(qa_rows) != 70
        or any(r["status"] != "completed" for r in qa_rows)
        or len(comparisons) != 44
    ):
        raise ValueError("70-cell/44-identity gate inventory differs")
    if any(
        not p["tokens_equal"]
        or p["max_answer_ll_error"] > 1e-5
        or p.get("next_token_max_abs_error", 0) > 1e-5
        for p in comparisons
    ) or any(r["max_abs_logit_error"] > 1e-5 for r in qa["final_next_token"]):
        raise ValueError("engineering parity failed")
    dictionaries = {}
    dictionary_meta = json.loads((run / "dictionaries.json").read_text())
    for method, meta in dictionary_meta["dictionaries"].items():
        dictionary = load_artifact(run / f"dictionaries/{method}.pt")["dictionary"]
        if tensor_material_sha256(dictionary) != meta["dictionary_material_sha256"]:
            raise ValueError("dictionary material differs")
        dictionaries[method] = dictionary
    transport_audit = {}
    if "jspace" in dictionaries:
        compatible(dictionary_meta["jspace_status"], 3584)
        transport = load_artifact(run / "transport.pt")["matrix"]
        if (
            tensor_material_sha256(transport)
            != dictionary_meta["dictionaries"]["jspace"]["jacobian_material_sha256"]
        ):
            raise ValueError("transport material differs")
        if config["study"] == FOLLOWUP_STUDY:
            transport_audit = audit_full_transport(run, dictionaries)
    basis = load_artifact(run / "basis.pt")
    if (
        basis["fit_images"] != fit
        or tensor_material_sha256(basis["vectors"]) != protocol["training_basis_material_sha256"]
    ):
        raise ValueError("basis was fitted on a different photograph set")
    if json.loads((run / "checkpoint.json").read_text()) != source["checkpoint"]:
        raise ValueError("model checkpoint differs from A5")
    processor = load_qwen_processor(PINNED_QWEN_7B)
    model_config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision
    )
    calls = generated = patches = greedy = 0
    profiles: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    supports: dict[tuple[str, int], dict[str, list[set[int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pair in cohort["pairs"]:
        identity, prompt = pair["base_image_id"], pair["prompt_id"]
        annotation = annotations[identity]
        path = dataset_root / annotation.relative_path
        if (
            sha256_file(path) != pair["image_sha256"]
            or list(annotation.labels) != pair["true_labels"]
        ):
            raise ValueError("photo or ground-truth label lineage differs")
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        target, damage, _ = annotation_masks(annotation, "lamp broken")
        masked_image = image.copy()
        masked_image.paste((128, 128, 128), mask=target)
        clean_p, masked_p = [
            prepare_qwen_input(processor, model_config, PROMPTS[prompt], image=value)
            for value in (image, masked_image)
        ]
        verify_alignment(clean_p, masked_p, spatial_merge_size=2)
        for prepared, condition in ((clean_p, "clean"), (masked_p, "corrupted")):
            if prepared_input_hash(prepared) != pair[condition]["prepared_input_sha256"]:
                raise ValueError("actual processor input differs")
            labels, valid, _ = parse_prediction(pair[condition]["generated_text"])
            if (
                not valid
                or labels != pair[condition]["predicted_labels"]
                or ("lamp broken" in labels) != (condition == "clean")
            ):
                raise ValueError("eligibility does not follow actual generation")
        mapping = map_regions(processor, clean_p, image, target, damage, identity=identity)
        changed = (
            clean_p.model_inputs["pixel_values"]
            .ne(masked_p.model_inputs["pixel_values"])
            .reshape(len(mapping["image_positions"]), -1)
            .any(dim=1)
        )
        mapping["processed_pixel_change_positions"] = [
            mapping["image_positions"][i] for i in changed.nonzero(as_tuple=True)[0].tolist()
        ]
        if (
            mapping != pair["mapping"]
            or not pair["alignment"]["passed"]
            or not pair["alignment"]["rope_position_ids_equal"]
        ):
            raise ValueError("independent spatial/RoPE mapping differs")
        positions = mapping["positions"][config["site"]]
        native_path = run / "states" / (stable_hash([identity, prompt, 0]) + ".pt")
        if (
            not native_path.exists()
            and not (run / "completed.json").exists()
            and not any(
                r.get("base_image_id") == identity
                and r.get("prompt_id") == prompt
                and r["status"] == "completed"
                and r.get("site")
                for r in rows
            )
        ):
            continue
        native = load_artifact(native_path)
        lineage = json.loads(native_path.with_suffix(".json").read_text())
        if (
            lineage["clean_input_sha256"] != pair["clean"]["prepared_input_sha256"]
            or lineage["corrupted_input_sha256"] != pair["corrupted"]["prepared_input_sha256"]
        ):
            raise ValueError("native-state input lineage differs")
        clean, masked = native["clean"][0], native["corrupted"][0]
        if (
            clean.dtype != torch.bfloat16
            or masked.dtype != clean.dtype
            or clean.shape != masked.shape
            or clean.shape != (clean_p.model_inputs["input_ids"].shape[1], 3584)
            or not bool(torch.isfinite(clean).all() & torch.isfinite(masked).all())
        ):
            raise ValueError("native state precision/shape invalid")
        delta = clean[positions].double() - masked[positions].double()
        for condition in ("clean", "corrupted"):
            baseline = lookup.get((identity, prompt, condition))
            if baseline and baseline["status"] == "completed":
                if (
                    baseline["generation"]["generated_token_ids"]
                    != pair[condition]["generated_token_ids"]
                    or baseline["generation"]["prepared_input_sha256"]
                    != pair[condition]["prepared_input_sha256"]
                ):
                    raise ValueError("baseline generation differs from frozen eligibility")
        for method, k in conditions():
            key = (identity, prompt, "C:0:" + name(method, k))
            row = lookup.get(key)
            if row is None:
                continue
            if row["status"] == "unavailable":
                reason = row["reason"]
                if (
                    reason == "compatible_jspace_arm_blocked"
                    and "jspace" not in dictionaries
                    and "jspace" in method
                    or reason == "no_frozen_spatial_positions"
                    and not positions
                ):
                    continue
                if reason != "bf16_norm_tolerance_unmet":
                    raise ValueError("unjustified unavailable arm")
            elif row["status"] != "completed":
                continue
            norm_target = None
            if method in ("native", "full_delta", "sham"):
                edit = torch.zeros_like(delta) if method == "sham" else delta
            else:
                artifact = run / "components" / (stable_hash(list(key)) + ".pt")
                payload = load_artifact(artifact)
                if sha256_file(artifact) != row["application"]["component_artifact_sha256"]:
                    raise ValueError("component artifact lineage differs")
                primary = method.removeprefix("random_")
                if method.startswith("random_"):
                    primary_row = lookup[identity, prompt, "C:0:" + name(primary, k)]
                    rank = primary_row["component"]["effective_span_rank"]
                    seed = int(
                        stable_hash([17, identity, prompt, primary, k, "random-subspace"])[:12], 16
                    )
                    expected_payload = project(delta, random_basis(3584, rank, seed), max(rank, 1))
                    norm_target = primary_row["application"]["applied_bf16_edit_norm"]
                elif method == "svd":
                    expected_payload = project(delta, basis["vectors"], k)
                else:
                    audit_greedy(delta, dictionaries[method], payload)
                    greedy += 1
                    expected_payload = payload
                    supports[method, k][identity].append(set(payload["indices"]))
                if not torch.allclose(
                    payload["vectors"], expected_payload["vectors"], rtol=0, atol=1e-12
                ) or not torch.allclose(
                    payload["coefficients"],
                    expected_payload["coefficients"],
                    rtol=1e-12,
                    atol=1e-12,
                ):
                    raise ValueError("basis, seed or coefficients differ")
                edit = reconstruct(payload)
                if row["status"] == "completed" and not close(
                    row["component"],
                    metrics(delta, edit, payload["vectors"], payload["coefficients"]),
                ):
                    raise ValueError("reconstruction/rank metrics differ")
            if method in ("native", "full_delta", "sham"):
                replacement, actual = bf16_source(masked, positions, edit)
            else:
                replacement, actual = replay_bf16(
                    masked,
                    positions,
                    edit,
                    payload["applied_bf16_values"],
                    row["application"]["scale"],
                    norm_target,
                )
            actual.update(applied_quality(delta, replacement, masked, positions))
            recorded = {
                a: b for a, b in row["application"].items() if a != "component_artifact_sha256"
            }
            if not close(recorded, actual):
                raise ValueError("applied BF16 edit/norm/rounding differs")
            if row["status"] == "unavailable":
                if actual["norm_match_valid"]:
                    raise ValueError("unavailable random norm is actually matched")
                continue
            labels, valid, _ = parse_prediction(row["generation"]["generated_text"])
            if (
                labels != row["generation"]["predicted_labels"]
                or valid != row["generation"]["parse_success"]
                or row["label_metrics"]
                != label_metrics(
                    row["generation"],
                    pair["true_labels"],
                    pair["clean"]["predicted_labels"],
                    pair["corrupted"]["predicted_labels"],
                )
            ):
                raise ValueError("generated-label/annotation/collateral metrics differ")
            site = region_site(masked_p, positions)
            if row["site"] != asdict(site) and row["site"] != {
                **asdict(site),
                "positions": positions,
            }:
                raise ValueError("block or exact token coordinates differ")
            verify_scope_result(row, site)
            if row["generation"]["prepared_input_sha256"] != pair["corrupted"][
                "prepared_input_sha256"
            ] or row["mapping_sha256"] != stable_hash(mapping):
                raise ValueError("patch input/map lineage differs")
            call = row["prefill_trace"]["calls"][0]
            if not math.isclose(
                call["actual_edit_norms"][0],
                actual["applied_bf16_edit_norm"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            ) or call["changed_token_counts"] != [actual["changed_token_positions"]]:
                raise ValueError("actual hook differs from reconstructed BF16 edit")
            baseline = lookup[identity, prompt, "corrupted"]
            for family, margin, gain in [
                ("annotated", "margin_gain", "annotated_ll_gain"),
                ("clean_report", "clean_report_margin_gain", "clean_report_ll_gain"),
            ]:
                changed_ll, base_ll = (
                    row["scores"][family]["log_likelihood"],
                    baseline["scores"][family]["log_likelihood"],
                )
                difference = (
                    changed_ll - row["scores"][family + "_without_lamp"]["log_likelihood"]
                ) - (base_ll - baseline["scores"][family + "_without_lamp"]["log_likelihood"])
                if not math.isclose(
                    row[gain], changed_ll - base_ll, rel_tol=1e-12, abs_tol=1e-12
                ) or not math.isclose(row[margin], difference, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("secondary answer-score gains differ")
            for trace in [
                row["prefill_trace"],
                row["generation"]["trace"],
                *[s["trace"] for s in {s["text"]: s for s in row["scores"].values()}.values()],
            ]:
                calls += len(trace["calls"])
                generated += sum(c["generated_positions_checked"] for c in trace["calls"])
            if k == 25 or method == "full_delta":
                applied_edit = replacement[positions].double() - masked[positions].double()
                profile = (
                    applied_edit.square()
                    .reshape(len(edit), 32, -1)
                    .mean(dim=(0, 2))
                    .sqrt()
                    .tolist()
                )
                profiles[method][identity].append(profile)
            patches += 1
        if positions and all(
            lookup.get((identity, prompt, "C:0:" + m), {}).get("status") == "completed"
            for m in ("native", "full_delta", "sham")
        ):
            parity_check(
                lookup[identity, prompt, "C:0:native"],
                lookup[identity, prompt, "C:0:full_delta"],
                1e-5,
            )
            parity_check(
                lookup[identity, prompt, "corrupted"], lookup[identity, prompt, "C:0:sham"], 1e-5
            )
    profile_table = {
        method: torch.stack([torch.tensor(values).mean(dim=0) for values in groups.values()])
        .mean(dim=0)
        .tolist()
        for method, groups in profiles.items()
        if sum(map(len, groups.values())) == len(cohort["pairs"])
    }
    stability = []
    for (method, k), groups in supports.items():
        values = [
            mean(len(a & b) / len(a | b) if a | b else 1 for a in groups[x] for b in groups[y])
            for x, y in itertools.combinations(groups, 2)
        ]
        stability.append(
            {
                "method": method,
                "k": k,
                "observed_photographs": len(groups),
                "eligible_photographs": len(ids),
                "observed_pairs": sum(map(len, groups.values())),
                "across_photo_support_jaccard": statistics(values),
            }
        )
    return (
        {
            "independent_audit_passed": True,
            "source_modules_verified": len(protocol["source_modules"]),
            "photo_hashes_verified": len(ids),
            "processor_maps_reconstructed": len(cohort["pairs"]),
            "patches_reconstructed": patches,
            "signed_selection_certificates_checked": greedy,
            "hook_calls_checked": calls,
            "generated_coordinate_comparisons": generated,
            "maximum_native_or_unselected_error": 0,
            "test_images_accessed": 0,
            "greedy_winner_relative_tolerance": 1e-5,
            **transport_audit,
        },
        rows,
        cohort,
        {"profiles": profile_table, "support_stability": stability},
    )


def render(table: Sequence[Mapping[str, Any]], profiles: Mapping[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = (*METHODS, *("random_" + m for m in METHODS), "native", "full_delta", "sham")
    colors = dict(zip(methods, plt.rcParams["axes.prop_cycle"].by_key()["color"], strict=False))
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for method, values in profiles.items():
        ax.plot(values, label=method, color=colors[method])
    ax.set(
        xlabel="Hidden-coordinate bin (112 coordinates each)",
        ylabel="Photo-averaged RMS delta",
        title="1 · Full difference versus compact reconstructions (K=25)",
    )
    if profiles:
        ax.legend(fontsize=7)
    save(fig, output / "figure-1-reconstruction")
    for number, field, title, ylabel in [
        (2, "applied_relative_error", "Applied BF16 reconstruction error", "Relative L2 error"),
        (3, "recovery", "Actual generated lamp recovery", "Lamp recovery (photo mean)"),
        (
            4,
            "unannotated_added",
            "Unannotated non-lamp labels newly introduced",
            "New labels / photo",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        for method in (*METHODS, *("random_" + m for m in METHODS)):
            values = [r for r in table if r["method"] == method and r[field]["mean"] is not None]
            if values:
                ax.plot(
                    [r["k"] for r in values],
                    [r[field]["mean"] for r in values],
                    marker="o",
                    label=method,
                    color=colors[method],
                )
        if number == 3:
            for method in ("native", "sham"):
                row = next(r for r in table if r["method"] == method)
                if row[field]["mean"] is not None:
                    ax.axhline(
                        row[field]["mean"], linestyle="--", label=method, color=colors[method]
                    )
        ax.set(
            xlabel="Component budget K (rank is reported separately)",
            ylabel=ylabel,
            title=f"{number} · {title}; unavailable arms omitted",
        )
        ax.set_xticks(BUDGETS)
        if ax.lines:
            ax.legend(fontsize=8)
        save(fig, output / f"figure-{number}-comparison")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for method in methods:
        points = [
            row
            for row in table
            if row["method"] == method
            and row["applied_bf16_edit_norm"]["mean"] is not None
            and row["recovery"]["mean"] is not None
        ]
        if points:
            ax.scatter(
                [r["applied_bf16_edit_norm"]["mean"] for r in points],
                [r["recovery"]["mean"] for r in points],
                label=method,
                color=colors[method],
                marker="x" if method == "full_delta" else "o",
            )
        if method == "svd":
            for row in points:
                ax.annotate(
                    f"K={row['k']}",
                    (row["applied_bf16_edit_norm"]["mean"], row["recovery"]["mean"]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                )
    ax.set(
        xlabel="Mean actual BF16 edit norm",
        ylabel="Lamp recovery (photo mean)",
        title="5 · Edit magnitude versus behavioral restoration",
    )
    if ax.collections:
        ax.legend(fontsize=8, ncol=2, loc="upper left")
    save(fig, output / "figure-5-norm")
    subset = [r for r in table if r["k"] == 25 or r["method"] == "native"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, field in zip(axes, ("recovery", "applied_relative_error"), strict=True):
        for i, row in enumerate(subset):
            value = row[field]["mean"]
            if value is None:
                ax.text(i, 0.03, "NA", transform=ax.get_xaxis_transform(), ha="center")
            else:
                ax.bar(i, value, color=colors[row["method"]])
        ax.set_xticks(range(len(subset)), [r["method"] for r in subset], rotation=35, ha="right")
        ax.set_ylabel("Lamp recovery (photo mean)" if field == "recovery" else "Relative L2 error")
    fig.suptitle("6 · Matched method comparison at K=25; NA is unavailable")
    save(fig, output / "figure-6-methods")


def build_report(run: Path, dataset_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError("report output must be new")
    audit, rows, cohort, extra = audit_records(run, dataset_root)
    table = aggregate(rows, cohort)
    protocol = json.loads((run / "protocol.json").read_text())
    result = {
        "study": protocol["config"]["study"],
        "run_completed": (run / "completed.json").exists(),
        "producer": protocol["code"],
        "eligible_pairs": len(cohort["pairs"]),
        "photographs": cohort["original_images"],
        "cell_status_counts": dict(Counter(r["status"] for r in rows)),
        "jspace_status": json.loads((run / "dictionaries.json").read_text())["jspace_status"],
        "independent_audit": audit,
        "table": table,
        "paired_vs_native": paired_outcomes(rows, cohort),
        **extra,
        "part_b_executed": False,
        "limitations": [
            *(
                [
                    "Follow-up reuses A6 after its parent outcomes were known; "
                    "not a new blind confirmation."
                ]
                if protocol["config"]["study"] == FOLLOWUP_STUDY
                else []
            ),
            "Oracle clean-reference reconstruction on eligible training pairs; "
            "not deployable steering.",
            "K counts shared dictionary atoms; each selected position has its own "
            "signed coefficients.",
            "Missing controls retain the full cohort; incomplete means are null; "
            "invalid JSON is unrecovered with unknown collateral labels.",
            "Unannotated labels are not automatically false damage.",
            "Approximate uncentered SVD is not J-Space; late-layer J100 is not reused.",
            "No A7 or final-test execution; human scientific review pending.",
        ],
    }
    output.mkdir(parents=True)
    atomic_write_json(output / "aggregate.json", result)
    atomic_write_json(output / "independent-audit.json", audit)
    render(table, extra["profiles"], output)
    lines = [
        "# A6 compact intervention results",
        "",
        "Status: "
        + ("completed" if result["run_completed"] else "partial; no completed-study claim"),
        "",
        "| Method | K | Measured / eligible | Recovered | Rank mean | Applied BF16 error "
        "| Photo recovery | Non-lamp introduced |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def show(row: Mapping[str, Any], field: str) -> str:
        value = row[field]["mean"]
        return "NA" if value is None else f"{value:.4f}"

    for row in table:
        lines.append(
            f"| {row['method']} | {row['k']} | {row['measured_pairs']}/{row['eligible_pairs']} "
            f"| {row['recovered_pairs']:g} | {show(row, 'effective_span_rank')} "
            f"| {show(row, 'applied_relative_error')} | {show(row, 'recovery')} "
            f"| {show(row, 'unannotated_added')} |"
        )
    lines += ["", *result["limitations"]]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name_ in ("run", "dataset-root", "output"):
        parser.add_argument("--" + name_, type=Path, required=True)
    args = parser.parse_args()
    build_report(args.run, args.dataset_root, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
