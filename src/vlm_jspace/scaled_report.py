"""A8 CPU artifact replay, photo-cluster statistics and measurement-only figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from PIL import Image

from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import applied_quality, metrics, project, reconstruct
from .compact_report import load_artifact, replay_bf16
from .data.cardd import load_cardd_split
from .experiments import DECODING, PROMPTS, parse_prediction, prepared_input_hash
from .followup_regions import annotation_masks
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .models.restoration import verify_alignment
from .models.spatial import map_regions, region_site
from .restoration_sites import parity_check
from .reusable_report import interval, traces
from .reusable_run import private
from .scaled_prepare import load_materials, verify_preparation
from .scaled_study import BUDGETS, CONDITIONS, METHODS, paired_interval, wilson


def close(actual: Any, expected: Any, *, tolerance: float = 1e-5) -> None:
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("replay metadata keys differ")
        for k, v in expected.items():
            close(actual[k], v, tolerance=tolerance)
    elif isinstance(expected, float):
        if not math.isfinite(actual) or abs(actual - expected) > tolerance * max(1, abs(expected)):
            raise ValueError("replay numerical value differs")
    elif actual != expected:
        raise ValueError("replay metadata differs")


def audit_selection(
    delta: torch.Tensor, dictionary: torch.Tensor, payload: dict[str, Any], *, ols: bool
) -> None:
    """Independent exhaustive CPU winner check; all vocabulary atoms, every saved step."""
    residual = delta.double().clone()
    used: list[int] = []
    for index in payload["indices"]:
        q = torch.linalg.qr(dictionary[used].double().T, mode="reduced")[0] if used else None
        best = -1.0
        chosen = None
        for start in range(0, len(dictionary), 4096):
            rows = dictionary[start : start + 4096].cpu()
            scores = (rows.float() @ residual.float().T).square().sum(1).double()
            if ols:
                d = rows.double()
                norms = d.square().sum(1)
                remaining = norms - ((d @ q).square().sum(1) if q is not None else 0)
                scores /= remaining.clamp_min(1e-300)
                scores[remaining <= 1e-6 * norms] = -1
            for prior in used:
                if start <= prior < start + len(rows):
                    scores[prior - start] = -1
            if start <= index < start + len(rows):
                chosen = float(scores[index - start])
            best = max(best, float(scores.max()))
        if chosen is None or chosen < best - 1e-4 * max(1, abs(best)):
            raise ValueError("saved atom is not an exhaustive greedy winner within FP32 tolerance")
        used.append(index)
        v = dictionary[used].double()
        coefficients = torch.linalg.lstsq(
            v.T, delta.double().T, rcond=1e-6, driver="gelsd"
        ).solution.T
        residual = delta.double() - coefficients @ v


def audit(run: Path, dataset_root: Path, materials: Path, *, stage: str) -> dict[str, Any]:
    """No model weights or inference: replay actual inputs, components, BF16 rows and outputs."""
    torch.set_num_threads(4)
    private(run, dataset_root, materials)
    protocol = json.loads((run / "protocol.json").read_text())
    prep = run / "prepared"
    if (
        sha256_file(prep / "manifest.json") != protocol["prepared_manifest_sha256"]
        or protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
        or protocol["code"]["git_dirty"]
    ):
        raise ValueError("run protocol, source or prepared lineage changed")
    producer = protocol["code"]["git_commit"]
    repository = Path(__file__).resolve().parents[2]
    tree = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(repository),
                "ls-tree",
                "-r",
                "--name-only",
                producer,
                "src/vlm_jspace",
            ]
        )
        .decode()
        .splitlines()
    )
    modules = {p.removeprefix("src/vlm_jspace/") for p in tree if p.endswith(".py")}
    if modules != set(protocol["source_modules"]):
        raise ValueError("producer module inventory differs")
    for name, digest in protocol["source_modules"].items():
        raw = subprocess.check_output(
            ["git", "-C", str(repository), "show", f"{producer}:src/vlm_jspace/{name}"]
        )
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("producer source bytes differ")
    lock = subprocess.check_output(["git", "-C", str(repository), "show", f"{producer}:uv.lock"])
    if hashlib.sha256(lock).hexdigest() != protocol["code"]["dependency_lock_hash"]:
        raise ValueError("producer lock bytes differ")
    cohorts, _ = verify_preparation(prep, prep / "config.json", materials)
    basis, dictionaries, source = load_materials(materials)
    if json.loads((run / "checkpoint.json").read_text()) != source["checkpoint"]:
        raise ValueError("checkpoint lineage differs")
    split = load_cardd_split(dataset_root, "train")
    if split.annotation_sha256 != protocol["config"]["train_annotation_sha256"]:
        raise ValueError("training annotations differ")
    annotations = {a.identity: a for a in split.images}
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision, local_files_only=True
    )
    processor: Any = load_qwen_processor(PINNED_QWEN_7B)
    random = load_artifact(prep / "random-basis.pt")["vectors"]
    folder = run / stage
    rows = [json.loads(p.read_text()) for p in (folder / "cells").glob("*.json")]
    lookup = {tuple(r["cell_key"]): r for r in rows}
    conditions = (*CONDITIONS, "zero", "native_copy") if stage == "pilot" else CONDITIONS
    planned = {
        (e["base_image_id"], p, c) for e in cohorts[stage] for p in PROMPTS for c in conditions
    }
    if len(lookup) != len(rows) or not set(lookup).issubset(planned):
        raise ValueError("duplicate or unplanned cells")
    if stage == "pilot" and (
        set(lookup) != planned or any(r["status"] != "completed" for r in rows)
    ):
        raise ValueError("pilot incomplete/failed/unavailable; large study must not start")
    calls = edits = component_count = greedy = pairs = 0
    # Freeze audit sample by cohort order, never by measured reconstruction or behavior.
    greedy_photos = {
        next(e["base_image_id"] for e in cohorts[stage] if e["focal_class"] == label)
        for label in ("lamp broken", "dent", "scratch")
    }
    for entry in cohorts[stage]:
        identity = entry["base_image_id"]
        annotation = annotations[identity]
        photo = dataset_root / annotation.relative_path
        if (
            sha256_file(photo) != entry["image_sha256"]
            or list(annotation.labels) != entry["labels"]
        ):
            raise ValueError("selected photograph/annotation changed")
        with Image.open(photo) as opened:
            image = opened.convert("RGB")
        target, damage, _ = annotation_masks(annotation, entry["focal_class"])
        masked_image = Image.composite(Image.new("RGB", image.size, (128, 128, 128)), image, target)
        for prompt in PROMPTS:
            key = [identity, prompt]
            pair_file = folder / "pairs" / (stable_hash(key) + ".json")
            if not pair_file.exists():
                if any(
                    lookup.get((*key, c), {}).get("status") in ("completed", "unavailable")
                    for c in conditions
                ):
                    raise ValueError("measured cell missing native input lineage")
                continue
            pair = json.loads(pair_file.read_text())
            prepared = {
                name: prepare_qwen_input(processor, model_config, PROMPTS[prompt], image=im)
                for name, im in [("clean", image), ("masked", masked_image)]
            }
            verify_alignment(prepared["clean"], prepared["masked"], spatial_merge_size=2)
            mapping = map_regions(
                processor, prepared["clean"], image, target, damage, identity=identity, seed=17
            )
            if mapping != pair["mapping"] or any(
                prepared_input_hash(p) != pair[name + "_input_sha256"]
                for name, p in prepared.items()
            ):
                raise ValueError("actual processor or token map replay differs")
            positions = mapping["positions"]["lamp_region"]
            state_file = folder / "states" / (stable_hash(key) + ".pt")
            if sha256_file(state_file) != pair["state_sha256"]:
                raise ValueError("native state changed")
            states = load_artifact(state_file)
            base, native = states["masked"], states["clean"]
            prefix = prepared["masked"].model_inputs["input_ids"].shape[1]
            if any(
                v.dtype != torch.bfloat16
                or v.shape != (prefix, 3584)
                or not torch.isfinite(v).all()
                for v in states.values()
            ):
                raise ValueError("native BF16 state geometry differs")
            delta = native[positions].double() - base[positions].double()
            payloads: dict[tuple[str, int], dict[str, Any]] = {}
            for method in METHODS:
                for k in BUDGETS:
                    p = folder / "components" / (stable_hash([*key, method, k]) + ".pt")
                    if not p.exists():
                        if stage == "pilot":
                            raise ValueError("pilot missing component artifact")
                        continue
                    v = load_artifact(p)
                    if (
                        v["base_image_id"] != identity
                        or v["prompt_id"] != prompt
                        or v["method"] != method
                        or v["k"] != k
                        or v["focal_class"] != entry["focal_class"]
                        or len(v["indices"]) > k
                        or len(set(v["indices"])) != len(v["indices"])
                        or (method == "svd" and v["indices"] != list(range(k)))
                    ):
                        raise ValueError("component identity, anchored K or support changed")
                    dictionary = (
                        basis
                        if method == "svd"
                        else dictionaries["jspace" if method.startswith("jspace_") else method]
                    )
                    vectors = dictionary[v["indices"]].double()
                    expected = (
                        delta @ vectors.T
                        if method == "svd"
                        else torch.linalg.lstsq(
                            vectors.T, delta.T, rcond=1e-6, driver="gelsd"
                        ).solution.T
                    )
                    if not torch.allclose(v["coefficients"], expected, rtol=1e-5, atol=1e-5):
                        raise ValueError("signed least-squares coefficient replay differs")
                    payload = {**v, "vectors": vectors}
                    edit = reconstruct(payload)
                    close(v["quality"], metrics(delta, edit, vectors, expected))
                    unscaled = base.clone()
                    unscaled[positions] = (base[positions].double() + edit).to(torch.bfloat16)
                    close(
                        v["unscaled_bf16_quality"],
                        applied_quality(delta, unscaled, base, positions),
                    )
                    if (
                        identity in greedy_photos
                        and prompt == next(iter(PROMPTS))
                        and k == 25
                        and method in ("jspace_omp", "jspace_ols")
                    ):
                        audit_selection(delta, dictionary, v, ols=method == "jspace_ols")
                        greedy += 1
                    payloads[method, k] = payload
                    component_count += 1
            svd25 = payloads.get(("svd", 25))
            if svd25 is None:
                continue
            natural_svd = (base[positions].double() + reconstruct(svd25)).to(torch.bfloat16)
            norm_target = float((natural_svd.double() - base[positions].double()).norm())
            for condition in conditions:
                row = lookup.get((*key, condition))
                if row is None or row["status"] == "failed":
                    continue
                expected_site = (
                    None
                    if condition == "clean"
                    else json.loads(json.dumps(asdict_site(prepared["masked"], positions)))
                )
                if (
                    row["cell_key"] != [*key, condition]
                    or row["site"] != expected_site
                    or row["true_labels"] != entry["labels"]
                    or row["input_state_sha256"] != sha256_file(state_file)
                ):
                    raise ValueError("condition scope/input lineage differs")
                norm = 0.0
                if condition in ("native", "native_copy") or "_k" in condition:
                    artifact = folder / "edits" / (stable_hash(row["cell_key"]) + ".pt")
                    app = row["application"]
                    values = load_artifact(artifact)["applied_rows"]
                    if sha256_file(artifact) != app["artifact_sha256"]:
                        raise ValueError("saved actual applied edit changed")
                    if condition == "native_copy":
                        if not torch.equal(values, base[positions]):
                            raise ValueError("identity copy differs")
                    else:
                        if condition == "native":
                            edit = delta
                        else:
                            method, k_text = condition.rsplit("_k", 1)
                            payload = (
                                project(delta, random, 25)
                                if method == "random"
                                else payloads[method, int(k_text)]
                            )
                            edit = reconstruct(payload)
                        replayed, check = replay_bf16(
                            base, positions, edit, values, app["scale"], app["norm_target"]
                        )
                        close({k: app[k] for k in check}, check)
                        if "_k" in condition:
                            close(app["norm_target"], norm_target)
                            close(
                                {
                                    k: app[k]
                                    for k in applied_quality(delta, replayed, base, positions)
                                },
                                applied_quality(delta, replayed, base, positions),
                            )
                        norm = check["applied_bf16_edit_norm"]
                        if row["status"] == "unavailable":
                            if check["norm_match_valid"]:
                                raise ValueError("feasible norm match mislabeled unavailable")
                            continue
                        if not check["norm_match_valid"]:
                            raise ValueError("unmatched edit was measured")
                    edits += 1
                if row["status"] != "completed":
                    raise ValueError("unknown execution status")
                generation = row["generation"]
                text = processor.tokenizer.decode(
                    generation["generated_token_ids"], skip_special_tokens=True
                )
                labels, valid, error = parse_prediction(text)
                if (text, labels, valid, error) != (
                    generation["generated_text"],
                    generation["predicted_labels"],
                    generation["parse_success"],
                    generation["parse_error"],
                ):
                    raise ValueError("generation token/JSON replay differs")
                condition_prepared = prepared["clean" if condition == "clean" else "masked"]
                if row["prepared_input_sha256"] != prepared_input_hash(condition_prepared):
                    raise ValueError("condition input hash differs")
                from .scaled_run import candidates

                for name, answer in candidates(entry["labels"], entry["focal_class"]).items():
                    score = row["scores"][name]
                    if (
                        score["text"] != answer
                        or score["token_ids"]
                        != processor.tokenizer.encode(answer, add_special_tokens=False)
                        or len(score["token_ids"]) != len(score["token_log_likelihoods"])
                        or not all(math.isfinite(x) for x in score["token_log_likelihoods"])
                        or abs(
                            float(
                                torch.tensor(
                                    score["token_log_likelihoods"], dtype=torch.float32
                                ).sum()
                            )
                            - score["log_likelihood"]
                        )
                        > 1e-5
                    ):
                        raise ValueError("likelihood accounting differs")
                close(
                    row["margin"],
                    row["scores"]["with_lamp"]["log_likelihood"]
                    - row["scores"]["without_lamp"]["log_likelihood"],
                )
                if condition != "clean":
                    calls += traces(row, norm)
                if condition in ("sham", "zero", "native_copy"):
                    baseline = lookup[*key, "masked"]
                    parity_check(baseline, row, 1e-5)
                    if condition == "sham" and stage == "evaluation":
                        if row.get("physical_assessment") is not False or row[
                            "reused_record_sha256"
                        ] != sha256_file(
                            folder / "cells" / (stable_hash(baseline["cell_key"]) + ".json")
                        ):
                            raise ValueError("sham alias provenance differs")
            if stage == "pilot":
                logits = load_artifact(folder / "final-logits" / (stable_hash(key) + ".pt"))
                if float((logits["reference"] - logits["changed"]).abs().max()) > 1e-5:
                    raise ValueError("final block copy numerical replay differs")
            pairs += 1
    return {
        "independent_replay_passed": True,
        "stage": stage,
        "pairs_checked": pairs,
        "planned_photos": len(cohorts[stage]),
        "component_payloads_checked": component_count,
        "actual_edits_checked": edits,
        "protected_hook_calls_checked": calls,
        "exhaustive_greedy_sequences_checked": greedy,
        "greedy_coverage": (
            "first cohort photo per focal class, first prompt, OMP/OLS K25; all atoms/steps"
        ),
        "all_other_components": (
            "all signed coefficients/geometry replayed; greedy selection spot-audited"
        ),
        "missing_cells": len(planned - set(lookup)),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "no_model_inference": True,
        "test_data_accessed": False,
        "limitation": (
            "saved native states/log-likelihoods are not new CPU model forward computations"
        ),
    }


def asdict_site(prepared: Any, positions: list[int]) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(region_site(prepared, positions))


def photo_values(
    rows: list[dict[str, Any]], field: str, *, required_prompts: int = 2
) -> dict[str, float]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["base_image_id"]].append(row)
    return {
        identity: mean(float(r[field]) for r in group)
        for identity, group in groups.items()
        if len(group) == required_prompts and all(r.get(field) is not None for r in group)
    }


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"photos": 0, "quantiles_0_25_50_75_100": None}
    v = torch.tensor(values, dtype=torch.float64)
    return {
        "photos": len(values),
        "quantiles_0_25_50_75_100": torch.quantile(
            v, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
        ).tolist(),
    }


def support_stability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    within: list[float] = []
    between: list[float] = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            left, right = set(a["support_indices"]), set(b["support_indices"])
            value = len(left & right) / len(left | right) if left | right else 1.0
            (within if a["base_image_id"] == b["base_image_id"] else between).append(value)
    return {
        "within_photo_prompt_jaccard": mean(within) if within else None,
        "between_photo_jaccard": mean(between) if between else None,
        "interpretation": "descriptive dependent pair comparisons, not independent samples",
    }


def aggregate(run: Path, *, stage: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cohort = json.loads((run / "prepared/cohorts.json").read_text())[stage]
    folder = run / stage
    rows = [json.loads(p.read_text()) for p in (folder / "cells").glob("*.json")]
    lookup = {tuple(r["cell_key"]): r for r in rows}
    geometries = []
    for p in (folder / "components").glob("*.pt"):
        v = load_artifact(p)
        geometries.append(
            {k: v[k] for k in ("base_image_id", "prompt_id", "method", "k", "focal_class")}
            | v["quality"]
            | v["unscaled_bf16_quality"]
            | v["support_geometry"]
            | {"support_indices": v["indices"]}
        )
    geometry_summary = []
    for method in METHODS:
        for k in BUDGETS:
            selected = [r for r in geometries if r["method"] == method and r["k"] == k]
            geometry_summary.append(
                {
                    "method": method,
                    "k": k,
                    "planned_photos": len(cohort),
                    "metrics": {
                        field: interval(list(photo_values(selected, field).values()))
                        for field in (
                            "relative_error",
                            "cosine",
                            "retained_energy",
                            "applied_relative_error",
                            "effective_span_rank",
                            "coefficient_slots",
                            "condition_number",
                            "reconstruction_rank",
                            "applied_matrix_rank",
                            "applied_cosine",
                            "applied_retained_energy",
                            "coefficient_fraction",
                            "maximum_atom_coherence",
                            "mean_svd25_atom_alignment",
                        )
                    },
                    "error_distribution": distribution(
                        list(photo_values(selected, "relative_error").values())
                    ),
                    "by_class": {
                        label: interval(
                            list(
                                photo_values(
                                    [r for r in selected if r["focal_class"] == label],
                                    "relative_error",
                                ).values()
                            )
                        )
                        for label in ("lamp broken", "dent", "scratch")
                    },
                    "by_prompt": {
                        prompt: interval(
                            list(
                                photo_values(
                                    [r for r in selected if r["prompt_id"] == prompt],
                                    "relative_error",
                                    required_prompts=1,
                                ).values()
                            )
                        )
                        for prompt in PROMPTS
                    },
                    "support_stability": support_stability(selected),
                }
            )
    primary = paired_interval(
        photo_values(
            [r for r in geometries if r["method"] == "jspace_omp" and r["k"] == 25],
            "relative_error",
        ),
        photo_values(
            [r for r in geometries if r["method"] == "jspace_ols" and r["k"] == 25],
            "relative_error",
        ),
        len(cohort),
    )
    primary["positive_means"] = "OLS lower unscaled relative error than original OMP"
    primary["scientific_status"] = "engineering only" if stage == "pilot" else "exploratory"
    behavior_rows = []
    conditional: dict[str, set[str]] = defaultdict(set)
    for entry in cohort:
        for prompt in PROMPTS:
            clean = lookup.get((entry["base_image_id"], prompt, "clean"), {})
            masked = lookup.get((entry["base_image_id"], prompt, "masked"), {})
            cg, mg = clean.get("generation", {}), masked.get("generation", {})
            focal = entry["focal_class"]
            eligible = bool(
                cg.get("parse_success")
                and mg.get("parse_success")
                and focal in cg.get("predicted_labels", [])
                and focal not in mg.get("predicted_labels", [])
            )
            if eligible:
                conditional[focal].add(entry["base_image_id"])
            for condition in CONDITIONS:
                row = lookup.get((entry["base_image_id"], prompt, condition), {})
                g = row.get("generation", {})
                ok = bool(row.get("status") == "completed" and g.get("parse_success"))
                pred = set(g.get("predicted_labels", [])) if ok else set()
                correct_clean = set(cg.get("predicted_labels", [])) & set(entry["labels"]) - {focal}
                behavior_rows.append(
                    {
                        "base_image_id": entry["base_image_id"],
                        "prompt_id": prompt,
                        "focal_class": focal,
                        "condition": condition,
                        "status": row.get("status", "missing"),
                        "target_report": int(ok and focal in pred),
                        "lamp_annotation_negative_report": int(ok and "lamp broken" in pred)
                        if "lamp broken" not in entry["labels"]
                        else None,
                        "invalid_or_missing": int(not ok),
                        "conditional_eligible": eligible,
                        "initially_omitted": bool(
                            cg.get("parse_success") and focal not in cg.get("predicted_labels", [])
                        ),
                        "annotation_exact": int(ok and pred == set(entry["labels"])),
                        "clean_agreement": int(
                            bool(
                                ok
                                and cg.get("parse_success")
                                and pred == set(cg.get("predicted_labels", []))
                            )
                        ),
                        "non_target_lost": len(correct_clean - pred)
                        if ok and cg.get("parse_success")
                        else None,
                        "non_target_added": len(pred - set(entry["labels"]) - {focal})
                        if ok
                        else None,
                        "margin": row.get("margin"),
                        "applied_norm": row.get("application", {}).get("applied_bf16_edit_norm"),
                    }
                )
    behavior = []
    for condition in CONDITIONS:
        selected = [r for r in behavior_rows if r["condition"] == condition]
        values = photo_values(selected, "target_report")
        both = sum(v == 1 for v in values.values())
        conditional_rows = [r for r in selected if r["conditional_eligible"]]
        groups: dict[str, list[float]] = defaultdict(list)
        for r in conditional_rows:
            groups[r["base_image_id"]].append(r["target_report"])
        behavior.append(
            {
                "condition": condition,
                "planned_photos": len(cohort),
                "statuses": dict(Counter(r["status"] for r in selected)),
                "both_prompt_reports": both,
                "both_prompt_wilson95": wilson(both, len(cohort)),
                "metrics": {
                    field: interval(list(photo_values(selected, field).values()))
                    for field in (
                        "target_report",
                        "annotation_exact",
                        "clean_agreement",
                        "invalid_or_missing",
                        "non_target_lost",
                        "non_target_added",
                        "margin",
                        "applied_norm",
                    )
                },
                "conditional_restoration": interval([mean(v) for v in groups.values()]),
                "conditional_eligible_pairs": len(conditional_rows),
                "by_class": {
                    label: {
                        "planned_photos": sum(e["focal_class"] == label for e in cohort),
                        "metrics": {
                            field: interval(
                                list(
                                    photo_values(
                                        [r for r in selected if r["focal_class"] == label], field
                                    ).values()
                                )
                            )
                            for field in (
                                "target_report",
                                "annotation_exact",
                                "non_target_lost",
                                "lamp_annotation_negative_report",
                                "margin",
                            )
                        },
                    }
                    for label in ("lamp broken", "dent", "scratch")
                },
            }
        )
    paired_behavior = paired_interval(
        photo_values(
            [r for r in behavior_rows if r["condition"] == "jspace_ols_k25"], "target_report"
        ),
        photo_values(
            [r for r in behavior_rows if r["condition"] == "jspace_omp_k25"], "target_report"
        ),
        len(cohort),
    )
    result = {
        "stage": stage,
        "planned_photos": len(cohort),
        "planned_prompt_pairs": len(cohort) * 2,
        "recorded_cells": len(rows),
        "expected_logical_cells": len(cohort) * (13 if stage == "pilot" else 11) * 2,
        "class_counts": dict(Counter(e["focal_class"] for e in cohort)),
        "multilabel_counts": dict(Counter(str(len(e["labels"])) for e in cohort)),
        "conditional_eligible_photos_by_class": {
            label: len(ids) for label, ids in conditional.items()
        },
        "initially_omitted_photo_counts": dict(
            Counter(
                label
                for label in ("lamp broken", "dent", "scratch")
                for _ in {
                    r["base_image_id"]
                    for r in behavior_rows
                    if r["condition"] == "clean"
                    and r["focal_class"] == label
                    and r["initially_omitted"]
                }
            )
        ),
        "lamp_annotation_negative_photos": sum("lamp broken" not in e["labels"] for e in cohort),
        "primary": primary,
        "geometry": geometry_summary,
        "behavior": behavior,
        "secondary_paired_target_reporting_ols_minus_omp25": paired_behavior,
        "uncertainty_unit": (
            "photo, prompts averaged within photo; 2000 seeded paired photo bootstrap"
        ),
        "missing_policy": (
            "all planned cells retained; failed/invalid/unavailable/missing do not count as reports"
        ),
        "continuous_missing_policy": (
            "explicit available complete-photo descriptions; full primary "
            "estimate null if any photo missing"
        ),
        "multiple_comparisons": (
            "one primary geometry contrast; every other comparison descriptive exploratory"
        ),
        "test_used": False,
        "new_jacobian_fit": False,
        "minimum_primary_coverage_met": primary["photos"] >= 180 if stage == "evaluation" else None,
        "minimum_conditional_lamp_coverage_met": len(conditional["lamp broken"]) >= 25,
        "timing": [
            {
                "focal_class": label,
                "pairs": len(values),
                "seconds_per_pair": distribution([r["core_seconds"] for r in values]),
                "peak_vram_bytes": max((r["peak_vram_bytes"] for r in values), default=0),
            }
            for label in ("lamp broken", "dent", "scratch")
            for values in [
                [
                    json.loads(p.read_text())
                    for p in (folder / "timing").glob("*.json")
                    if json.loads(p.read_text())["focal_class"] == label
                ]
            ]
        ],
        "interpretation": (
            "oracle annotation-localized restoration; not donor-independent "
            "steering or confirmed reasoning workspace"
        ),
    }
    # Private points remain local; only aggregate distributions are rendered.
    return result, geometries + [{**r, "type": "behavior"} for r in behavior_rows]


def render(result: dict[str, Any], points: list[dict[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geometry = [r for r in points if r.get("type") != "behavior"]
    behavior = [r for r in points if r.get("type") == "behavior"]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
    for method in METHODS:
        data = [r for r in result["geometry"] if r["method"] == method]
        axes[0, 0].plot(
            [r["k"] for r in data],
            [r["metrics"]["relative_error"]["mean"] for r in data],
            "o-",
            label=method,
        )
    axes[0, 0].set(
        title="Unscaled reconstruction", xlabel="K", ylabel="Photo mean relative L2 error"
    )
    axes[0, 0].legend(fontsize=7)
    labels = [m for m in METHODS]
    errors = [
        list(
            photo_values(
                [r for r in geometry if r["method"] == m and r["k"] == 25], "relative_error"
            ).values()
        )
        for m in labels
    ]
    if all(errors):
        axes[0, 1].boxplot(errors, tick_labels=labels, showfliers=True)
    axes[0, 1].set(title="K25 J-Space vs transfer SVD", ylabel="Per-photo error")
    for method in ("jspace_omp", "jspace_ols"):
        values = [
            next(r for r in result["behavior"] if r["condition"] == f"{method}_k{k}")
            for k in BUDGETS
        ]
        axes[0, 2].plot(
            BUDGETS, [r["metrics"]["target_report"]["mean"] for r in values], "o-", label=method
        )
    axes[0, 2].set(
        title="Actual generated focal reports", xlabel="K", ylabel="Photo mean report fraction"
    )
    axes[0, 2].legend(fontsize=7)
    for method in ("jspace_omp", "jspace_ols"):
        geom = photo_values(
            [r for r in geometry if r["method"] == method and r["k"] == 25], "relative_error"
        )
        reports = photo_values(
            [r for r in behavior if r["condition"] == method + "_k25"], "target_report"
        )
        baseline_reports = photo_values(
            [r for r in behavior if r["condition"] == "masked"], "target_report"
        )
        ids = sorted(set(geom) & set(reports))
        axes[0, 3].scatter(
            [geom[i] for i in ids],
            [reports[i] - baseline_reports.get(i, 0) for i in ids],
            alpha=0.3,
            s=12,
            label=method,
        )
    axes[0, 3].set(
        title="Geometry vs generated behavior", xlabel="K25 error", ylabel="Report change vs masked"
    )
    for method, values in zip(labels, errors, strict=True):
        if values:
            axes[1, 0].hist(values, bins=15, histtype="step", label=method)
    axes[1, 0].set(
        title="Independent-photo error distributions", xlabel="K25 error", ylabel="Photos"
    )
    for label in ("lamp broken", "dent", "scratch"):
        v = [
            r
            for r in geometry
            if r["method"] == "jspace_ols" and r["k"] == 25 and r["focal_class"] == label
        ]
        means = [
            mean([r["relative_error"] for r in v if r["prompt_id"] == p])
            if any(r["prompt_id"] == p for r in v)
            else float("nan")
            for p in PROMPTS
        ]
        axes[1, 1].plot(range(2), means, "o-", label=label)
    axes[1, 1].set(
        title="Class / prompt sensitivity (OLS25)",
        xticks=range(2),
        xticklabels=list(PROMPTS),
        ylabel="Relative error",
    )
    axes[1, 1].legend(fontsize=7)
    supports = [r for r in geometry if r["method"] == "jspace_ols" and r["k"] == 25]
    axes[1, 2].scatter(
        [r["maximum_atom_coherence"] for r in supports],
        [r["relative_error"] for r in supports],
        alpha=0.3,
        s=8,
    )
    axes[1, 2].set(
        title="Support conditioning (paired prompts)",
        xlabel="Maximum atom coherence",
        ylabel="Error",
    )
    for row in result["behavior"]:
        x = row["metrics"]["non_target_lost"]["mean"]
        y = row["metrics"]["target_report"]["mean"]
        if x is not None and y is not None:
            axes[1, 3].scatter(x, y)
            axes[1, 3].annotate(row["condition"], (x, y), fontsize=6)
    axes[1, 3].set(
        title="Reporting vs collateral label loss",
        xlabel="Previously correct non-target labels lost",
        ylabel="Focal report fraction",
    )
    fig.suptitle(
        f"A8 {result['stage']} — planned N={result['planned_photos']} photos; "
        "source: saved components/cells\n"
        "Geometry unscaled; behavior actual BF16 norm matched to SVD25; "
        "unavailable/invalid count as no report"
    )
    for ax in axes.flat:
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
    fig.savefig(output / "study.png", dpi=160)
    fig.savefig(output / "study.svg")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "dataset-root", "materials", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "evaluation"), required=True)
    args = parser.parse_args()
    replay = audit(args.run, args.dataset_root, args.materials, stage=args.stage)
    result, points = aggregate(args.run, stage=args.stage)
    result["independent_audit"] = replay
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output / "aggregate.json", result)
    render(result, points, args.output)
    print(json.dumps({"audit": replay, "primary": result["primary"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
