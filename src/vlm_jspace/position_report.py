"""Independent remote A9 replay and aggregate-only reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict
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
from .jspace import build_token_dictionary
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .models.spatial import map_regions, region_site
from .position_prepare import remote_only, verify
from .position_study import CLASSES, CONDITIONS, METHODS, VARIANTS, position_sets
from .restoration_sites import parity_check
from .reusable_report import interval, traces
from .scaled_prepare import load_materials
from .scaled_report import audit_selection, close, distribution, photo_values
from .scaled_run import candidates
from .scaled_solvers import support_geometry
from .scaled_study import paired_interval


def dictionaries_and_fit_audit(
    run: Path, materials: Path, dataset: Path
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    basis, original, _ = load_materials(materials)
    dictionaries = {"ordinary": original["ordinary"], "original_jspace": original["jspace"]}
    readout = load_artifact(run / "readout.pt")
    original_ids = load_artifact(materials / "dictionaries/jspace.pt")["eligible_ids"]
    if not torch.equal(readout["eligible_ids"], original_ids):
        raise ValueError("A9 vocabulary IDs changed")
    ordinary = build_token_dictionary(
        readout["unembedding"], readout["gain"], original_ids, jacobian=None, device="cpu"
    )
    if not torch.allclose(ordinary, dictionaries["ordinary"], rtol=1e-5, atol=1e-5):
        raise ValueError("readout material differs from frozen ordinary dictionary")
    del ordinary
    contexts = json.loads((run / "prepared/cohorts.json").read_text())["fit"]
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision, local_files_only=True
    )
    processor: Any = load_qwen_processor(PINNED_QWEN_7B)
    prepared_contexts = []
    for entry in contexts:
        path = dataset / entry["relative_path"]
        if sha256_file(path) != entry["image_sha256"]:
            raise ValueError("fitting image bytes changed")
        with Image.open(path) as opened:
            prepared_contexts.append(
                prepare_qwen_input(
                    processor, config, PROMPTS[entry["prompt_id"]], image=opened.convert("RGB")
                )
            )
    chunks_checked = 0
    for variant in VARIANTS:
        expected = torch.zeros(3584, 3584, dtype=torch.float32)
        for index, prepared in enumerate(prepared_contexts):
            directory = run / "fit" / variant / str(index)
            probe = load_artifact(directory / "probe.pt")
            from .models.restoration import prefix_token_groups

            sources, targets = position_sets(
                prepared.model_inputs["input_ids"].shape[1],
                list(prefix_token_groups(prepared)["image"]),
                variant,
            )
            expected_metadata = {
                "input_sha256": prepared_input_hash(prepared),
                "source_positions": sources,
                "target_positions": targets,
                "source_layer": 0,
                "target_layer": 27,
                "orientation": "target_by_source",
                "final_norm_in_jacobian": False,
                "source_reduction": "mean",
                "target_reduction": "sum",
                "variant": variant,
            }
            if any(probe["metadata"][k] != v for k, v in expected_metadata.items()):
                raise ValueError("fitting position sets or actual processor input differ")
            if not torch.allclose(probe["probe"][:4], probe["replay"], rtol=0, atol=1e-6):
                raise ValueError("deterministic gradient replay differs")
            if variant == "pooled_pooled" and not torch.allclose(
                probe["probe"][:4], probe["legacy"], rtol=0, atol=1e-6
            ):
                raise ValueError("reference position reduction differs")
            pieces = []
            for first in range(0, 3584, 64):
                value = load_artifact(directory / f"rows-{first:04d}.pt")
                info = value["metadata"]
                if any(info[k] != v for k, v in expected_metadata.items()):
                    raise ValueError("row chunk source/target position lineage differs")
                if (
                    info["dimensions"] != list(range(first, first + 64))
                    or info["variant"] != variant
                    or value["rows"].shape != (64, 3584)
                ):
                    raise ValueError("Jacobian chunk identity or shape differs")
                close(info["input_sha256"], probe["metadata"]["input_sha256"])
                if not torch.isfinite(value["rows"]).all():
                    raise ValueError("nonfinite Jacobian chunk")
                pieces.append(value["rows"])
                chunks_checked += 1
            matrix = torch.cat(pieces)
            if not torch.equal(
                matrix, load_artifact(directory / "matrix.pt")["matrix"]
            ) or not torch.allclose(matrix[:64], probe["probe"], rtol=0, atol=1e-6):
                raise ValueError("completed matrix and saved chunks differ")
            expected += matrix / 6
        transport = load_artifact(run / "transports" / (variant + ".pt"))["matrix"]
        if not torch.equal(expected, transport):
            raise ValueError("six-context arithmetic mean differs")
        payload = load_artifact(run / "dictionaries" / (variant + ".pt"))
        if not torch.equal(payload["eligible_ids"], original_ids) or payload[
            "dictionary"
        ].shape != (151651, 3584):
            raise ValueError("position dictionary shape or eligibility differs")
        rebuilt = build_token_dictionary(
            readout["unembedding"], readout["gain"], original_ids, jacobian=transport, device="cpu"
        )
        if not torch.allclose(payload["dictionary"], rebuilt, rtol=1e-5, atol=1e-5):
            raise ValueError("all-atom position dictionary replay differs")
        dictionaries[variant] = payload["dictionary"]
        del rebuilt
    return (
        basis,
        dictionaries,
        {
            "context_matrices_checked": 24,
            "row_chunks_checked": chunks_checked,
            "complete_dictionaries_checked": 4,
            "all_vocabulary_atoms_checked": True,
            "fresh_cpu_gradient_computation": False,
        },
    )


def audit(run: Path, dataset: Path, materials: Path, *, stage: str = "all") -> dict[str, Any]:
    remote_only()
    torch.set_num_threads(4)
    protocol = json.loads((run / "protocol.json").read_text())
    if (
        protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
        or protocol["code"]["git_dirty"]
    ):
        raise ValueError("A9 source/prompt/decoding protocol differs")
    repo = Path(__file__).resolve().parents[2]
    producer = protocol["code"]["git_commit"]
    names = (
        subprocess.check_output(
            ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", producer, "src/vlm_jspace"]
        )
        .decode()
        .splitlines()
    )
    modules = {p.removeprefix("src/vlm_jspace/") for p in names if p.endswith(".py")}
    if modules != set(protocol["source_modules"]):
        raise ValueError("producer module inventory differs")
    for name, expected in protocol["source_modules"].items():
        raw = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{producer}:src/vlm_jspace/{name}"]
        )
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("producer source hash differs")
    cohort = verify(run / "prepared", run / "prepared/config.json", materials)
    if sha256_file(run / "prepared/manifest.json") != protocol["prepared_manifest_sha256"]:
        raise ValueError("prepared manifest lineage differs")
    basis, dictionaries, fit_audit = dictionaries_and_fit_audit(run, materials, dataset)
    random = load_artifact(run / "prepared/random-basis.pt")["vectors"]
    split = load_cardd_split(dataset, "train")
    lineage = json.loads((run / "prepared/lineage.json").read_text())
    if split.annotation_sha256 != lineage["train_annotation_sha256"]:
        raise ValueError("TRAIN annotation bytes differ")
    annotations = {a.identity: a for a in split.images}
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision, local_files_only=True
    )
    processor: Any = load_qwen_processor(PINNED_QWEN_7B)
    stages = ["pilot"] if stage == "pilot" else ["pilot", "geometry", "behavior"]
    component_count = edits = pairs = greedy = hook_calls = 0
    statuses: Counter[str] = Counter()
    for current in stages:
        directory = run / current
        rows = [json.loads(p.read_text()) for p in (directory / "cells").glob("*.json")]
        lookup = {tuple(r["cell_key"]): r for r in rows}
        conditions = (
            (*CONDITIONS, "zero", "native_copy")
            if current == "pilot"
            else CONDITIONS
            if current == "behavior"
            else ()
        )
        expected_keys = {
            (e["base_image_id"], p, c) for e in cohort[current] for p in PROMPTS for c in conditions
        }
        if len(lookup) != len(rows) or set(lookup) != expected_keys:
            raise ValueError("missing, duplicate or unplanned A9 assessment cells")
        statuses.update(r["status"] for r in rows)
        if any(r["status"] not in ("completed", "unavailable") for r in rows):
            raise ValueError("failed or unknown scientific assessment")
        greedy_photos = (
            {
                next(e["base_image_id"] for e in cohort[current] if e["focal_class"] == label)
                for label in CLASSES
            }
            if current in ("pilot", "geometry")
            else set()
        )
        for entry in cohort[current]:
            identity = entry["base_image_id"]
            annotation = annotations[identity]
            photo = dataset / annotation.relative_path
            if (
                sha256_file(photo) != entry["image_sha256"]
                or list(annotation.labels) != entry["labels"]
            ):
                raise ValueError("photo bytes or annotation differ")
            with Image.open(photo) as opened:
                image = opened.convert("RGB")
            target, damage, _ = annotation_masks(annotation, entry["focal_class"])
            prefix = stable_hash(identity)
            for suffix, expected in [("target", target), ("damage", damage)]:
                with Image.open(run / "prepared/masks" / (prefix + "-" + suffix + ".png")) as saved:
                    if saved.convert("L").tobytes() != expected.tobytes():
                        raise ValueError("exact saved polygon raster differs")
            masked_image = Image.composite(
                Image.new("RGB", image.size, (128, 128, 128)), image, target
            )
            for prompt in PROMPTS:
                key = [identity, prompt]
                pair = json.loads((directory / "pairs" / (stable_hash(key) + ".json")).read_text())
                prepared = {
                    n: prepare_qwen_input(processor, config, PROMPTS[prompt], image=im)
                    for n, im in [("clean", image), ("masked", masked_image)]
                }
                mapping = map_regions(
                    processor, prepared["clean"], image, target, damage, identity=identity, seed=17
                )
                if mapping != pair["mapping"] or any(
                    prepared_input_hash(v) != pair[n + "_input_sha256"] for n, v in prepared.items()
                ):
                    raise ValueError("actual processor tensor hashes or token maps differ")
                state_path = directory / "states" / (stable_hash(key) + ".pt")
                if sha256_file(state_path) != pair["state_sha256"]:
                    raise ValueError("native state artifact changed")
                states = load_artifact(state_path)
                base, native = states["masked"], states["clean"]
                length = prepared["masked"].model_inputs["input_ids"].shape[1]
                if any(
                    t.dtype != torch.bfloat16
                    or t.shape != (length, 3584)
                    or not torch.isfinite(t).all()
                    for t in states.values()
                ):
                    raise ValueError("native state geometry differs")
                positions = mapping["positions"]["lamp_region"]
                delta = native[positions].double() - base[positions].double()
                payloads = {}
                for method in METHODS:
                    value = load_artifact(
                        directory / "components" / (stable_hash([*key, method, 25]) + ".pt")
                    )
                    dictionary = basis if method == "svd" else dictionaries[method]
                    vectors = dictionary[value["indices"]].double()
                    if (
                        value["cell_key"] != [*key, method, 25]
                        or len(set(value["indices"])) != len(value["indices"])
                        or len(value["indices"]) > 25
                    ):
                        raise ValueError("component identity or support changed")
                    if method == "svd" and value["indices"] != list(range(25)):
                        raise ValueError("anchored SVD support changed")
                    expected_coefficients = (
                        delta @ vectors.T
                        if method == "svd"
                        else torch.linalg.lstsq(
                            vectors.T, delta.T, rcond=1e-6, driver="gelsd"
                        ).solution.T
                    )
                    if not torch.allclose(
                        value["coefficients"], expected_coefficients, rtol=1e-5, atol=1e-5
                    ):
                        raise ValueError("signed component coefficient replay differs")
                    payload = {**value, "vectors": vectors}
                    edit = reconstruct(payload)
                    close(value["quality"], metrics(delta, edit, vectors, expected_coefficients))
                    close(value["support_geometry"], support_geometry(payload, basis))
                    source = base.clone()
                    source[positions] = (base[positions].double() + edit).to(torch.bfloat16)
                    close(
                        value["unscaled_bf16_quality"],
                        applied_quality(delta, source, base, positions),
                    )
                    if (
                        identity in greedy_photos
                        and prompt == next(iter(PROMPTS))
                        and method not in ("svd", "ordinary")
                    ):
                        audit_selection(delta, dictionary, value, ols=True)
                        greedy += 1
                    payloads[method] = payload
                    component_count += 1
                natural = (base[positions].double() + reconstruct(payloads["svd"])).to(
                    torch.bfloat16
                )
                norm_target = float((natural.double() - base[positions].double()).norm())
                for condition in conditions:
                    row = lookup[identity, prompt, condition]
                    expected_site = (
                        None
                        if condition == "clean"
                        else json.loads(
                            json.dumps(asdict(region_site(prepared["masked"], positions)))
                        )
                    )
                    if (
                        row["site"] != expected_site
                        or row["input_state_sha256"] != sha256_file(state_path)
                        or row["true_labels"] != entry["labels"]
                    ):
                        raise ValueError("assessment scope or source lineage changed")
                    norm = 0.0
                    if condition in ("native", "native_copy") or condition.endswith("_k25"):
                        artifact = directory / "edits" / (stable_hash(row["cell_key"]) + ".pt")
                        app = row["application"]
                        if sha256_file(artifact) != app["artifact_sha256"]:
                            raise ValueError("actual applied edit artifact changed")
                        values = load_artifact(artifact)["applied_rows"]
                        if condition == "native_copy":
                            if not torch.equal(values, base[positions]):
                                raise ValueError("identity native copy changed")
                        else:
                            if condition == "native":
                                edit = delta
                            else:
                                method = condition.removesuffix("_k25")
                                payload = (
                                    project(delta, random, 25)
                                    if method == "random"
                                    else payloads[method]
                                )
                                edit = reconstruct(payload)
                            replayed, check = replay_bf16(
                                base, positions, edit, values, app["scale"], app["norm_target"]
                            )
                            close({k: app[k] for k in check}, check)
                            if condition.endswith("_k25"):
                                close(app["norm_target"], norm_target)
                                close(
                                    {
                                        k: app[k]
                                        for k in applied_quality(delta, replayed, base, positions)
                                    },
                                    applied_quality(delta, replayed, base, positions),
                                )
                            if row["status"] == "unavailable":
                                if check["norm_match_valid"]:
                                    raise ValueError("feasible norm match labeled unavailable")
                                continue
                            if not check["norm_match_valid"]:
                                raise ValueError("unmatched edit was assessed")
                            norm = check["applied_bf16_edit_norm"]
                        edits += 1
                    if row["status"] != "completed":
                        raise ValueError("unknown unavailable condition")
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
                        raise ValueError("saved generation tokens/JSON differ")
                    actual = prepared["clean" if condition == "clean" else "masked"]
                    if prepared_input_hash(actual) != row["prepared_input_sha256"]:
                        raise ValueError("assessment input hash differs")
                    for name, answer in candidates(entry["labels"], entry["focal_class"]).items():
                        score = row["scores"][name]
                        if (
                            score["text"] != answer
                            or score["token_ids"]
                            != processor.tokenizer.encode(answer, add_special_tokens=False)
                            or len(score["token_ids"]) != len(score["token_log_likelihoods"])
                            or not all(math.isfinite(v) for v in score["token_log_likelihoods"])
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
                            raise ValueError("complete-answer likelihood accounting differs")
                    close(
                        row["margin"],
                        row["scores"]["with_lamp"]["log_likelihood"]
                        - row["scores"]["without_lamp"]["log_likelihood"],
                    )
                    if condition != "clean":
                        hook_calls += traces(row, norm)
                    if condition in ("sham", "zero", "native_copy"):
                        baseline = lookup[identity, prompt, "masked"]
                        parity_check(baseline, row, 1e-5)
                        if current != "pilot" and (
                            row["physical_assessment"] is not False
                            or row["reused_record_sha256"]
                            != sha256_file(
                                directory / "cells" / (stable_hash(baseline["cell_key"]) + ".json")
                            )
                        ):
                            raise ValueError("sham alias provenance differs")
                if current == "pilot":
                    logits = load_artifact(directory / "final-logits" / (stable_hash(key) + ".pt"))
                    if float((logits["reference"] - logits["changed"]).abs().max()) > 1e-5:
                        raise ValueError("final block copy numerical replay failed")
                pairs += 1
    return {
        "independent_replay_passed": True,
        "stage": stage,
        "prompt_pairs_checked": pairs,
        "component_payloads_checked": component_count,
        "actual_edits_checked": edits,
        "protected_hook_calls_checked": hook_calls,
        "exhaustive_greedy_sequences_checked": greedy,
        "greedy_coverage": (
            "first cohort photo/class, first prompt, five J dictionaries; pilot and geometry"
        ),
        "statuses": dict(statuses),
        "fit": fit_audit,
        "test_data_accessed": False,
        "limitation": (
            "Saved native states and likelihoods are replayed without a fresh CPU "
            "neural-network forward or gradient computation."
        ),
    }


def aggregate(run: Path) -> dict[str, Any]:
    cohorts = json.loads((run / "prepared/cohorts.json").read_text())
    geometry = []
    for path in (run / "geometry/components").glob("*.pt"):
        v = load_artifact(path)
        geometry.append(
            {k: v[k] for k in ["base_image_id", "prompt_id", "method", "focal_class"]}
            | v["quality"]
            | v["support_geometry"]
        )
    description: list[dict[str, Any]] = []
    for method in METHODS:
        rows = [r for r in geometry if r["method"] == method]
        description.append(
            {
                "method": method,
                "relative_error": interval(list(photo_values(rows, "relative_error").values())),
                "retained_energy": interval(list(photo_values(rows, "retained_energy").values())),
                "conditioning": {
                    field: interval(list(photo_values(rows, field).values()))
                    for field in [
                        "condition_number",
                        "maximum_atom_coherence",
                        "mean_svd25_atom_alignment",
                    ]
                },
                "by_class": {
                    label: {
                        field: {
                            **interval(
                                list(
                                    photo_values(
                                        [r for r in rows if r["focal_class"] == label], field
                                    ).values()
                                )
                            ),
                            **distribution(
                                list(
                                    photo_values(
                                        [r for r in rows if r["focal_class"] == label], field
                                    ).values()
                                )
                            ),
                        }
                        for field in ("relative_error", "retained_energy")
                    }
                    for label in CLASSES
                },
            }
        )
    primary = paired_interval(
        photo_values([r for r in geometry if r["method"] == "pooled_pooled"], "relative_error"),
        photo_values([r for r in geometry if r["method"] == "image_prediction"], "relative_error"),
        200,
    )
    retained = next(r["retained_energy"] for r in description if r["method"] == "image_prediction")
    contrasts = [
        ("source_effect_pooled_target", "pooled_pooled", "image_pooled"),
        ("source_effect_prediction_target", "pooled_prediction", "image_prediction"),
        ("target_effect_pooled_source", "pooled_pooled", "pooled_prediction"),
        ("target_effect_image_source", "image_pooled", "image_prediction"),
        *((method + "_minus_svd", method, "svd") for method in METHODS if method != "svd"),
    ]
    secondary = {
        name: paired_interval(
            photo_values([r for r in geometry if r["method"] == left], "relative_error"),
            photo_values([r for r in geometry if r["method"] == right], "relative_error"),
            200,
        )
        for name, left, right in contrasts
    }
    success = bool(
        primary["photos"] == 200
        and primary["ci95"]
        and primary["ci95"][0] > 0
        and retained["photos"] == 200
        and retained["mean"] is not None
        and retained["mean"] >= 0.2
    )
    rows = [json.loads(p.read_text()) for p in (run / "behavior/cells").glob("*.json")]
    lookup = {tuple(r["cell_key"]): r for r in rows}
    behavior = []
    eligible_photos: dict[str, set[str]] = defaultdict(set)
    points = []
    for entry in cohorts["behavior"]:
        identity, focal = entry["base_image_id"], entry["focal_class"]
        for prompt in PROMPTS:
            clean = lookup.get((identity, prompt, "clean"), {}).get("generation", {})
            masked = lookup.get((identity, prompt, "masked"), {}).get("generation", {})
            eligible = bool(
                clean.get("parse_success")
                and masked.get("parse_success")
                and focal in clean.get("predicted_labels", [])
                and focal not in masked.get("predicted_labels", [])
            )
            if eligible:
                eligible_photos[focal].add(identity)
            for condition in CONDITIONS:
                row = lookup.get((identity, prompt, condition), {})
                generation = row.get("generation", {})
                valid = bool(row.get("status") == "completed" and generation.get("parse_success"))
                predictions = set(generation.get("predicted_labels", [])) if valid else set()
                correct = (set(clean.get("predicted_labels", [])) & set(entry["labels"])) - {focal}
                points.append(
                    {
                        "base_image_id": identity,
                        "prompt_id": prompt,
                        "focal_class": focal,
                        "condition": condition,
                        "status": row.get("status", "missing"),
                        "report": int(valid and focal in predictions),
                        "eligible": eligible,
                        "invalid_or_missing": int(not valid),
                        "non_target_lost": len(correct - predictions) if valid else None,
                        "unannotated_non_target": len(predictions - set(entry["labels"]) - {focal})
                        if valid
                        else None,
                        "annotation_exact": int(valid and predictions == set(entry["labels"])),
                    }
                )
    for condition in CONDITIONS:
        selected = [p for p in points if p["condition"] == condition]
        groups: dict[str, list[float]] = defaultdict(list)
        for p in selected:
            if p["eligible"]:
                groups[p["base_image_id"]].append(p["report"])
        behavior.append(
            {
                "condition": condition,
                "planned_photos": 60,
                "statuses": dict(Counter(p["status"] for p in selected)),
                "metrics": {
                    field: interval(list(photo_values(selected, field).values()))
                    for field in [
                        "report",
                        "invalid_or_missing",
                        "non_target_lost",
                        "unannotated_non_target",
                        "annotation_exact",
                    ]
                },
                "eligible_pairs": sum(p["eligible"] for p in selected),
                "restored_pairs": sum(p["report"] for p in selected if p["eligible"]),
                "conditional_restoration": interval([mean(v) for v in groups.values()]),
                "by_class": {
                    label: {
                        "eligible_pairs": sum(
                            p["eligible"] for p in selected if p["focal_class"] == label
                        ),
                        "restored_pairs": sum(
                            p["report"]
                            for p in selected
                            if p["focal_class"] == label and p["eligible"]
                        ),
                        "focal_reporting": interval(
                            list(
                                photo_values(
                                    [p for p in selected if p["focal_class"] == label], "report"
                                ).values()
                            )
                        ),
                        "conditional_restoration": interval(
                            [
                                mean(
                                    [
                                        p["report"]
                                        for p in selected
                                        if p["base_image_id"] == identity and p["eligible"]
                                    ]
                                )
                                for identity in sorted(eligible_photos[label])
                            ]
                        ),
                        "eligible_photos": len(eligible_photos[label]),
                        "estimable": bool(eligible_photos[label]),
                    }
                    for label in CLASSES
                },
            }
        )
    return {
        "scientific_status": "exploratory A8 reuse; no independent final-test confirmation",
        "geometry_photos": 200,
        "behavior_photos": 60,
        "geometry": description,
        "primary": primary,
        "secondary_paired_error_differences": secondary,
        "primary_positive_means": (
            "image-source/prediction-target has lower error than balanced pooled estimator"
        ),
        "substantial_coverage_progress": success,
        "minimum_retained_energy": 0.2,
        "behavior": behavior,
        "eligible_photos_by_class": {label: len(eligible_photos[label]) for label in CLASSES},
        "recorded_behavior_cells": len(rows),
        "expected_behavior_logical_cells": 1440,
        "planned_behavior_physical_assessments": 1320,
        "completed_physical_behavior_assessments": sum(
            r["status"] == "completed" and r["physical_assessment"] for r in rows
        ),
        "test_split_used": False,
        "uncertainty": (
            "2000 seeded photo bootstrap; prompts averaged within photo; "
            "secondary comparisons descriptive"
        ),
        "missing_policy": (
            "missing/invalid/unavailable do not count as reports; "
            "primary full-cohort estimate null if incomplete"
        ),
        "interpretation": (
            "oracle annotation-localized restoration; no reusable steering "
            "or reasoning-workspace claim"
        ),
    }


def render(result: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    geometry = result["geometry"]
    labels = [r["method"] for r in geometry]
    axes[0, 0].bar(
        labels,
        [
            r["relative_error"]["mean"] if r["relative_error"]["mean"] is not None else float("nan")
            for r in geometry
        ],
    )
    axes[0, 0].set(title="K25 reconstruction: lower is better", ylabel="Photo mean relative error")
    axes[0, 1].bar(
        labels,
        [
            100
            * (
                r["retained_energy"]["mean"]
                if r["retained_energy"]["mean"] is not None
                else float("nan")
            )
            for r in geometry
        ],
    )
    axes[0, 1].axhline(20, color="black", linestyle="--", label="predeclared 20% threshold")
    axes[0, 1].set(title="Activation-change energy retained", ylabel="Photo mean percent")
    axes[0, 1].legend()
    behavioral = [
        r for r in result["behavior"] if r["condition"] not in ("clean", "masked", "sham")
    ]
    axes[1, 0].bar(
        [r["condition"] for r in behavioral],
        [r["conditional_restoration"]["mean"] or 0 for r in behavioral],
    )
    axes[1, 0].set(title="Generated conditional restoration", ylabel="Eligible-photo mean")
    for r in behavioral:
        x, y = r["metrics"]["non_target_lost"]["mean"], r["metrics"]["report"]["mean"]
        if x is not None and y is not None:
            axes[1, 1].scatter(x, y)
            axes[1, 1].annotate(r["condition"], (x, y), fontsize=7)
    axes[1, 1].set(
        title="Reporting and collateral label loss",
        xlabel="Correct non-target labels lost",
        ylabel="Focal report fraction",
    )
    for ax in axes.flat:
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
    figure.suptitle(
        "A9 exploratory position comparison: 200 geometry photos / 60 behavior photos\n"
        "Actual saved measurements; compact behavioral norms matched to frozen SVD25"
    )
    figure.savefig(output / "study.png", dpi=160)
    figure.savefig(output / "study.svg")
    plt.close(figure)


def main() -> int:
    remote_only()
    parser = argparse.ArgumentParser()
    for name in ["run", "dataset-root", "a6-run", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    replay = audit(args.run, args.dataset_root, args.a6_run)
    result = aggregate(args.run)
    result["independent_audit"] = replay
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output / "aggregate.json", result)
    render(result, args.output)
    summary = "# A9 — Position-aware J-Space coverage\n\n"
    summary += "Exploratory reuse of A8 data. The protected final test was not accessed.\n\n"
    summary += (
        f"Primary pooled-minus-image/prediction error difference: {result['primary']['mean']}; "
        f"95% photo-bootstrap interval {result['primary']['ci95']}.\n\n"
    )
    summary += (
        f"Predeclared substantial coverage progress: {result['substantial_coverage_progress']}.\n\n"
    )
    summary += "| Method | Relative error | Retained energy |\n|---|---:|---:|\n"
    for row in result["geometry"]:
        error = row["relative_error"]["mean"]
        energy = row["retained_energy"]["mean"]
        summary += f"| {row['method']} | {error} | {energy} |\n"
    summary += (
        "\n| Condition | Restored pairs | Eligible pairs | Eligible-photo mean |\n"
        "|---|---:|---:|---:|\n"
    )
    for row in result["behavior"]:
        summary += (
            f"| {row['condition']} | {row['restored_pairs']} | {row['eligible_pairs']} | "
            f"{row['conditional_restoration']['mean']} |\n"
        )
    summary += (
        f"\nEligible photos by class: {result['eligible_photos_by_class']}. "
        "Zero eligibility is not an estimate of zero recovery.\n"
    )
    summary += (
        "\nAll raw archives, tensors, generations, and scientific computation remain on Chameleon. "
        "Numerical replay is not a fresh CPU model forward pass.\n"
    )
    (args.output / "summary.md").write_text(summary)
    print(
        json.dumps(
            {
                "audit": replay,
                "primary": result["primary"],
                "substantial_coverage_progress": result["substantial_coverage_progress"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
