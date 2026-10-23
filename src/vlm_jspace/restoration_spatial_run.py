"""A5: preregistered spatial-origin subsets, one immutable native-BF16 queue."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import torch

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime
from .followup_regions import annotation_masks
from .models.restoration import RestorationSite, prefix_token_groups
from .models.spatial import (
    CONDITIONS,
    MATCHED,
    map_regions,
    matched_region_source,
    processor_contract,
    region_site,
    verify_vision_order,
)
from .restoration_early_run import freeze, screen_pair
from .restoration_scope_run import (
    assess_scope,
    measure_baseline,
    measure_pair,
)
from .restoration_scope_run import (
    engineering as broad_engineering,
)
from .restoration_sites import FOCAL, answer_candidates, logit_comparison, parity_check, prefill
from .restoration_sites_run import (
    CellStore,
    ExecutionBudget,
    _once,
    _pair,
    capture_pair,
    checkpoint_preflight,
    gpu_preflight,
)

STUDY = "experiment-a5-spatial-restoration-v1-h100"
A4_PRODUCER = "dd8724978d4f0cb5ab04707dab93cfec5d050f47"
A4_ARCHIVE = "6f2ece094e74209bc82d4817338759f5c8a31ff61ce1fc6951310cdcb729e60a"


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "schema_version": 1,
        "study": STUDY,
        "revision": REVISION,
        "seed": 17,
        "prompts": list(PROMPTS),
        "layer": 0,
        "conditions": list(CONDITIONS),
        "magnitude_matched_conditions": list(MATCHED),
        "overlap_threshold": 0.01,
        "cohort_images": 24,
        "max_screen_images": 200,
        "benchmark_cells": 64,
        "parity_atol": 1e-5,
        "final_logit_atol": 1e-5,
        "candidate_batch_size": 1,
        "mask_fill": 128,
        "test_split_used": False,
        "magnitude_relative_tolerance": 0.001,
        "magnitude_target": "same_pair_native_lamp_region_l2",
        "control_policy": "exact_token_shape_translation_minimum_annotation_overlap_seeded_tie",
        "cohort_policy": "fresh_after_a1_a4_geometry_unavailable_retained",
        "forecast_floor_seconds_per_cell": 5.0,
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError("A5 conditions, geometry, cohort and numerical rules are frozen")
    if not 0 < config["execution_budget_seconds"] <= 14400 or config["forecast_buffer"] < 1.25:
        raise ValueError("A5 requires a four-hour cap and at least 25% time buffer")
    if config["reserve_disk_bytes"] < 2 * 1024**3:
        raise ValueError("A5 requires a 2 GiB durable disk reserve")
    for key in ("exposure_source_sha256", "train_annotation_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", config[key]):
            raise ValueError("frozen private-source and annotation hashes required")
    sources = config.get("processor_source_sha256", {})
    if set(sources) != {
        "image_processing_qwen2_vl.py",
        "modeling_qwen2_5_vl.py",
        "vision_utils.py",
        "image_processing_backends.py",
    } or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in sources.values()):
        raise ValueError("four CPU-verified processor implementation hashes required")
    return config


def load_exposure(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    source: dict[str, Any] = json.loads(path.read_text())
    excluded = source["excluded_original_images"]
    if (
        sha256_file(path) != config["exposure_source_sha256"]
        or source["study"] != "experiment-a5-exposure-source-v1"
        or source["a4_producer_commit"] != A4_PRODUCER
        or source["a4_archive_sha256"] != A4_ARCHIVE
        or source["train_annotation_sha256"] != config["train_annotation_sha256"]
        or source["model_revision"] != REVISION
        or len(excluded) != len(set(excluded))
        or len(excluded) != 291
        or any(not i.startswith("train:") for i in excluded)
        or source["engineering_image"] not in excluded
        or len(source["a4_screen_sha256"]) != 100
        or len(source["a4_native_sha256"]) != 36
    ):
        raise ValueError("A5 exposure source differs from verified A1–A4 records")
    return source


def resource_approval(path: Path) -> dict[str, Any]:
    approval: dict[str, Any] = json.loads(path.read_text())
    if (
        approval.get("study") != STUDY
        or approval.get("approved") is not True
        or not 0 < approval.get("max_hours", 0) <= 4
        or approval.get("visible_gpu_count") != 1
        or approval.get("reserved_gpu_count") != 1
        or approval.get("execution_queues") != 1
        or approval.get("a4_resources_released_verified") is not True
        or not 0 < approval.get("max_project_service_units", math.inf) <= 16
    ):
        raise ValueError("fresh explicit A5 authorization required; A4 approval cannot be reused")
    return approval


def pair_mapping(runtime: Any, pair: Mapping[str, Any], annotation: CardDImage) -> dict[str, Any]:
    target, damage, _ = annotation_masks(annotation, FOCAL)
    mapping = map_regions(
        runtime.processor,
        pair["clean_prepared"],
        pair["clean_image"],
        target,
        damage,
        identity=annotation.identity,
    )
    # Record bicubic/antialias spill separately from nominal geometric patch origins.
    clean = pair["clean_prepared"].model_inputs["pixel_values"].cpu()
    masked = pair["corrupt_prepared"].model_inputs["pixel_values"].cpu()
    changed = clean.ne(masked).reshape(len(mapping["image_positions"]), -1).any(-1)
    mapping["processed_pixel_change_positions"] = [
        mapping["image_positions"][i] for i in changed.nonzero(as_tuple=True)[0].tolist()
    ]
    return mapping


def screen_spatial(runtime: Any, root: Path, annotation: CardDImage, prompt: str) -> dict[str, Any]:
    row = screen_pair(runtime, root, annotation, prompt)
    if "alignment" in row:
        pair = _pair(runtime, root, annotation, prompt)
        row["mapping"] = pair_mapping(runtime, pair, annotation)
        row["token_groups"] = {
            k: list(v) for k, v in prefix_token_groups(pair["clean_prepared"]).items()
        }
    # Eligibility is never conditioned on a successful/compact region or control.
    return row


def recruit(
    runtime: Any,
    root: Path,
    annotations: Sequence[CardDImage],
    excluded: set[str],
    config: Mapping[str, Any],
    store: CellStore,
    budget: ExecutionBudget,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    ordered = sorted(
        (a for a in annotations if a.identity not in excluded),
        key=lambda a: stable_hash([config["seed"], a.identity]),
    )[: config["max_screen_images"]]
    for annotation in ordered:
        rows = [
            _once(
                store,
                [annotation.identity, prompt],
                budget,
                partial(screen_spatial, runtime, root, annotation, prompt),
            )
            for prompt in config["prompts"]
        ]
        selected.extend(r for r in rows if r["eligible"])
        if len({r["base_image_id"] for r in selected}) >= config["cohort_images"]:
            break
    return selected


def selected_positions(selected: Mapping[str, Any], condition: str) -> list[int]:
    return list(
        selected["token_groups"]["prefix"]
        if condition == "prefix"
        else selected["mapping"]["positions"][condition]
    )


def patch_site(prepared: Any, selected: Mapping[str, Any], condition: str) -> RestorationSite:
    return (
        RestorationSite.from_prepared(prepared, 0, "prefix")
        if condition == "prefix"
        else region_site(prepared, selected_positions(selected, condition))
    )


def measure(
    runtime: Any,
    pair: Mapping[str, Any],
    selected: Mapping[str, Any],
    candidates: Mapping[str, str],
    logits: torch.Tensor,
    states: Mapping[int, torch.Tensor],
    baseline: Mapping[str, Any],
    condition: str,
    stage: str,
    native: Mapping[str, Mapping[int, torch.Tensor]],
) -> dict[str, Any]:
    site = patch_site(pair["corrupt_prepared"], selected, condition)
    diagnostic = None
    if stage == "M":
        source, diagnostic = matched_region_source(
            native["clean"][0],
            native["corrupted"][0],
            selected_positions(selected, "lamp_region"),
            list(site.positions),
        )
        states = {0: source}
    row = measure_pair(runtime, pair, selected, candidates, logits, site, states, baseline, stage)
    image = set(selected["mapping"]["image_positions"])
    return {
        **row,
        "condition": f"{stage}:0:{condition}",
        "spatial_condition": condition,
        "copied_visual_token_count": len(image & set(site.positions)),
        "copied_visual_token_fraction": len(image & set(site.positions)) / len(image),
        "mapping_sha256": stable_hash(selected["mapping"]),
        "native_state_key": [selected["base_image_id"], selected["prompt_id"], 0],
        "edit_direction": "native_clean_minus_masked"
        if stage == "P"
        else "scaled_native_delta_BF16_rounded",
        "magnitude_matching": diagnostic,
    }


def search(
    runtime: Any,
    root: Path,
    by_id: Mapping[str, CardDImage],
    cohort: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
) -> None:
    store = CellStore(output / "cells")
    for selected in cohort["pairs"]:
        identity, prompt = selected["base_image_id"], selected["prompt_id"]
        pair = _pair(runtime, root, by_id[identity], prompt)
        if (
            pair["image_sha256"] != selected["image_sha256"]
            or pair_mapping(runtime, pair, by_id[identity]) != selected["mapping"]
        ):
            raise ValueError("frozen photograph or spatial mapping changed")
        logits, states = capture_pair(
            runtime, pair, [0], output / "states", [identity, prompt, 0], budget
        )
        native = torch.load(
            output / "states" / (stable_hash([identity, prompt, 0]) + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        candidates = answer_candidates(
            selected["true_labels"], selected["clean"]["predicted_labels"]
        )
        baselines = {
            c: _once(
                store,
                [identity, prompt, c],
                budget,
                partial(measure_baseline, runtime, pair, selected, candidates, logits, c),
            )
            for c in ("clean", "corrupted")
        }
        for stage, conditions in (("P", CONDITIONS), ("M", MATCHED)):
            for condition in conditions:
                key = [identity, prompt, f"{stage}:0:{condition}"]
                reason = selected["mapping"]["unavailable"].get(condition)
                if stage == "M" and not selected_positions(selected, "lamp_region"):
                    reason = "no_native_lamp_region_norm_target"
                if reason:
                    unavailable = {
                        "base_image_id": identity,
                        "prompt_id": prompt,
                        "condition": key[2],
                        "status": "unavailable",
                        "reason": reason,
                        "stage": stage,
                    }
                    old = store.get(key)
                    if old is None:
                        store.put(key, unavailable)
                    elif old != {"cell_key": key, **unavailable}:
                        raise ValueError("unavailable condition changed")
                    continue
                _once(
                    store,
                    key,
                    budget,
                    partial(
                        measure,
                        runtime,
                        pair,
                        selected,
                        candidates,
                        logits,
                        states,
                        baselines["corrupted"],
                        condition,
                        stage,
                        native,
                    ),
                )


def engineering(
    runtime: Any,
    root: Path,
    annotation: CardDImage,
    config: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
) -> dict[str, Any]:
    start = time.perf_counter()
    qa = broad_engineering(
        runtime,
        root,
        annotation,
        {**config, "benchmark_cells": 26},
        output,
        budget,
        scopes=("prefix", "image"),
    )
    store, checks = CellStore(output / "spatial-engineering"), []
    broad = CellStore(output / "engineering")
    for prompt in config["prompts"]:
        pair = _pair(runtime, root, annotation, prompt)
        mapping = pair_mapping(runtime, pair, annotation)
        if mapping["unavailable"]:
            raise ValueError("frozen engineering photograph lacks required geometry controls")
        clean_baseline = broad.get(["qa", prompt, "clean"])
        baseline = broad.get(["qa", prompt, "masked"])
        if clean_baseline is None or baseline is None:
            raise ValueError("missing immutable engineering baselines")
        selected = {
            "base_image_id": annotation.identity,
            "prompt_id": prompt,
            "true_labels": list(annotation.labels),
            "mapping": mapping,
            "token_groups": {
                k: list(v) for k, v in prefix_token_groups(pair["clean_prepared"]).items()
            },
            "clean": clean_baseline["generation"],
            "corrupted": baseline["generation"],
        }
        logits, states = capture_pair(
            runtime,
            pair,
            [0, 27],
            output / "engineering-states",
            [annotation.identity, prompt],
            budget,
        )
        corrupt_logits, masked_states, _ = prefill(runtime, pair["corrupt_prepared"], layers=[0])
        candidates = answer_candidates(annotation.labels, annotation.labels)
        for condition in CONDITIONS[2:]:
            site = patch_site(pair["corrupt_prepared"], selected, condition)
            for mode in ("no_op", "zero", "masked_state", "clean_state"):
                source = (
                    {0: states[0]}
                    if mode == "clean_state"
                    else {0: masked_states[0]}
                    if mode == "masked_state"
                    else None
                )
                row = _once(
                    store,
                    ["qa", prompt, condition, mode],
                    budget,
                    partial(
                        assess_scope,
                        runtime,
                        pair,
                        prompt,
                        candidates,
                        logits,
                        site,
                        source,
                        mode == "zero",
                    ),
                )
                if mode != "clean_state":
                    parity = parity_check(baseline, row, config["parity_atol"])
                    changed, _, _ = prefill(
                        runtime,
                        pair["corrupt_prepared"],
                        site=site,
                        states=source,
                        zero=mode == "zero",
                    )
                    error = logit_comparison(corrupt_logits, changed)["max_abs_logit_error"]
                    if error > config["parity_atol"]:
                        raise ValueError("spatial identity changed logits")
                    checks.append(
                        {
                            "prompt": prompt,
                            "condition": condition,
                            "mode": mode,
                            "next_token_max_abs_error": error,
                            **parity,
                        }
                    )
        native = torch.load(
            output / "engineering-states" / (stable_hash([annotation.identity, prompt]) + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        for condition in MATCHED:
            _once(
                store,
                ["qa", prompt, condition, "magnitude"],
                budget,
                partial(
                    measure,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    logits,
                    states,
                    baseline,
                    condition,
                    "M",
                    native,
                ),
            )
    rows = [*broad.rows(), *store.rows()]
    if len(rows) != 64 or len(checks) + len(qa["parity"]) != 40:
        raise ValueError("incomplete 64-cell / 40-identity spatial gate")
    return {
        **qa,
        "measured_cells": 64,
        "spatial_parity": checks,
        "seconds_per_cell": max(sum(r["wall_seconds"] for r in rows), time.perf_counter() - start)
        / 64,
        "peak_vram_bytes": max(r["peak_vram_bytes"] for r in rows),
    }


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    exposure = load_exposure(args.exposure_source, config)
    approval = resource_approval(args.resource_approval)
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if (
        deadline.tzinfo is None
        or not 0 < (deadline - datetime.now(UTC)).total_seconds() <= approval["max_hours"] * 3600
    ):
        raise ValueError("future execution deadline must fit fresh A5 authorization")
    root, output = args.dataset_root.resolve(), args.output.resolve()
    if any(
        _inside_git_worktree(p.resolve())
        for p in (root, output, args.exposure_source, args.resource_approval)
    ):
        raise ValueError("licensed data, outputs and authorization must remain outside Git")
    split = load_cardd_split(root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotations changed")
    annotations = [a for a in split.images if a.eligible and FOCAL in a.labels]
    by_id = {a.identity: a for a in annotations}
    excluded = set(exposure["excluded_original_images"])
    engineering_image = by_id[exposure["engineering_image"]]
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"]:
        raise ValueError("A5 GPU producer requires a clean immutable commit")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        output / "protocol.json",
        {
            "config": config,
            "config_sha256": sha256_file(args.config),
            "code": code,
            "source_sha256": {
                str(p.relative_to(Path(__file__).parent)): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
            "model": asdict(PINNED_QWEN_7B),
            "prompts": PROMPTS,
            "decoding": DECODING,
            "reservation_ends_at": deadline.isoformat(),
            "exposure_source_sha256": sha256_file(args.exposure_source),
            "resource_approval_sha256": sha256_file(args.resource_approval),
            "excluded_original_images": sorted(excluded),
            "engineering_image": engineering_image.identity,
        },
    )
    freeze(output / "exposure-source.json", exposure)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            gpu, checkpoint = gpu_preflight(config), checkpoint_preflight()
            if checkpoint != exposure["checkpoint"]:
                raise ValueError("checkpoint bytes differ from A4")
            freeze(output / "checkpoint.json", checkpoint)
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if runtime.dtype != torch.bfloat16 or runtime.architecture.num_layers != 28:
                raise ValueError("pinned native-BF16 28-block model required")
            contract = processor_contract(runtime.processor)
            if contract["implementation_sha256"] != config["processor_source_sha256"]:
                raise ValueError("processor implementation differs from CPU-verified source")
            freeze(
                output / "processor-verification.json",
                {**contract, "ordering": verify_vision_order()},
            )
            atomic_write_json(
                output / "resources.json",
                {
                    **gpu,
                    "native_dtype": str(runtime.dtype),
                    "model_load_seconds": runtime.model_load_seconds,
                    "free_disk_bytes": shutil.disk_usage(output).free,
                },
            )
            qa = engineering(runtime, root, engineering_image, config, output, budget)
            freeze(output / "engineering.json", qa)
            # Two full native captures per science pair and a separate magnitude pass allowance.
            forecast_rate = max(qa["seconds_per_cell"], config["forecast_floor_seconds_per_cell"])
            maximum_pairs = config["cohort_images"] * len(config["prompts"])
            budget.admit(
                "bounded-study",
                2 * config["max_screen_images"] * len(config["prompts"])
                + maximum_pairs * (8 + len(CONDITIONS) + len(MATCHED)),
                forecast_rate,
            )
            path = output / "selected.json"
            if path.exists():
                cohort = json.loads(path.read_text())
            else:
                pairs = recruit(
                    runtime,
                    root,
                    annotations,
                    excluded,
                    config,
                    CellStore(output / "screen"),
                    budget,
                )
                cohort = {
                    "pairs": pairs,
                    "original_images": len({r["base_image_id"] for r in pairs}),
                    "excluded_original_images": sorted(excluded),
                    "frozen_before_scientific_patches": True,
                }
                freeze(path, cohort)
            validate_cohort(cohort, excluded, config)
            if not cohort["pairs"]:
                raise ValueError("no eligible fresh pairs under fixed screening cap")
            budget.admit(
                "fixed-science",
                len(cohort["pairs"]) * (8 + len(CONDITIONS) + len(MATCHED)),
                forecast_rate,
            )
            search(runtime, root, by_id, cohort, output, budget)
            freeze(
                output / "completed.json",
                {
                    "planned_condition_cells": len(cohort["pairs"]) * 11,
                    "unavailable_cells_retained": True,
                },
            )
        except BaseException as exc:
            budget.finish(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            budget.finish("completed")


def validate_cohort(
    cohort: Mapping[str, Any], excluded: set[str], config: Mapping[str, Any]
) -> None:
    pairs = cohort["pairs"]
    keys = {(r["base_image_id"], r["prompt_id"]) for r in pairs}
    ids = {k[0] for k in keys}
    if (
        len(keys) != len(pairs)
        or ids & excluded
        or len(ids) != cohort["original_images"]
        or len(ids) > config["cohort_images"]
        or cohort["excluded_original_images"] != sorted(excluded)
        or not cohort["frozen_before_scientific_patches"]
        or any(
            not r["eligible"]
            or r["prompt_id"] not in config["prompts"]
            or not r["mapping"]["verified"]
            for r in pairs
        )
    ):
        raise ValueError("frozen fresh cohort or mapping provenance invalid")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment-a5-v1-h100.json"))
    for name in ("exposure-source", "resource-approval", "dataset-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reservation-ends-at", required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
