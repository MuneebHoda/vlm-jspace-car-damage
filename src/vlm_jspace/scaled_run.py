"""A8 single-H100, immutable pilot and forecast-gated larger exploratory evaluation."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .artifacts import collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import applied_quality, bf16_source, metrics, project, reconstruct, signed_pursuit
from .compact_data import save_numerical
from .compact_report import load_artifact
from .data.cardd import load_cardd_split
from .experiments import DECODING, PROMPTS, ExperimentRuntime, prepared_input_hash
from .followup_regions import annotation_masks
from .models.restoration import RestorationSite
from .models.spatial import map_regions, processor_contract, region_site, verify_vision_order
from .restoration_early_run import freeze
from .restoration_sites import (
    aligned_rope,
    canonical_answer,
    logit_comparison,
    parity_check,
    prefill,
)
from .restoration_sites_run import CellStore, ExecutionBudget, checkpoint_preflight, gpu_preflight
from .reusable import verify_traces
from .reusable_run import assess, persist, private
from .scaled_prepare import load_materials, verify_preparation
from .scaled_solvers import orthogonal_least_squares, support_geometry
from .scaled_study import BUDGETS, CONDITIONS, STUDY, load_config


def candidates(labels: list[str], focal: str) -> dict[str, str]:
    """Legacy score helper names refer to the declared focal target, including dent/scratch."""
    without = [label for label in labels if label != focal]
    return {
        "annotated": canonical_answer(labels),
        "with_lamp": canonical_answer(labels),
        "without_lamp": canonical_answer(without),
    }


def components(
    delta: torch.Tensor, basis: torch.Tensor, dictionaries: dict[str, torch.Tensor]
) -> dict[tuple[str, int], dict[str, Any]]:
    result = {("svd", k): project(delta, basis, k) for k in BUDGETS}
    for method, dictionary in dictionaries.items():
        label = "jspace_omp" if method == "jspace" else method
        result.update(
            {(label, k): v for k, v in signed_pursuit(delta, dictionary, budgets=BUDGETS).items()}
        )
    result.update(
        {
            ("jspace_ols", k): v
            for k, v in orthogonal_least_squares(
                delta, dictionaries["jspace"], budgets=BUDGETS
            ).items()
        }
    )
    return result


def vectors_for(
    method: str, indices: list[int], basis: torch.Tensor, dictionaries: dict[str, torch.Tensor]
) -> torch.Tensor:
    source = (
        basis
        if method == "svd"
        else dictionaries["jspace" if method.startswith("jspace_") else method]
    )
    return source[indices].double().cpu()


def execute_pair(
    runtime: Any,
    annotation: Any,
    entry: dict[str, Any],
    prompt: str,
    root: Path,
    output: Path,
    basis: torch.Tensor,
    dictionaries: dict[str, torch.Tensor],
    random: torch.Tensor,
    budget: ExecutionBudget,
    pilot: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    identity = entry["base_image_id"]
    key = [identity, prompt]
    path = root / annotation.relative_path
    if sha256_file(path) != entry["image_sha256"] or list(annotation.labels) != entry["labels"]:
        raise ValueError("selected photo or annotation changed")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    target, all_damage, mask = annotation_masks(annotation, entry["focal_class"])
    masked_image = Image.composite(Image.new("RGB", image.size, (128, 128, 128)), image, target)
    clean = runtime.prepare(image, prompt)
    masked = runtime.prepare(masked_image, prompt)
    alignment = aligned_rope(runtime, clean, masked)
    mapping = map_regions(
        runtime.processor, clean, image, target, all_damage, identity=identity, seed=17
    )
    positions = mapping["positions"]["lamp_region"]
    if not positions:
        raise ValueError("empty actual focal token map; retain selected photo as failure")
    site = region_site(masked, positions)
    budget.check()
    clean_logits, clean_states, _ = prefill(runtime, clean, layers=[0])
    masked_logits, masked_states, _ = prefill(runtime, masked, layers=[0])
    native, base = clean_states[0], masked_states[0]
    state_path = output / "states" / (stable_hash(key) + ".pt")
    states = {"clean": native, "masked": base}
    if state_path.exists():
        saved = load_artifact(state_path)
        if any(not torch.equal(saved[k], v) for k, v in states.items()):
            raise ValueError("resumed native captures differ")
    else:
        save_numerical(state_path, states)
    freeze(
        output / "pairs" / (stable_hash(key) + ".json"),
        {
            **entry,
            "prompt_id": prompt,
            "mask": mask,
            "mapping": mapping,
            "alignment": alignment,
            "clean_input_sha256": prepared_input_hash(clean),
            "masked_input_sha256": prepared_input_hash(masked),
            "state_sha256": sha256_file(state_path),
            "site": json.loads(json.dumps(asdict(site))),
        },
    )
    delta = native[positions].double() - base[positions].double()
    full, _ = bf16_source(base, positions, delta)
    if not torch.equal(full[positions], native[positions]):
        raise ValueError("full delta fails exact BF16 native reconstruction")
    prefix = output / "components"
    payloads: dict[tuple[str, int], dict[str, Any]] = {}
    all_paths = {
        mk: prefix / (stable_hash([*key, *mk]) + ".pt")
        for mk in [(m, k) for m in ("svd", "ordinary", "jspace_omp", "jspace_ols") for k in BUDGETS]
    }
    if all(p.exists() for p in all_paths.values()):
        for (method, k), p in all_paths.items():
            v = load_artifact(p)
            payloads[method, k] = {
                **v,
                "vectors": vectors_for(method, v["indices"], basis, dictionaries),
            }
    else:
        payloads = components(delta, basis, dictionaries)
        for (method, k), payload in payloads.items():
            reconstruction = reconstruct(payload)
            unscaled_source, _ = bf16_source(base, positions, reconstruction)
            value = {name: v for name, v in payload.items() if name != "vectors"}
            value.update(
                {
                    "base_image_id": identity,
                    "prompt_id": prompt,
                    "method": method,
                    "k": k,
                    "focal_class": entry["focal_class"],
                    "quality": metrics(
                        delta, reconstruction, payload["vectors"], payload["coefficients"]
                    ),
                    "unscaled_bf16_quality": applied_quality(
                        delta, unscaled_source, base, positions
                    ),
                    "support_geometry": support_geometry(payload, basis),
                }
            )
            p = all_paths[method, k]
            if p.exists():
                old = load_artifact(p)
                if old["indices"] != value["indices"] or not torch.equal(
                    old["coefficients"], value["coefficients"]
                ):
                    raise ValueError("resumed decomposition differs")
            else:
                save_numerical(p, value)
    svd_edit = reconstruct(payloads["svd", 25])
    _, svd_applied = bf16_source(base, positions, svd_edit)
    norm_target = svd_applied["applied_bf16_edit_norm"]
    answers = candidates(entry["labels"], entry["focal_class"])
    store = CellStore(output / "cells")
    rows: dict[str, dict[str, Any]] = {}
    core_seconds = time.perf_counter() - started
    planned = (*CONDITIONS, "zero", "native_copy") if pilot else CONDITIONS
    for condition in planned:
        before = time.perf_counter()
        cell_key = [*key, condition]
        if condition == "sham" and not pilot:
            prior = store.get(cell_key)
            value = {k: v for k, v in rows["masked"].items() if k != "cell_key"}
            value.update(
                {
                    "condition": "sham",
                    "physical_assessment": False,
                    "reused_from": rows["masked"]["cell_key"],
                    "reused_record_sha256": sha256_file(store.path(rows["masked"]["cell_key"])),
                }
            )
            rows[condition] = prior if prior is not None else store.put(cell_key, value)
            continue
        source: torch.Tensor | None = None
        applied: dict[str, Any] = {}
        prepared, actual_image = (clean, image) if condition == "clean" else (masked, masked_image)
        actual_site = None if condition == "clean" else site
        if condition == "native":
            source, applied = bf16_source(base, positions, delta)
        elif condition == "native_copy":
            source = base
        elif "_k" in condition:
            method, k_text = condition.rsplit("_k", 1)
            payload = (
                project(delta, random, 25) if method == "random" else payloads[method, int(k_text)]
            )
            source, applied = bf16_source(
                base, positions, reconstruct(payload), norm_target=norm_target
            )
            applied.update(applied_quality(delta, source, base, positions))
        metadata = {
            "base_image_id": identity,
            "prompt_id": prompt,
            "condition": condition,
            "focal_class": entry["focal_class"],
            "true_labels": entry["labels"],
            "site": asdict(actual_site) if actual_site else None,
            "physical_assessment": True,
            "application": applied,
            "input_state_sha256": sha256_file(state_path),
        }
        if source is not None:
            p = output / "edits" / (stable_hash(cell_key) + ".pt")
            value = {"applied_rows": source[positions].clone()}
            if p.exists():
                if not torch.equal(load_artifact(p)["applied_rows"], value["applied_rows"]):
                    raise ValueError("resumed actual BF16 edit differs")
            else:
                save_numerical(p, value)
            applied["artifact_sha256"] = sha256_file(p)
        if not applied.get("norm_match_valid", True):
            old_row = store.get(cell_key)
            rows[condition] = (
                old_row
                if old_row is not None
                else store.put(
                    cell_key,
                    {**metadata, "status": "unavailable", "reason": "bf16_norm_tolerance_unmet"},
                )
            )
            continue

        def produce(
            actual_image: Any = actual_image,
            prepared: Any = prepared,
            actual_site: Any = actual_site,
            source: Any = source,
            condition: str = condition,
            metadata: Any = metadata,
            applied: Any = applied,
        ) -> dict[str, Any]:
            value = assess(
                runtime,
                actual_image,
                prompt,
                prepared,
                answers,
                masked_logits,
                actual_site,
                source,
                condition == "zero",
            )
            if actual_site:
                verify_traces({**metadata, **value}, applied.get("applied_bf16_edit_norm", 0))
            return value

        rows[condition] = persist(store, cell_key, budget, metadata, produce)
        if condition not in ("sham", "zero", "native_copy"):
            core_seconds += time.perf_counter() - before
    if pilot:
        for condition in ("sham", "zero", "native_copy"):
            parity_check(rows["masked"], rows[condition], 1e-5)
            if rows[condition]["next_token"]["max_abs_logit_error"] > 1e-5:
                raise ValueError("identity intervention changes initial logits")
        logits, states27, _ = prefill(runtime, masked, layers=[27])
        changed, _, _ = prefill(
            runtime,
            masked,
            site=RestorationSite.from_prepared(masked, 27, "prefix"),
            states=states27,
        )
        if logit_comparison(logits, changed)["max_abs_logit_error"] > 1e-5:
            raise ValueError("final block copy sanity failed")
        p = output / "final-logits" / (stable_hash(key) + ".pt")
        if not p.exists():
            save_numerical(p, {"reference": logits, "changed": changed})
    measurement = {
        "base_image_id": identity,
        "prompt_id": prompt,
        "focal_class": entry["focal_class"],
        "core_seconds": core_seconds,
        "wall_seconds": time.perf_counter() - started,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "clean_capture_logit_finite": bool(torch.isfinite(clean_logits).all()),
    }
    # First complete measurement is immutable; resumed timing cannot understate original work.
    p = output / "timing" / (stable_hash(key) + ".json")
    if not p.exists():
        freeze(p, measurement)
    return measurement


def forecast(timings: list[dict[str, Any]], remaining_seconds: float) -> dict[str, Any]:
    rates = {
        label: sum(r["core_seconds"] for r in timings if r["focal_class"] == label) / 8
        for label in ("lamp broken", "dent", "scratch")
    }
    if len(timings) != 48 or any(rate <= 0 for rate in rates.values()):
        raise ValueError("forecast requires the complete representative 24-photo pilot")
    estimate = (
        sum(rates[label] * n for label, n in [("lamp broken", 80), ("dent", 60), ("scratch", 60)])
        * 1.25
    )
    return {
        "class_seconds_per_photo": rates,
        "evaluation_photos": 200,
        "evaluation_physical_assessments": 4000,
        "buffer": 1.25,
        "forecast_evaluation_seconds": estimate,
        "preservation_seconds_already_reserved": 1200,
        "remaining_execution_seconds": remaining_seconds,
        "admitted": estimate <= remaining_seconds,
        "if_rejected": "preserve pilot; request a cost-versus-precision design decision",
    }


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    torch.set_num_threads(4)
    config = load_config(args.config)
    private(args.output, args.prepared, args.materials, args.dataset_root, args.resource_approval)
    cohort, lineage = verify_preparation(args.prepared, args.config, args.materials)
    basis, dictionaries, source = load_materials(args.materials)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"] or not code["git_commit"]:
        raise ValueError("immutable clean committed producer required")
    approval = json.loads(args.resource_approval.read_text())
    expected = {
        "study": STUDY,
        "approved": True,
        "max_h100_hours": 4,
        "max_service_units": 16,
        "gpu_count": 1,
        "producer_commit": code["git_commit"],
        "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
        "config_sha256": sha256_file(args.config),
        "new_jacobian_fitting": False,
    }
    if any(approval.get(k) != v for k, v in expected.items()):
        raise ValueError("resource approval, source or inputs differ")
    end = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    start = datetime.fromisoformat(approval["lease_starts_at"].replace("Z", "+00:00"))
    if (
        not end.tzinfo
        or not start.tzinfo
        or end <= datetime.now(UTC)
        or not 0 < (end - start).total_seconds() <= 14400
        or approval["lease_ends_at"] != args.reservation_ends_at
    ):
        raise ValueError("lease must fit the total four-hour approved budget")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        args.output / "protocol.json",
        {
            "config": config,
            "code": code,
            "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
            "approval": approval,
            "prompts": PROMPTS,
            "decoding": DECODING,
            "source_lineage": lineage,
            "source_modules": {
                p.relative_to(Path(__file__).parent).as_posix(): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
        },
    )
    for name in ("prepared",):
        dest = args.output / name
        if not dest.exists():
            shutil.copytree(args.prepared, dest)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(args.output, config, end - timedelta(seconds=1200))
        try:
            resources = gpu_preflight({**config, "study": "experiment-a6-jspace-followup-v1-h100"})
            checkpoint = checkpoint_preflight()
            if checkpoint != source["checkpoint"]:
                raise ValueError("model bytes differ from A6")
            freeze(args.output / "checkpoint.json", checkpoint)
            split = load_cardd_split(args.dataset_root, "train")
            if split.annotation_sha256 != config["train_annotation_sha256"]:
                raise ValueError("training annotations changed")
            annotations = {a.identity: a for a in split.images}
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if (
                runtime.dtype != torch.bfloat16
                or len(runtime.architecture.decoder_blocks) != 28
                or any(p.requires_grad for p in runtime.model.parameters())
            ):
                raise ValueError("native BF16 28-block model required")
            contract = processor_contract(runtime.processor)
            old = json.loads(Path("configs/experiment-a6-v1-h100.json").read_text())
            if contract["implementation_sha256"] != old["processor_source_sha256"]:
                raise ValueError("pinned processor differs")
            freeze(args.output / "processor.json", contract)
            freeze(args.output / "vision-order.json", verify_vision_order())
            dictionaries = {k: v.to(runtime.device) for k, v in dictionaries.items()}
            random = load_artifact(args.prepared / "random-basis.pt")["vectors"]
            for stage in ("pilot", "evaluation"):
                directory = args.output / stage
                directory.mkdir(exist_ok=True, mode=0o700)
                if stage == "evaluation":
                    from .scaled_report import audit

                    gate = audit(args.output, args.dataset_root, args.materials, stage="pilot")
                    freeze(args.output / "pilot-audit.json", gate)
                    timings = [
                        json.loads(p.read_text())
                        for p in (args.output / "pilot/timing").glob("*.json")
                    ]
                    decision = forecast(timings, budget.remaining())
                    freeze(args.output / "large-study-forecast.json", decision)
                    print("A8_FORECAST", json.dumps(decision), flush=True)
                    if not decision["admitted"]:
                        budget.finish("pilot_completed_large_study_not_admitted")
                        return
                for entry in cohort[stage]:
                    for prompt in PROMPTS:
                        budget.check()
                        execute_pair(
                            runtime,
                            annotations[entry["base_image_id"]],
                            entry,
                            prompt,
                            args.dataset_root,
                            directory,
                            basis,
                            dictionaries,
                            random,
                            budget,
                            stage == "pilot",
                        )
                    print(
                        "A8_PHOTO_COMPLETED",
                        stage,
                        entry["focal_class"],
                        len(list((directory / "timing").glob("*.json"))) // 2,
                        flush=True,
                    )
                freeze(
                    directory / "completed.json",
                    {
                        "photos": len(cohort[stage]),
                        "logical_cells": len(CellStore(directory / "cells").rows()),
                        "resources": resources,
                        "test_split_used": False,
                    },
                )
            budget.finish("completed")
        except BaseException as exc:
            budget.finish("failed", f"{type(exc).__name__}: {exc}")
            raise


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "materials", "dataset-root", "output", "resource-approval"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reservation-ends-at", required=True)
    run(p.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
