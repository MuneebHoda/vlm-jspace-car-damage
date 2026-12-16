"""A9 single-H100 producer; fixed workload, immutable chunks, no wall-clock stop rule."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import applied_quality, bf16_source, metrics, project, reconstruct, signed_pursuit
from .compact_report import load_artifact
from .data.cardd import load_cardd_split
from .experiments import DECODING, PROMPTS, ExperimentRuntime, prepared_input_hash
from .models.restoration import RestorationSite
from .models.spatial import map_regions, processor_contract, region_site, verify_vision_order
from .position_prepare import remote_only, verify
from .position_storage import ready, save_numerical
from .position_study import CONDITIONS, METHODS, STUDY, CompletionBudget, load_config
from .position_transport import fit
from .restoration_early_run import freeze
from .restoration_sites import aligned_rope, logit_comparison, parity_check, prefill
from .restoration_sites_run import CellStore, checkpoint_preflight, gpu_preflight
from .reusable import verify_traces
from .reusable_run import assess, persist, private
from .scaled_prepare import load_materials
from .scaled_run import candidates
from .scaled_solvers import orthogonal_least_squares, support_geometry


def save_progress(root: Path, **values: Any) -> None:
    atomic_write_json(root / "progress.json", {"elapsed_time_is_not_a_stop_rule": True, **values})
    print("A9_PROGRESS " + json.dumps(values), flush=True)


def component(
    runtime: Any,
    delta: torch.Tensor,
    method: str,
    basis: torch.Tensor,
    dictionaries: dict[str, torch.Tensor],
    folder: Path,
    key: list[str],
    focal: str,
    base: torch.Tensor,
    positions: list[int],
) -> dict[str, Any]:
    path = folder / "components" / (stable_hash([*key, method, 25]) + ".pt")
    dictionary = basis if method == "svd" else dictionaries[method]
    if ready(path):
        payload = load_artifact(path)
        if payload["cell_key"] != [*key, method, 25]:
            raise ValueError("component identity changed")
        return {**payload, "vectors": dictionary[payload["indices"]].double().cpu()}
    if method == "svd":
        payload = project(delta, basis, 25)
    elif method == "ordinary":
        payload = signed_pursuit(delta, dictionary, budgets=(25,))[25]
    else:
        payload = orthogonal_least_squares(delta, dictionary, budgets=(25,))[25]
    edit = reconstruct(payload)
    unscaled, _ = bf16_source(base, positions, edit)
    value = {k: v for k, v in payload.items() if k != "vectors"}
    value.update(
        {
            "cell_key": [*key, method, 25],
            "base_image_id": key[0],
            "prompt_id": key[1],
            "method": method,
            "k": 25,
            "focal_class": focal,
            "quality": metrics(delta, edit, payload["vectors"], payload["coefficients"]),
            "unscaled_bf16_quality": applied_quality(delta, unscaled, base, positions),
            "support_geometry": support_geometry(payload, basis),
        }
    )
    save_numerical(path, value)
    return payload


def execute_pair(
    runtime: Any,
    entry: dict[str, Any],
    annotation: Any,
    args: argparse.Namespace,
    stage: str,
    prompt: str,
    basis: torch.Tensor,
    dictionaries: dict[str, torch.Tensor],
    random: torch.Tensor,
    budget: CompletionBudget,
    behavioral: bool,
) -> None:
    directory = args.output / stage
    directory.mkdir(parents=True, exist_ok=True)
    key = [entry["base_image_id"], prompt]
    timing_path = directory / "timing" / (stable_hash(key) + ".json")
    if timing_path.exists():
        return
    budget.check()
    started = time.perf_counter()
    path = args.dataset_root / annotation.relative_path
    if sha256_file(path) != entry["image_sha256"] or list(annotation.labels) != entry["labels"]:
        raise ValueError("selected image or annotation changed")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    prefix = stable_hash(entry["base_image_id"])
    target = Image.open(args.prepared / "masks" / (prefix + "-target.png")).convert("L")
    damage = Image.open(args.prepared / "masks" / (prefix + "-damage.png")).convert("L")
    masked_image = Image.composite(Image.new("RGB", image.size, (128, 128, 128)), image, target)
    clean, masked = runtime.prepare(image, prompt), runtime.prepare(masked_image, prompt)
    alignment = aligned_rope(runtime, clean, masked)
    mapping = map_regions(
        runtime.processor, clean, image, target, damage, identity=entry["base_image_id"], seed=17
    )
    positions = mapping["positions"]["lamp_region"]
    if not positions:
        raise ValueError("selected focal mask has no actual image-token positions")
    site = region_site(masked, positions)
    clean_logits, clean_states, _ = prefill(runtime, clean, layers=[0])
    masked_logits, masked_states, _ = prefill(runtime, masked, layers=[0])
    base, native = masked_states[0], clean_states[0]
    state_path = directory / "states" / (stable_hash(key) + ".pt")
    if ready(state_path):
        previous_state = load_artifact(state_path)
        if not torch.equal(previous_state["clean"], native) or not torch.equal(
            previous_state["masked"], base
        ):
            raise ValueError("resumed native BF16 states differ")
    else:
        save_numerical(state_path, {"clean": native, "masked": base})
    freeze(
        directory / "pairs" / (stable_hash(key) + ".json"),
        {
            **entry,
            "mapping": mapping,
            "alignment": alignment,
            "prompt_id": prompt,
            "site": asdict(site),
            "state_sha256": sha256_file(state_path),
            "clean_input_sha256": prepared_input_hash(clean),
            "masked_input_sha256": prepared_input_hash(masked),
        },
    )
    delta = native[positions].double() - base[positions].double()
    full, _ = bf16_source(base, positions, delta)
    if not torch.equal(full[positions], native[positions]):
        raise ValueError("native localized full-copy rounding differs")
    payloads = {
        method: component(
            runtime,
            delta,
            method,
            basis,
            dictionaries,
            directory,
            key,
            entry["focal_class"],
            base,
            positions,
        )
        for method in METHODS
    }
    geometry_seconds = time.perf_counter() - started
    if behavioral:
        _, svd_applied = bf16_source(base, positions, reconstruct(payloads["svd"]))
        norm = svd_applied["applied_bf16_edit_norm"]
        store = CellStore(directory / "cells")
        planned = (*CONDITIONS, "zero", "native_copy") if stage == "pilot" else CONDITIONS
        records = {}
        for condition in planned:
            budget.check()
            cell_key = [*key, condition]
            previous = store.get(cell_key)
            if previous is not None:
                if previous["status"] == "failed":
                    raise RuntimeError(
                        "failed scientific cell is immutable; preserve before reviewed repair"
                    )
                records[condition] = previous
                continue
            if condition == "sham" and stage != "pilot":
                value = {k: v for k, v in records["masked"].items() if k != "cell_key"}
                value.update(
                    {
                        "condition": condition,
                        "physical_assessment": False,
                        "reused_from": records["masked"]["cell_key"],
                        "reused_record_sha256": sha256_file(
                            store.path(records["masked"]["cell_key"])
                        ),
                    }
                )
                records[condition] = store.put(cell_key, value)
                continue
            source = None
            application: dict[str, Any] = {}
            if condition == "native":
                source, application = bf16_source(base, positions, delta)
            elif condition == "native_copy":
                source = base
            elif condition.endswith("_k25"):
                method = condition.removesuffix("_k25")
                payload = project(delta, random, 25) if method == "random" else payloads[method]
                source, application = bf16_source(
                    base, positions, reconstruct(payload), norm_target=norm
                )
                application.update(applied_quality(delta, source, base, positions))
            if source is not None:
                artifact = directory / "edits" / (stable_hash(cell_key) + ".pt")
                save_numerical(artifact, {"applied_rows": source[positions].clone()})
                application["artifact_sha256"] = sha256_file(artifact)
            actual_site = None if condition == "clean" else site
            prepared, actual_image = (
                (clean, image) if condition == "clean" else (masked, masked_image)
            )
            metadata = {
                "base_image_id": key[0],
                "prompt_id": prompt,
                "condition": condition,
                "focal_class": entry["focal_class"],
                "true_labels": entry["labels"],
                "site": asdict(actual_site) if actual_site else None,
                "application": application,
                "input_state_sha256": sha256_file(state_path),
                "physical_assessment": True,
            }
            if not application.get("norm_match_valid", True):
                records[condition] = store.put(
                    cell_key,
                    {**metadata, "status": "unavailable", "reason": "bf16_norm_tolerance_unmet"},
                )
                continue

            def produce(
                prepared: Any = prepared,
                actual_image: Any = actual_image,
                actual_site: Any = actual_site,
                source: Any = source,
                condition: str = condition,
                metadata: Any = metadata,
                application: Any = application,
            ) -> dict[str, Any]:
                result = assess(
                    runtime,
                    actual_image,
                    prompt,
                    prepared,
                    candidates(entry["labels"], entry["focal_class"]),
                    masked_logits,
                    actual_site,
                    source,
                    condition == "zero",
                )
                if actual_site:
                    verify_traces(
                        {**metadata, **result}, application.get("applied_bf16_edit_norm", 0)
                    )
                return result

            records[condition] = persist(store, cell_key, budget, metadata, produce)
        if stage == "pilot":
            for identity in ("sham", "zero", "native_copy"):
                parity_check(records["masked"], records[identity], 1e-5)
                if records[identity]["next_token"]["max_abs_logit_error"] > 1e-5:
                    raise ValueError("identity intervention changes initial logits")
            logits, states27, _ = prefill(runtime, masked, layers=[27])
            changed, _, _ = prefill(
                runtime,
                masked,
                site=RestorationSite.from_prepared(masked, 27, "prefix"),
                states=states27,
            )
            if logit_comparison(logits, changed)["max_abs_logit_error"] > 1e-5:
                raise ValueError("final block copy numerical check failed")
            save_numerical(
                directory / "final-logits" / (stable_hash(key) + ".pt"),
                {"reference": logits, "changed": changed},
            )
    freeze(
        timing_path,
        {
            "base_image_id": key[0],
            "prompt_id": prompt,
            "focal_class": entry["focal_class"],
            "geometry_seconds": geometry_seconds,
            "wall_seconds": time.perf_counter() - started,
            "behavioral": behavioral,
            "clean_logits_finite": bool(torch.isfinite(clean_logits).all()),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        },
    )


def run(args: argparse.Namespace) -> None:
    remote_only()
    os.umask(0o077)
    torch.set_num_threads(4)
    config = load_config(args.config)
    private(
        args.prepared,
        args.a6_run,
        args.a8_run,
        args.output,
        args.dataset_root,
        args.resource_approval,
    )
    cohort = verify(args.prepared, args.config, args.a6_run)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"] or not code["git_commit"]:
        raise ValueError("clean committed A9 scientific producer required")
    approval = json.loads(args.resource_approval.read_text())
    expected = {
        "study": STUDY,
        "approved": True,
        "completion_driven": True,
        "max_h100_hours": None,
        "max_service_units": None,
        "max_simultaneous_gpus": 1,
        "producer_commit": code["git_commit"],
        "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
        "config_sha256": sha256_file(args.config),
        "raw_local_downloads": False,
    }
    if any(approval.get(k) != v for k, v in expected.items()):
        raise ValueError("A9 completion-driven authorization or source lineage differs")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    budget = CompletionBudget(args.output)
    freeze(
        args.output / "protocol.json",
        {
            "config": config,
            "code": code,
            "approval": approval,
            "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
            "prompts": PROMPTS,
            "decoding": DECODING,
            "source_modules": {
                p.relative_to(Path(__file__).parent).as_posix(): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
        },
    )
    if not (args.output / "prepared").exists():
        shutil.copytree(args.prepared, args.output / "prepared")
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources = gpu_preflight({"study": "experiment-a6-jspace-followup-v1-h100"})
        checkpoint = checkpoint_preflight()
        basis, frozen, source = load_materials(args.a6_run)
        if checkpoint != source["checkpoint"]:
            raise ValueError("A9 pinned checkpoint bytes differ from A6")
        freeze(args.output / "checkpoint.json", checkpoint)
        freeze(args.output / "hardware.json", resources)
        split = load_cardd_split(args.dataset_root, "train")
        if (
            split.annotation_sha256
            != json.loads((args.prepared / "lineage.json").read_text())["train_annotation_sha256"]
        ):
            raise ValueError("TRAIN annotation source changed")
        annotations = {a.identity: a for a in split.images}
        runtime = ExperimentRuntime(PINNED_QWEN_7B)
        if runtime.dtype != torch.bfloat16 or len(runtime.architecture.decoder_blocks) != 28:
            raise ValueError("native BF16 pinned 28-block model required")
        contract = processor_contract(runtime.processor)
        old = json.loads(Path("configs/experiment-a6-v1-h100.json").read_text())
        if contract["implementation_sha256"] != old["processor_source_sha256"]:
            raise ValueError("processor implementation differs")
        freeze(args.output / "processor.json", contract)
        freeze(args.output / "vision-order.json", verify_vision_order())
        ids = load_artifact(args.a6_run / "dictionaries/jspace.pt")["eligible_ids"]
        if not ready(args.output / "readout.pt"):
            model: Any = runtime.model
            final_norm: Any = runtime.architecture.final_norm
            save_numerical(
                args.output / "readout.pt",
                {
                    "unembedding": model.get_output_embeddings().weight.detach().cpu(),
                    "gain": final_norm.weight.detach().cpu(),
                    "eligible_ids": ids,
                },
            )
        contexts = []
        for entry in cohort["fit"]:
            path = args.dataset_root / entry["relative_path"]
            if sha256_file(path) != entry["image_sha256"]:
                raise ValueError("fitting photograph changed")
            with Image.open(path) as opened:
                prepared = runtime.prepare(opened.convert("RGB"), entry["prompt_id"])
            contexts.append(prepared)
        dictionaries = fit(runtime, contexts, args.output, ids, budget)
        dictionaries.update(
            {
                "ordinary": frozen["ordinary"].to(runtime.device),
                "original_jspace": frozen["jspace"].to(runtime.device),
            }
        )
        random = load_artifact(args.prepared / "random-basis.pt")["vectors"]
        for stage in ("pilot", "geometry", "behavior"):
            if (args.output / stage / "completed.json").exists():
                continue
            if stage == "geometry" and not (args.output / "pilot-audit.json").exists():
                from .position_report import audit

                gate = audit(args.output, args.dataset_root, args.a6_run, stage="pilot")
                freeze(args.output / "pilot-audit.json", gate)
            for index, entry in enumerate(cohort[stage]):
                for prompt in PROMPTS:
                    execute_pair(
                        runtime,
                        entry,
                        annotations[entry["base_image_id"]],
                        args,
                        stage,
                        prompt,
                        basis,
                        dictionaries,
                        random,
                        budget,
                        stage != "geometry",
                    )
                save_progress(
                    args.output,
                    phase=stage,
                    completed_photos=index + 1,
                    planned_photos=len(cohort[stage]),
                )
            freeze(
                args.output / stage / "completed.json",
                {
                    "photos": len(cohort[stage]),
                    "prompt_pairs": len(cohort[stage]) * 2,
                    "logical_cells": len(CellStore(args.output / stage / "cells").rows())
                    if stage != "geometry"
                    else 0,
                },
            )
        freeze(
            args.output / "completed.json",
            {
                "scientific_workload_complete": True,
                "geometry_photos": 200,
                "behavior_photos": 60,
                "pilot_photos": 24,
                "test_split_used": False,
                "elapsed_time_is_not_a_stop_rule": True,
            },
        )
        save_progress(args.output, phase="completed", scientific_workload_complete=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in [
        "config",
        "prepared",
        "a6-run",
        "a8-run",
        "dataset-root",
        "resource-approval",
        "output",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
