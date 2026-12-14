"""Prepare immutable A8 inputs, or explicitly execute the approved A10 workload."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import shutil
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .artifacts import sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact import applied_quality, bf16_source, reconstruct
from .compact_data import save_numerical
from .compact_report import load_artifact
from .data.cardd import load_cardd_split
from .experiments import DECODING, PROMPTS, ExperimentRuntime, prepared_input_hash
from .followup_regions import annotation_masks
from .models.spatial import map_regions, processor_contract, region_site
from .remainder_study import (
    FROZEN,
    NEW_CONDITIONS,
    REUSED_CONDITIONS,
    STUDY,
    load_config,
    planned_assessments,
)
from .restoration_early_run import freeze
from .restoration_sites import aligned_rope, parity_check, prefill
from .restoration_sites_run import CellStore, ExecutionBudget, checkpoint_preflight, gpu_preflight
from .reusable import verify_traces
from .reusable_run import assess, persist, private
from .scaled_prepare import load_materials
from .scaled_prepare import verify_preparation as verify_a8_preparation
from .scaled_run import candidates
from .scaled_study import CONDITIONS as A8_CONDITIONS


def remote_only() -> None:
    marker = Path("/root/a10-bootstrap.json")
    if platform.system() != "Linux" or not marker.is_file():
        raise RuntimeError("A10 private artifacts and scientific computation stay on Chameleon")
    if json.loads(marker.read_text()).get("study") != STUDY:
        raise ValueError("wrong scientific worker scope")


def source_inventory() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/vlm_jspace", "uv.lock"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    names = {name for name in tracked if name.endswith(".py") or name == "uv.lock"}
    names.update(
        {
            "src/vlm_jspace/remainder_run.py",
            "src/vlm_jspace/remainder_study.py",
            "src/vlm_jspace/remainder_analysis.py",
            "configs/experiment-a10-remainder-v1.json",
            "configs/experiment-a8-v2.json",
            "configs/experiment-a6-v1-h100.json",
        }
    )
    return {name: sha256_file(root / name) for name in sorted(names)}


def protect_parents(output: Path, *parents: Path) -> None:
    destination = output.resolve()
    for parent in parents:
        resolved = parent.resolve()
        if (
            destination == resolved
            or destination.is_relative_to(resolved)
            or resolved.is_relative_to(destination)
        ):
            raise ValueError("output and immutable parent storage must be separate directories")


def construct_edits(
    base: torch.Tensor,
    native: torch.Tensor,
    positions: list[int],
    component: torch.Tensor,
    norm_target: float,
) -> dict[str, tuple[torch.Tensor, dict[str, Any]]]:
    """Subtract the unscaled component, then independently cast each one-shot edit."""
    if base.dtype != torch.bfloat16 or native.dtype != torch.bfloat16 or base.shape != native.shape:
        raise ValueError("aligned native BF16 states required")
    delta = native[positions].double() - base[positions].double()
    if component.shape != delta.shape or not torch.isfinite(component).all():
        raise ValueError("unscaled component must cover the exact selected positions")
    remainder = delta - component.double()
    identity_error = float((component.double() + remainder - delta).abs().max())
    if not torch.allclose(component.double() + remainder, delta, rtol=1e-12, atol=1e-12):
        raise ValueError("unscaled component-plus-remainder identity failed")
    # Recombining the terms can lose small values before the single BF16 write.
    full, _ = bf16_source(base, positions, delta)
    if not torch.equal(full[positions], native[positions]):
        raise ValueError("one-shot full change must reproduce native BF16")
    result = {}
    for name, edit, matched in (
        ("natural_j", component, False),
        ("natural_remainder", remainder, False),
        ("matched_remainder", remainder, True),
        ("matched_full", delta, True),
    ):
        _, unscaled = bf16_source(base, positions, edit)
        if matched and norm_target and not float(edit.norm()):
            result[name] = (
                base.clone(),
                {
                    **unscaled,
                    "norm_target": norm_target,
                    "scale": 0.0,
                    "norm_relative_error": 1.0,
                    "norm_match_valid": False,
                    "natural_edit_norm": 0.0,
                    "unscaled_bf16_edit_norm": unscaled["applied_bf16_edit_norm"],
                    "decomposition_identity_max_abs_error": identity_error,
                    "unavailable_reason": "zero_direction_cannot_match_nonzero_norm",
                },
            )
            continue
        source, application = bf16_source(
            base, positions, edit, norm_target=norm_target if matched else None
        )
        application.update(
            {
                "natural_edit_norm": float(edit.double().norm()),
                "unscaled_bf16_edit_norm": unscaled["applied_bf16_edit_norm"],
                "decomposition_identity_max_abs_error": identity_error,
                **applied_quality(delta, source, base, positions),
            }
        )
        result[name] = source, application
    return result


def _safe_hashes(root: Path, files: dict[str, str]) -> None:
    for name, expected in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or sha256_file(root / path) != expected:
            raise ValueError("frozen parent artifact changed")


def saved_component(parent: Path, key: list[str], dictionary: torch.Tensor) -> torch.Tensor:
    payload = load_artifact(parent / "components" / f"{stable_hash([*key, 'jspace_ols', 25])}.pt")
    if (payload["base_image_id"], payload["prompt_id"], payload["method"], payload["k"]) != (
        *key,
        "jspace_ols",
        25,
    ):
        raise ValueError("saved original J-OLS25 component identity differs")
    return reconstruct({**payload, "vectors": dictionary[payload["indices"]].double().cpu()})


def _parent_files(a8_run: Path, materials: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = json.loads((a8_run / "protocol.json").read_text())
    if (
        protocol["code"]["git_commit"] != FROZEN["a8_producer"]
        or protocol["code"]["git_dirty"]
        or sha256_file(a8_run / "protocol.json") != FROZEN["a8_protocol_sha256"]
        or sha256_file(a8_run / "prepared/manifest.json") != FROZEN["a8_prepared_sha256"]
        or protocol["prompts"] != PROMPTS
        or protocol["decoding"] != DECODING
    ):
        raise ValueError("audited A8 producer/input lineage required")
    for name in (
        "checkpoints.py",
        "experiments.py",
        "compact.py",
        "followup_regions.py",
        "models/hooks.py",
        "models/qwen_vl.py",
        "models/restoration.py",
        "models/spatial.py",
        "restoration_sites.py",
        "reusable_run.py",
    ):
        if sha256_file(Path(__file__).parent / name) != protocol["source_modules"].get(name):
            raise ValueError("parent model/hook/scoring helper changed; control reuse is unsafe")
    old_config = Path(__file__).resolve().parents[2] / "configs/experiment-a8-v2.json"
    cohorts, lineage = verify_a8_preparation(a8_run / "prepared", old_config, materials)
    ids = [r["base_image_id"] for stage in cohorts.values() for r in stage]
    if (
        len(cohorts["pilot"]) != 24
        or len(cohorts["evaluation"]) != 200
        or len(set(ids)) != 224
        or any(not p.startswith("train:") for p in ids)
    ):
        raise ValueError("all 224 frozen TRAIN photos required without outcome filtering")
    files: set[str] = {"protocol.json", "prepared/manifest.json", "prepared/cohorts.json"}
    for stage in ("pilot", "evaluation"):
        complete = json.loads((a8_run / stage / "completed.json").read_text())
        if complete["photos"] != len(cohorts[stage]) or complete["test_split_used"] is not False:
            raise ValueError("complete frozen A8 cohort required")
        conditions = (*A8_CONDITIONS, "zero", "native_copy") if stage == "pilot" else A8_CONDITIONS
        expected_keys = {
            (entry["base_image_id"], prompt, condition)
            for entry in cohorts[stage]
            for prompt in PROMPTS
            for condition in conditions
        }
        found_keys = set()
        for cell_path in sorted((a8_run / stage / "cells").glob("*.json")):
            cell = json.loads(cell_path.read_text())
            key_tuple = tuple(cell["cell_key"])
            if (
                key_tuple in found_keys
                or cell_path.stem != stable_hash(list(key_tuple))
                or cell["status"] != "completed"
            ):
                raise ValueError("duplicate, malformed or incomplete parent cell")
            found_keys.add(key_tuple)
            files.add(cell_path.relative_to(a8_run).as_posix())
        if found_keys != expected_keys or complete["logical_cells"] != len(expected_keys):
            raise ValueError("complete exact parent cell grid required")
        files.add(f"{stage}/completed.json")
        for entry in cohorts[stage]:
            for prompt in PROMPTS:
                key = [entry["base_image_id"], prompt]
                pair_path = f"{stage}/pairs/{stable_hash(key)}.json"
                state_path = f"{stage}/states/{stable_hash(key)}.pt"
                pair = json.loads((a8_run / pair_path).read_text())
                if pair["state_sha256"] != sha256_file(a8_run / state_path):
                    raise ValueError("parent state bytes changed")
                files.update({pair_path, state_path, str(Path(state_path).with_suffix(".json"))})
                component = f"{stage}/components/{stable_hash([*key, 'jspace_ols', 25])}.pt"
                files.update({component, str(Path(component).with_suffix(".json"))})
                for condition in ("clean", "masked", "native", *REUSED_CONDITIONS):
                    path = f"{stage}/cells/{stable_hash([*key, condition])}.json"
                    row = json.loads((a8_run / path).read_text())
                    if row["cell_key"] != [*key, condition] or row["status"] != "completed":
                        raise ValueError("complete matched parent reference/control required")
                    if row["input_state_sha256"] != pair["state_sha256"]:
                        raise ValueError("parent control state lineage differs")
                    files.add(path)
                    if condition in REUSED_CONDITIONS:
                        edit = f"{stage}/edits/{stable_hash([*key, condition])}.pt"
                        if row["application"]["artifact_sha256"] != sha256_file(a8_run / edit):
                            raise ValueError("parent applied edit changed")
                        files.update({edit, str(Path(edit).with_suffix(".json"))})
    return cohorts, {
        "a8": {name: sha256_file(a8_run / name) for name in sorted(files)},
        "materials": lineage["files"],
    }


def prepare(args: argparse.Namespace) -> None:
    remote_only()
    private(args.a8_run, args.materials, args.a8_archive, args.output)
    protect_parents(args.output, args.a8_run, args.materials, args.a8_archive)
    config = load_config(args.config)
    if args.output.exists():
        raise ValueError("use a new private preparation directory")
    if sha256_file(args.a8_archive) != config["a8_archive_sha256"]:
        raise ValueError("verified complete A8 archive required")
    cohorts, parents = _parent_files(args.a8_run, args.materials)
    selected_rows = 0
    for stage in ("pilot", "evaluation"):
        for entry in cohorts[stage]:
            for prompt in PROMPTS:
                key = [entry["base_image_id"], prompt]
                pair = json.loads(
                    (args.a8_run / stage / "pairs" / f"{stable_hash(key)}.json").read_text()
                )
                selected_rows += len(pair["site"]["positions"])
    payload_bytes = selected_rows * config["width"] * 2 * 5
    metadata_bytes = 3232 * 256 * 1024
    storage = {
        "selected_token_rows": selected_rows,
        "saved_applied_edits_per_pair": 5,
        "applied_bf16_payload_bytes": payload_bytes,
        "metadata_allowance_bytes": metadata_bytes,
        "estimated_additional_bytes": payload_bytes + metadata_bytes,
        "parent_files_bytes": sum((args.a8_run / p).stat().st_size for p in parents["a8"]),
        "free_bytes": shutil.disk_usage(args.output.parent).free,
        "reserve_bytes": config["reserve_disk_bytes"],
        "parent_archives_or_states_copied": False,
    }
    if storage["free_bytes"] < storage["estimated_additional_bytes"] + storage["reserve_bytes"]:
        raise OSError("preparation storage forecast would cross the 16 GiB reserve")
    args.output.mkdir(parents=True, mode=0o700)
    for name, value in (
        ("config.json", config),
        ("cohorts.json", cohorts),
        ("parents.json", parents),
        ("source.json", source_inventory()),
        ("storage.json", storage),
    ):
        freeze(args.output / name, value)
    freeze(
        args.output / "manifest.json",
        {
            "study": STUDY,
            "config_sha256": sha256_file(args.config),
            "files": {p.name: sha256_file(p) for p in sorted(args.output.iterdir())},
            "producer_source_sha256": stable_hash(source_inventory()),
            "a8_archive_sha256": config["a8_archive_sha256"],
            "max_physical_assessments": planned_assessments(),
            "assessment_counts": {
                "new_conditions": 1792,
                "reference_replays": 1344,
                "pilot_identity_controls": 96,
                "total_maximum": 3232,
                "additional_unscored_state_capture_prefill_forwards": 896,
                "reused_parent_logical_control_records": 1792,
            },
            "model_inference_performed": False,
            "test_split_used": False,
        },
    )
    print(json.dumps({"prepared_manifest_sha256": sha256_file(args.output / "manifest.json")}))


def validate_preparation(
    prepared: Path, a8_run: Path, materials: Path, config_path: Path
) -> dict[str, Any]:
    config = load_config(config_path)
    manifest = json.loads((prepared / "manifest.json").read_text())
    if (
        manifest["study"] != STUDY
        or manifest["config_sha256"] != sha256_file(config_path)
        or set(manifest["files"])
        != {"config.json", "cohorts.json", "parents.json", "source.json", "storage.json"}
        or manifest["max_physical_assessments"] != 3232
        or manifest["model_inference_performed"] is not False
        or manifest["a8_archive_sha256"] != config["a8_archive_sha256"]
        or manifest["test_split_used"] is not False
    ):
        raise ValueError("frozen A10 preparation differs")
    _safe_hashes(prepared, manifest["files"])
    if json.loads((prepared / "config.json").read_text()) != config:
        raise ValueError("prepared configuration changed")
    source = json.loads((prepared / "source.json").read_text())
    if source != source_inventory() or stable_hash(source) != manifest["producer_source_sha256"]:
        raise ValueError("reviewed producer source changed; prepare a new snapshot")
    parents = json.loads((prepared / "parents.json").read_text())
    _safe_hashes(a8_run, parents["a8"])
    _safe_hashes(materials, parents["materials"])
    cohorts, expected = _parent_files(a8_run, materials)
    if parents != expected or cohorts != json.loads((prepared / "cohorts.json").read_text()):
        raise ValueError("parent cohort or checksummed inventory changed")
    return cohorts


def verify_approval(args: argparse.Namespace) -> tuple[dict[str, Any], datetime]:
    if not args.execute:
        raise ValueError("run requires --execute and a separately authorized resource approval")
    approval: dict[str, Any] = json.loads(args.resource_approval.read_text())
    expected = {
        "study": STUDY,
        "approved": True,
        "gpu_count": 1,
        "max_physical_assessments": 3232,
        "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
        "producer_source_sha256": stable_hash(source_inventory()),
        "config_sha256": sha256_file(args.config),
        "new_dictionary_fitting": False,
        "test_split_used": False,
    }
    if any(approval.get(k) != v for k, v in expected.items()):
        raise ValueError("explicit approval must bind exact inputs, source and bounded workload")
    start = datetime.fromisoformat(approval["lease_starts_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(approval["lease_ends_at"].replace("Z", "+00:00"))
    hours, units = float(approval["max_h100_hours"]), float(approval["max_service_units"])
    rate = float(approval["h100_service_units_per_hour"])
    if (
        not start.tzinfo
        or not end.tzinfo
        or not all(math.isfinite(v) and v > 0 for v in (hours, units, rate))
        or not start <= datetime.now(UTC) < end - timedelta(minutes=20)
        or not 0 < (end - start).total_seconds() <= hours * 3600
        or hours * rate > units
    ):
        raise ValueError("approval requires a live bounded lease, preservation time and SU ceiling")
    return approval, end


def execute_pair(
    runtime: Any,
    annotation: Any,
    entry: dict[str, Any],
    prompt: str,
    dataset_root: Path,
    parent: Path,
    output: Path,
    dictionary: torch.Tensor,
    budget: Any,
    *,
    pilot: bool,
) -> None:
    key = [entry["base_image_id"], prompt]
    saved_pair = json.loads((parent / "pairs" / f"{stable_hash(key)}.json").read_text())
    path = dataset_root / annotation.relative_path
    if sha256_file(path) != entry["image_sha256"] or list(annotation.labels) != entry["labels"]:
        raise ValueError("frozen TRAIN photograph/annotations changed")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    target, damage, mask = annotation_masks(annotation, entry["focal_class"])
    masked_image = Image.composite(Image.new("RGB", image.size, (128, 128, 128)), image, target)
    clean, masked = runtime.prepare(image, prompt), runtime.prepare(masked_image, prompt)
    aligned_rope(runtime, clean, masked)
    mapping = map_regions(runtime.processor, clean, image, target, damage, identity=key[0], seed=17)
    positions = mapping["positions"]["lamp_region"]
    site = region_site(masked, positions)
    if (
        mask != saved_pair["mask"]
        or mapping != saved_pair["mapping"]
        or json.loads(json.dumps(asdict(site))) != saved_pair["site"]
        or prepared_input_hash(clean) != saved_pair["clean_input_sha256"]
        or prepared_input_hash(masked) != saved_pair["masked_input_sha256"]
    ):
        raise ValueError("exact parent inputs, masks and token maps must replay")
    _, clean_states, _ = prefill(runtime, clean, layers=[0])
    masked_logits, masked_states, _ = prefill(runtime, masked, layers=[0])
    state_path = parent / "states" / f"{stable_hash(key)}.pt"
    states = load_artifact(state_path)
    if not torch.equal(states["clean"], clean_states[0]) or not torch.equal(
        states["masked"], masked_states[0]
    ):
        raise ValueError("fresh native states differ from the saved parent")
    base, native = states["masked"], states["clean"]
    component = saved_component(parent, key, dictionary)
    parent_store, store = CellStore(parent / "cells"), CellStore(output / "cells")
    svd = parent_store.get([*key, "svd_k25"])
    if svd is None:
        raise ValueError("matched SVD parent missing")
    edits = construct_edits(base, native, positions, component, svd["application"]["norm_target"])
    answers = candidates(entry["labels"], entry["focal_class"])
    native_source, native_application = bf16_source(
        base, positions, native[positions].double() - base[positions].double()
    )
    planned = ["clean", "masked", "native", *(["sham", "zero"] if pilot else []), *NEW_CONDITIONS]
    for condition in planned:
        budget.check()
        source, application = edits.get(condition, (None, {}))
        if condition == "native":
            source, application = native_source, native_application
        prepared, actual_image = (clean, image) if condition == "clean" else (masked, masked_image)
        actual_site = None if condition == "clean" else site
        metadata = {
            "base_image_id": key[0],
            "prompt_id": prompt,
            "condition": condition,
            "focal_class": entry["focal_class"],
            "true_labels": entry["labels"],
            "site": asdict(actual_site) if actual_site else None,
            "input_state_sha256": sha256_file(state_path),
            "physical_assessment": True,
            "application": application,
        }
        if source is not None:
            artifact = output / "edits" / f"{stable_hash([*key, condition])}.pt"
            application["artifact_sha256"] = save_numerical(
                artifact, {"applied_rows": source[positions].clone()}
            )
        if not application.get("norm_match_valid", True):
            if store.get([*key, condition]) is None:
                store.put(
                    [*key, condition],
                    {
                        **metadata,
                        "status": "unavailable",
                        "physical_assessment": False,
                        "reason": "bf16_norm_tolerance_unmet",
                    },
                )
            continue

        def produce(
            actual_image: Any = actual_image,
            prepared: Any = prepared,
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
                answers,
                masked_logits,
                actual_site,
                source,
                condition == "zero",
            )
            if actual_site:
                verify_traces({**metadata, **result}, application.get("applied_bf16_edit_norm", 0))
            if condition in ("clean", "masked", "native"):
                previous = parent_store.get([*key, condition])
                if previous is None:
                    raise ValueError("parent reference missing")
                parity_check(previous, result, 1e-5)
            if condition in ("sham", "zero"):
                previous = store.get([*key, "masked"])
                if previous is None:
                    raise ValueError("masked replay missing")
                parity_check(previous, result, 1e-5)
                if result["next_token"]["max_abs_logit_error"] > 1e-5:
                    raise ValueError("identity control changes next-token logits")
            return result

        persist(store, [*key, condition], budget, metadata, produce)


def run(args: argparse.Namespace) -> None:
    remote_only()
    private(
        args.prepared,
        args.a8_run,
        args.materials,
        args.dataset_root,
        args.output,
        args.resource_approval,
    )
    protect_parents(args.output, args.prepared, args.a8_run, args.materials, args.dataset_root)
    config = load_config(args.config)
    approval, end = verify_approval(args)
    cohorts = validate_preparation(args.prepared, args.a8_run, args.materials, args.config)
    _, dictionaries, fitting = load_materials(args.materials)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        args.output / "protocol.json",
        {
            "study": STUDY,
            "config": config,
            "code": {"source_sha256": stable_hash(source_inventory())},
            "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
            "parent_protocol_sha256": config["a8_protocol_sha256"],
            "parent_prepared_manifest_sha256": config["a8_prepared_sha256"],
            "approval": approval,
            "prompts": PROMPTS,
            "decoding": DECODING,
        },
    )
    if not (args.output / "prepared").exists():
        shutil.copytree(args.prepared, args.output / "prepared")
    validate_preparation(args.output / "prepared", args.a8_run, args.materials, args.config)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(
            args.output,
            {**config, "execution_budget_seconds": float(approval["max_h100_hours"]) * 3600},
            end - timedelta(minutes=20),
        )
        try:
            gpu_preflight({"study": "experiment-a6-jspace-followup-v1-h100"})
            if checkpoint_preflight() != fitting["checkpoint"]:
                raise ValueError("checkpoint bytes differ from the frozen parent")
            split = load_cardd_split(args.dataset_root, "train")
            if split.annotation_sha256 != config["train_annotation_sha256"]:
                raise ValueError("TRAIN annotation hash differs")
            annotations = {a.identity: a for a in split.images}
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if (
                runtime.dtype != torch.bfloat16
                or len(runtime.architecture.decoder_blocks) != 28
                or any(p.requires_grad for p in runtime.model.parameters())
            ):
                raise ValueError("frozen native BF16 model required")
            old = json.loads(
                (
                    Path(__file__).resolve().parents[2] / "configs/experiment-a6-v1-h100.json"
                ).read_text()
            )
            if (
                processor_contract(runtime.processor)["implementation_sha256"]
                != old["processor_source_sha256"]
            ):
                raise ValueError("pinned parent processor required")
            for stage in ("pilot", "evaluation"):
                directory = args.output / stage
                for entry in cohorts[stage]:
                    for prompt in PROMPTS:
                        execute_pair(
                            runtime,
                            annotations[entry["base_image_id"]],
                            entry,
                            prompt,
                            args.dataset_root,
                            args.a8_run / stage,
                            directory,
                            dictionaries["jspace"],
                            budget,
                            pilot=stage == "pilot",
                        )
                freeze(
                    directory / "completed.json",
                    {
                        "photos": len(cohorts[stage]),
                        "logical_cells": len(CellStore(directory / "cells").rows()),
                        "test_split_used": False,
                    },
                )
            budget.finish("completed")
        except BaseException as exc:
            budget.finish("failed", f"{type(exc).__name__}: {exc}")
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "run"):
        sub = subparsers.add_parser(command)
        for name in ("config", "a8-run", "materials", "output"):
            sub.add_argument("--" + name, required=True, type=Path)
        if command == "prepare":
            sub.add_argument("--a8-archive", required=True, type=Path)
        else:
            for name in ("prepared", "dataset-root", "resource-approval"):
                sub.add_argument("--" + name, required=True, type=Path)
            sub.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    (prepare if args.command == "prepare" else run)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
