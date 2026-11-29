"""A11 private, frozen-geometry preparation and bounded single-H100 execution."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from . import spatial_steering_v2 as v2
from .artifacts import collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .compact_data import save_numerical
from .data.cardd import CardDImage, load_cardd_split
from .experiments import DECODING, PROMPTS, ExperimentRuntime, prepared_input_hash
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import load_qwen_processor, prepare_qwen_input
from .models.restoration import RestorationSite
from .models.spatial import processor_contract, region_site
from .restoration_early_run import freeze
from .restoration_sites import logit_comparison, parity_check, prefill
from .restoration_sites_run import CellStore, ExecutionBudget, checkpoint_preflight, gpu_preflight
from .reusable import application as a7_application
from .reusable import verify_traces
from .reusable_run import assess, candidates, persist, private
from .reusable_run import prepared_material as a7_prepared_material
from .spatial_steering import (
    CONDITIONS,
    EXACT_DIRECTIONS_FORMAT,
    STUDY,
    STUDY_V2,
    annotation_geometry,
    annotation_mapping,
    application,
    cohort_pairs,
    load_config,
)

A7_MANIFEST_SHA256 = "a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8"
SCIENTIFIC_CELLS = 192
ENGINEERING_CELLS = 32
ENGINEERING_UNITS = 36


def forecast(seconds_per_unit: float = 5.0) -> dict[str, Any]:
    if not math.isfinite(seconds_per_unit) or seconds_per_unit <= 0:
        raise ValueError("positive measured rate required")
    rate = max(5.0, seconds_per_unit)
    return {
        "scientific_cells": SCIENTIFIC_CELLS,
        "engineering_assessments": ENGINEERING_CELLS,
        "engineering_final_block_checks": 4,
        "engineering_work_units": ENGINEERING_UNITS,
        "total_work_units": SCIENTIFIC_CELLS + ENGINEERING_UNITS,
        "seconds_per_unit": rate,
        "buffered_assessment_seconds": 228 * rate * 1.25,
        "setup_allowance_seconds": 600,
        "preservation_allowance_seconds": 900,
        "total_planning_seconds": 228 * rate * 1.25 + 1500,
        "minimum_free_disk_bytes": 2 * 1024**3,
        "a11_execution_measured": False,
        "historical_a7_runner_seconds": 535.270841514,
        "historical_a7_worker_seconds": 611.64103,
    }


def execution_host() -> None:
    """Model execution and v1 preparation require the approved Linux host."""
    if platform.system() != "Linux":
        raise ValueError("A11 real-data preparation/execution requires approved Linux storage")
    offline()


def offline() -> None:
    if any(os.environ.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ValueError("require HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1; no downloads")


def verify_processor_contract(contract: Mapping[str, Any]) -> None:
    previous = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/experiment-a6-v1-h100.json").read_text()
    )
    if contract["implementation_sha256"] != previous["processor_source_sha256"]:
        raise ValueError("pinned A5/A7 processor implementation hashes differ")


def producer_sources() -> dict[str, str]:
    root = Path.cwd().resolve()
    source = Path(__file__).resolve().parent
    if source != root / "src/vlm_jspace":
        raise ValueError("execution must import modules from the clean producer checkout")
    committed = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "src/vlm_jspace"], text=True
    ).splitlines()
    expected = {name.removeprefix("src/vlm_jspace/") for name in committed if name.endswith(".py")}
    modules = {p.relative_to(source).as_posix(): sha256_file(p) for p in source.rglob("*.py")}
    if set(modules) != expected:
        raise ValueError("producer module inventory must be fully committed")
    for name, digest in modules.items():
        raw = subprocess.check_output(["git", "show", f"HEAD:src/vlm_jspace/{name}"])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("imported producer module bytes differ from committed source")
    return modules


def entry(annotation: CardDImage, root: Path) -> dict[str, Any]:
    if annotation.split != "train" or not annotation.eligible:
        raise ValueError("only eligible TRAIN photographs are permitted")
    return {
        "base_image_id": annotation.identity,
        "relative_path": annotation.relative_path.as_posix(),
        "image_sha256": sha256_file(root / annotation.relative_path),
        "width": annotation.width,
        "height": annotation.height,
        "labels": list(annotation.labels),
        "stratum": "positive" if "lamp broken" in annotation.labels else "negative",
    }


def verify_entry(record: Mapping[str, Any], annotation: CardDImage, root: Path) -> None:
    if entry(annotation, root) != dict(record):
        raise ValueError(f"frozen TRAIN photo/annotation changed: {record['base_image_id']}")


def exclusion_bytes(
    identities: set[str], annotations: Mapping[str, CardDImage], root: Path
) -> dict[str, str]:
    if not identities.issubset(annotations) or any(
        annotations[i].split != "train" for i in identities
    ):
        raise ValueError("A11-v2 exclusions must resolve to frozen TRAIN identities")
    return {i: sha256_file(root / annotations[i].relative_path) for i in sorted(identities)}


def engineering_cohort(
    annotations: Sequence[CardDImage],
    cohort: Mapping[str, Any],
    prototype: Mapping[str, Any],
    lineage: Mapping[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Prespecify previously exposed, disjoint engineering photos without model answers."""
    excluded = {r["base_image_id"] for r in cohort["photographs"]} | set(
        prototype["training_images"]
    )
    exposed = set(lineage["excluded_original_images"])
    chosen = []
    for positive in (True, False):
        eligible = [
            a
            for a in annotations
            if a.split == "train"
            and a.eligible
            and a.identity in exposed
            and a.identity not in excluded
            and ("lamp broken" in a.labels) == positive
        ]
        eligible.sort(
            key=lambda a: (
                not (positive and a.identity == lineage["engineering_image"]),
                stable_hash([17, STUDY, "engineering", positive, a.identity]),
            )
        )
        if not eligible:
            raise ValueError(
                f"missing previously exposed disjoint TRAIN engineering stratum {positive}"
            )
        chosen.append(entry(eligible[0], root))
    if len({r["image_sha256"] for r in chosen}) != 2 or {r["image_sha256"] for r in chosen} & {
        r["image_sha256"] for r in cohort["photographs"]
    }:
        raise ValueError("engineering photographs contain duplicate scientific/photo bytes")
    return {"photographs": chosen, "selected_before_inference": True}


def freeze_geometry(
    records: Sequence[Mapping[str, Any]],
    annotations: Mapping[str, CardDImage],
    root: Path,
    processor: Any,
    model_config: Any,
) -> dict[str, Any]:
    """Build every support with the processor only, before a model can be loaded."""
    if len(records) == 2 and [r["stratum"] for r in records] == ["positive", "negative"]:
        pairing = {records[1]["base_image_id"]: records[0]["base_image_id"]}
    else:
        pairing = cohort_pairs(records)
    ordered = sorted(records, key=lambda r: r["stratum"] != "positive")
    result: dict[str, Any] = {}
    for record in ordered:
        identity = record["base_image_id"]
        verify_entry(record, annotations[identity], root)
        geometry: dict[str, Any] = {}
        with Image.open(root / record["relative_path"]) as raw:
            image = raw.convert("RGB")
            if image.size != (record["width"], record["height"]):
                raise ValueError("decoded dimensions differ from frozen TRAIN annotation")
            for prompt in PROMPTS:
                prepared = prepare_qwen_input(processor, model_config, PROMPTS[prompt], image=image)
                paired = result[pairing[identity]][prompt] if identity in pairing else None
                mapped = annotation_geometry(
                    annotations[identity],
                    prepared,
                    processor,
                    image,
                    image_sha256=record["image_sha256"],
                    paired_positive_support=paired,
                )
                geometry[prompt] = {
                    **mapped,
                    "prepared_input_sha256": prepared_input_hash(prepared),
                }
        first, second = (geometry[p] for p in PROMPTS)
        if any(
            first[k] != second[k]
            for k in ("merged_grid_rc", "target_grid_indices", "wrong_grid_indices")
        ):
            raise ValueError("prompt-specific grids/supports disagree; no geometry fallback")
        result[identity] = geometry
    return result


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Prepare exact A7 inputs and all TRAIN-only geometry; load no model weights."""
    os.umask(0o077)
    config = load_config(args.config)
    version_two = config["study"] == STUDY_V2
    if version_two:
        offline()
    else:
        execution_host()
    private(args.a7_prepared, args.dataset_root, args.output)
    if args.output.exists():
        raise ValueError("preparation requires a new private directory")
    if sha256_file(args.a7_prepared / "manifest.json") != A7_MANIFEST_SHA256:
        raise ValueError("exact preserved A7 prepared manifest is required")
    a7_options = {"pinned_manifest_sha256": A7_MANIFEST_SHA256} if version_two else {}
    proto, cohort, lineage = a7_prepared_material(
        args.a7_prepared, args.a7_prepared / "config.json", **a7_options
    )
    split = load_cardd_split(args.dataset_root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("TRAIN annotation SHA differs")
    annotations = {a.identity: a for a in split.images}
    pilots = engineering_cohort(split.images, cohort, proto, lineage, args.dataset_root)
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(
        PINNED_QWEN_7B.model_id, revision=PINNED_QWEN_7B.model_revision, local_files_only=True
    )
    processor = load_qwen_processor(PINNED_QWEN_7B)
    contract = processor_contract(processor)
    verify_processor_contract(contract)
    original = cohort
    selection = None
    if version_two:
        exclusions = exclusion_bytes(
            v2.excluded_ids(proto, lineage, pilots), annotations, args.dataset_root
        )

        def read_maps(record: Mapping[str, Any]) -> dict[str, Any]:
            annotation = annotations[record["base_image_id"]]
            maps = {}
            with Image.open(args.dataset_root / record["relative_path"]) as raw:
                image = raw.convert("RGB")
                for prompt, template in PROMPTS.items():
                    prepared = prepare_qwen_input(processor, model_config, template, image=image)
                    maps[prompt] = {
                        **annotation_mapping(
                            annotation,
                            prepared,
                            processor,
                            image,
                            image_sha256=record["image_sha256"],
                        ),
                        "prepared_input_sha256": prepared_input_hash(prepared),
                    }
            return maps

        cohort, science, selection = v2.select_cohort(
            original,
            split.images,
            lambda identity: entry(annotations[identity], args.dataset_root),
            read_maps,
            exclusions,
        )
        selection["random_direction_sha256"] = tensor_material_sha256(
            v2.frozen_random(args.a7_prepared)
        )
    else:
        science = freeze_geometry(
            cohort["photographs"], annotations, args.dataset_root, processor, model_config
        )
    geometry = {
        "frozen_before_inference": True,
        "photographs": science,
        "engineering": freeze_geometry(
            pilots["photographs"], annotations, args.dataset_root, processor, model_config
        ),
    }
    if selection is not None:
        v2.validate_selection(original, cohort, pilots, proto, lineage, geometry, selection)
    args.output.mkdir(parents=True, mode=0o700)
    a7_manifest = json.loads((args.a7_prepared / "manifest.json").read_text())
    (args.output / "a7").mkdir()
    for name in (*a7_manifest["files"], "manifest.json"):
        shutil.copyfile(args.a7_prepared / name, args.output / "a7" / name)
    shutil.copyfile(args.config, args.output / "config.json")
    freeze(args.output / "cohort.json", cohort)
    freeze(args.output / "engineering-cohort.json", pilots)
    freeze(args.output / "geometry.json", geometry)
    freeze(args.output / "processor.json", contract)
    if selection is not None:
        freeze(args.output / "selection.json", selection)
    freeze(
        args.output / "manifest.json",
        {
            "study": config["study"],
            "config_sha256": sha256_file(args.config),
            "a7_prepared_manifest_sha256": A7_MANIFEST_SHA256,
            "files": {
                p.relative_to(args.output).as_posix(): sha256_file(p)
                for p in sorted(args.output.rglob("*"))
                if p.is_file()
            },
            "scientific_cells": SCIENTIFIC_CELLS,
            "engineering_work_units": ENGINEERING_UNITS,
            "model_inference_performed": False,
            "test_split_used": False,
        },
    )
    return {
        "prepared_manifest_sha256": sha256_file(args.output / "manifest.json"),
        "geometry_sha256": sha256_file(args.output / "geometry.json"),
        "photographs": 16,
        "engineering_photographs": 2,
        "forecast": forecast(),
    }


def prepared_material(
    directory: Path, config_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = load_config(config_path)
    manifest = json.loads((directory / "manifest.json").read_text())
    files = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and p != directory / "manifest.json"
    }
    if (
        manifest.get("study") != config["study"]
        or manifest.get("config_sha256") != sha256_file(config_path)
        or manifest.get("a7_prepared_manifest_sha256") != A7_MANIFEST_SHA256
        or set(manifest.get("files", {})) != files
        or json.loads((directory / "config.json").read_text()) != config
    ):
        raise ValueError("A11 prepared inventory/config differs")
    for name, digest in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or sha256_file(directory / path) != digest:
            raise ValueError("A11 prepared file changed/unsafe")
    if sha256_file(directory / "a7/manifest.json") != A7_MANIFEST_SHA256:
        raise ValueError("A7 manifest changed")
    version_two = config["study"] == STUDY_V2
    a7_options = {"pinned_manifest_sha256": A7_MANIFEST_SHA256} if version_two else {}
    proto, original, lineage = a7_prepared_material(
        directory / "a7", directory / "a7/config.json", **a7_options
    )
    cohort = json.loads((directory / "cohort.json").read_text())
    if not version_two and cohort != original:
        raise ValueError("A11 must preserve exact saved A7 cohort")
    pilots = json.loads((directory / "engineering-cohort.json").read_text())
    geometry = json.loads((directory / "geometry.json").read_text())
    banned = {r["base_image_id"] for r in cohort["photographs"]} | set(proto["training_images"])
    if (
        pilots.get("selected_before_inference") is not True
        or [r["stratum"] for r in pilots["photographs"]] != ["positive", "negative"]
        or len({r["base_image_id"] for r in pilots["photographs"]}) != 2
        or any(
            r["base_image_id"] in banned
            or r["base_image_id"] not in lineage["excluded_original_images"]
            or not r["base_image_id"].startswith("train:")
            for r in pilots["photographs"]
        )
        or geometry.get("frozen_before_inference") is not True
    ):
        raise ValueError("engineering separation/frozen geometry invalid")
    for kind, selected in (("photographs", cohort), ("engineering", pilots)):
        if set(geometry[kind]) != {r["base_image_id"] for r in selected["photographs"]}:
            raise ValueError("geometry photograph inventory differs")
        for record in selected["photographs"]:
            maps = geometry[kind][record["base_image_id"]]
            if set(maps) != set(PROMPTS) or any(
                maps[p]["image_sha256"] != record["image_sha256"]
                or maps[p]["stratum"] != record["stratum"]
                or set(maps[p]["positions"]) != set(CONDITIONS)
                or not maps[p].get("prepared_input_sha256")
                for p in PROMPTS
            ):
                raise ValueError("geometry prompt/photo/support inventory differs")
    if version_two:
        if (
            manifest.get("model_inference_performed") is not False
            or manifest.get("test_split_used") is not False
            or manifest.get("scientific_cells") != SCIENTIFIC_CELLS
            or manifest.get("engineering_work_units") != ENGINEERING_UNITS
            or "selection.json" not in files
        ):
            raise ValueError("A11-v2 private preparation lacks frozen selection proof")
        selection = json.loads((directory / "selection.json").read_text())
        v2.validate_selection(original, cohort, pilots, proto, lineage, geometry, selection)
        if selection["random_direction_sha256"] != tensor_material_sha256(
            v2.frozen_random(directory / "a7")
        ):
            raise ValueError("A11-v2 frozen seed-1 direction digest differs")
    return proto, cohort, lineage, geometry, pilots


def approval(path: Path, prepared: Path, config: Path, producer: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "study": load_config(config)["study"],
        "approved": True,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "max_model_fit_seconds": 0,
        "exclusive_owned_gpu_verified": True,
        "final_test_untouched": True,
        "producer_commit": producer,
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "config_sha256": sha256_file(config),
    }
    if (
        any(value.get(k) != v for k, v in fixed.items())
        or not 0 < value.get("max_hours", 0) <= 1
        or not 0 < value.get("max_project_service_units", 0) <= 4
        or not isinstance(value.get("scientific_reviewer"), str)
        or not value["scientific_reviewer"].strip()
    ):
        raise ValueError("A11-specific one-H100/one-hour authorization is required")
    return value


def execute_pair(
    runtime: Any,
    image: Image.Image,
    record: Mapping[str, Any],
    prompt: str,
    prototype: Mapping[str, Any],
    geometry: Mapping[str, Any],
    output: Path,
    budget: Any,
    *,
    engineering: bool = False,
    random_direction: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    prepared = runtime.prepare(image, prompt)
    if prepared_input_hash(prepared) != geometry["prepared_input_sha256"]:
        raise ValueError("runtime input differs from frozen pre-inference geometry")
    directions = output / "directions"
    collection = output / "engineering" if engineering else output

    def record_direction(direction: torch.Tensor, digest: str) -> None:
        save_numerical(directions / f"{digest}.pt", {"direction": direction.detach().cpu().clone()})

    all_site = RestorationSite.from_prepared(prepared, 0, "image")
    reference, native, _ = prefill(runtime, prepared, layers=[0])
    base = native[0]
    identity = record["base_image_id"]
    pair_key = [identity, prompt]
    input_sha = save_numerical(
        collection / "inputs" / (stable_hash(pair_key) + ".pt"),
        {
            "baseline_state": base,
            "positions": list(all_site.positions),
            "prefix_length": all_site.prefix_length,
            **{"input__" + k: v.cpu() for k, v in prepared.model_inputs.items()},
        },
    )
    store = CellStore(collection / "cells")
    answers = candidates(list(record["labels"]))
    planned = (*CONDITIONS, "zero", "native_copy") if engineering else CONDITIONS
    rows: list[dict[str, Any]] = []
    target_norm: float | None = None
    for condition in planned:
        key = [identity, prompt, condition]
        positions = geometry["positions"].get(condition, list(all_site.positions))
        site = region_site(prepared, positions) if positions else all_site
        metadata = {
            "base_image_id": identity,
            "prompt_id": prompt,
            "condition": condition,
            "stratum": record["stratum"],
            "true_labels": list(record["labels"]),
            "input_artifact_sha256": input_sha,
            "prepared_input_sha256": prepared_input_hash(prepared),
            "selection_sha256": geometry["selection_sha256"],
            "site": asdict(site),
            "application": {},
        }
        reason = geometry.get("unavailable", {}).get(condition)
        if condition == "target_region_random" and target_norm is None:
            reason = "target_prototype_unavailable_for_norm_matching"
        if reason:
            previous = store.get(key)
            value = {**metadata, "status": "unavailable", "reason": reason}
            rows.append(previous if previous is not None else store.put(key, value))
            continue
        source = None
        applied: dict[str, Any] = {}
        try:
            if condition == "native_copy":
                source = base
            elif condition not in ("baseline", "sham", "zero"):
                source, applied = application(
                    base,
                    prepared,
                    prototype=prototype,
                    evaluation_image=identity,
                    condition=condition,
                    geometry=geometry,
                    norm_target=target_norm if condition == "target_region_random" else None,
                    record_direction=record_direction,
                    random_direction=random_direction,
                )
                if engineering and condition == "all_image_prototype":
                    replay, expected = a7_application(
                        base, prepared, prototype=prototype, evaluation_image=identity
                    )
                    if not torch.equal(source, replay) or any(
                        applied[k] != expected[k]
                        for k in ("source_sha256", "scale", "applied_bf16_edit_norm")
                    ):
                        raise ValueError("A11 all-image source differs from A7 byte parity")
                    applied["a7_all_image_parity_passed"] = True
            if source is not None:
                applied["artifact_sha256"] = save_numerical(
                    collection / "edits" / (stable_hash(key) + ".pt"),
                    {
                        "applied_rows": source[list(site.positions)].clone(),
                        "application": dict(applied),
                    },
                )
            metadata["application"] = applied
        except Exception as exc:
            if store.get(key) is None:
                store.put(
                    key,
                    {**metadata, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"},
                )
            raise
        if not applied.get("norm_match_valid", True):
            previous = store.get(key)
            value = {**metadata, "status": "unavailable", "reason": "bf16_norm_tolerance_unmet"}
            rows.append(previous if previous is not None else store.put(key, value))
            continue
        if condition == "target_region_prototype":
            target_norm = float(applied["applied_bf16_edit_norm"])

        def produce(
            condition: str = condition,
            source: torch.Tensor | None = source,
            site: RestorationSite = site,
            metadata: Mapping[str, Any] = metadata,
            applied: Mapping[str, Any] = applied,
        ) -> dict[str, Any]:
            value = assess(
                runtime,
                image,
                prompt,
                prepared,
                answers,
                reference,
                None if condition == "baseline" else site,
                source,
                condition == "zero",
            )
            if condition != "baseline":
                verify_traces(
                    {**metadata, **value}, float(applied.get("applied_bf16_edit_norm", 0))
                )
            return value

        rows.append(persist(store, key, budget, metadata, produce))
    baseline = rows[0]
    for row in rows:
        if row["condition"] in ("sham", "zero", "native_copy"):
            parity_check(baseline, row, 1e-5)
            if row["next_token"]["max_abs_logit_error"] > 1e-5:
                raise ValueError("identity changed initial logits")
    if engineering:
        logits, states, _ = prefill(runtime, prepared, layers=[27])
        changed, _, _ = prefill(
            runtime,
            prepared,
            site=RestorationSite.from_prepared(prepared, 27, "prefix"),
            states=states,
        )
        comparison = logit_comparison(logits, changed)
        if comparison["max_abs_logit_error"] > 1e-5:
            raise ValueError("existing final-block numerical sanity failed")
        save_numerical(
            collection / "final-logits" / (stable_hash(pair_key) + ".pt"),
            {"reference": logits, "changed": changed},
        )
    return rows


def directory_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def storage_admission(output: Path, remaining: int, bytes_per_cell: float) -> dict[str, Any]:
    projected = math.ceil(remaining * bytes_per_cell * 1.25)
    free = shutil.disk_usage(output).free
    record = {
        "remaining_scientific_cells": remaining,
        "measured_engineering_bytes_per_assessment": bytes_per_cell,
        "projected_remaining_output_bytes_with_25pct_margin": projected,
        "minimum_free_disk_bytes": 2 * 1024**3,
        "free_disk_bytes": free,
        "admitted": free >= projected + 2 * 1024**3,
    }
    sequence = len(list(output.glob("storage-admission-*.json")))
    freeze(output / f"storage-admission-{sequence:04d}.json", record)
    if not record["admitted"]:
        raise OSError("projected A11 outputs plus margin would cross the 2 GiB free-space floor")
    return record


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    execution_host()
    torch.set_num_threads(4)
    config = load_config(args.config)
    private(args.prepared, args.output, args.dataset_root, args.resource_approval)
    prototype, cohort, lineage, geometry, pilots = prepared_material(args.prepared, args.config)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"] or not code["git_commit"]:
        raise ValueError("GPU execution requires an immutable clean producer checkout")
    modules = producer_sources()
    authorized = approval(args.resource_approval, args.prepared, args.config, code["git_commit"])
    end = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if (
        end.tzinfo is None
        or not 900 < (end - datetime.now(UTC)).total_seconds() <= authorized["max_hours"] * 3600
    ):
        raise ValueError("deadline must leave preservation time inside A11 authorization")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze(
        args.output / "protocol.json",
        {
            "study": config["study"],
            "exact_directions_format": EXACT_DIRECTIONS_FORMAT,
            "config": config,
            "config_sha256": sha256_file(args.config),
            "code": code,
            "prompts": PROMPTS,
            "decoding": DECODING,
            "prepared_manifest_sha256": sha256_file(args.prepared / "manifest.json"),
            "approval_sha256": sha256_file(args.resource_approval),
            "reservation_ends_at": end.isoformat(),
            "source_modules": modules,
            "exploratory": True,
            "test_split_used": False,
        },
    )
    for source in sorted(args.prepared.rglob("*")):
        if source.is_file():
            dest = args.output / "prepared" / source.relative_to(args.prepared)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and sha256_file(dest) != sha256_file(source):
                raise ValueError("resume preparation differs")
            if not dest.exists():
                shutil.copyfile(source, dest)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(args.output, config, end - timedelta(seconds=900))
        try:
            resources = gpu_preflight({**config, "study": "experiment-a6-jspace-followup-v1-h100"})
            checkpoint = checkpoint_preflight()
            if checkpoint != lineage["checkpoint"]:
                raise ValueError("checkpoint bytes differ from original A7 lineage")
            freeze(args.output / "checkpoint.json", checkpoint)
            split = load_cardd_split(args.dataset_root, "train")
            if split.annotation_sha256 != config["train_annotation_sha256"]:
                raise ValueError("TRAIN annotation changed")
            annotations = {a.identity: a for a in split.images}
            for selected in (cohort, pilots):
                for record in selected["photographs"]:
                    verify_entry(record, annotations[record["base_image_id"]], args.dataset_root)
            random_direction = None
            if config["study"] == STUDY_V2:
                prepared_dir = args.output / "prepared"
                selection = json.loads((prepared_dir / "selection.json").read_text())
                if selection["excluded_photo_sha256_by_id"] != exclusion_bytes(
                    v2.excluded_ids(prototype, lineage, pilots), annotations, args.dataset_root
                ):
                    raise ValueError("A11-v2 frozen TRAIN exclusion bytes changed")
                random_direction = v2.frozen_random(prepared_dir / "a7")
                if tensor_material_sha256(random_direction) != selection["random_direction_sha256"]:
                    raise ValueError("A11-v2 frozen seed-1 direction digest differs")
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if (
                runtime.dtype != torch.bfloat16
                or len(runtime.architecture.decoder_blocks) != 28
                or any(p.requires_grad for p in runtime.model.parameters())
            ):
                raise ValueError("native BF16 frozen 28-block model required")
            contract = processor_contract(runtime.processor)
            verify_processor_contract(contract)
            if contract != json.loads((args.prepared / "processor.json").read_text()):
                raise ValueError("runtime processor differs from frozen geometry processor")
            freeze(args.output / "processor.json", contract)
            qa_path = args.output / "engineering.json"
            if qa_path.exists():
                qa = json.loads(qa_path.read_text())
                if qa.get("passed") is not True or qa.get("measured_work_units") != 36:
                    raise ValueError("saved A11 engineering gate invalid")
            else:
                budget.admit("engineering", ENGINEERING_UNITS, 5.0)
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                for record in pilots["photographs"]:
                    for prompt in PROMPTS:
                        with Image.open(args.dataset_root / record["relative_path"]) as raw:
                            rows = execute_pair(
                                runtime,
                                raw.convert("RGB"),
                                record,
                                prompt,
                                prototype,
                                geometry["engineering"][record["base_image_id"]][prompt],
                                args.output,
                                budget,
                                engineering=True,
                                random_direction=random_direction,
                            )
                        if any(r["status"] != "completed" for r in rows):
                            raise ValueError("engineering control unavailable; science not started")
                elapsed = time.perf_counter() - started
                qa = {
                    "passed": True,
                    "measured_work_units": ENGINEERING_UNITS,
                    "measured_assessments": ENGINEERING_CELLS,
                    "final_block_checks": 4,
                    "elapsed_seconds": elapsed,
                    "seconds_per_unit": max(5.0, elapsed / ENGINEERING_UNITS),
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "derived_output_bytes": directory_bytes(args.output / "engineering"),
                }
                qa["bytes_per_assessment"] = qa["derived_output_bytes"] / ENGINEERING_CELLS
                qa["forecast"] = forecast(qa["seconds_per_unit"])
                freeze(qa_path, qa)
            science_store = CellStore(args.output / "cells")
            remaining = SCIENTIFIC_CELLS - len(science_store.rows())
            budget.admit("science", remaining, qa["seconds_per_unit"])
            storage_admission(args.output, remaining, qa["bytes_per_assessment"])
            for record in cohort["photographs"]:
                for prompt in PROMPTS:
                    pending = sum(
                        science_store.get([record["base_image_id"], prompt, c]) is None
                        for c in CONDITIONS
                    )
                    budget.admit("next-pair", pending, qa["seconds_per_unit"])
                    remaining = SCIENTIFIC_CELLS - len(science_store.rows())
                    storage_admission(args.output, remaining, qa["bytes_per_assessment"])
                    with Image.open(args.dataset_root / record["relative_path"]) as raw:
                        execute_pair(
                            runtime,
                            raw.convert("RGB"),
                            record,
                            prompt,
                            prototype,
                            geometry["photographs"][record["base_image_id"]][prompt],
                            args.output,
                            budget,
                            random_direction=random_direction,
                        )
            if len(science_store.rows()) != SCIENTIFIC_CELLS:
                raise ValueError("scientific inventory incomplete")
            freeze(
                args.output / "completed.json",
                {
                    "planned_cells": SCIENTIFIC_CELLS,
                    "a11_executed": True,
                    "exploratory": True,
                    "test_split_used": False,
                    "resources": resources,
                },
            )
        except BaseException as exc:
            budget.finish("failed", f"{type(exc).__name__}: {exc}")
            raise
        else:
            budget.finish("completed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="processor-only TRAIN geometry; no model weights")
    for name in ("config", "a7-prepared", "dataset-root", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    execution = sub.add_parser("run", help="A11-authorized engineering then bounded science")
    for name in ("config", "prepared", "resource-approval", "dataset-root", "output"):
        execution.add_argument("--" + name, type=Path, required=True)
    execution.add_argument("--reservation-ends-at", required=True)
    estimate = sub.add_parser("estimate", help="historical planning estimate; no GPU")
    estimate.add_argument("--seconds-per-unit", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args), indent=2))
    elif args.command == "run":
        run(args)
    else:
        print(json.dumps(forecast(args.seconds_per_unit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
