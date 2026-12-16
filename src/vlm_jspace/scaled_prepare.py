"""Private A8 preparation with immutable A6 dictionaries and outcome-free sampling."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .artifacts import sha256_file
from .checkpoints import PINNED_QWEN_7B
from .compact import random_basis
from .compact_data import save_numerical
from .compact_report import load_artifact
from .data.cardd import load_cardd_split
from .followup_regions import annotation_masks
from .followup_sparse import tensor_material_sha256
from .models.qwen_vl import load_qwen_processor
from .models.spatial import mask_fractions, processor_contract
from .restoration_early_run import freeze
from .reusable_run import prepared_material, private
from .scaled_study import FROZEN, STUDY, load_config, precision_plan, select_cohorts

MATERIAL_HASHES = {
    "jspace": "e44b2c387f85663c602c4c34aa4c42a789dffc5cc899bcb60d2d8d9f7809f16d",
    "ordinary": "b8849783ea53d4cf56ffde78b0ccf785c65617d72c32d9cf5a6c9872622eea55",
}


def load_materials(root: Path) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["code"]["git_commit"] != "80e03972bd57f545c80d81b65965bb0d1d5dc440":
        raise ValueError("original audited full-J A6 producer required")
    manifest = json.loads((root / "dictionaries.json").read_text())
    fit = json.loads((root / "training-source.json").read_text())
    if (
        sha256_file(root / "training-source.json")
        != "dc5ca2bb09ba1522397a7a9d0bc7bbe0da8b408c394020603d04530453b5bd73"
    ):
        raise ValueError("A6 training-source lineage differs")
    if (
        manifest["jspace_status"]["source_layer"],
        manifest["jspace_status"]["target_layer"],
        manifest["jspace_status"]["width"],
        manifest["jspace_status"]["complete"],
    ) != (0, 27, 3584, True):
        raise ValueError("incompatible Jacobian site/width/completion")
    dictionaries = {}
    for method, digest in MATERIAL_HASHES.items():
        payload = load_artifact(root / "dictionaries" / f"{method}.pt")
        vectors = payload["dictionary"]
        if vectors.shape != (151651, 3584) or tensor_material_sha256(vectors) != digest:
            raise ValueError("frozen dictionary material changed")
        if (
            tensor_material_sha256(payload["eligible_ids"])
            != manifest["dictionaries"][method]["eligible_ids_material_sha256"]
        ):
            raise ValueError("vocabulary-linked indices changed")
        dictionaries[method] = vectors
    basis = load_artifact(root / "basis.pt")
    if set(basis["fit_images"]) != set(fit["partition"]["fit"]) or basis["vectors"].shape != (
        25,
        3584,
    ):
        raise ValueError("frozen A6 SVD fitting role changed")
    return basis["vectors"], dictionaries, fit


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    os.umask(0o077)
    torch.set_num_threads(4)
    private(args.output, args.a6_run, args.a7_prepared, args.dataset_root, args.historical_records)
    config = load_config(args.config)
    if args.output.exists():
        raise ValueError("use a new private preparation directory")
    basis, dictionaries, fit = load_materials(args.a6_run)
    del basis, dictionaries
    _, a7, prior = prepared_material(
        args.a7_prepared, Path(__file__).resolve().parents[2] / "configs/experiment-a7-v1-h100.json"
    )
    excluded = set(prior["excluded_original_images"]) | {
        r["base_image_id"] for r in a7["photographs"]
    }
    if len(excluded) != 2072:
        raise ValueError("A1–A7 plus documented team exclusion union differs")
    split = load_cardd_split(args.dataset_root, "train")
    if not excluded.issubset({a.identity for a in split.images}):
        raise ValueError("exclusion ledger contains unknown identities")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("TRAIN annotations changed")
    processor = load_qwen_processor(PINNED_QWEN_7B)
    contract = processor_contract(processor)
    expected = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/experiment-a6-v1-h100.json").read_text()
    )["processor_source_sha256"]
    if contract["implementation_sha256"] != expected:
        raise ValueError("pinned processor implementation differs")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    entries = []
    all_counts: Counter[str] = Counter()
    remaining_counts: Counter[str] = Counter()
    geometry_counts: Counter[str] = Counter()
    for annotation in split.images:
        all_counts.update(annotation.labels)
        valid = []
        if annotation.identity not in excluded:
            remaining_counts.update(annotation.labels)
            h, w = smart_resize(
                annotation.height, annotation.width, factor=28, min_pixels=3136, max_pixels=12845056
            )
            for label in annotation.labels:
                target, _, meta = annotation_masks(annotation, label)
                if not meta["geometry_failure"]:
                    fractions = mask_fractions(target, h // 28, w // 28)
                    if max(fractions, default=0) >= 0.01:
                        valid.append(label)
                        geometry_counts[label] += 1
        entries.append(
            {
                "base_image_id": annotation.identity,
                "relative_path": annotation.relative_path.as_posix(),
                "image_sha256": sha256_file(args.dataset_root / annotation.relative_path),
                "labels": list(annotation.labels),
                "width": annotation.width,
                "height": annotation.height,
                "eligible": annotation.eligible,
                "valid_focal_masks": valid,
            }
        )
    cohorts = select_cohorts(entries, excluded)
    historical = json.loads(args.historical_records.read_text())
    exposed = {
        r["base_image_id"]
        for r in historical
        if r.get("split") == "train" and r.get("experiment_stage") == "baseline"
    }
    args.output.mkdir(parents=True, mode=0o700)
    shutil.copyfile(args.config, args.output / "config.json")
    freeze(args.output / "cohorts.json", cohorts)
    save_numerical(args.output / "random-basis.pt", {"vectors": random_basis(3584, 25, 17)})
    freeze(args.output / "train-inventory-private.json", {"entries": entries})
    freeze(
        args.output / "exposure.json",
        {
            "excluded_original_images": sorted(excluded),
            "a7_prepared_manifest_sha256": sha256_file(args.a7_prepared / "manifest.json"),
            "historical_behavior_records_sha256": sha256_file(args.historical_records),
            "historical_train_behavior_photos": len(exposed),
            "selected_historical_behavior_overlap": {
                s: sum(r["base_image_id"] in exposed for r in v) for s, v in cohorts.items()
            },
            "outcomes_used_in_selection": False,
            "criteria_membership_verified": False,
            "exposure_scope": (
                "A1–A7/source-fit and documented single-class exclusions; "
                "historical behavior/readout/criteria exposure remains "
                "exploratory, not globally unused"
            ),
            "prior_fit_photos": fit["partition"]["fit"],
            "prior_development_photos": fit["partition"]["development"],
        },
    )
    files = [
        "protocol.json",
        "dictionaries.json",
        "training-source.json",
        "basis.pt",
        "basis.json",
        "dictionaries/jspace.pt",
        "dictionaries/jspace.json",
        "dictionaries/ordinary.pt",
        "dictionaries/ordinary.json",
    ]
    freeze(
        args.output / "materials.json",
        {
            "files": {f: sha256_file(args.a6_run / f) for f in files},
            "dictionary_material_hashes": MATERIAL_HASHES,
            "checkpoint": fit["checkpoint"],
        },
    )
    chosen = cohorts["pilot"] + cohorts["evaluation"]
    if {r["base_image_id"] for r in chosen} & set(
        fit["partition"]["fit"] + fit["partition"]["development"]
    ):
        raise ValueError("fitting/development and evaluation overlap")
    inventory = {
        "total_cardd_photos": 4000,
        "train_photos": len(split.images),
        "prior_validation_photos": 810,
        "frozen_test_photos_not_accessed": 374,
        "documented_exclusions": len(excluded),
        "remaining_photos": len([r for r in entries if r["base_image_id"] not in excluded]),
        "train_class_counts": dict(all_counts),
        "remaining_class_counts": dict(remaining_counts),
        "valid_nominal_region_counts": dict(geometry_counts),
        "pilot_photos": 24,
        "evaluation_photos": 200,
        "evaluation_focal_class_counts": dict(
            Counter(r["focal_class"] for r in cohorts["evaluation"])
        ),
        "exact_byte_unique_selected_photos": len({r["image_sha256"] for r in chosen}),
        "minimum_primary_complete_photos": 180,
        "minimum_conditional_lamp_photos": 25,
        "precision_plan": precision_plan(),
        "test_split_used": False,
        "mask_precheck": (
            "nominal footprints only for eligibility; actual pinned processor "
            "mapping is independently verified at execution"
        ),
        "all_geometry_exclusions_before_inference": True,
    }
    freeze(args.output / "inventory.json", inventory)
    manifest = {
        "study": STUDY,
        "config_sha256": sha256_file(args.config),
        "files": {p.name: sha256_file(p) for p in sorted(args.output.iterdir())},
        "selection_before_new_inference": True,
        "test_used": False,
        "scientific_status": FROZEN["scientific_status"],
    }
    freeze(args.output / "manifest.json", manifest)
    print(
        json.dumps(
            {"manifest_sha256": sha256_file(args.output / "manifest.json"), "inventory": inventory}
        ),
        flush=True,
    )
    return manifest


def verify_preparation(
    directory: Path, config_path: Path, materials: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    load_config(config_path)
    m = json.loads((directory / "manifest.json").read_text())
    if set(m["files"]) != {
        "config.json",
        "cohorts.json",
        "random-basis.pt",
        "random-basis.json",
        "train-inventory-private.json",
        "exposure.json",
        "materials.json",
        "inventory.json",
    }:
        raise ValueError("prepared inventory differs")
    if m["study"] != STUDY or m["config_sha256"] != sha256_file(config_path):
        raise ValueError("A8 preparation/config mismatch")
    for name, digest in m["files"].items():
        if Path(name).name != name or sha256_file(directory / name) != digest:
            raise ValueError("prepared artifact changed")
    lineage = json.loads((directory / "materials.json").read_text())
    for name, digest in lineage["files"].items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or sha256_file(materials / name) != digest
        ):
            raise ValueError("A6 material bytes changed")
    cohorts = json.loads((directory / "cohorts.json").read_text())
    entries = json.loads((directory / "train-inventory-private.json").read_text())["entries"]
    exposure = json.loads((directory / "exposure.json").read_text())
    if cohorts != select_cohorts(entries, set(exposure["excluded_original_images"])):
        raise ValueError("deterministic frozen A8 cohorts changed")
    return cohorts, lineage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["config", "a6-run", "a7-prepared", "dataset-root", "historical-records", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
