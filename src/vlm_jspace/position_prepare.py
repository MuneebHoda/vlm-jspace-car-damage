"""Chameleon-only A9 preparation; reuse the frozen A8 allocation without outcome screening."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, stable_hash
from .data.cardd import load_cardd_split
from .followup_regions import annotation_masks
from .position_study import CLASSES, FROZEN, STUDY, load_config, select_behavior
from .restoration_early_run import freeze
from .reusable_run import private
from .scaled_prepare import load_materials, verify_preparation


def remote_only() -> None:
    import platform

    if platform.system() != "Linux" or not Path("/root/a9-bootstrap.json").is_file():
        raise RuntimeError(
            "A9 preparation, tensors, and scientific computation must stay on Chameleon"
        )


def prepare(args: argparse.Namespace) -> None:
    remote_only()
    os.umask(0o077)
    config = load_config(args.config)
    private(args.a6_run, args.a8_run, args.dataset_root, args.output)
    if args.output.exists():
        verify(args.output, args.config, args.a6_run)
        return
    protocol = json.loads((args.a8_run / "protocol.json").read_text())
    if (
        protocol["code"]["git_commit"] != config["a8_producer"]
        or protocol["code"]["git_dirty"]
        or sha256_file(args.a8_run / "protocol.json") != config["a8_protocol_sha256"]
        or sha256_file(args.a8_run / "prepared/manifest.json") != config["a8_prepared_sha256"]
    ):
        raise ValueError("audited A8 source lineage differs")
    complete = json.loads((args.a8_run / "evaluation/completed.json").read_text())
    if complete["photos"] != 200 or complete["logical_cells"] != 4400:
        raise ValueError("completed A8 assessment required")
    old_config = args.a8_run / "prepared/config.json"
    cohorts, _ = verify_preparation(args.a8_run / "prepared", old_config, args.a6_run)
    _, _, lineage = load_materials(args.a6_run)
    keys = json.loads((args.a6_run / "fit-contexts.json").read_text())["keys"]
    identities = sorted({k[0] for k in keys})
    if len(identities) != 3 or not set(identities).issubset(lineage["partition"]["fit"]):
        raise ValueError("original three fitting photographs required")
    if set(identities) & {e["base_image_id"] for rows in cohorts.values() for e in rows}:
        raise ValueError("fit and A8 cohorts overlap")
    split = load_cardd_split(args.dataset_root, "train")
    if split.annotation_sha256 != protocol["config"]["train_annotation_sha256"]:
        raise ValueError("TRAIN annotation bytes changed")
    annotations = {a.identity: a for a in split.images}
    fit = [
        {
            "base_image_id": identity,
            "prompt_id": prompt,
            "relative_path": annotations[identity].relative_path.as_posix(),
            "image_sha256": sha256_file(args.dataset_root / annotations[identity].relative_path),
        }
        for identity in identities
        for prompt in protocol["prompts"]
    ]
    selected = {
        "fit": fit,
        "pilot": cohorts["pilot"],
        "geometry": cohorts["evaluation"],
        "behavior": select_behavior(cohorts["evaluation"]),
    }
    args.output.mkdir(parents=True, mode=0o700)
    shutil.copyfile(args.config, args.output / "config.json")
    freeze(args.output / "cohorts.json", selected)
    shutil.copyfile(args.a8_run / "prepared/random-basis.pt", args.output / "random-basis.pt")
    shutil.copyfile(args.a8_run / "prepared/random-basis.json", args.output / "random-basis.json")
    for entry in selected["pilot"] + selected["geometry"]:
        a = annotations[entry["base_image_id"]]
        if (
            sha256_file(args.dataset_root / a.relative_path) != entry["image_sha256"]
            or list(a.labels) != entry["labels"]
        ):
            raise ValueError("A8 photograph or labels changed")
        target, damage, _ = annotation_masks(a, entry["focal_class"])
        folder = args.output / "masks"
        folder.mkdir(exist_ok=True)
        prefix = stable_hash(entry["base_image_id"])
        target.save(folder / (prefix + "-target.png"))
        damage.save(folder / (prefix + "-damage.png"))
    freeze(
        args.output / "lineage.json",
        {
            "a8_protocol_sha256": config["a8_protocol_sha256"],
            "a8_archive_sha256": config["a8_archive_sha256"],
            "a6_training_sha256": sha256_file(args.a6_run / "training-source.json"),
            "a6_fit_contexts_sha256": sha256_file(args.a6_run / "fit-contexts.json"),
            "train_annotation_sha256": split.annotation_sha256,
            "test_split_used": False,
            "fit_count": 3,
            "fit_context_count": 6,
            "pilot_count": 24,
            "geometry_count": 200,
            "behavior_count": 60,
            "classes": list(CLASSES),
            "scientific_status": FROZEN["scientific_status"],
        },
    )
    freeze(
        args.output / "manifest.json",
        {
            "study": STUDY,
            "config_sha256": sha256_file(args.config),
            "files": {
                p.relative_to(args.output).as_posix(): sha256_file(p)
                for p in sorted(args.output.rglob("*"))
                if p.is_file()
            },
            "selection_before_new_inference": True,
            "test_split_used": False,
        },
    )
    print(
        json.dumps(
            {
                "prepared_manifest_sha256": sha256_file(args.output / "manifest.json"),
                "geometry_photos": 200,
                "behavior_photos": 60,
            }
        ),
        flush=True,
    )


def verify(directory: Path, config_path: Path, materials: Path) -> dict[str, Any]:
    load_config(config_path)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["study"] != STUDY or manifest["config_sha256"] != sha256_file(config_path):
        raise ValueError("A9 prepared configuration changed")
    for name, digest in manifest["files"].items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or sha256_file(directory / name) != digest
        ):
            raise ValueError("immutable A9 preparation changed")
    cohorts: dict[str, Any] = json.loads((directory / "cohorts.json").read_text())
    if cohorts["behavior"] != select_behavior(cohorts["geometry"]) or len(cohorts["pilot"]) != 24:
        raise ValueError("A9 deterministic cohort allocation changed")
    fit = {r["base_image_id"] for r in cohorts["fit"]}
    if (
        len(fit) != 3
        or len(cohorts["fit"]) != 6
        or fit
        & {r["base_image_id"] for rows in [cohorts["pilot"], cohorts["geometry"]] for r in rows}
    ):
        raise ValueError("A9 fitting roles changed")
    lineage = json.loads((directory / "lineage.json").read_text())
    if (
        sha256_file(materials / "training-source.json") != lineage["a6_training_sha256"]
        or sha256_file(materials / "fit-contexts.json") != lineage["a6_fit_contexts_sha256"]
    ):
        raise ValueError("A6 fitting lineage changed")
    return cohorts


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ["config", "a6-run", "a8-run", "dataset-root", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
