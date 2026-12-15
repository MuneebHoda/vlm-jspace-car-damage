"""Verified A5 numerical development material and image-disjoint A6 partitions."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .artifacts import sha256_file, stable_hash
from .data.manifest import _inside_git_worktree
from .experiments import REVISION
from .followup_sparse import tensor_material_sha256
from .lens.runner import atomic_torch_save
from .restoration_early_run import freeze

A5_PRODUCER = "c60618110f8450ff00fde0f6555c1dea50b0a9a5"
A5_ARCHIVE = "73571b9692c4fc623a7347f3f7fe1b18d5fdbdb60d620854c398648cd595819b"


def save_numerical(path: Path, payload: dict[str, Any]) -> str:
    """Bind immutable tensor bytes and component metadata, including on resume."""
    signature = stable_hash(
        {k: tensor_material_sha256(v) if isinstance(v, Tensor) else v for k, v in payload.items()}
    )
    metadata = path.with_suffix(".json")
    if path.exists():
        old = json.loads(metadata.read_text())
        if old["semantic_sha256"] != signature or old["sha256"] != sha256_file(path):
            raise ValueError("immutable compact artifact changed")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        needed = sum(
            v.numel() * v.element_size() for v in payload.values() if isinstance(v, Tensor)
        )
        if shutil.disk_usage(path.parent).free < needed + 2 * 1024**3:
            raise OSError("compact artifact would cross durable disk reserve")
        atomic_torch_save(path, payload)
        freeze(metadata, {"semantic_sha256": signature, "sha256": sha256_file(path)})
    return sha256_file(path)


def partitions(pairs: list[dict[str, Any]]) -> dict[str, list[str]]:
    ids = sorted(
        {p["base_image_id"] for p in pairs}, key=lambda x: stable_hash([17, "a6-partition", x])
    )
    if len(ids) != 24 or any(not x.startswith("train:") for x in ids):
        raise ValueError("A6 development requires the verified 24-photo A5 cohort")
    return {"fit": ids[:16], "development": ids[16:]}


def prepare_source(run: Path, archive: Path, audited_report: Path, output: Path) -> dict[str, Any]:
    if _inside_git_worktree(output.resolve()):
        raise ValueError("private A6 source identities must remain outside Git")
    protocol = json.loads((run / "protocol.json").read_text())
    report = json.loads((audited_report / "aggregate.json").read_text())
    cohort = json.loads((run / "selected.json").read_text())
    old = json.loads((run / "exposure-source.json").read_text())
    if (
        sha256_file(archive) != A5_ARCHIVE
        or protocol["code"]["git_commit"] != A5_PRODUCER
        or protocol["code"]["git_dirty"]
        or not (run / "completed.json").exists()
        or not report["run_completed"]
        or not report["independent_audit"]["independent_audit_passed"]
    ):
        raise ValueError("completed immutable A5 archive and independent audit required")
    if (
        report["protocol_sha256"] != sha256_file(run / "protocol.json")
        or report["producer_code"] != protocol["code"]
    ):
        raise ValueError("A5 aggregate lineage mismatch")
    if sha256_file(run / "exposure-source.json") != protocol["exposure_source_sha256"]:
        raise ValueError("A1–A4 exposure lineage differs")
    screens = {
        str(p.relative_to(run)): sha256_file(p) for p in sorted((run / "screen").glob("*.json"))
    }
    excluded = set(old["excluded_original_images"])
    excluded.update(json.loads((run / p).read_text())["base_image_id"] for p in screens)
    if len(screens) != 152 or len(excluded) != 367:
        raise ValueError("verified A1–A5 exposure inventory differs")
    native = {}
    for folder in ("states", "engineering-states"):
        for path in (run / folder).glob("*.pt"):
            digest = sha256_file(path)
            if digest != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("A5 state checksum mismatch")
            native[str(path.relative_to(run))] = digest
    if len(native) != 42 or len(cohort["pairs"]) != 40:
        raise ValueError("A5 native inventory differs")
    lamp = next(r for r in report["table"] if r["condition"] == "P:0:lamp_region")
    if lamp["restored_pairs"] != 34 or lamp["eligible_pairs"] != 40:
        raise ValueError("A5 site-selection evidence differs")
    partition = partitions(cohort["pairs"])
    if not set(partition["fit"] + partition["development"]).issubset(excluded):
        raise ValueError("development photographs missing from exposure ledger")
    source = {
        "study": "experiment-a6-source-v1",
        "revision": REVISION,
        "a5_producer": A5_PRODUCER,
        "a5_archive_sha256": A5_ARCHIVE,
        "a5_protocol_sha256": sha256_file(run / "protocol.json"),
        "a5_aggregate_sha256": sha256_file(audited_report / "aggregate.json"),
        "a5_cohort_sha256": sha256_file(run / "selected.json"),
        "a5_native_sha256": native,
        "a5_screen_sha256": screens,
        "a5_exposure_sha256": sha256_file(run / "exposure-source.json"),
        "excluded_original_images": sorted(excluded),
        "partition": partition,
        "engineering_image": protocol["engineering_image"],
        "checkpoint": json.loads((run / "checkpoint.json").read_text()),
        "site": "lamp_region",
        "site_rule": "A5 case A frozen before A6 outcomes",
        "train_annotation_sha256": protocol["config"]["train_annotation_sha256"],
        "exposure_scope": (
            "verified A1–A5 screens/development/engineering; not a global never-exposed claim "
            "for legacy 600-photo sparse readouts"
        ),
    }
    freeze(output, source)
    return source


def load_deltas(run: Path, source: dict[str, Any], partition: str) -> dict[str, list[Tensor]]:
    cohort = json.loads((run / "selected.json").read_text())
    if (
        sha256_file(run / "selected.json") != source["a5_cohort_sha256"]
        or partitions(cohort["pairs"]) != source["partition"]
    ):
        raise ValueError("frozen A6 fitting partition changed")
    result: dict[str, list[Tensor]] = defaultdict(list)
    for pair in cohort["pairs"]:
        identity = pair["base_image_id"]
        if identity not in source["partition"][partition]:
            continue
        key = [identity, pair["prompt_id"], 0]
        path = run / "states" / (stable_hash(key) + ".pt")
        if sha256_file(path) != source["a5_native_sha256"][str(path.relative_to(run))]:
            raise ValueError("A5 fitting-state lineage mismatch")
        native = torch.load(path, map_location="cpu", weights_only=True)
        clean, masked = native["clean"][0], native["corrupted"][0]
        positions = pair["mapping"]["positions"][source["site"]]
        if (
            clean.dtype != torch.bfloat16
            or masked.dtype != clean.dtype
            or clean.shape != masked.shape
            or not positions
        ):
            raise ValueError("invalid native fitting tensors or frozen site")
        result[identity].append(clean[positions].double() - masked[positions].double())
    return dict(result)
