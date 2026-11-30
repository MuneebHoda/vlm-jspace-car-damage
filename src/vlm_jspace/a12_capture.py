"""A12 cohort freeze and bounded original closed-prompt capture."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .a12_metrics import LAMP
from .artifacts import atomic_write_json, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import EXPECTED_DAMAGE_CLASSES
from .data.cohort import create_cohort
from .experiments import (
    DECODING,
    HOOK_LOCATION,
    PROMPTS,
    REVISION,
    SEED,
    ExperimentRuntime,
    _input_fingerprint,
    _read_image,
    parse_prediction,
    select_records,
)
from .followup_sparse import tensor_material_sha256
from .lens.runner import atomic_torch_save
from .models.spatial import processor_contract
from .restoration_sites_run import CellStore
from .reusable import FROZEN as A7
from .reusable_run import private
from .spatial_steering_run import verify_processor_contract

LAYER, POSITION, WIDTH = 22, "pre_generation", 3584
TRAIN_PHOTOS, VALIDATION_PHOTOS, ENGINEERING_PHOTOS, PILOT_PHOTOS = 2780, 810, 4, 64
TRAIN_PROMPTS = ("closed_v1", "closed_v2")
ROLE_SUBSETS = {
    "engineering": "smoke",
    "train": "train_discovery",
    "calibration": "validation",
    "scoring": "validation",
}
ROLE_PROMPTS = {
    role: TRAIN_PROMPTS if subset != "validation" else ("closed_v1",)
    for role, subset in ROLE_SUBSETS.items()
}
SPLIT_DIRS = {"train": "train2017", "validation": "val2017"}
# Ordered inventories and annotations from the completed October 2 capture manifests.
HISTORICAL_IDS = {
    "train": "17256e3e56c6803faa1768da6622ff7193c8ddb95bc2c5031d032e2004b82543",
    "validation": "8fd7278d8201f06faca014c978660eb6b1000bfe7baf6cb183847740ad330fe8",
}
ANNOTATIONS = {
    "train": "175052757f0c85a5fe7bf3d0f3d3b27fcfd5e2d7ed0246309f5ea1864ee9637a",
    "validation": "25d445e2da4d86a14390d419d8147a1ace97f8f71f2e37cd2e7c6be79398a8d2",
}


class A12Error(ValueError):
    """An error whose message contains no private path or photo identifier."""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def code_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parent
    files = (
        "a12.py",
        "a12_capture.py",
        "a12_metrics.py",
        "analysis.py",
        "followup_probes.py",
        "experiments.py",
        "models/qwen_vl.py",
        "models/positions.py",
        "models/spatial.py",
        "data/cohort.py",
        "restoration_sites_run.py",
        "followup_sparse.py",
    )
    pinned = ("uv.lock", "configs/experiment-a6-v1-h100.json")
    return {name: sha256_file(package / name) for name in files} | {
        name: sha256_file(package.parents[1] / name) for name in pinned
    }


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def photo_groups(records: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Take the transitive closure of same-original and exact-byte links."""
    parent = {row["identity"]: row["identity"] for row in records}

    def root(key: str) -> str:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners: dict[tuple[str, str], str] = {}
    for row in records:
        identity = row["identity"]
        for name in ("original_group_id", "source_content_sha256"):
            value = row.get(name)
            if isinstance(value, str) and value:
                first = owners.setdefault((name, value), identity)
                parent[root(identity)] = root(first)
    members: dict[str, list[str]] = defaultdict(list)
    for identity in parent:
        members[root(identity)].append(identity)
    groups = {}
    for identities in members.values():
        key = stable_hash(sorted(identities))
        groups.update(dict.fromkeys(identities, key))
    return groups


def rank(scope: str, identity: str) -> tuple[str, str]:
    return stable_hash([SEED, "a12", scope, identity]), identity


def split_plan(manifest: dict[str, Any], output: Path) -> dict[str, Any]:
    """Freeze private allowlists from the audited historical development manifest."""
    private(output)
    seen = set()
    for row in manifest["images"]:
        split, identity = row["split"], row["identity"]
        if split not in SPLIT_DIRS or not identity.startswith(split + ":"):
            raise A12Error("use a TRAIN/validation-only manifest with TEST records excluded")
        if identity in seen:
            raise A12Error("duplicate photo in development manifest")
        seen.add(identity)
    if any(not set(ids) <= seen for ids in manifest["subsets"].values()):
        raise A12Error("development subsets contain an unknown or protected photo")

    picked = {}
    for split, subset, size in (
        ("train", "train_discovery", TRAIN_PHOTOS),
        ("validation", "validation", VALIDATION_PHOTOS),
    ):
        ids = create_cohort(manifest, size, split, SEED)["image_ids"]
        if stable_hash(ids) != HISTORICAL_IDS[split]:
            raise A12Error(f"ordered {split} inventory differs from the historical capture")
        picked[split] = select_records(manifest, subset, cohort=ids)
    smoke = select_records(manifest, "smoke")
    train, validation = picked["train"], picked["validation"]
    for row in (*train, *validation, *smoke):
        if (
            row["source_annotation_sha256"] != ANNOTATIONS[row["split"]]
            or not is_sha256(row["source_content_sha256"])
            or not isinstance(row["original_group_id"], str)
            or not row["original_group_id"]
            or not set(row["labels"]) <= set(EXPECTED_DAMAGE_CLASSES)
            or row["eligible"] is not True
        ):
            raise A12Error("selected photo has incomplete or mismatched audited provenance")
        relative_image_path(row)
    groups = photo_groups(manifest["images"])
    train_groups = {groups[row["identity"]] for row in train}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validation:
        by_group[groups[row["identity"]]].append(row)
    if train_groups & by_group.keys():
        raise A12Error("original-photo or exact-byte overlap across TRAIN and validation")

    engineering = []
    used = train_groups | by_group.keys()
    for row in sorted(smoke, key=lambda row: rank("engineering", row["identity"])):
        group = groups[row["identity"]]
        if group not in used:
            engineering.append(row)
            used.add(group)
        if len(engineering) == ENGINEERING_PHOTOS:
            break
    if len(engineering) != ENGINEERING_PHOTOS:
        raise A12Error("fewer than four disjoint TRAIN engineering photos")

    ordered = sorted(by_group, key=lambda group: rank("validation", group))
    prefix = [0]
    for group in ordered:
        prefix.append(prefix[-1] + len(by_group[group]))
    cut = min(range(len(prefix)), key=lambda i: abs(2 * prefix[i] - len(validation)))
    cal_groups = set(ordered[:cut])
    calibration = [row for row in validation if groups[row["identity"]] in cal_groups]
    scoring = [row for row in validation if groups[row["identity"]] not in cal_groups]
    if not calibration or not scoring:
        raise A12Error("validation groups cannot form two disjoint partitions")

    representatives = [
        min(by_group[group], key=lambda row: rank("pilot-representative", row["identity"]))
        for group in ordered[cut:]
    ]
    ranked = sorted(representatives, key=lambda row: rank("steering", row["identity"]))
    positive = [row for row in ranked if LAMP in row["labels"]]
    negative = [row for row in ranked if LAMP not in row["labels"]]
    half = PILOT_PHOTOS // 2
    stratified = min(len(positive), len(negative)) >= half
    pilot = positive[:half] + negative[:half] if stratified else ranked[:PILOT_PHOTOS]
    if len(pilot) != PILOT_PHOTOS:
        raise A12Error("scoring lacks enough distinct groups for the frozen steering subset")
    pilot_ids = {row["identity"] for row in pilot}

    output.mkdir(parents=True, mode=0o700)
    roles = {}
    for role, rows in zip(ROLE_SUBSETS, (engineering, train, calibration, scoring), strict=True):
        fields = (
            "identity",
            "split",
            "relative_path",
            "original_size",
            "labels",
            "source_content_sha256",
        )
        records = [
            {key: row[key] for key in fields}
            | {"photo_group": groups[row["identity"]], "pilot": row["identity"] in pilot_ids}
            for row in rows
        ]
        atomic_write_json(output / f"{role}.json", records)
        roles[role] = {
            "photos": len(records),
            "groups": len({row["photo_group"] for row in records}),
            "cells": len(records) * len(ROLE_PROMPTS[role]),
            "inventory_sha256": stable_hash(records),
        }
    protocol = {
        "schema_version": 1,
        "study": "a12-exploratory",
        "scope": "exploratory development on previously examined validation photos",
        "test_split_used": False,
        "seed": SEED,
        "dataset_manifest_sha256": stable_hash(manifest),
        "historical_ordered_inventories": HISTORICAL_IDS,
        "annotation_sha256": ANNOTATIONS,
        "roles": roles,
        "steering_subset": {
            "photos": PILOT_PHOTOS,
            "lamp_stratified": stratified,
            "annotated_positive_photos": sum(LAMP in row["labels"] for row in pilot),
            "expected_a7_prototype": {
                key: A7[key]
                for key in (
                    "layer",
                    "site",
                    "prototype_sha256",
                    "prototype_direction_sha256",
                    "training_norm_per_token",
                )
            },
        },
        "capture": {
            "checkpoint": asdict(PINNED_QWEN_7B),
            "condition": "original",
            "protocol": "closed_set",
            "layer": LAYER,
            "position": POSITION,
            "hook": HOOK_LOCATION,
            "dtype": "bfloat16",
            "prompts": {name: PROMPTS[name] for name in TRAIN_PROMPTS},
            "decoding": DECODING,
        },
        "code_sha256": code_hashes(),
    }
    atomic_write_json(output / "protocol.json", protocol)
    return {"status": "frozen", "roles": roles, "steering_subset": protocol["steering_subset"]}


def load_plan(directory: Path) -> dict[str, Any]:
    protocol: dict[str, Any] = read_json(directory / "protocol.json")
    if (
        protocol.get("study") != "a12-exploratory"
        or protocol.get("schema_version") != 1
        or protocol.get("test_split_used") is not False
        or protocol.get("code_sha256") != code_hashes()
    ):
        raise A12Error("A12 split protocol or frozen code differs")
    return protocol


def load_role(plan: Path, protocol: dict[str, Any], role: str) -> list[dict[str, Any]]:
    if role not in ROLE_SUBSETS:
        raise A12Error("only frozen A12 capture roles are permitted")
    rows: list[dict[str, Any]] = read_json(plan / f"{role}.json")
    spec = protocol["roles"][role]
    split = "validation" if ROLE_SUBSETS[role] == "validation" else "train"
    if (
        stable_hash(rows) != spec["inventory_sha256"]
        or len(rows) != spec["photos"]
        or any(row["split"] != split or not row["identity"].startswith(split + ":") for row in rows)
    ):
        raise A12Error("private allowlist changed or contains a protected split")
    return rows


def relative_image_path(record: dict[str, Any]) -> tuple[Path, Path]:
    relative = Path(record["relative_path"])
    prefix = Path("CarDD_COCO") / SPLIT_DIRS[record["split"]]
    if not relative.is_relative_to(prefix) or relative == prefix or ".." in relative.parts:
        raise A12Error("photo path is outside its authorized TRAIN or validation split")
    return prefix, relative.relative_to(prefix)


def _capture_state(compact: dict[str, Any]) -> Tensor:
    if (
        compact["model_revision"] != REVISION
        or compact["processor_revision"] != REVISION
        or compact["hook_location"] != HOOK_LOCATION
        or compact["protocol"] != "closed_set"
    ):
        raise A12Error("capture provenance differs from the pinned closed-prompt site")
    vector: Tensor = compact["residuals"][
        compact["layers"].index(LAYER), compact["positions"].index(POSITION)
    ].clone()
    return _check_state(vector)


def _check_state(value: object) -> Tensor:
    if (
        not isinstance(value, Tensor)
        or value.layout != torch.strided
        or value.shape != (WIDTH,)
        or value.dtype != torch.bfloat16
        or not torch.isfinite(value).all()
    ):
        raise A12Error("invalid layer-22 pre-generation BF16 state")
    return value


def _check_budget(deadline: datetime, output: Path) -> None:
    if datetime.now(UTC) >= deadline:
        raise TimeoutError("capture deadline reached")
    if shutil.disk_usage(output).free < 2 * 1024**3:
        raise OSError("capture reached the 2 GiB disk reserve")


def _cell_files(
    store: CellStore, assessments: Sequence[tuple[dict[str, Any], str]]
) -> tuple[int, Path | None]:
    expected = [store.path([row["identity"], prompt]) for row, prompt in assessments]
    cells = set(store.directory.glob("*.json"))
    tensors = set(store.directory.glob("*.pt"))
    count = len(cells)
    saved_tensors = {path.with_suffix(".pt") for path in expected[:count]}
    if (
        cells != set(expected[:count])
        or not saved_tensors <= tensors
        or any(path.is_symlink() or not path.is_file() for path in cells | tensors)
    ):
        raise A12Error("missing or unexpected capture cell or tensor")
    orphan = expected[count].with_suffix(".pt") if count < len(expected) else None
    extra = tensors - saved_tensors
    if extra and extra != {orphan}:
        raise A12Error("unexpected uncommitted capture tensor")
    return count, orphan if extra else None


def _read_cell(
    store: CellStore, row: dict[str, Any], prompt: str
) -> tuple[str, Tensor, list[str] | None, float]:
    key = [row["identity"], prompt]
    cell = store.get(key)
    if (
        not isinstance(cell, dict)
        or cell.get("status") != "completed"
        or cell.get("cell_key") != key
        or cell.get("prompt_id") != prompt
        or cell.get("model_revision") != REVISION
        or cell.get("processor_revision") != REVISION
        or stable_hash(cell.get("decoding_config")) != stable_hash(DECODING)
        or cell.get("input_fingerprint") != _input_fingerprint(row, prompt, "original")
        or not is_sha256(cell.get("prepared_input_sha256"))
        or not isinstance(cell.get("generated_text"), str)
        or type(cell.get("latency_seconds")) not in (int, float)
    ):
        raise A12Error("missing or mismatched capture cell")
    try:
        value = torch.load(
            store.path(key).with_suffix(".pt"), map_location="cpu", weights_only=True
        )
    except Exception:
        raise A12Error("could not read captured activation tensor") from None
    vector = _check_state(value)
    if tensor_material_sha256(vector) != cell.get("activation_material_sha256"):
        raise A12Error("captured activation material digest differs")
    labels, valid, error = parse_prediction(cell["generated_text"])
    if (
        labels != cell.get("predicted_labels")
        or valid is not cell.get("parse_success")
        or "parse_error" not in cell
        or error != cell["parse_error"]
    ):
        raise A12Error("saved baseline parse disagrees with the historical parser")
    return stable_hash(cell), vector, labels if valid else None, cell["latency_seconds"]


def _check_progress(manifest: dict[str, Any], digests: list[str]) -> None:
    count = manifest.get("completed_cells")
    pending = manifest.get("pending_cell_sha256")
    if (
        type(count) is not int
        or not 0 <= count <= len(digests)
        or stable_hash(digests[:count]) != manifest.get("cells_sha256")
        or (pending is not None and (manifest["status"] != "running" or not is_sha256(pending)))
        or (len(digests) != count and digests[count:] != [pending])
    ):
        raise A12Error("capture cell inventory digest differs")


def _saved_progress(
    directory: Path,
    assessments: Sequence[tuple[dict[str, Any], str]],
    manifest: dict[str, Any],
) -> tuple[list[str], list[float], Path | None]:
    digests: list[str] = []
    timings: list[float] = []
    orphan = None
    if directory.is_dir():
        store = CellStore(directory)
        count, orphan = _cell_files(store, assessments)
        for row, prompt in assessments[:count]:
            digest, _, _, latency = _read_cell(store, row, prompt)
            digests.append(digest)
            timings.append(latency)
    _check_progress(manifest, digests)
    return digests, timings, orphan


def capture(
    plan: Path, dataset_root: Path, output: Path, roles: Sequence[str], deadline: datetime
) -> dict[str, Any]:
    """Resume the frozen assessments in output under a new operational deadline."""
    private(plan / "protocol.json", output)
    if (
        not roles
        or len(set(roles)) != len(roles)
        or any(role not in ROLE_PROMPTS for role in roles)
    ):
        raise A12Error("only frozen A12 capture roles are permitted")
    if deadline.utcoffset() != UTC.utcoffset(None) or datetime.now(UTC) >= deadline:
        raise A12Error("capture requires a future absolute UTC deadline")
    protocol = load_plan(plan)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise A12Error("another capture is using this output") from None
        return _capture_roles(plan, dataset_root, output, roles, deadline, protocol)
    finally:
        os.close(lock)


def _capture_roles(
    plan: Path,
    dataset_root: Path,
    output: Path,
    roles: Sequence[str],
    deadline: datetime,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    frozen = {"protocol_sha256": stable_hash(protocol)}
    protocol_path = output / "protocol.json"
    if protocol_path.is_symlink() or (protocol_path.exists() and not protocol_path.is_file()):
        raise A12Error("invalid frozen capture protocol path")
    if protocol_path.exists():
        if read_json(protocol_path) != frozen:
            raise A12Error("capture output belongs to a different frozen protocol")
    elif any((output / role).exists() or (output / role).is_symlink() for role in ROLE_PROMPTS):
        raise A12Error("capture output is missing its frozen protocol")
    else:
        atomic_write_json(protocol_path, frozen)

    work = {}
    for role in roles:
        directory = output / role
        cells, path = directory / "cells", directory / "manifest.json"
        if (
            any(item.is_symlink() for item in (directory, cells, path))
            or (directory.exists() and not directory.is_dir())
            or (cells.exists() and not cells.is_dir())
            or (path.exists() and not path.is_file())
        ):
            raise A12Error("invalid capture role path")
        rows = load_role(plan, protocol, role)
        assessments = [(row, prompt) for row in rows for prompt in ROLE_PROMPTS[role]]
        binding = frozen | {"role": role, "planned_cells": protocol["roles"][role]["cells"]}
        if len(assessments) != binding["planned_cells"]:
            raise A12Error("capture role differs from the frozen inventory")
        if not path.exists():
            if cells.exists():
                raise A12Error("capture cells are missing their attempt manifest")
            previous = None
            digests: list[str] = []
            orphan = None
        else:
            previous = read_json(path)
            if (
                not isinstance(previous, dict)
                or any(previous.get(key) != value for key, value in binding.items())
                or previous.get("status") not in ("running", "interrupted", "failed", "completed")
                or not isinstance(previous.get("attempts"), list)
                or not previous["attempts"]
            ):
                raise A12Error("capture role differs from the frozen protocol or attempt manifest")
            digests, _, orphan = _saved_progress(cells, assessments, previous)
            if previous["status"] == "completed" and len(digests) != len(assessments):
                raise A12Error("completed capture role has missing assessments")
        work[role] = rows, assessments, binding, previous, digests, orphan

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root, runtime = dataset_root.resolve(), None
    completed = {}
    for role, (rows, assessments, binding, previous, digests, orphan) in work.items():
        if previous is not None and previous["status"] == "completed":
            completed[role] = {
                key: previous[key]
                for key in (
                    "status",
                    "stop_reason",
                    "completed_cells",
                    "elapsed_seconds",
                    "mean_assessment_seconds",
                )
            }
            continue

        directory = output / role
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / "manifest.json"
        started = time.perf_counter()
        status, reason = "running", None
        reused = len(digests)
        progress = {"completed_cells": reused, "cells_sha256": stable_hash(digests)}
        attempts = previous["attempts"] if previous is not None else []
        if previous is not None and previous["status"] == "running":
            attempts[-1] = (
                attempts[-1]
                | progress
                | {
                    "status": "interrupted",
                    "stop_reason": "unclean_interruption",
                }
            )
        attempt = {
            "status": status,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "deadline_utc": deadline.isoformat(),
            "reused_cells": reused,
        }
        if orphan is not None:
            attempt["orphan_tensor_at_start"] = orphan.name
        attempts.append(attempt)
        manifest = binding | {"attempts": attempts}
        atomic_write_json(path, manifest | progress | {"status": status})
        try:
            _check_budget(deadline, directory)
            store = CellStore(directory / "cells")
            if orphan is not None:
                destination = orphan.with_suffix(f".pt.orphan-{len(attempts)}")
                if destination.exists() or destination.is_symlink():
                    raise A12Error("orphan capture quarantine path already exists")
                orphan.rename(destination)
            prompts = ROLE_PROMPTS[role]
            for index, row in enumerate(rows):
                missing = prompts[max(0, reused - index * len(prompts)) :]
                if not missing:
                    continue
                _check_budget(deadline, directory)
                prefix, relative = relative_image_path(row)
                allowed = root / prefix
                if allowed.resolve() != allowed:
                    raise A12Error(
                        "dataset split root must resolve inside its authorized directory"
                    )
                source = {
                    "relative_path": relative,
                    "source_content_sha256": row["source_content_sha256"],
                }
                with _read_image(allowed, source) as image:
                    if list(image.size) != row["original_size"]:
                        raise A12Error("photo dimensions differ from frozen audit")
                    for prompt in missing:
                        _check_budget(deadline, directory)
                        if runtime is None:
                            runtime = ExperimentRuntime(PINNED_QWEN_7B, offline=True)
                            verify_processor_contract(processor_contract(runtime.processor))
                            attempt["model_load_seconds"] = runtime.model_load_seconds
                            _check_budget(deadline, directory)
                        # Only original pixels and the fixed closed prompt reach the model.
                        result = runtime.assess_image(image, prompt)
                        vector = _capture_state(result.pop("compact_activations"))
                        key = [row["identity"], prompt]
                        record = result | {
                            "status": "completed",
                            "input_fingerprint": _input_fingerprint(row, prompt, "original"),
                            "activation_material_sha256": tensor_material_sha256(vector),
                        }
                        digest = stable_hash({"cell_key": key, **record})
                        # Record the exact next cell before either of its files can appear.
                        atomic_write_json(
                            path,
                            manifest
                            | {
                                "status": status,
                                "completed_cells": len(digests),
                                "cells_sha256": stable_hash(digests),
                                "pending_cell_sha256": digest,
                            },
                        )
                        atomic_torch_save(store.path(key).with_suffix(".pt"), vector)
                        store.put(key, record)
                        digests.append(digest)
            _check_budget(deadline, directory)
            status = "completed"
        except (KeyboardInterrupt, TimeoutError) as exc:
            status, reason = "interrupted", type(exc).__name__
            raise
        except Exception as exc:
            status, reason = "failed", type(exc).__name__
            raise
        finally:
            digests, timings, _ = _saved_progress(directory / "cells", assessments, read_json(path))
            summary = {
                "status": status,
                "stop_reason": reason,
                "completed_cells": len(digests),
                "elapsed_seconds": time.perf_counter() - started,
                "mean_assessment_seconds": sum(timings) / len(timings) if timings else None,
            }
            digest = stable_hash(digests)
            attempt.update(summary)
            attempt["cells_sha256"] = digest
            atomic_write_json(path, manifest | summary | {"cells_sha256": digest})
        completed[role] = summary
    return completed


def read_captures(
    captures: Path, protocol: dict[str, Any], role: str, rows: Sequence[dict[str, Any]]
) -> tuple[Tensor, list[list[str] | None], str]:
    """Read a complete role and bind every vector to its original generated input."""
    prompts = ROLE_PROMPTS.get(role)
    if prompts is None:
        raise A12Error("only frozen A12 capture roles are permitted")
    directory = captures / role
    manifest = read_json(directory / "manifest.json")
    n = protocol["roles"][role]["cells"]
    if (
        manifest["status"] != "completed"
        or manifest["role"] != role
        or manifest["protocol_sha256"] != stable_hash(protocol)
        or manifest["planned_cells"] != n
        or manifest["completed_cells"] != n
        or n != len(rows) * len(prompts)
        or not (directory / "cells").is_dir()
    ):
        raise A12Error("capture role must be complete and bound to the frozen inventory")
    store = CellStore(directory / "cells")
    assessments = [(row, prompt) for row in rows for prompt in prompts]
    count, _ = _cell_files(store, assessments)
    if count != n:
        raise A12Error("capture role has missing assessments")
    features = torch.empty((n, WIDTH), dtype=torch.float32, device="cpu")
    predictions: list[list[str] | None] = []
    digests = []
    for index, (row, prompt) in enumerate(assessments):
        digest, vector, baseline, _ = _read_cell(store, row, prompt)
        features[index] = vector
        predictions.append(baseline)
        digests.append(digest)
    _check_progress(manifest, digests)
    return features, predictions, stable_hash(manifest)
