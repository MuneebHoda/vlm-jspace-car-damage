"""Additional label accounting from a verified private CPU result archive only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from vlm_jspace.reusable_report import interval
from vlm_jspace.reusable_run import private

STUDY = "experiment-a10-remainder-v1"
SOURCE = "bf1e60b1932de2396a230a56011515457ef1dfd58766b65f23c850d0a27fe780"
CONFIG = "282d2ad83dcf974b2dc240125335f6163735098717f1f286b80f89633cf2d78a"
REPORTS = {"a8": 200, "a9": 60, "a8-on-a9-cohort": 60, "a8-a9-matched": 60}
LABELS = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
CLASSES = ("lamp broken", "dent", "scratch")
METRICS = (
    "target_report",
    "recovery",
    "recovery_with_correct_other_loss",
    "recovery_without_correct_other_loss",
    "recovery_without_loss_or_new_neither",
    "correct_other_label_losses",
    "new_neither_label_instances",
    "already_either_label_instances",
    "already_both_label_instances",
)
PER_LABEL = (
    "correct_other_label_losses",
    "new_neither_label_instances",
    "already_either_label_instances",
    "already_both_label_instances",
)


def digest(path: Path, algorithm: str) -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            result.update(block)
    return result.hexdigest()


def verify_bytes(path: Path, record: dict[str, Any]) -> None:
    if (
        path.stat().st_size != record["bytes"]
        or digest(path, "sha256") != record["sha256"]
        or digest(path, "sha512") != record["sha512"]
    ):
        raise ValueError("original published CPU artifact bytes differ")


def remote_only() -> None:
    marker = Path("/root/a10-bootstrap.json")
    if platform.system() != "Linux" or not marker.is_file():
        raise RuntimeError("private label accounting stays on the approved Chameleon CPU host")
    if json.loads(marker.read_text()).get("study") != STUDY:
        raise ValueError("wrong scientific worker scope")


def verify_inputs(cfg: dict[str, Any], manifest_path: Path, archive: Path) -> dict[str, Any]:
    if (
        cfg.get("study") != STUDY
        or cfg.get("role") != "cpu_preparation"
        or cfg.get("producer_source_sha256") != SOURCE
        or cfg.get("config_sha256") != CONFIG
    ):
        raise ValueError("the frozen CPU publication identity is required")
    verify_bytes(manifest_path, cfg["manifest"])
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    expected = {
        "study": STUDY,
        "role": "cpu_preparation",
        "status": "completed",
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "model_inference_performed": False,
        "raw_artifact_downloads_allowed": False,
        "gpu_count": 0,
        "test_split_used": False,
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
    }
    if (
        any(manifest.get(key) != value for key, value in expected.items())
        or manifest.get("derived_preservation") != cfg["archive"]
    ):
        raise ValueError("completed original CPU publication and exact private archive required")
    expected_files = {
        f"{name}-aggregate.{extension}" for name in REPORTS for extension in ("json", "svg")
    }
    files = manifest["files"]
    if len(files) != 8 or {row["name"] for row in files} != expected_files:
        raise ValueError("the original completed CPU publication requires all eight aggregates")
    verify_bytes(archive, cfg["archive"])
    return manifest


def known_labels(record: dict[str, Any]) -> set[str] | None:
    if (
        record.get("status", "completed") != "completed"
        or not record.get("parse_valid")
        or record.get("predicted_labels") is None
    ):
        return None
    labels = set(record["predicted_labels"])
    if not labels.issubset(LABELS):
        raise ValueError("unexpected label in the frozen parsed label set")
    return labels


def outcome(row: dict[str, Any], method: str) -> dict[str, Any]:
    focal, truth = row["focal_class"], set(row["true_labels"])
    if focal not in CLASSES or not truth.issubset(LABELS):
        raise ValueError("frozen focal class/annotations differ")
    record = row["methods"].get(method, {"status": "missing", "parse_valid": False})
    predicted = known_labels(record)
    clean, masked = (known_labels(row["references"][name]) for name in ("clean", "masked"))
    eligible = bool(row["conditional_eligible"])
    expected_eligible = bool(
        clean is not None and masked is not None and focal in clean and focal not in masked
    )
    if eligible != expected_eligible:
        raise ValueError("original shared-baseline conditional eligibility differs")
    losses = (
        (clean & truth - {focal}) - predicted
        if clean is not None and predicted is not None
        else None
    )
    disagreements = predicted - truth - {focal} if predicted is not None else None
    clean_extra = clean - truth - {focal} if clean is not None else None
    masked_extra = masked - truth - {focal} if masked is not None else None
    new_neither: set[str] | None = None
    already_either: set[str] | None = None
    already_both: set[str] | None = None
    if disagreements is not None and clean_extra is not None and masked_extra is not None:
        new_neither = disagreements - (clean_extra | masked_extra)
        already_either = disagreements & (clean_extra | masked_extra)
        already_both = disagreements & clean_extra & masked_extra
    target = int(focal in predicted) if predicted is not None else None
    recovery = target if eligible else None
    values = {
        "target_report": target,
        "recovery": recovery,
        "recovery_with_correct_other_loss": int(bool(target and losses))
        if eligible and target is not None and losses is not None
        else None,
        "recovery_without_correct_other_loss": int(bool(target and not losses))
        if eligible and target is not None and losses is not None
        else None,
        "recovery_without_loss_or_new_neither": int(bool(target and not losses and not new_neither))
        if eligible and target is not None and losses is not None and new_neither is not None
        else None,
        "correct_other_label_losses": len(losses) if losses is not None else None,
        "new_neither_label_instances": len(new_neither) if new_neither is not None else None,
        "already_either_label_instances": len(already_either)
        if already_either is not None
        else None,
        "already_both_label_instances": len(already_both) if already_both is not None else None,
    }
    sets = {
        "correct_other_label_losses": losses,
        "new_neither_label_instances": new_neither,
        "already_either_label_instances": already_either,
        "already_both_label_instances": already_both,
    }
    return {
        "status": record.get("status", "missing"),
        "method_known": predicted is not None,
        "clean_reference_known": clean is not None,
        "masked_reference_known": masked is not None,
        "eligibility_known": clean is not None and masked is not None,
        "values": values,
        "label_sets": {
            key: sorted(value) if value is not None else None for key, value in sets.items()
        },
        "per_label": {
            label: {
                key: int(label in value) if value is not None else None
                for key, value in sets.items()
            }
            for label in LABELS
            if label != focal
        },
    }


def photo_metric(rows: list[dict[str, Any]], values: list[int | None]) -> dict[str, Any]:
    groups: dict[str, list[int | None]] = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        groups[row["base_image_id"]].append(value)
    unknown_photos = sum(any(value is None for value in group) for group in groups.values())
    complete = [
        mean(value for value in group if value is not None)
        for group in groups.values()
        if all(value is not None for value in group)
    ]
    summary = interval(complete)
    summary.pop("interpretation", None)
    return {
        **summary,
        "applicable_pairs": len(rows),
        "known_pairs": sum(value is not None for value in values),
        "unknown_pairs": sum(value is None for value in values),
        "applicable_photos": len(groups),
        "unknown_photos": unknown_photos,
        "full_cohort_estimate": unknown_photos == 0,
    }


def audit_photographs(
    photos: list[dict[str, Any]], *, reference_policy: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reusable for later GPU JSONLs; never loads images, tensors or a model."""
    rows, seen = [], set()
    for photo in photos:
        identity = photo["base_image_id"]
        if identity in seen or not identity.startswith("train:"):
            raise ValueError("duplicate or non-TRAIN original photograph")
        seen.add(identity)
        prompts = photo["prompts"]
        if len(prompts) != 2 or {r["prompt_id"] for r in prompts} != {"closed_v1", "closed_v2"}:
            raise ValueError("both frozen prompts required for every original photograph")
        if any(r["base_image_id"] != identity for r in prompts):
            raise ValueError("prompt identity differs from original photograph")
        rows.extend(prompts)
    methods = sorted({method for row in rows for method in row["methods"]})
    enriched = [
        {**row, "label_audit": {method: outcome(row, method) for method in methods}} for row in rows
    ]
    strata = (
        "all",
        *sorted({row["baseline_stratum"] for row in rows}),
        "conditional_eligible",
        "native_success",
        "native_failure",
        "native_invalid_or_missing",
    )
    tables = []
    for focal in ("all", *CLASSES):
        for stratum in strata:
            selected = [
                row
                for row in enriched
                if (focal == "all" or row["focal_class"] == focal)
                and (
                    stratum == "all"
                    or row["baseline_stratum"] == stratum
                    or row["native_stratum"] == stratum
                    or stratum == "conditional_eligible"
                    and row["conditional_eligible"]
                )
            ]
            if not selected:
                continue
            for method in methods:
                counts: dict[str, Any] = {
                    "pairs": len(selected),
                    "photos": len({row["base_image_id"] for row in selected}),
                    "statuses": dict(
                        Counter(row["label_audit"][method]["status"] for row in selected)
                    ),
                    "conditional_eligible_pairs": sum(
                        row["conditional_eligible"] for row in selected
                    ),
                }
                for key in (
                    "method_known",
                    "clean_reference_known",
                    "masked_reference_known",
                    "eligibility_known",
                ):
                    counts["unknown_" + key.replace("_known", "") + "_pairs"] = sum(
                        not row["label_audit"][method][key] for row in selected
                    )
                metrics: dict[str, Any] = {}
                per_label: dict[str, Any] = {}
                for key in METRICS:
                    applicable = [
                        row
                        for row in selected
                        if not key.startswith("recovery") or row["conditional_eligible"]
                    ]
                    values = [row["label_audit"][method]["values"][key] for row in applicable]
                    metrics[key] = photo_metric(applicable, values)
                    counts[key] = sum(value for value in values if value is not None)
                    counts[key + "_unknown_pairs"] = sum(value is None for value in values)
                for label in LABELS:
                    applicable = [row for row in selected if row["focal_class"] != label]
                    per_label[label] = {}
                    for key in PER_LABEL:
                        values = [
                            row["label_audit"][method]["per_label"][label][key]
                            for row in applicable
                        ]
                        per_label[label][key] = {
                            "instances": sum(value for value in values if value is not None),
                            **photo_metric(applicable, values),
                        }
                tables.append(
                    {
                        "class": focal,
                        "stratum": stratum,
                        "condition": method,
                        "counts": counts,
                        "metrics": metrics,
                        "per_label": per_label,
                    }
                )
    private_photos = [
        {
            "base_image_id": photo["base_image_id"],
            "prompts": [row for row in enriched if row["base_image_id"] == photo["base_image_id"]],
        }
        for photo in photos
    ]
    return {
        "tables": tables,
        "reference_policy": reference_policy,
        "unknown_policy": (
            "invalid/missing method or required reference stays unknown; complete-photo CIs"
        ),
        "uncertainty_unit": (
            "original photo; applicable prompts averaged; 2000 bootstrap resamples seed17"
        ),
        "bootstrap_note": (
            "descriptive complete-photo intervals; "
            "degenerate intervals do not establish population certainty"
        ),
        "classification_note": (
            "already_both is a subset of already_either; new_neither "
            "and already_either partition known disagreements"
        ),
        "model_inference_performed": False,
    }, private_photos


def audit_archive(cfg: dict[str, Any], manifest_path: Path, archive: Path, output: Path) -> None:
    remote_only()
    private(manifest_path, archive, output)
    if output.exists() or any(
        path.resolve().is_relative_to(output.resolve()) for path in (manifest_path, archive)
    ):
        raise ValueError("use a separate new private audit output directory")
    manifest = verify_inputs(cfg, manifest_path, archive)
    targets = {f"derived/saved-record-join/{name}-perphoto-private.jsonl": name for name in REPORTS}
    reports: dict[str, Any] = {}
    private_rows: list[dict[str, Any]] = []
    found: set[str] = set()
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            if member.name not in targets:
                continue
            if member.name in found or not member.isfile():
                raise ValueError("duplicate or non-file private CPU reporting member")
            found.add(member.name)
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("missing private reporting member bytes")
            with stream:
                photos = [json.loads(line) for line in stream if line.strip()]
            name = targets[member.name]
            if len(photos) != REPORTS[name]:
                raise ValueError("complete frozen original-photo cohort required")
            reports[name], enriched = audit_photographs(
                photos,
                reference_policy=(
                    "cross-study: A8 baseline shared"
                    if name == "a8-a9-matched"
                    else "original own-run clean/masked baselines"
                ),
            )
            private_rows.extend({"report": name, **row} for row in enriched)
    if found != set(targets):
        raise ValueError("all four original private photograph reports required")
    output.mkdir(parents=True, mode=0o700)
    result = {
        "study": STUDY,
        "measurement_status": "derived from original saved predictions; no inference",
        "source_manifest": cfg["manifest"],
        "source_archive": cfg["archive"],
        "prepared_manifest_sha256": manifest["prepared_manifest_sha256"],
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "reports": reports,
        "model_inference_performed": False,
    }
    (output / "label-audit-aggregate.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
    with (output / "label-audit-perphoto-private.jsonl").open("x") as output_stream:
        for row in private_rows:
            output_stream.write(json.dumps(row, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--verification", dest="verification", type=Path, required=True)
    for name in ("manifest", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    audit_archive(
        json.loads(args.verification.read_text()), args.manifest, args.archive, args.output
    )


if __name__ == "__main__":
    main()
