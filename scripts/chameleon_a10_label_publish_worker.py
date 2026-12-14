"""Publish existing original-lease label-audit outputs; never recompute measurements."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import signal
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import chameleon_a10_worker as shared

SHARED = "0925b95e32bf4305c8acec9fad4fbb723c0d09a7c31f7d70c91e7f9cf380dde2"
HELPER = "e43b2cefd607ce0e6655e6deef604c869a3c0425ad87fd74c9f15a6bca623538"
SOURCE = "bf1e60b1932de2396a230a56011515457ef1dfd58766b65f23c850d0a27fe780"
CONFIG = "282d2ad83dcf974b2dc240125335f6163735098717f1f286b80f89633cf2d78a"
EXPORT_CAPS = {"compressed_bytes": 10 * 1024**2, "uncompressed_bytes": 100 * 1024**2}
REPORTS = {"a8": 200, "a9": 60, "a8-on-a9-cohort": 60, "a8-a9-matched": 60}
AGGREGATE = "label-audit-aggregate.json"
PRIVATE = "label-audit-perphoto-private.jsonl"


def remaining(cfg: dict[str, Any], *, preservation: bool = False) -> float:
    del preservation
    return (shared.utc(cfg["lease_ends_at"]) - datetime.now(UTC)).total_seconds() - 30


def validate(cfg: dict[str, Any]) -> None:
    expected = {
        "study": shared.STUDY,
        "role": "cpu_enrichment",
        "approved": True,
        "gpu_count": 0,
        "cpu_worker_count": 1,
        "vcpu_count": 16,
        "memory_gib": 32,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "cpu_service_units_per_hour": 0.3,
        "model_inference_allowed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "helper_sha256": HELPER,
        "export_caps": EXPORT_CAPS,
    }
    start, end = shared.utc(cfg["lease_starts_at"]), shared.utc(cfg["lease_ends_at"])
    if (
        any(cfg.get(k) != v for k, v in expected.items())
        or not cfg.get("authorization_source")
        or not 0 < (end - start).total_seconds() <= 7200
        or shared.utc(cfg["token_expires_at"]) <= end + timedelta(minutes=30)
        or not cfg.get("token")
        or not cfg["image_endpoint"].startswith("https://")
        or shared.digest(Path(shared.__file__)) != SHARED
    ):
        raise ValueError("only existing original-lease bounded publication is allowed")


def record(path: Path) -> dict[str, Any]:
    return {
        "sha256": shared.digest(path),
        "sha512": shared.digest(path, "sha512"),
        "bytes": path.stat().st_size,
    }


def verify_file(path: Path, expected: dict[str, Any]) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError("preserved original bytes differ")
    actual = record(path)
    if any(actual[key] != expected[key] for key in ("sha256", "sha512", "bytes")):
        raise ValueError("preserved original bytes differ")


def verify_preservation(cfg: dict[str, Any], root: Path, base: Path, images: shared.Images) -> Path:
    for key, kind, path in (
        ("source_cpu_manifest", "cpu-derived-manifest", root / "cpu-result-manifest.json"),
        (
            "existing_private_archive",
            "cpu-label-audit-archive",
            base.parent / "label-audit-private-results.tar.gz",
        ),
    ):
        artifact = cfg[key]
        verify_file(path, artifact)
        meta = images.metadata(artifact["id"])
        images.verify_metadata(meta, artifact)
        if any(
            meta.get(k) != v
            for k, v in {
                "vlm_study": shared.STUDY,
                "vlm_lease_id": cfg["lease_id"],
                "vlm_kind": kind,
            }.items()
        ):
            raise ValueError("existing preservation is outside the original CPU lease")
    manifest = json.loads((root / "cpu-result-manifest.json").read_text())
    expected = {
        "study": shared.STUDY,
        "role": "cpu_preparation",
        "status": "completed",
        "lease_id": cfg["lease_id"],
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "derived_preservation": cfg["source_cpu_archive"],
        "gpu_count": 0,
        "model_inference_performed": False,
        "test_split_used": False,
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("completed original CPU source binding differs")
    if shared.digest(root / "derived/prepared/manifest.json") != cfg["prepared_manifest_sha256"]:
        raise ValueError("prepared source identity differs")
    status = json.loads((base / "audit-status.json").read_text())
    expected_status = {
        "completed": True,
        "error_type": None,
        "source_cpu_manifest": cfg["source_cpu_manifest"],
        "source_cpu_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "helper_sha256": HELPER,
    }
    if any(status.get(k) != v for k, v in expected_status.items()):
        raise ValueError("label helper has no completed original audit record")
    names = (
        "audit-status.json",
        "chameleon_a10_label_audit.py",
        "outputs/" + AGGREGATE,
        "outputs/" + PRIVATE,
    )
    expected_members = {"enrichment/" + name: base / name for name in names}
    if shared.digest(base / "chameleon_a10_label_audit.py") != HELPER:
        raise ValueError("original completed helper code differs")
    found: set[str] = set()
    archive_path = base.parent / "label-audit-private-results.tar.gz"
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name not in expected_members:
                continue
            if member.name in found or not member.isfile():
                raise ValueError("duplicate or non-file original audit member")
            path = expected_members[member.name]
            if path.is_symlink() or member.size != path.stat().st_size:
                raise ValueError("original audit member size differs")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("missing original audit member")
            digest = hashlib.sha256()
            with stream:
                while block := stream.read(1024**2):
                    digest.update(block)
            if digest.hexdigest() != shared.digest(path):
                raise ValueError("original audit member bytes differ")
            found.add(member.name)
    if found != set(expected_members):
        raise ValueError("completed original private archive lacks audit outputs")
    return base / "outputs" / AGGREGATE


def validate_outputs(cfg: dict[str, Any], aggregate_path: Path) -> dict[str, Any]:
    if not 0 < aggregate_path.stat().st_size <= EXPORT_CAPS["uncompressed_bytes"]:
        raise ValueError("uncompressed aggregate exceeds explicit export cap")
    aggregate = json.loads(aggregate_path.read_text())
    expected = {
        "study": shared.STUDY,
        "source_manifest": cfg["source_cpu_manifest"],
        "source_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "model_inference_performed": False,
        "measurement_status": "derived from original saved predictions; no inference",
    }
    if any(aggregate.get(k) != v for k, v in expected.items()) or set(
        aggregate.get("reports", {})
    ) != set(REPORTS):
        raise ValueError("existing aggregate source/report binding differs")
    for report in aggregate["reports"].values():
        if report.get("model_inference_performed") is not False or not report.get("tables"):
            raise ValueError("existing report is incomplete")
    seen: dict[str, set[str]] = {name: set() for name in REPORTS}
    with aggregate_path.with_name(PRIVATE).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            report, identity = row["report"], row["base_image_id"]
            if report not in seen or identity in seen[report] or not identity.startswith("train:"):
                raise ValueError("private audit cohort identity is incomplete or duplicated")
            prompts = row["prompts"]
            if (
                len(prompts) != 2
                or {p["prompt_id"] for p in prompts}
                != {
                    "closed_v1",
                    "closed_v2",
                }
                or any(p["base_image_id"] != identity or not p.get("label_audit") for p in prompts)
            ):
                raise ValueError("private audit lacks both completed prompt records")
            seen[report].add(identity)
    if {name: len(photos) for name, photos in seen.items()} != REPORTS:
        raise ValueError("private audit cohort cardinality differs")
    return record(aggregate_path)


def publish(cfg: dict[str, Any], images: shared.Images) -> dict[str, Any]:
    root = Path(cfg.get("root", "/srv/a10-cpu"))
    base = root / "enrichment/label-audit"
    source = verify_preservation(cfg, root, base, images)
    uncompressed = validate_outputs(cfg, source)
    destination = root / "enrichment/label-publication-repair"
    if destination.exists():
        raise ValueError("publication recovery is single-attempt and keeps original outputs")
    destination.mkdir(mode=0o700)
    compressed = destination / (AGGREGATE + ".gz")
    with source.open("rb") as input_stream, compressed.open("xb") as output_stream:
        with gzip.GzipFile(filename="", fileobj=output_stream, mode="wb", mtime=0) as zipped:
            shutil.copyfileobj(input_stream, zipped, length=1024**2)
    if not 0 < compressed.stat().st_size <= EXPORT_CAPS["compressed_bytes"]:
        raise ValueError("compressed aggregate exceeds explicit export cap")
    artifact = images.publish(compressed, "cpu-label-repair-aggregate")
    manifest = {
        "study": shared.STUDY,
        "role": "cpu_enrichment_publication",
        "lease_id": cfg["lease_id"],
        "status": "completed",
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "source_cpu_manifest": cfg["source_cpu_manifest"],
        "source_cpu_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "helper_sha256": HELPER,
        "private_archive": cfg["existing_private_archive"],
        "aggregate": artifact,
        "aggregate_encoding": "gzip",
        "aggregate_uncompressed": uncompressed,
        "files": [{"name": AGGREGATE, "encoding": "gzip", **uncompressed}],
        "export_caps": EXPORT_CAPS,
        "publication_only": True,
        "scientific_measurements_recomputed": False,
        "model_inference_performed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "raw_artifact_downloads_allowed": False,
        "gpu_count": 0,
        "additional_lease_created": False,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
    }
    path = destination / "label-audit-repair-manifest.json"
    shared.save(path, manifest)
    published = images.publish(path, "cpu-label-repair-manifest")
    shared.save(destination / "published.json", published)
    shared.event("cpu_label_publication", "completed", aggregate_files=1)
    return manifest


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    validate(cfg)
    shared.remaining = remaining
    seconds = remaining(cfg)
    if seconds <= 0:
        raise TimeoutError("original CPU publication deadline reached")
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return publish(cfg, shared.Images(cfg))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a10-publication-repair.json"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("private publication stays on the original Chameleon CPU volume")
    os.umask(0o077)

    def interrupted(_signum: int, _frame: Any) -> None:
        raise TimeoutError("finite publication deadline")

    signal.signal(signal.SIGALRM, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(dict(json.loads(args.config.read_text())))
    except Exception as exc:
        shared.event("cpu_label_publication", "unconfirmed", error_type=type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
