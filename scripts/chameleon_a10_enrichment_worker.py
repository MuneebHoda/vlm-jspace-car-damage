"""Original-lease saved-label audit; no parent, model or dataset fetch and no inference."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import signal
import subprocess
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import chameleon_a10_worker as shared

SHARED_SHA256 = "0925b95e32bf4305c8acec9fad4fbb723c0d09a7c31f7d70c91e7f9cf380dde2"
SOURCE = "bf1e60b1932de2396a230a56011515457ef1dfd58766b65f23c850d0a27fe780"
CONFIG = "282d2ad83dcf974b2dc240125335f6163735098717f1f286b80f89633cf2d78a"
AGGREGATE = "label-audit-aggregate.json"


def now() -> datetime:
    return datetime.now(UTC)


def remaining(cfg: dict[str, Any], *, preservation: bool = False) -> float:
    return (shared.utc(cfg["lease_ends_at"]) - now()).total_seconds() - (
        30 if preservation else 300
    )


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
    }
    start, end = shared.utc(cfg["lease_starts_at"]), shared.utc(cfg["lease_ends_at"])
    if (
        any(cfg.get(k) != v for k, v in expected.items())
        or not cfg.get("authorization_source")
        or not 0 < (end - start).total_seconds() <= 7200
        or shared.utc(cfg["token_expires_at"]) <= end + timedelta(minutes=30)
        or not cfg["image_endpoint"].startswith("https://")
        or not cfg.get("token")
        or shared.digest(Path(shared.__file__)) != SHARED_SHA256
    ):
        raise ValueError(
            "only the original finite CPU lease and unchanged shared helper are allowed"
        )


def verify_file(path: Path, record: dict[str, Any]) -> None:
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or shared.digest(path) != record["sha256"]
        or shared.digest(path, "sha512") != record["sha512"]
    ):
        raise ValueError("original preserved CPU bytes differ")


def verify_source(root: Path) -> Path:
    code = root / "code/source"
    freeze = dict(json.loads((code / "SOURCE_FREEZE.json").read_text()))
    files = freeze["files"]
    digest = hashlib.sha256(
        json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        digest != SOURCE
        or freeze["producer_source_sha256"] != SOURCE
        or freeze["config_sha256"] != CONFIG
    ):
        raise ValueError("frozen source/config identity differs")
    for name, expected in files.items():
        relative = Path(name)
        path = code / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or path.is_symlink()
            or shared.digest(path) != expected
        ):
            raise ValueError("frozen source file changed")
    if not (code / ".git/index").is_file():
        raise ValueError("original source Git index is required")
    return code


def inputs(cfg: dict[str, Any], root: Path, images: shared.Images) -> tuple[Path, Path]:
    manifest_path, archive_path = (
        root / "cpu-result-manifest.json",
        root / "a10-cpu-derived-results.tar.gz",
    )
    for path, key, kind in (
        (manifest_path, "source_cpu_manifest", "cpu-derived-manifest"),
        (archive_path, "source_cpu_archive", "cpu-derived-archive"),
    ):
        record = cfg[key]
        verify_file(path, record)
        meta = images.metadata(record["id"])
        images.verify_metadata(meta, record)
        if (
            meta.get("vlm_study") != shared.STUDY
            or meta.get("vlm_lease_id") != cfg["lease_id"]
            or meta.get("vlm_kind") != kind
        ):
            raise ValueError("source preservation belongs to another CPU lease")
    manifest = dict(json.loads(manifest_path.read_text()))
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
        "raw_artifact_downloads_allowed": False,
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("original completed CPU preparation is required")
    if shared.digest(root / "derived/prepared/manifest.json") != cfg["prepared_manifest_sha256"]:
        raise ValueError("prepared manifest changed on the original CPU volume")
    return manifest_path, archive_path


def pipeline(cfg: dict[str, Any], root: Path, base: Path, images: shared.Images) -> None:
    if remaining(cfg) <= 0:
        raise TimeoutError("CPU audit work cutoff reached")
    code = verify_source(root)
    manifest, archive = inputs(cfg, root, images)
    record = cfg["label_code"]
    if not 0 < record["bytes"] <= 1024**2 or record["sha256"] != cfg["helper_sha256"]:
        raise ValueError("reviewed code artifact exceeds its bounded scope")
    meta = images.metadata(record["id"])
    images.verify_metadata(meta, record)
    if meta.get("vlm_study") != shared.STUDY or meta.get("vlm_kind") != "label-audit-code":
        raise ValueError("label helper publication is outside approved code scope")
    helper = base / "chameleon_a10_label_audit.py"
    images.fetch(record, helper)
    if shared.digest(helper) != cfg["helper_sha256"]:
        raise ValueError("reviewed label-audit helper changed")
    verification = {
        "study": shared.STUDY,
        "role": "cpu_preparation",
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "manifest": cfg["source_cpu_manifest"],
        "archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
    }
    config_path = base / "verification.json"
    shared.save(config_path, verification)
    env = {
        **os.environ,
        "PYTHONPATH": str(code / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    python = cfg.get("python", str(root / "environment/bin/python"))
    with (base / "helper-private.log").open("xb") as log:
        result = subprocess.run(
            [
                python,
                str(helper),
                "--config",
                str(config_path),
                "--manifest",
                str(manifest),
                "--archive",
                str(archive),
                "--output",
                str(base / "outputs"),
            ],
            cwd=code,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=max(1, remaining(cfg)),
            check=False,
        )
    if result.returncode:
        raise RuntimeError("label-audit helper did not complete")


def preserve(
    cfg: dict[str, Any],
    base: Path,
    images: shared.Images,
    *,
    completed: bool,
    error_type: str | None,
) -> dict[str, Any]:
    shared.save(
        base / "audit-status.json",
        {
            "completed": completed,
            "error_type": error_type,
            "source_cpu_manifest": cfg["source_cpu_manifest"],
            "source_cpu_archive": cfg["source_cpu_archive"],
            "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
            "helper_sha256": cfg["helper_sha256"],
        },
    )
    paths = [p for p in base.rglob("*") if p.is_file()]
    if any(p.is_symlink() for p in base.rglob("*")):
        raise ValueError("unexpected link in enrichment outputs")
    archive_path = base.parent / "label-audit-private-results.tar.gz"
    with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
        for path in sorted(paths):
            name = str(Path("enrichment") / path.relative_to(base))
            if path.suffix == ".log":
                content = path.read_bytes().replace(cfg["token"].encode(), b"[REDACTED]")
                info = archive.gettarinfo(str(path), arcname=name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
            else:
                archive.add(path, arcname=name, recursive=False)
    private = images.publish(archive_path, "cpu-label-audit-archive")
    aggregate_path = base / "outputs" / AGGREGATE
    aggregate = None
    files = []
    if aggregate_path.is_file():
        if not 0 < aggregate_path.stat().st_size <= 10 * 1024**2:
            raise ValueError("safe label aggregate exceeds the approved size")
        aggregate = images.publish(aggregate_path, "cpu-label-audit-aggregate")
        files = [{"name": AGGREGATE, "sha256": aggregate["sha256"], "bytes": aggregate["bytes"]}]
    if completed and aggregate is None:
        raise ValueError("completed label audit has no aggregate")
    manifest = {
        "study": shared.STUDY,
        "role": "cpu_enrichment",
        "lease_id": cfg["lease_id"],
        "status": "completed" if completed else "partial",
        "error_type": error_type,
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "source_cpu_manifest": cfg["source_cpu_manifest"],
        "source_cpu_archive": cfg["source_cpu_archive"],
        "prepared_manifest_sha256": cfg["prepared_manifest_sha256"],
        "helper_sha256": cfg["helper_sha256"],
        "private_archive": private,
        "aggregate": aggregate,
        "files": files,
        "model_inference_performed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "raw_artifact_downloads_allowed": False,
        "gpu_count": 0,
        "additional_lease_created": False,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
    }
    path = base.parent / "label-audit-result-manifest.json"
    shared.save(path, manifest)
    record = images.publish(path, "cpu-label-audit-manifest")
    shared.save(base.parent / "label-audit-published.json", record)
    shared.event(
        "cpu_label_audit_preservation",
        "completed",
        aggregate_files=len(files),
        private_archive_verified=True,
    )
    return manifest


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    validate(cfg)
    shared.remaining = remaining
    root = Path(cfg.get("root", "/srv/a10-cpu"))
    base = root / "enrichment/label-audit"
    if base.exists():
        raise ValueError("use the separate untouched enrichment output directory once")
    base.mkdir(parents=True, mode=0o700)
    images = shared.Images(cfg)
    completed, error_type = False, None
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.01, remaining(cfg)))
        shared.event("cpu_label_audit", "running")
        pipeline(cfg, root, base, images)
        completed = True
    except BaseException as exc:
        error_type = type(exc).__name__
        shared.event("cpu_label_audit", "partial", error_type=error_type)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    seconds = remaining(cfg, preservation=True)
    if seconds <= 0:
        raise TimeoutError("publication cutoff reached; preserve the original CPU volume")
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return preserve(cfg, base, images, completed=completed, error_type=error_type)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a10-enrichment-cloud.json"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("saved private enrichment stays on the original Chameleon CPU volume")
    os.umask(0o077)

    def interrupted(_signum: int, _frame: Any) -> None:
        raise TimeoutError("bounded enrichment deadline")

    signal.signal(signal.SIGALRM, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(dict(json.loads(args.config.read_text())))
    except Exception as exc:
        shared.event("cpu_label_audit_publication", "unconfirmed", error_type=type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
