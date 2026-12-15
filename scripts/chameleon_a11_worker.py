"""One authorized A11 H100 hour; bounded work and private Glance preservation.

The unchanged A10 worker supplies transport/process/archive helpers in an
isolated module. No A10 scientific artifact, run or resource API is consulted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

STUDY = "experiment-a11-spatial-selectivity-v1"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
A7_MANIFEST = "a5fb84d92e19fc12241a8f0d16921745bc4e59638c15bf428db0f4126b1be3b8"
CONFIG = "configs/experiment-a11-spatial-selectivity-v1.json"
FREEZE = "results/experiment-a11-spatial-selectivity-v1/source-freeze.json"
PUBLIC = frozenset(
    {
        "aggregate.json",
        "reproducibility.json",
        "report.md",
        "comparative.png",
        "comparative.svg",
        "independent-audit.json",
    }
)


def remaining(cfg: dict[str, Any], *, preservation: bool = False) -> float:
    reserve = 60 if preservation else 300 if cfg.get("_cpu_audit_phase") else 900
    return float((utc(cfg["lease_ends_at"]) - datetime.now(UTC)).total_seconds() - reserve)


def event(phase: str, status: str, **values: Any) -> None:
    print("A11_EVENT " + json.dumps({"phase": phase, "status": status, **values}), flush=True)


def transport() -> Any:
    """Load a fresh helper namespace so A10 imports/state remain untouched."""
    path = Path(__file__).with_name("chameleon_a10_worker.py")
    spec = importlib.util.spec_from_file_location("_a11_isolated_worker_transport", path)
    if spec is None or spec.loader is None:
        raise ImportError("unchanged existing worker transport is required")
    result: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    result.STUDY, result.remaining, result.event = STUDY, remaining, event
    result.SAFE_FILES = frozenset()
    return result


_transport = transport()
utc, save, digest = _transport.utc, _transport.save, _transport.digest
Images, command, ensure_tools = _transport.Images, _transport.command, _transport.ensure_tools


def validate_config(cfg: dict[str, Any]) -> None:
    start, end = utc(cfg["lease_starts_at"]), utc(cfg["lease_ends_at"])
    if (
        cfg.get("study") != STUDY
        or not 0 < (end - start).total_seconds() <= 3600
        or not start <= datetime.now(UTC) < end
        or not cfg.get("authorization_source", "").strip()
        or cfg.get("max_hours", 1) != 1
        or cfg.get("gpu_count", 1) != 1
        or cfg.get("max_service_units", 4) != 4
        or utc(cfg["token_expires_at"]) <= end + timedelta(minutes=30)
        or not cfg.get("image_endpoint", "").startswith("https://")
        or not cfg.get("token")
        or not cfg.get("lease_id")
        or set(cfg["archives"]) != {"preparation", "train"}
        or not re.fullmatch(r"[0-9a-f]{64}", cfg.get("source_sha256", ""))
        or not re.fullmatch(r"[0-9a-f]{64}", cfg.get("config_sha256", ""))
        or not re.fullmatch(r"[0-9a-f]{40}", cfg.get("producer_commit", ""))
    ):
        raise ValueError("A11 requires one existing-token, one-host, one-hour authorization")
    for record in (cfg["code"], *cfg["archives"].values()):
        if (
            not record.get("id")
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or not re.fullmatch(r"[0-9a-f]{128}", record["sha512"])
            or type(record["bytes"]) is not int
            or record["bytes"] <= 0
        ):
            raise ValueError("approved artifacts require identities, exact bytes and both digests")


def extract_train(archive: Path, destination: Path) -> None:
    """Validate all headers and materialize only the frozen TRAIN inputs."""
    signature = digest(archive)
    marker = destination / ".a11-train-archive-sha256"
    if destination.exists():
        if marker.is_file() and marker.read_text() == signature:
            return
        raise ValueError("refusing to overlay an existing TRAIN extraction")
    with tarfile.open(archive, "r:*") as source:
        names: set[PurePosixPath] = set()
        roots: set[tuple[str, ...]] = set()
        selected = []
        annotations = images = 0
        for member in source.getmembers():
            name = PurePosixPath(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in member.name
                or not (member.isfile() or member.isdir())
                or name in names
            ):
                raise ValueError("unsafe or duplicate TRAIN archive member; nothing extracted")
            names.add(name)
            if re.search(r"(^|[/_.-])(test|tst|val|validation)[0-9]*([/_.-]|$)", member.name, re.I):
                raise ValueError("protected/non-TRAIN member; nothing extracted")
            if name.parts.count("CarDD_COCO") > 1:
                raise ValueError("ambiguous TRAIN archive root; nothing extracted")
            if not member.isfile() or "CarDD_COCO" not in name.parts:
                continue
            boundary = name.parts.index("CarDD_COCO") + 1
            suffix = name.parts[boundary:]
            annotation = suffix == ("annotations", "instances_train2017.json")
            image = len(suffix) > 1 and suffix[0] == "train2017"
            if annotation or image:
                selected.append(member)
                roots.add(name.parts[:boundary])
                annotations += int(annotation)
                images += int(image)
        if len(roots) != 1 or annotations != 1 or not images:
            raise ValueError("one complete TRAIN image and annotation tree required")
        if (
            sum(m.size for m in selected) + _transport.RESERVE
            > shutil.disk_usage(destination.parent).free
        ):
            raise OSError("TRAIN extraction would cross the free-space reserve")
        destination.mkdir(mode=0o700)
        for member in selected:
            path = destination / member.name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("missing TRAIN archive member bytes")
            with stream, path.open("xb") as output:
                shutil.copyfileobj(stream, output, 8 * 1024**2)
            path.chmod(0o600)
        marker.write_text(signature)
        marker.chmod(0o600)


def safe_extract(
    archive: Path, destination: Path, *, train: bool = False, code: bool = False
) -> None:
    """Validate TRAIN inventory and restore executable modes for frozen code."""
    if train:
        if code:
            raise ValueError("the TRAIN archive cannot contain executable source")
        extract_train(archive, destination)
        return
    _transport.safe_extract(archive, destination, train=train)
    if code:
        # The private extractor removes mode bits that a clean Git checkout requires.
        with tarfile.open(archive, "r:*") as source:
            for member in source:
                if member.isfile() and member.mode & 0o100:
                    (destination / member.name).chmod(0o700)


def locate(root: Path) -> dict[str, Path]:
    preparation = [
        p.parent
        for p in (root / "parents/preparation").rglob("manifest.json")
        if digest(p) == A7_MANIFEST
    ]
    train = [
        p.parent.parent.parent
        for p in (root / "parents/train").rglob("instances_train2017.json")
        if p.parent.name == "annotations" and p.parent.parent.name == "CarDD_COCO"
    ]
    return {"preparation": _transport.unique(preparation), "train": _transport.unique(train)}


def verify_source(cfg: dict[str, Any], code: Path) -> None:
    """Check frozen file bytes and clean producer identity before environment setup."""
    frozen = json.loads((code / FREEZE).read_text())
    material = json.dumps(
        frozen["files"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    if (
        frozen["source_sha256"] != cfg["source_sha256"]
        or hashlib.sha256(material).hexdigest() != cfg["source_sha256"]
        or digest(code / CONFIG) != cfg["config_sha256"]
    ):
        raise ValueError("A11 frozen source/configuration binding differs")
    for name, expected in frozen["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or digest(code / name) != expected:
            raise ValueError("A11 frozen source file differs")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=code, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=code, check=True, capture_output=True, text=True
    ).stdout.strip()
    if commit != cfg["producer_commit"] or dirty:
        raise ValueError("immutable clean A11 producer checkout required")


def pipeline(cfg: dict[str, Any], root: Path, images: Any) -> None:
    progress = root / "control/progress.json"
    for label, record in {"code": cfg["code"], **cfg["archives"]}.items():
        if remaining(cfg) <= 0:
            raise TimeoutError("A11 input recovery reached preservation cutoff")
        archive = root / "archives" / (label + ".tar.gz")
        save(progress, {"phase": "input_" + label, "status": "running"})
        images.fetch(record, archive)
        destination = root / "code" if label == "code" else root / "parents" / label
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        safe_extract(archive, destination, train=label == "train", code=label == "code")
        event("input_recovery", "completed", artifact=label)
    save(progress, {"phase": "locate_inputs", "status": "running"})
    code, paths = root / "code/source", locate(root)
    env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(root / "environment"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(code / "src"),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HOME": str(root / "model-cache"),
        "MPLCONFIGDIR": str(root / "plot-cache"),
    }
    uv = ensure_tools(cfg, root)
    save(progress, {"phase": "source_verification", "status": "running"})
    verify_source(cfg, code)
    save(
        root / "control/source-verification.json",
        {
            "source_sha256": cfg["source_sha256"],
            "producer_commit": cfg["producer_commit"],
            "config_sha256": cfg["config_sha256"],
            "clean_checkout": True,
        },
    )
    event("source_verification", "completed")
    command(
        cfg,
        root,
        "environment",
        [
            uv,
            "sync",
            "--locked",
            "--python",
            "3.11.18",
            "--extra",
            "cu126",
            "--group",
            "dev",
            "--group",
            "lens",
            "--group",
            "qwen",
            "--group",
            "demo",
        ],
        cwd=code,
        env=env,
    )
    python = str(root / "environment/bin/python")
    offline = {**env, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    command(
        cfg,
        root,
        "gpu_preflight",
        [
            python,
            "-c",
            "from vlm_jspace.restoration_sites_run import gpu_preflight; "
            "gpu_preflight({'study':'experiment-a6-jspace-followup-v1-h100'})",
        ],
        cwd=code,
        env=offline,
    )
    command(
        cfg,
        root,
        "model_cache",
        [
            python,
            "-c",
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download({MODEL!r},revision={REVISION!r})",
        ],
        cwd=code,
        env=env,
    )
    command(
        cfg,
        root,
        "checkpoint_preflight",
        [
            python,
            "-c",
            "from vlm_jspace.restoration_sites_run import checkpoint_preflight; "
            "checkpoint_preflight()",
        ],
        cwd=code,
        env=offline,
    )
    config, derived = code / CONFIG, root / "derived"
    derived.mkdir(parents=True, exist_ok=True, mode=0o700)
    prepared = derived / "prepared"
    command(
        cfg,
        root,
        "preparation",
        [
            python,
            "-m",
            "vlm_jspace.spatial_steering_run",
            "prepare",
            "--config",
            str(config),
            "--a7-prepared",
            str(paths["preparation"]),
            "--dataset-root",
            str(paths["train"]),
            "--output",
            str(prepared),
        ],
        cwd=code,
        env=offline,
    )
    approval = {
        "study": STUDY,
        "approved": True,
        "reserved_gpu_count": 1,
        "visible_gpu_count": 1,
        "execution_queues": 1,
        "max_model_fit_seconds": 0,
        "exclusive_owned_gpu_verified": True,
        "final_test_untouched": True,
        "producer_commit": cfg["producer_commit"],
        "prepared_manifest_sha256": digest(prepared / "manifest.json"),
        "config_sha256": cfg["config_sha256"],
        "max_hours": 1,
        "max_project_service_units": 4,
        "scientific_reviewer": cfg["authorization_source"],
    }
    approval_path = derived / "resource-approval.json"
    save(approval_path, approval)
    command(
        cfg,
        root,
        "inference",
        [
            python,
            "-m",
            "vlm_jspace.spatial_steering_run",
            "run",
            "--config",
            str(config),
            "--prepared",
            str(prepared),
            "--resource-approval",
            str(approval_path),
            "--dataset-root",
            str(paths["train"]),
            "--output",
            str(derived / "a11-run"),
            "--reservation-ends-at",
            cfg["lease_ends_at"],
        ],
        cwd=code,
        env=offline,
    )
    if not (derived / "a11-run/completed.json").is_file():
        raise ValueError("A11 runner exited without a completed scientific inventory")
    save(root / "control/scientific-workload-completed.json", {"completed": True})


def bundle_outputs(
    root: Path,
    token: str,
    *,
    raw_name: str = "a11-private-results.tar.gz",
    public: bool = False,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    _transport.SAFE_FILES = PUBLIC if public else frozenset()
    try:
        raw, aggregates, files = _transport.bundle_outputs(root, token, raw_name=raw_name)
    finally:
        _transport.SAFE_FILES = frozenset()
    if sum(item["bytes"] for item in files) > 20 * 1024**2:
        raise ValueError("A11 public aggregate limit exceeded")
    renamed = root / "a11-aggregates.tar.gz"
    aggregates.replace(renamed)
    return raw, renamed, files


def analyze(cfg: dict[str, Any], root: Path) -> None:
    """Use reserved CPU time only after original raw preservation is verified."""
    if not (root / "control/original-raw-preservation.json").is_file():
        raise ValueError("CPU audit must follow verified original private preservation")
    code, derived = root / "code/source", root / "derived"
    run = derived / "a11-run"
    if not (run / "protocol.json").is_file():
        return
    python = str(root / "environment/bin/python")
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(code / "src"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(root / "model-cache"),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "CUDA_VISIBLE_DEVICES": "",
        "MPLCONFIGDIR": str(root / "plot-cache"),
    }
    audit_cfg = {**cfg, "_cpu_audit_phase": True}
    audit_file = derived / "independent-audit.json"
    snippet = (
        "from pathlib import Path; from vlm_jspace.spatial_steering_report import audit; "
        "from vlm_jspace.artifacts import atomic_write_json; "
        f"result=audit(Path({str(run)!r})); "
        "assert result['independent_saved_edit_replay_passed'] is True; "
        f"atomic_write_json(Path({str(audit_file)!r}),result)"
    )
    command(audit_cfg, root, "independent_audit", [python, "-c", snippet], cwd=code, env=env)
    if json.loads(audit_file.read_text()).get("independent_saved_edit_replay_passed") is not True:
        raise ValueError("independent saved-edit audit failed")
    command(
        audit_cfg,
        root,
        "result_analysis",
        [
            python,
            "-m",
            "vlm_jspace.spatial_steering_report",
            "--run",
            str(run),
            "--output",
            str(derived / "result-analysis"),
        ],
        cwd=code,
        env=env,
    )
    shutil.copyfile(audit_file, derived / "result-analysis/independent-audit.json")
    save(root / "control/analysis-completed.json", {"independent_replay_passed": True})


def preserve(
    cfg: dict[str, Any],
    root: Path,
    images: Any,
    *,
    completed: bool,
    error_type: str | None,
) -> dict[str, Any]:
    raw, _, _ = bundle_outputs(root, cfg["token"], raw_name="a11-original-results.tar.gz")
    original = images.publish(raw, "raw-archive")
    save(root / "control/original-raw-preservation.json", original)
    try:
        analyze(cfg, root)
    except BaseException as exc:
        completed, error_type = False, type(exc).__name__
        save(root / "control/analysis-failure.json", {"error_type": error_type})
    analyzed = (root / "control/analysis-completed.json").is_file()
    raw, aggregates, files = bundle_outputs(
        root, cfg["token"], raw_name="a11-final-results.tar.gz", public=analyzed
    )
    final = images.publish(raw, "audited-archive" if analyzed else "partial-archive")
    aggregate_record = images.publish(aggregates, "aggregate-bundle")
    scientific = (root / "control/scientific-workload-completed.json").is_file()
    progress = root / "control/progress.json"
    failure_phase = None
    if error_type:
        failure_phase = (
            json.loads(progress.read_text())["phase"] if progress.is_file() else "startup"
        )
    run_root = root / "derived/a11-run"
    manifest = {
        "study": STUDY,
        "lease_id": cfg["lease_id"],
        "source_sha256": cfg["source_sha256"],
        "config_sha256": cfg["config_sha256"],
        "producer_commit": cfg["producer_commit"],
        "status": "completed" if completed and scientific and analyzed else "partial",
        "error_type": error_type,
        "failure_phase": failure_phase,
        "scientific_records": sum(1 for _ in (run_root / "cells").glob("*.json")),
        "engineering_records": sum(1 for _ in (run_root / "engineering/cells").glob("*.json")),
        "raw_preservation": original,
        "audited_preservation": final if analyzed else None,
        "partial_preservation": final if not analyzed else None,
        "aggregate_bundle": aggregate_record,
        "files": files,
        "raw_artifact_downloads_allowed": False,
        "raw_preservation_verified": True,
        "scientific_workload_completed": scientific,
        "analysis_completed": analyzed,
        "max_physical_assessments": 224,
        "engineering_identity_checks": 4,
    }
    path = root / "result-manifest.json"
    save(path, manifest)
    delivery = images.publish(path, "result-manifest")
    save(root / "published-result.json", delivery)
    event("preservation", "completed", manifest_id=delivery["id"], status_saved=manifest["status"])
    return manifest


def run(cfg: dict[str, Any]) -> None:
    validate_config(cfg)
    root = Path(cfg.get("root", "/srv/a11"))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    images = Images(cfg)
    completed, error_type = False, None
    try:
        pipeline(cfg, root, images)
        completed = True
    except BaseException as exc:
        error_type = type(exc).__name__
        progress = root / "control/progress.json"
        phase = json.loads(progress.read_text())["phase"] if progress.is_file() else "startup"
        message = str(exc).replace(cfg["token"], "[REDACTED]")
        save(
            root / "control/failure.json",
            {"phase": phase, "error_type": error_type, "message": message[:2048]},
        )
        event("pipeline", "partial", phase_failed=phase, error_type=error_type)
    finally:
        preserve(cfg, root, images, completed=completed, error_type=error_type)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a11-cloud.json"))
    args = parser.parse_args()
    os.umask(0o077)

    def interrupted(_signal: int, _frame: Any) -> None:
        raise InterruptedError("bounded A11 worker shutdown requested")

    signal.signal(signal.SIGTERM, interrupted)
    run(dict(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
