"""Separately approved two-hour CPU preparation; no inference or resource API."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import chameleon_a10_worker as shared

ROLE = "cpu_preparation"
SOURCE = "bf1e60b1932de2396a230a56011515457ef1dfd58766b65f23c850d0a27fe780"
CONFIG = "282d2ad83dcf974b2dc240125335f6163735098717f1f286b80f89633cf2d78a"
CODE = "58417f51b3fa15e0e81e2c50b84b60fa1000e8c31c7b81941bb7cb99169e1962"
ARCHIVES = {
    "a6": "cbaffda87588b144803167ed38a634253017f6e98453c79f753b28e7bbacd497",
    "a8": "8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d",
    "a9": "95d8ad2a7c00779af3cd3be7f2e94ab6c44e5575113a3b94c1dc542c8f667bb7",
}


def validate_config(cfg: dict[str, Any]) -> None:
    start, end = shared.utc(cfg["lease_starts_at"]), shared.utc(cfg["lease_ends_at"])
    expected = {
        "study": shared.STUDY,
        "role": ROLE,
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
    if (
        any(cfg.get(key) != value for key, value in expected.items())
        or not cfg["authorization_source"].strip()
        or not 0 < (end - start).total_seconds() <= 7200
        or shared.utc(cfg["token_expires_at"]) <= end + timedelta(minutes=30)
        or not cfg["image_endpoint"].startswith("https://")
        or not cfg["token"]
        or set(cfg["archives"]) != set(ARCHIVES)
        or cfg["code"]["sha256"] != CODE
    ):
        raise ValueError("separate finite CPU-only approval and existing token required")
    for record in (cfg["code"], *cfg["archives"].values()):
        if (
            not record.get("id")
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or not re.fullmatch(r"[0-9a-f]{128}", record["sha512"])
            or not isinstance(record["bytes"], int)
            or record["bytes"] <= 0
        ):
            raise ValueError("approved artifact metadata requires bytes and both digests")
    for name, expected_digest in ARCHIVES.items():
        if cfg["archives"][name]["sha256"] != expected_digest:
            raise ValueError("CPU preparation requires the frozen parent archives")


def locate(root: Path) -> dict[str, Path]:
    parents = root / "parents"
    return {
        "a6": shared.unique(
            [
                p.parent
                for p in (parents / "a6").rglob("training-source.json")
                if shared.digest(p) == shared.A6_TRAINING
            ]
        ),
        "a8": shared.unique(
            [
                p.parent
                for p in (parents / "a8").rglob("protocol.json")
                if shared.digest(p) == shared.A8_PROTOCOL
            ]
        ),
        "a9": shared.unique(
            [
                p.parent
                for p in (parents / "a9").rglob("protocol.json")
                if json.loads(p.read_text()).get("code", {}).get("git_commit") == shared.A9_PRODUCER
            ]
        ),
    }


def pipeline(cfg: dict[str, Any], root: Path, images: shared.Images) -> None:
    for name, record in {"code": cfg["code"], **cfg["archives"]}.items():
        if shared.remaining(cfg) <= 0:
            raise TimeoutError("CPU preservation cutoff before input recovery")
        archive = root / "archives" / (name + ".tar.gz")
        images.fetch(record, archive)
        destination = root / "code" if name == "code" else root / "parents" / name
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        shared.safe_extract(archive, destination)
        shared.event(
            "cpu_input_recovery",
            "completed",
            artifacts_completed=len(list((root / "archives").glob("*.tar.gz"))),
        )
    code, parents = root / "code/source", locate(root)
    if not (code / ".git/index").is_file():
        raise ValueError("frozen scientific source requires the reviewed Git index")
    env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(root / "environment"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(code / "src"),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HOME": str(root / "unused-model-cache"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    uv = shared.ensure_tools(cfg, root)
    shared.command(
        cfg,
        root,
        "cpu_environment",
        [
            uv,
            "sync",
            "--locked",
            "--python",
            "3.11.18",
            "--extra",
            "cpu",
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
    verify = (
        "from pathlib import Path; from vlm_jspace.remainder_run import source_inventory; "
        "from vlm_jspace.artifacts import stable_hash,sha256_file; "
        f"assert stable_hash(source_inventory())=={cfg['producer_source_sha256']!r}; "
        "assert sha256_file(Path('configs/experiment-a10-remainder-v1.json'))=="
        f"{cfg['config_sha256']!r}"
    )
    shared.command(cfg, root, "cpu_source_verification", [python, "-c", verify], cwd=code, env=env)
    shared.save(Path("/root/a9-bootstrap.json"), {"study": "experiment-a9-position-coverage-v1"})
    shared.save(Path("/root/a10-bootstrap.json"), {"study": shared.STUDY})
    derived = root / "derived"
    derived.mkdir(exist_ok=True, mode=0o700)
    shared.command(
        cfg,
        root,
        "cpu_saved_record_join",
        [
            python,
            "-m",
            "vlm_jspace.remainder_analysis",
            "--a8-run",
            str(parents["a8"]),
            "--a9-run",
            str(parents["a9"]),
            "--materials",
            str(parents["a6"]),
            "--output",
            str(derived / "saved-record-join"),
        ],
        cwd=code,
        env=env,
    )
    shared.command(
        cfg,
        root,
        "cpu_preparation",
        [
            python,
            "-m",
            "vlm_jspace.remainder_run",
            "prepare",
            "--config",
            str(code / "configs/experiment-a10-remainder-v1.json"),
            "--a8-run",
            str(parents["a8"]),
            "--materials",
            str(parents["a6"]),
            "--a8-archive",
            str(root / "archives/a8.tar.gz"),
            "--output",
            str(derived / "prepared"),
        ],
        cwd=code,
        env=env,
    )
    shared.save(
        root / "control/cpu-preparation-completed.json",
        {"completed": True, "model_inference_performed": False},
    )


def preserve(
    cfg: dict[str, Any],
    root: Path,
    images: shared.Images,
    *,
    completed: bool,
    error_type: str | None,
) -> dict[str, Any]:
    private_archive, aggregate_archive, files = shared.bundle_outputs(
        root, cfg["token"], raw_name="a10-cpu-derived-results.tar.gz"
    )
    private_record = images.publish(
        private_archive, "cpu-derived-archive" if completed else "cpu-partial-archive"
    )
    aggregate_record = images.publish(aggregate_archive, "cpu-aggregate")
    prepared = root / "derived/prepared/manifest.json"
    manifest = {
        "study": shared.STUDY,
        "role": ROLE,
        "lease_id": cfg["lease_id"],
        "status": "completed" if completed else "partial",
        "error_type": error_type,
        "derived_preservation": private_record,
        "aggregate_bundle": aggregate_record,
        "files": files,
        "producer_source_sha256": cfg["producer_source_sha256"],
        "config_sha256": cfg["config_sha256"],
        "prepared_manifest_sha256": shared.digest(prepared) if prepared.is_file() else None,
        "raw_artifact_downloads_allowed": False,
        "model_inference_performed": False,
        "gpu_count": 0,
        "cpu_worker_count": 1,
        "vcpu_count": 16,
        "memory_gib": 32,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "test_split_used": False,
        "technical_diagnostics": technical_diagnostics(root, error_type),
    }
    path = root / "cpu-result-manifest.json"
    shared.save(path, manifest)
    delivery = images.publish(path, "cpu-derived-manifest")
    shared.save(root / "published-cpu-result.json", delivery)
    shared.event(
        "cpu_preservation",
        "completed",
        manifest_id=delivery["id"],
        sha256=delivery["sha256"],
        scientific_status=manifest["status"],
    )
    return manifest


def technical_diagnostics(root: Path, error_type: str | None) -> dict[str, Any] | None:
    """Export code locations only; exception text and photograph identifiers stay private."""
    if error_type is None:
        return None
    progress = root / "control/progress.json"
    phase = json.loads(progress.read_text()).get("phase") if progress.is_file() else None
    allowed = {
        "bootstrap_apt_update",
        "bootstrap_apt_install",
        "bootstrap_uv_download",
        "bootstrap_uv_install",
        "cpu_environment",
        "cpu_source_verification",
        "cpu_saved_record_join",
        "cpu_preparation",
    }
    phase = phase if phase in allowed else "input_recovery"
    frames, exceptions = [], []
    log = root / "logs" / (phase + ".log")
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            lines = stream.read().decode(errors="replace").splitlines()
        for line in lines:
            frame = re.search(
                r'File "[^"\n]*/src/vlm_jspace/([A-Za-z0-9_]+\.py)", '
                r"line ([0-9]+), in ([A-Za-z0-9_.<>]+)$",
                line,
            )
            if frame:
                frames.append({"module": frame[1], "line": int(frame[2]), "function": frame[3]})
            exception = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))(?::|$)", line)
            if exception:
                exceptions.append(exception[1])
    return {
        "phase": phase,
        "worker_error_type": error_type,
        "traceback_frames": frames[-20:],
        "exception_types": exceptions[-10:],
    }


def run(cfg: dict[str, Any]) -> None:
    validate_config(cfg)
    root = Path(cfg.get("root", "/srv/a10-cpu"))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    images, completed, error_type = shared.Images(cfg), False, None
    try:
        work_seconds = shared.remaining(cfg)
        if work_seconds <= 0:
            raise TimeoutError("CPU preservation cutoff already reached")
        signal.setitimer(signal.ITIMER_REAL, work_seconds)
        pipeline(cfg, root, images)
        completed = True
    except BaseException as exc:
        error_type = type(exc).__name__
        shared.save(root / "control/cpu-failure.json", {"error_type": error_type})
        shared.event("cpu_pipeline", "partial", error_type=error_type)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        seconds = (shared.utc(cfg["lease_ends_at"]) - datetime.now(UTC)).total_seconds() - 60
        if seconds <= 0:
            raise TimeoutError("CPU preservation deadline reached; private volume must be retained")
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            preserve(cfg, root, images, completed=completed, error_type=error_type)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a10-cpu-cloud.json"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("private CPU preparation stays on the approved Chameleon host")
    os.umask(0o077)

    def interrupted(_signal: int, _frame: Any) -> None:
        raise TimeoutError("bounded CPU worker deadline or shutdown")

    signal.signal(signal.SIGALRM, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    run(dict(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
