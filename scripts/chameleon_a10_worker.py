"""One approved host, finite A10 workload, private preservation; no resource API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

STUDY = "experiment-a10-remainder-v1"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
A8_PROTOCOL = "2bc6b2d657c79d6f8d0056e885bdebbc04780bc90616d57a4ee6fe71a09585d4"
A6_TRAINING = "dc5ca2bb09ba1522397a7a9d0bc7bbe0da8b408c394020603d04530453b5bd73"
A9_PRODUCER = "56f0e30e9fdbb046fe8e286626423977ad8c68ab"
RESERVE = 16 * 1024**3
SAFE_FILES = frozenset(
    {
        f"{prefix}-aggregate.{extension}"
        for prefix in ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched", "remainder")
        for extension in ("json", "svg")
    }
    | {"execution.json", "provenance.json", "summary.md", "independent-audit.json"}
)


def utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timezone-aware timestamps required")
    return result


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def digest(path: Path, algorithm: str = "sha256") -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            result.update(block)
    return result.hexdigest()


def event(phase: str, status: str, **values: Any) -> None:
    print("A10_EVENT " + json.dumps({"phase": phase, "status": status, **values}), flush=True)


def remaining(cfg: dict[str, Any], *, preservation: bool = False) -> float:
    reserve = 60 if preservation else 1200
    return (utc(cfg["lease_ends_at"]) - datetime.now(UTC)).total_seconds() - reserve


def validate_config(cfg: dict[str, Any]) -> None:
    start, end = utc(cfg["lease_starts_at"]), utc(cfg["lease_ends_at"])
    if (
        cfg["study"] != STUDY
        or cfg["max_h100_hours"] != 4
        or cfg["max_service_units"] != 16
        or cfg["h100_service_units_per_hour"] != 4
        or cfg["gpu_count"] != 1
        or not cfg["authorization_source"].strip()
        or not 0 < (end - start).total_seconds() <= 14400
        or utc(cfg["token_expires_at"]) <= end + timedelta(minutes=30)
        or not cfg["image_endpoint"].startswith("https://")
        or not cfg["token"]
        or set(cfg["archives"]) != {"a6", "a8", "a9", "train"}
    ):
        raise ValueError("finite existing-token single-host approval required")
    for record in (cfg["code"], *cfg["archives"].values()):
        if (
            not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or not re.fullmatch(r"[0-9a-f]{128}", record["sha512"])
            or not isinstance(record["bytes"], int)
            or record["bytes"] <= 0
        ):
            raise ValueError("every approved artifact requires bytes and both digests")


class Images:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def request(
        self,
        method: str,
        suffix: str,
        *,
        data: Any = None,
        content_type: str = "application/json",
        size: int | None = None,
    ) -> Any:
        headers = {"X-Auth-Token": self.cfg["token"], "Content-Type": content_type}
        if size is not None:
            headers["Content-Length"] = str(size)
        timeout = max(1, min(1200, remaining(self.cfg, preservation=True)))
        return urllib.request.urlopen(
            urllib.request.Request(
                self.cfg["image_endpoint"].rstrip("/") + suffix,
                data=data,
                headers=headers,
                method=method,
            ),
            timeout=timeout,
        )

    def metadata(self, identity: str) -> dict[str, Any]:
        with self.request("GET", "/images/" + identity) as response:
            return dict(json.load(response))

    @staticmethod
    def verify_metadata(meta: dict[str, Any], record: dict[str, Any]) -> None:
        if (
            meta.get("status") != "active"
            or meta.get("visibility") != "private"
            or meta.get("os_hidden") is not True
            or meta.get("size") != record["bytes"]
            or meta.get("os_hash_algo") != "sha512"
            or meta.get("os_hash_value") != record["sha512"]
            or meta.get("vlm_sha256") != record["sha256"]
        ):
            raise ValueError("private artifact metadata/checksums differ")

    def fetch(self, record: dict[str, Any], destination: Path) -> None:
        self.verify_metadata(self.metadata(record["id"]), record)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = destination.with_suffix(destination.suffix + ".part")
            with (
                self.request("GET", "/images/" + record["id"] + "/file") as response,
                temporary.open("wb") as stream,
            ):
                while block := response.read(8 * 1024**2):
                    if remaining(self.cfg) <= 0:
                        raise TimeoutError("input recovery reached preservation cutoff")
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(destination)
        if (
            destination.stat().st_size != record["bytes"]
            or digest(destination) != record["sha256"]
            or digest(destination, "sha512") != record["sha512"]
        ):
            raise ValueError("downloaded artifact bytes differ")

    def publish(self, path: Path, kind: str) -> dict[str, Any]:
        record: dict[str, Any] = {
            "sha256": digest(path),
            "sha512": digest(path, "sha512"),
            "bytes": path.stat().st_size,
        }
        body = {
            "name": "vlm-a10-" + kind + "-" + self.cfg["lease_id"],
            "visibility": "private",
            "os_hidden": True,
            "container_format": "bare",
            "disk_format": "raw",
            "vlm_study": STUDY,
            "vlm_kind": kind,
            "vlm_lease_id": self.cfg["lease_id"],
            "vlm_sha256": record["sha256"],
        }
        with self.request("POST", "/images", data=json.dumps(body).encode()) as response:
            record["id"] = json.load(response)["id"]
        with (
            path.open("rb") as stream,
            self.request(
                "PUT",
                "/images/" + record["id"] + "/file",
                data=stream,
                content_type="application/octet-stream",
                size=record["bytes"],
            ) as response,
        ):
            response.read()
        for _ in range(12):
            meta = self.metadata(record["id"])
            if meta.get("status") == "active":
                self.verify_metadata(meta, record)
                return record
            if remaining(self.cfg, preservation=True) <= 5:
                break
            time.sleep(2)
        raise RuntimeError("published private archive was not verified active")


def safe_extract(archive: Path, destination: Path, *, train: bool = False) -> None:
    signature = digest(archive)
    marker = destination / ".a10-archive-sha256"
    if destination.exists():
        if marker.is_file() and marker.read_text() == signature:
            return
        raise ValueError("refusing to overlay an existing extraction")
    with tarfile.open(archive, "r:*") as source:
        members = source.getmembers()
        total, names = 0, set()
        for item in members:
            name = PurePosixPath(item.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in item.name
                or not (item.isfile() or item.isdir())
                or item.name in names
            ):
                raise ValueError("unsafe or duplicate archive member")
            if train and re.search(r"(^|[/_.-])(test|tst)[0-9]*([/_.-]|$)", item.name, re.I):
                raise ValueError("final-test member in TRAIN archive; nothing extracted")
            names.add(item.name)
            total += item.size
        if total + RESERVE > shutil.disk_usage(destination.parent).free:
            raise OSError("extraction would cross the 16 GiB reserve")
        destination.mkdir(parents=True, mode=0o700)
        for item in members:
            path = destination / item.name
            if item.isdir():
                path.mkdir(parents=True, exist_ok=True, mode=0o700)
            else:
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                stream = source.extractfile(item)
                if stream is None:
                    raise ValueError("missing archive member bytes")
                with stream, path.open("xb") as output:
                    shutil.copyfileobj(stream, output, 8 * 1024**2)
                path.chmod(0o600)
    marker.write_text(signature)


def command(
    cfg: dict[str, Any], root: Path, phase: str, argv: list[str], *, cwd: Path, env: dict[str, str]
) -> None:
    marker = root / "control" / (phase + "-completed.json")
    signature = hashlib.sha256(json.dumps(argv).encode()).hexdigest()
    if marker.exists():
        if json.loads(marker.read_text()).get("argv_sha256") != signature:
            raise ValueError("resumed phase inputs changed")
        return
    timeout = min(remaining(cfg), 2100 if phase == "saved_record_join" else float("inf"))
    if timeout <= 0:
        raise TimeoutError("preservation cutoff reached")
    save(root / "control/progress.json", {"phase": phase, "status": "running"})
    event(phase, "running")
    log_path = root / "logs" / (phase + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        started = time.monotonic()
        try:
            while True:
                available = min(remaining(cfg), timeout - (time.monotonic() - started))
                if available <= 0:
                    raise TimeoutError("phase reached bounded preservation cutoff")
                try:
                    returncode = process.wait(timeout=min(60, available))
                    break
                except subprocess.TimeoutExpired:
                    counts = {
                        stage: len(
                            list((root / "derived/remainder-run" / stage / "cells").glob("*.json"))
                        )
                        for stage in ("pilot", "evaluation")
                    }
                    event(
                        phase,
                        "running",
                        logical_cells=counts,
                        free_gib=round(shutil.disk_usage(root).free / 1024**3, 2),
                    )
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if returncode:
        raise RuntimeError("subprocess phase failed: " + phase)
    save(marker, {"argv_sha256": signature, "returncode": 0})
    save(root / "control/progress.json", {"phase": phase, "status": "completed"})
    event(phase, "completed")


def unique(paths: list[Path]) -> Path:
    if len(paths) != 1:
        raise ValueError("expected one exact parent artifact root")
    return paths[0]


def locate(root: Path) -> dict[str, Path]:
    parents = root / "parents"
    a6 = unique(
        [
            p.parent
            for p in (parents / "a6").rglob("training-source.json")
            if digest(p) == A6_TRAINING
        ]
    )
    a8 = unique(
        [p.parent for p in (parents / "a8").rglob("protocol.json") if digest(p) == A8_PROTOCOL]
    )
    a9 = unique(
        [
            p.parent
            for p in (parents / "a9").rglob("protocol.json")
            if json.loads(p.read_text()).get("code", {}).get("git_commit") == A9_PRODUCER
        ]
    )
    train = unique(
        [
            p.parent.parent.parent
            for p in (parents / "train").rglob("instances_train2017.json")
            if p.parent.name == "annotations" and p.parent.parent.name == "CarDD_COCO"
        ]
    )
    return {"a6": a6, "a8": a8, "a9": a9, "train": train}


def ensure_tools(cfg: dict[str, Any], root: Path) -> str:
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    if shutil.which("git") is None or shutil.which("curl") is None:
        command(cfg, root, "bootstrap_apt_update", ["apt-get", "update"], cwd=root, env=env)
        command(
            cfg,
            root,
            "bootstrap_apt_install",
            ["apt-get", "install", "-y", "git", "curl", "ca-certificates"],
            cwd=root,
            env=env,
        )
    candidates = [
        cfg.get("uv_bin", "/usr/local/bin/uv"),
        shutil.which("uv"),
        "/root/.local/bin/uv",
        str(root / "tools/uv"),
    ]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return str(candidate)
    installer = root / "control/uv-install.sh"
    command(
        cfg,
        root,
        "bootstrap_uv_download",
        [
            "curl",
            "--proto",
            "=https",
            "--tlsv1.2",
            "-LsSf",
            "https://astral.sh/uv/install.sh",
            "-o",
            str(installer),
        ],
        cwd=root,
        env=env,
    )
    command(
        cfg,
        root,
        "bootstrap_uv_install",
        ["sh", str(installer)],
        cwd=root,
        env={**env, "UV_INSTALL_DIR": str(root / "tools"), "UV_NO_MODIFY_PATH": "1"},
    )
    if not os.access(root / "tools/uv", os.X_OK):
        raise RuntimeError("official uv installer did not create an executable")
    return str(root / "tools/uv")


def pipeline(cfg: dict[str, Any], root: Path, images: Images) -> None:
    for label, record in {"code": cfg["code"], **cfg["archives"]}.items():
        if remaining(cfg) <= 0:
            raise TimeoutError("preservation cutoff before input recovery")
        archive = root / "archives" / (label + ".tar.gz")
        images.fetch(record, archive)
        destination = root / "code" if label == "code" else root / "parents" / label
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        safe_extract(archive, destination, train=label == "train")
        event(
            "input_recovery",
            "completed",
            artifacts_completed=len(list((root / "archives").glob("*.tar.gz"))),
        )
    code = root / "code/source"
    paths = locate(root)
    if not (code / ".git/index").is_file():
        raise ValueError("frozen source inventory requires the reviewed Git index")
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
    }
    uv = ensure_tools(cfg, root)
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
    verify = (
        "from pathlib import Path; from vlm_jspace.remainder_run import source_inventory; "
        "from vlm_jspace.artifacts import stable_hash,sha256_file; "
        f"assert stable_hash(source_inventory())=={cfg['producer_source_sha256']!r}; "
        "assert sha256_file(Path('configs/experiment-a10-remainder-v1.json'))=="
        f"{cfg['config_sha256']!r}"
    )
    command(cfg, root, "source_verification", [python, "-c", verify], cwd=code, env=offline)
    save(Path("/root/a9-bootstrap.json"), {"study": "experiment-a9-position-coverage-v1"})
    save(Path("/root/a10-bootstrap.json"), {"study": STUDY})
    derived = root / "derived"
    derived.mkdir(exist_ok=True, mode=0o700)
    join = [
        python,
        "-m",
        "vlm_jspace.remainder_analysis",
        "--a8-run",
        str(paths["a8"]),
        "--a9-run",
        str(paths["a9"]),
        "--materials",
        str(paths["a6"]),
    ]
    command(
        cfg,
        root,
        "saved_record_join",
        [*join, "--output", str(derived / "saved-record-join")],
        cwd=code,
        env=offline,
    )
    config = code / "configs/experiment-a10-remainder-v1.json"
    prepared = derived / "prepared"
    common = [
        "--config",
        str(config),
        "--a8-run",
        str(paths["a8"]),
        "--materials",
        str(paths["a6"]),
    ]
    command(
        cfg,
        root,
        "preparation",
        [
            python,
            "-m",
            "vlm_jspace.remainder_run",
            "prepare",
            *common,
            "--a8-archive",
            str(root / "archives/a8.tar.gz"),
            "--output",
            str(prepared),
        ],
        cwd=code,
        env=offline,
    )
    if remaining(cfg) < 1800:
        raise TimeoutError("insufficient bounded window before model download/inference")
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
    approval = {
        "study": STUDY,
        "approved": True,
        "authorization_source": cfg["authorization_source"],
        "gpu_count": 1,
        "max_physical_assessments": 3232,
        "prepared_manifest_sha256": digest(prepared / "manifest.json"),
        "producer_source_sha256": cfg["producer_source_sha256"],
        "config_sha256": cfg["config_sha256"],
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "lease_starts_at": cfg["lease_starts_at"],
        "lease_ends_at": cfg["lease_ends_at"],
        "max_h100_hours": 4,
        "max_service_units": 16,
        "h100_service_units_per_hour": 4,
    }
    approval_path = derived / "resource-approval.json"
    save(approval_path, approval)
    if remaining(cfg) < 1800:
        raise TimeoutError("insufficient bounded inference window")
    command(
        cfg,
        root,
        "inference",
        [
            python,
            "-m",
            "vlm_jspace.remainder_run",
            "run",
            *common,
            "--prepared",
            str(prepared),
            "--dataset-root",
            str(paths["train"]),
            "--output",
            str(derived / "remainder-run"),
            "--resource-approval",
            str(approval_path),
            "--execute",
        ],
        cwd=code,
        env=offline,
    )
    save(root / "control/scientific-workload-completed.json", {"completed": True})
    raw, _, _ = bundle_outputs(root, cfg["token"], raw_name="a10-original-results.tar.gz")
    original = images.publish(raw, "raw-archive")
    save(root / "control/original-raw-preservation.json", original)
    event("original_preservation", "completed", sha256=original["sha256"], bytes=original["bytes"])
    command(
        cfg,
        root,
        "result_analysis",
        [
            *join,
            "--remainder-run",
            str(derived / "remainder-run"),
            "--output",
            str(derived / "result-analysis"),
        ],
        cwd=code,
        env=offline,
    )
    save(root / "control/analysis-completed.json", {"completed": True})


def bundle_outputs(
    root: Path, token: str, *, raw_name: str = "a10-private-results.tar.gz"
) -> tuple[Path, Path, list[dict[str, Any]]]:
    private_archive, aggregate_archive = (
        root / raw_name,
        root / "a10-aggregates.tar.gz",
    )
    safe_logs = root / "sanitized-logs"
    safe_logs.mkdir(exist_ok=True, mode=0o700)
    needed = sum(
        p.stat().st_size
        for directory in ("derived", "control", "logs")
        for p in (root / directory).rglob("*")
        if p.is_file()
    )
    if needed + RESERVE > shutil.disk_usage(root).free:
        raise OSError("preservation archive would cross the 16 GiB reserve")
    for log in (root / "logs").glob("*.log"):
        (safe_logs / log.name).write_text(
            log.read_text(errors="replace").replace(token, "[REDACTED]")
        )
    with tarfile.open(private_archive, "w:gz", compresslevel=1) as archive:
        for directory in ("derived", "control", "sanitized-logs"):
            path = root / directory
            if path.exists():
                if any(p.is_symlink() for p in path.rglob("*")):
                    raise ValueError("unexpected link in derived preservation output")
                archive.add(path, arcname=directory)
    candidates: dict[str, Path] = {}
    for report_directory in (root / "derived/saved-record-join", root / "derived/result-analysis"):
        for name in SAFE_FILES:
            path = report_directory / name
            if path.is_file():
                if path.stat().st_size > 10 * 1024**2:
                    raise ValueError("aggregate exceeds approved per-file limit")
                candidates[name] = path
    if sum(p.stat().st_size for p in candidates.values()) > 100 * 1024**2:
        raise ValueError("aggregate bundle exceeds approved limit")
    records = []
    with tarfile.open(aggregate_archive, "w:gz") as archive:
        for name, path in sorted(candidates.items()):
            archive.add(path, arcname=name, recursive=False)
            records.append({"name": name, "sha256": digest(path), "bytes": path.stat().st_size})
    return private_archive, aggregate_archive, records


def preserve(
    cfg: dict[str, Any], root: Path, images: Images, *, completed: bool, error_type: str | None
) -> dict[str, Any]:
    raw, aggregates, files = bundle_outputs(root, cfg["token"], raw_name="a10-final-results.tar.gz")
    original = root / "control/original-raw-preservation.json"
    analysis_completed = (root / "control/analysis-completed.json").is_file()
    final_record = images.publish(
        raw,
        "audited-archive"
        if analysis_completed
        else "partial-archive"
        if original.is_file()
        else "raw-archive",
    )
    raw_record = json.loads(original.read_text()) if original.is_file() else final_record
    aggregate_record = images.publish(aggregates, "aggregate-bundle")
    manifest = {
        "study": STUDY,
        "lease_id": cfg["lease_id"],
        "status": "completed" if completed else "partial",
        "error_type": error_type,
        "raw_preservation": raw_record,
        "audited_preservation": final_record if analysis_completed else None,
        "partial_preservation": final_record
        if original.is_file() and not analysis_completed
        else None,
        "aggregate_bundle": aggregate_record,
        "files": files,
        "producer_source_sha256": cfg["producer_source_sha256"],
        "config_sha256": cfg["config_sha256"],
        "raw_artifact_downloads_allowed": False,
        "scientific_workload_completed": (
            root / "control/scientific-workload-completed.json"
        ).is_file(),
        "analysis_completed": (root / "control/analysis-completed.json").is_file(),
        "raw_preservation_verified": True,
        "max_physical_assessments": 3232,
    }
    path = root / "result-manifest.json"
    save(path, manifest)
    delivery = images.publish(path, "result-manifest")
    save(root / "published-result.json", delivery)
    event(
        "preservation",
        "completed",
        manifest_id=delivery["id"],
        sha256=delivery["sha256"],
        scientific_status=manifest["status"],
    )
    return manifest


def run(cfg: dict[str, Any]) -> None:
    validate_config(cfg)
    root = Path(cfg.get("root", "/srv/a10"))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    images = Images(cfg)
    completed, error_type = False, None
    try:
        pipeline(cfg, root, images)
        completed = True
    except BaseException as exc:
        error_type = type(exc).__name__
        save(
            root / "control/failure.json",
            {
                "error_type": error_type,
                "phase": json.loads((root / "control/progress.json").read_text()).get("phase")
                if (root / "control/progress.json").exists()
                else "input_recovery",
            },
        )
        event("pipeline", "partial", error_type=error_type)
    finally:
        preserve(cfg, root, images, completed=completed, error_type=error_type)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a10-cloud.json"))
    args = parser.parse_args()
    os.umask(0o077)

    def interrupted(_signal: int, _frame: Any) -> None:
        raise InterruptedError("worker shutdown requested")

    signal.signal(signal.SIGTERM, interrupted)
    run(dict(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
