"""Durable Chameleon CPU orchestrator for one fixed, completion-driven A9 workload."""

from __future__ import annotations

import base64
import fcntl
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests
import yaml
from openstack.connection import Connection

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vlm_jspace.position_cloudio import digest, extract, fetch, publish  # noqa: E402
from vlm_jspace.position_policy import STUDY, needs_extension, public_file  # noqa: E402

BASE = Path("/srv/vlm")
CONTROL = BASE / "control"
GPU_FLAVOR = "e81f12f8-de06-4107-acfd-e649217036ef"
BOOT = "b3afbc7b-5723-4b9f-b27e-88503e5946e4"
NETWORK = "50073c73-5817-49c3-8e3a-69b8c357e158"
RUN_ID = "a9-20261106"
A6 = BASE / "a6/private-results/run-01"
A8 = BASE / "a8/private-results/run-01"
SCIENCE = BASE / "env/bin/python"
BRANCH = "research/experiment-a9-position-coverage"
RESERVATION_CREDENTIAL = Path("/root/a9-reservation-credential.json")
_reservation_connection: Any = None
_reservation_credential_id: str | None = None


def save(name: str, value: Any) -> Any:
    CONTROL.mkdir(parents=True, exist_ok=True)
    destination = CONTROL / name
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    return value


def read(name: str, default: Any = None) -> Any:
    path = CONTROL / name
    return json.loads(path.read_text()) if path.exists() else default


def event(kind: str, **values: Any) -> None:
    print(
        "A9_CONTROL "
        + json.dumps({"kind": kind, "at_utc": datetime.now(UTC).isoformat(), **values}),
        flush=True,
    )


def configuration() -> dict[str, Any]:
    return json.loads(Path("/root/a9-bootstrap.json").read_text())


def connection() -> Any:
    cfg = configuration()
    return Connection(
        auth_type="v3applicationcredential",
        auth_url=cfg["identity_endpoint"],
        application_credential_id=cfg["credential_id"],
        application_credential_secret=cfg["credential_secret"],
        region_name="KVM@TACC",
    )


def reservation(method: str, suffix: str, body: dict[str, Any] | None = None) -> Any:
    cfg = configuration()
    global _reservation_connection, _reservation_credential_id
    if RESERVATION_CREDENTIAL.is_file():
        credential = json.loads(RESERVATION_CREDENTIAL.read_text())
        if _reservation_credential_id != credential["id"]:
            _reservation_connection = Connection(
                auth_type="v3applicationcredential",
                auth_url=cfg["identity_endpoint"],
                application_credential_id=credential["id"],
                application_credential_secret=credential["secret"],
                region_name="KVM@TACC",
            )
            _reservation_credential_id = credential["id"]
        bearer = _reservation_connection.session.get_token()
    else:
        auth = json.loads(Path("/root/a9-reservation-auth.json").read_text())
        if datetime.fromisoformat(auth["expires_at"].replace("Z", "+00:00")) <= datetime.now(UTC):
            raise RuntimeError(
                "reservation authentication refresh required; work remains preserved"
            )
        bearer = auth["token"]
    response = requests.request(
        method,
        cfg["reservation_endpoint"] + suffix,
        json=body,
        headers={"X-Auth-Token": bearer, "Accept": "application/json"},
        timeout=120,
    )
    response.raise_for_status()
    return response.json() if response.content else None


def science(*arguments: str) -> None:
    env = {
        **os.environ,
        "HF_HOME": str(BASE / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "MPLCONFIGDIR": str(BASE / "mpl"),
        "PYTHONPATH": str(REPO / "src"),
    }
    subprocess.run([str(SCIENCE), *arguments], cwd=REPO, env=env, check=True)


def stage() -> None:
    if read("staged.json"):
        return
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], cwd=REPO, check=True)
    science(
        "-m",
        "vlm_jspace.position_prepare",
        "--config",
        "configs/experiment-a9-v1.json",
        "--a6-run",
        str(A6),
        "--a8-run",
        str(A8),
        "--dataset-root",
        str(BASE / "cardd"),
        "--output",
        str(BASE / "prepared"),
    )
    approval = {
        "study": STUDY,
        "approved": True,
        "completion_driven": True,
        "max_h100_hours": None,
        "max_service_units": None,
        "max_simultaneous_gpus": 1,
        "raw_local_downloads": False,
        "producer_commit": producer,
        "prepared_manifest_sha256": digest(BASE / "prepared/manifest.json"),
        "config_sha256": digest(REPO / "configs/experiment-a9-v1.json"),
        "authorization_source": (
            "User: PLEASE IMPLEMENT THIS PLAN; run until finished with no fixed SU ceiling; "
            "only code and small reports on Mac."
        ),
    }
    save("resource-approval.json", approval)
    bundle = BASE / "a9-source.bundle"
    if not bundle.exists():
        subprocess.run(["git", "bundle", "create", str(bundle), BRANCH], cwd=REPO, check=True)
    source = publish(bundle, "scientific-source", vlm_run=RUN_ID)
    package = BASE / "a9-prepared.tar.gz"
    with tarfile.open(package, "w:gz") as output:
        output.add(BASE / "prepared", arcname="prepared")
        output.add(CONTROL / "resource-approval.json", arcname="resource-approval.json")
    prepared = publish(package, "prepared", vlm_run=RUN_ID)
    save("staged.json", {"source": source, "prepared": prepared, "producer": producer})
    event("inputs_staged", producer=producer, raw_artifacts_remote_only=True)


def acquire_lease() -> dict[str, Any]:
    attempts = read("attempts.json", [])
    current = attempts[-1] if attempts else None
    if current and not current.get("lease_ended"):
        try:
            live = reservation("GET", "/leases/" + current["lease"]["id"])["lease"]
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
            if current.get("server_id") and connection().compute.find_server(
                current["server_id"], ignore_missing=True
            ):
                raise RuntimeError(
                    "removed lease still has a server; wait for provider removal"
                ) from exc
            live = {**current["lease"], "status": "DELETED"}
        if live["status"] not in ["TERMINATED", "DELETED", "ERROR"]:
            current["lease"] = live
            save("attempts.json", attempts)
            return current
        if current.get("server_id") and connection().compute.find_server(
            current["server_id"], ignore_missing=True
        ):
            # Lease updates can fail while the worker still preserves its results.
            current["lease"] = live
            save("attempts.json", attempts)
            event("provider_lease_error_worker_active", status=live["status"])
            return current
        current["lease_ended"] = True
        save("attempts.json", attempts)

    for previous in attempts:
        if previous.get("server_id") and connection().compute.find_server(
            previous["server_id"], ignore_missing=True
        ):
            raise RuntimeError("an A9 GPU still exists; replacement reservation blocked")

    def remember(lease: dict[str, Any]) -> dict[str, Any]:
        record = {"number": len(attempts) + 1, "lease": lease, "initial_hours": 4, "extensions": []}
        attempts.append(record)
        save("attempts.json", attempts)
        event(
            "gpu_reserved",
            attempt=record["number"],
            start=lease["start_date"],
            end=lease["end_date"],
        )
        return record

    name = f"vlm-a9-gpu-{len(attempts) + 1}"
    # Recover a provider-accepted POST whose response was lost before our ledger write.
    existing = [
        lease
        for lease in reservation("GET", "/leases")["leases"]
        if lease["name"] == name and lease["status"] not in ("TERMINATED", "DELETED", "ERROR")
    ]
    if len(existing) > 1:
        raise ValueError("ambiguous owned GPU reservations; investigation required")
    if existing:
        return remember(existing[0])
    candidate = (datetime.now(UTC) + timedelta(minutes=2)).replace(second=0, microsecond=0)
    for offset in range(7 * 48):
        start = candidate + timedelta(minutes=30 * offset)
        end = start + timedelta(hours=4)
        body = {
            "name": name,
            "start_date": start.strftime("%Y-%m-%d %H:%M"),
            "end_date": end.strftime("%Y-%m-%d %H:%M"),
            "reservations": [
                {
                    "resource_type": "flavor:instance",
                    "flavor_id": GPU_FLAVOR,
                    "amount": 1,
                    "affinity": "None",
                    "before_end": "",
                }
            ],
            "events": [],
        }
        try:
            lease = reservation("POST", "/leases", body)["lease"]
        except requests.HTTPError as exc:
            if (
                exc.response.status_code != 400
                or "Not enough hosts available" not in exc.response.text
            ):
                raise
            time.sleep(1)
            continue
        return remember(lease)
    raise RuntimeError(
        "no H100 opening in current seven-day search; preserve and retry availability"
    )


def gpu_script(staged: dict[str, Any]) -> str:
    commands = []
    inputs = [
        ("source.bundle", staged["source"]),
        ("a9-prepared.tar.gz", staged["prepared"]),
        (
            "train-inputs.tar.gz",
            {
                "image_id": "8c9e7a26-c6de-4eb6-8861-865164560164",
                "sha256": "d5a36d85373d3af4ff0039aec2bf527578543f15afee05283a975c02ed778cc2",
            },
        ),
        (
            "a6-inputs.tar.gz",
            {
                "image_id": "59f0cb25-f78a-42d2-af06-d8d37c410dfb",
                "sha256": "cbaffda87588b144803167ed38a634253017f6e98453c79f753b28e7bbacd497",
            },
        ),
        (
            "a8-inputs.tar.gz",
            {
                "image_id": "35d21e08-2361-4063-bcb2-c4f56df024c7",
                "sha256": "8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d",
            },
        ),
    ]
    for name, record in inputs:
        commands.append(
            f"python3 /root/a9-transfer.py fetch --image-id {record['image_id']} "
            f"--sha256 {record['sha256']} --path /srv/vlm/{name}"
        )
    source = "\n".join(commands)
    producer = shlex.quote(staged["producer"])
    return f"""#!/usr/bin/env bash
set -euo pipefail
umask 077
export DEBIAN_FRONTEND=noninteractive
export UV_CACHE_DIR=/srv/vlm/uv-cache
export UV_PROJECT_ENVIRONMENT=/srv/vlm/env
export HF_HOME=/srv/vlm/huggingface
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR=/srv/vlm/mpl
mkdir -p /srv/vlm/results/run-01
cd /srv/vlm
command -v git >/dev/null || {{ apt-get update -qq; apt-get install -y -qq git curl; }}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"
{source}
if [ ! -d /srv/vlm/repo/.git ]; then
 git clone -q --branch {BRANCH} /srv/vlm/source.bundle /srv/vlm/repo
fi
git -C /srv/vlm/repo checkout -q --detach {producer}
python3 - <<'PY'
import tarfile
from pathlib import Path
for name,directory in [('train','cardd'),('a6','a6'),('a8','a8')]:
 p=Path('/srv/vlm')/directory
 if not (p/'.a9-input-ready').exists():
  p.mkdir(exist_ok=True)
  with tarfile.open('/srv/vlm/'+name+'-inputs.tar.gz','r:gz') as archive:
   archive.extractall(p,filter='data')
  (p/'.a9-input-ready').touch()
if not Path('/srv/vlm/prepared').exists():
 with tarfile.open('/srv/vlm/a9-prepared.tar.gz','r:gz') as archive:
  archive.extractall('/srv/vlm',filter='data')
PY
cd /srv/vlm/repo
uv sync --locked --python 3.11.18 --extra cu126 --group dev --group lens --group qwen --group demo
export PYTHONPATH=/srv/vlm/repo/src
/srv/vlm/env/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from vlm_jspace.experiments import REVISION
snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct',revision=REVISION)
PY
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
/srv/vlm/env/bin/python -u -m vlm_jspace.position_run --config configs/experiment-a9-v1.json \\
 --prepared /srv/vlm/prepared --a6-run /srv/vlm/a6/private-results/run-01 \\
 --a8-run /srv/vlm/a8/private-results/run-01 --dataset-root /srv/vlm/cardd \\
 --resource-approval /srv/vlm/resource-approval.json --output /srv/vlm/results/run-01
"""


def launch_gpu(attempt: dict[str, Any]) -> None:
    conn = connection()
    lease = reservation("GET", "/leases/" + attempt["lease"]["id"])["lease"]
    if lease["status"] != "ACTIVE":
        event("waiting_for_gpu_window", start=lease["start_date"])
        return
    if attempt.get("server_id") and conn.compute.find_server(
        attempt["server_id"], ignore_missing=True
    ):
        return
    previous = read("attempts.json", [])[:-1]
    for old in previous:
        if old.get("server_id") and conn.compute.find_server(old["server_id"], ignore_missing=True):
            raise RuntimeError("previous H100 still exists; one-GPU invariant blocks launch")
    name = "vlm-a9-gpu-" + str(attempt["number"])
    existing = conn.compute.find_server(name, ignore_missing=True)
    if existing:
        if existing.metadata.get("vlm_study") != STUDY or existing.metadata.get("a9_role") != "gpu":
            raise ValueError("GPU server name belongs to another scope")
        attempts = read("attempts.json")
        attempts[-1].update(
            {
                "server_id": existing.id,
                "job_image_id": existing.metadata["a9_job_image_id"],
                "security_group_id": existing.metadata["a9_security_group_id"],
            }
        )
        save("attempts.json", attempts)
        event("gpu_server_recovered", attempt=attempt["number"])
        return
    cfg = {
        **configuration(),
        "role": "gpu",
        "lease_id": lease["id"],
        "server_name": name,
        "run_id": RUN_ID,
    }
    cfg.pop("server_id", None)
    worker = (REPO / "scripts/chameleon_a9_worker.py").read_text()
    transfer = (
        (REPO / "src/vlm_jspace/position_cloudio.py")
        .read_text()
        .replace("from .position_policy import STUDY", f"STUDY = {STUDY!r}")
    )
    sg = conn.network.create_security_group(
        name=name + "-outbound", description="A9 owned GPU; no ingress"
    )
    script = gpu_script(read("staged.json"))
    job_path = CONTROL / (name + "-job.json")
    job_path.write_text(
        json.dumps(
            {
                "script": script,
                "script_sha256": __import__("hashlib").sha256(script.encode()).hexdigest(),
            }
        )
    )
    job = publish(job_path, "gpu-job", vlm_run=RUN_ID)
    cloudinit = {
        "write_files": [
            {"path": "/root/a9-bootstrap.json", "permissions": "0600", "content": json.dumps(cfg)},
            {"path": "/root/a9-worker.py", "permissions": "0700", "content": worker},
            {"path": "/root/a9-transfer.py", "permissions": "0700", "content": transfer},
        ],
        "runcmd": [
            ["bash", "-lc", "systemctl disable --now ssh.socket ssh.service 2>/dev/null || true"],
            [
                "bash",
                "-lc",
                "systemd-run --unit=a9-worker --property=Restart=always "
                "--property=RestartSec=15 --property=StandardOutput=journal+console "
                "--property=StandardError=journal+console /usr/bin/python3 -u /root/a9-worker.py",
            ],
        ],
    }
    volume = next((a.get("volume_id") for a in reversed(previous) if a.get("volume_id")), None)
    mapping = {
        "boot_index": 0,
        "uuid": volume or BOOT,
        "source_type": "volume" if volume else "image",
        "destination_type": "volume",
        "delete_on_termination": False,
    }
    if not volume:
        mapping["volume_size"] = 200
    server = conn.compute.create_server(
        name=name,
        flavor_id=lease["reservations"][0]["flavor_id"],
        block_device_mapping_v2=[mapping],
        config_drive=True,
        networks=[{"uuid": NETWORK}],
        security_groups=[{"name": sg.id}],
        metadata={
            "vlm_study": STUDY,
            "a9_role": "gpu",
            "a9_job_image_id": job["image_id"],
            "a9_security_group_id": sg.id,
        },
        user_data=base64.b64encode(
            ("#cloud-config\n" + yaml.safe_dump(cloudinit)).encode()
        ).decode(),
    )
    attempts = read("attempts.json")
    attempts[-1].update(
        {
            "server_id": server.id,
            "security_group_id": sg.id,
            "job_image_id": job["image_id"],
            "launched_at": datetime.now(UTC).isoformat(),
        }
    )
    save("attempts.json", attempts)
    event(
        "gpu_launched",
        attempt=attempt["number"],
        initial_end=lease["end_date"],
        scientific_time_cap=None,
    )


def monitor(attempt: dict[str, Any]) -> dict[str, Any] | None:
    conn = connection()
    server = conn.compute.find_server(attempt["server_id"], ignore_missing=True)
    if server is None:
        event(
            "provider_interruption", attempt=attempt["number"], resume_from_persistent_volume=True
        )
        try:
            reservation("DELETE", "/leases/" + attempt["lease"]["id"])
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
        attempts = read("attempts.json")
        attempts[-1]["lease_ended"] = True
        save("attempts.json", attempts)
        return None
    if not attempt.get("volume_id"):
        owned = [
            v
            for v in conn.block_storage.volumes(details=True)
            if any(a.get("server_id") == server.id for a in v.attachments)
        ]
        if owned:
            assert len(owned) == 1 and owned[0].size == 200
            attempts = read("attempts.json")
            attempts[-1]["volume_id"] = owned[0].id
            save("attempts.json", attempts)
    output = conn.compute.get_server_console_output(server, length=120)
    console = output["output"] if isinstance(output, dict) else str(output)
    events = []
    for line in console.splitlines():
        if "A9_EVENT " in line:
            try:
                events.append(json.loads(line.split("A9_EVENT ", 1)[1]))
            except ValueError:
                pass
    finished = [
        e
        for e in events
        if e["kind"] == "job_finished" and e.get("job_id") == attempt["job_image_id"]
    ]
    if finished:
        return finished[-1]
    progress = [e for e in events if e["kind"] == "scientific_progress"]
    if progress:
        save("gpu-progress.json", progress[-1])
        event("gpu_progress", **{k: v for k, v in progress[-1].items() if k not in ["kind", "utc"]})
    lease = reservation("GET", "/leases/" + attempt["lease"]["id"])["lease"]
    if lease.get("status") in ["TERMINATED", "DELETED", "ERROR"]:
        event("provider_lease_error_worker_active", status=lease["status"])
        return None
    start = datetime.fromisoformat(lease["start_date"]).replace(tzinfo=UTC)
    end = datetime.fromisoformat(lease["end_date"]).replace(tzinfo=UTC)
    if needs_extension(start, end, datetime.now(UTC), False):
        try:
            amended = reservation(
                "PUT",
                "/leases/" + lease["id"],
                {"end_date": (end + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")},
            )["lease"]
            attempts = read("attempts.json")
            attempts[-1]["lease"] = amended
            attempts[-1]["extensions"].append(
                {"at": datetime.now(UTC).isoformat(), "new_end": amended["end_date"]}
            )
            save("attempts.json", attempts)
            event("gpu_lease_extended", end=amended["end_date"])
        except requests.HTTPError as exc:
            if exc.response.status_code != 400:
                raise
            event("extension_unavailable", checkpoint_resume_enabled=True)
    return None


def release_gpu(delete_volumes: bool = False) -> None:
    conn = connection()
    for attempt in read("attempts.json", []):
        if attempt.get("server_id"):
            server = conn.compute.find_server(attempt["server_id"], ignore_missing=True)
            if server:
                assert (
                    server.metadata.get("vlm_study") == STUDY
                    and server.metadata.get("a9_role") == "gpu"
                )
                conn.compute.delete_server(server)
                conn.compute.wait_for_delete(server, wait=55, interval=5)
        if not attempt.get("lease_ended"):
            try:
                reservation("DELETE", "/leases/" + attempt["lease"]["id"])
            except requests.HTTPError as exc:
                if exc.response.status_code != 404:
                    raise
            attempt["lease_ended"] = True
        if attempt.get("security_group_id"):
            conn.network.delete_security_group(attempt["security_group_id"], ignore_missing=True)
        if delete_volumes and attempt.get("volume_id"):
            volume = conn.block_storage.find_volume(attempt["volume_id"], ignore_missing=True)
            if volume:
                assert volume.size == 200 and not volume.attachments
                conn.block_storage.delete_volume(volume)
    # Persist only after each owned resource operation has completed successfully.
    attempts = read("attempts.json", [])
    for attempt in attempts:
        attempt["lease_ended"] = True
    save("attempts.json", attempts)


def finish(record: dict[str, Any]) -> None:
    if "artifact" not in record:
        raise RuntimeError("GPU finished without a verified archive")
    raw = record["artifact"]
    destination = BASE / "a9-gpu-results.tar.gz"
    fetch(raw["image_id"], raw["sha256"], destination)
    save("raw-preservation.json", raw)
    extracted = BASE / "gpu-preserved"
    if not (extracted / "results/run-01/completed.json").exists():
        extract(destination, extracted)
    run = extracted / "results/run-01"
    if record["returncode"] != 0 or not (run / "completed.json").exists():
        save(
            "scientific-error.json",
            {"gpu_returncode": record["returncode"], "raw_archive_preserved": True},
        )
        release_gpu()
        raise RuntimeError(
            "scientific/engineering failure preserved; investigate before a new reviewed attempt"
        )
    release_gpu()
    public = BASE / "public"
    if not (public / "aggregate.json").exists():
        science(
            "-m",
            "vlm_jspace.position_report",
            "--run",
            str(run),
            "--dataset-root",
            str(BASE / "cardd"),
            "--a6-run",
            str(A6),
            "--output",
            str(public),
        )
    result = json.loads((public / "aggregate.json").read_text())
    if not result["independent_audit"]["independent_replay_passed"]:
        raise ValueError("independent final audit did not pass")
    cpu_leases = {}
    for entry in read("cpu-provider-ledger.json", []):
        cpu_leases[entry["snapshot"]["id"]] = entry["snapshot"]
    execution = {
        "study": STUDY,
        "completion_driven": True,
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "max_service_units": None,
        "max_h100_hours": None,
        "scientific_workload_complete": True,
        "raw_artifacts_on_chameleon_only": True,
        "remote_cpu_audit_passed": True,
        "gpu_reservations": len(read("attempts.json")),
        "gpu_rate_su_per_hour": 4,
        "cpu_rate_su_per_hour": 0.3,
        "cpu_reserved_hours": sum(
            (
                datetime.fromisoformat(a["end_date"]).replace(tzinfo=UTC)
                - datetime.fromisoformat(a["start_date"]).replace(tzinfo=UTC)
            ).total_seconds()
            / 3600
            for a in cpu_leases.values()
        ),
        "ledger_observed_at_utc": datetime.now(UTC).isoformat(),
        "gpu_reserved_hours": sum(
            (
                datetime.fromisoformat(a["lease"]["end_date"])
                - datetime.fromisoformat(a["lease"]["start_date"])
            ).total_seconds()
            / 3600
            for a in read("attempts.json")
        ),
        "actual_billing_verified": False,
        "test_split_used": False,
        "human_scientific_review": "pending",
    }
    (public / "execution.json").write_text(json.dumps(execution, indent=2, sort_keys=True) + "\n")
    if not read("audited-archive.json"):
        archive = BASE / "a9-audited-results.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=1) as output:
            output.add(
                run,
                arcname="results/run-01",
                filter=lambda item: None if item.name.endswith(".tmp") else item,
            )
            output.add(public, arcname="public")
            output.add(
                CONTROL,
                arcname="control",
                filter=lambda item: None if item.name.endswith((".tmp", ".lock")) else item,
            )
        audited = publish(archive, "audited-results", vlm_run=RUN_ID)
        save("audited-archive.json", audited)
    audited = read("audited-archive.json")
    for path in public.glob("*.svg"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    provenance = {
        "study": STUDY,
        "producer_commit": read("staged.json")["producer"],
        "prepared_manifest_sha256": digest(BASE / "prepared/manifest.json"),
        "raw_archive_sha256": raw["sha256"],
        "audited_archive_sha256": audited["sha256"],
        "both_private_archives_verified": True,
        "scientific_computation_location": "Chameleon CPU and GPU workers",
        "local_raw_downloads": False,
        "files": {
            p.name: digest(p)
            for p in public.iterdir()
            if p.is_file() and p.name != "provenance.json"
        },
        "human_scientific_review": "pending",
    }
    (public / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    records = []
    for path in sorted(public.iterdir()):
        if not public_file(path.name, path.stat().st_size):
            raise ValueError("public report allow-list violation")
        artifact = publish(path, "public-file", vlm_run=RUN_ID, vlm_public_name=path.name)
        records.append({"name": path.name, **artifact})
    manifest = BASE / "public-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "study": STUDY,
                "run_id": RUN_ID,
                "producer": read("staged.json")["producer"],
                "files": records,
                "raw_artifact_downloads_allowed": False,
                "completion": "audited",
                "raw_preservation": raw,
                "audited_preservation": audited,
                "owned_gpu_attempts": read("attempts.json"),
            },
            indent=2,
        )
    )
    public_manifest = publish(manifest, "public-manifest", vlm_run=RUN_ID)
    save("public-manifest-artifact.json", public_manifest)
    release_gpu(delete_volumes=True)
    event(
        "workload_complete",
        public_manifest_image=public_manifest["image_id"],
        audit_passed=True,
        raw_artifacts_remote_only=True,
    )
    save(
        "completed.json",
        {
            "public_manifest": public_manifest,
            "raw": raw,
            "audited": audited,
            "finished_at": datetime.now(UTC).isoformat(),
        },
    )
    # End paid CPU compute even if the local chat is offline. Retain the CPU volume
    # until the operator independently checks the public manifest and scoped cleanup.
    reservation("DELETE", "/leases/" + configuration()["lease_id"])


def main() -> int:
    os.umask(0o077)
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read("completed.json"):
            return 0
        while True:
            try:
                if read("scientific-error.json"):
                    event("scientific_error_preserved", no_automatic_retuning=True)
                    return 2
                stage()
                if read("finished-job.json"):
                    finish(read("finished-job.json"))
                    return 0
                attempt = acquire_lease()
                if not attempt.get("server_id"):
                    launch_gpu(attempt)
                attempts = read("attempts.json")
                current = attempts[-1]
                if current.get("server_id"):
                    record = monitor(current)
                    if record:
                        save("finished-job.json", record)
                time.sleep(30)
            except (ValueError, subprocess.CalledProcessError) as exc:
                save(
                    "scientific-error.json",
                    {
                        "phase": "cpu_preparation_or_audit",
                        "error": type(exc).__name__,
                        "detail": str(exc)[:500],
                        "requires_investigation": True,
                    },
                )
                event("scientific_error_preserved", error=type(exc).__name__)
                return 2
            except Exception as exc:
                event("controller_retry", error=type(exc).__name__, detail=str(exc)[:250])
                time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
