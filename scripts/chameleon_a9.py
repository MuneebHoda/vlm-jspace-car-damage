"""A9 operator entrypoint. Only code and allow-listed aggregate files reach the Mac."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import os
import subprocess
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import openstack
import yaml
from openstack.connection import Connection

ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a9-20261106"
PRIVATE = ROOT.parent
REPO = Path(__file__).resolve().parents[1]
STUDY = "experiment-a9-position-coverage-v1"
IDENTITY = "https://kvm.tacc.chameleoncloud.org:5000/v3"
BOOT = "b3afbc7b-5723-4b9f-b27e-88503e5946e4"
NETWORK = "50073c73-5817-49c3-8e3a-69b8c357e158"


def save(name: str, value: Any) -> Any:
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return value


def read(name: str) -> Any:
    return json.loads((ROOT / name).read_text())


def connect() -> tuple[Any, str, str]:
    original = openstack.connect(cloud="acto-uc")
    cfg = copy.deepcopy(original.config.config)
    cfg["auth"]["auth_url"] = IDENTITY
    cfg["auth"]["project_id"] = json.loads(
        (PRIVATE / "experiment-a3-kvm-scoped-session.json").read_text()
    )["project_id"]
    cfg["region_name"] = "KVM@TACC"
    conn = Connection(**cfg)
    image = conn.session.get_endpoint(service_type="image", interface="public").rstrip("/")
    if not image.endswith("/v2"):
        image += "/v2"
    reservation = conn.session.get_endpoint(service_type="reservation", interface="public").rstrip(
        "/"
    )
    return conn, image, reservation


def publish(conn: Any, image: str, path: Path, kind: str) -> dict[str, Any]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    response = conn.session.post(
        image + "/images",
        json={
            "name": "vlm-a9-" + kind + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S"),
            "visibility": "private",
            "os_hidden": True,
            "container_format": "bare",
            "disk_format": "raw",
            "vlm_study": STUDY,
            "vlm_sha256": digest,
        },
        timeout=60,
    )
    response.raise_for_status()
    identity = response.json()["id"]
    with path.open("rb") as stream:
        response = conn.session.put(
            image + "/images/" + identity + "/file",
            data=stream,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(path.stat().st_size),
            },
            timeout=1200,
        )
        response.raise_for_status()
    metadata = conn.image.get_image(identity)
    assert metadata.status == "active" and metadata.visibility == "private" and metadata.is_hidden
    assert (
        metadata.hash_algo == "sha512"
        and metadata.hash_value == hashlib.sha512(path.read_bytes()).hexdigest()
    )
    return {"id": identity, "sha256": digest, "bytes": path.stat().st_size}


def boot_cpu() -> None:
    conn, image, reservation = connect()
    if (ROOT / "cpu-instance.json").exists():
        print(json.dumps({"existing_cpu": read("cpu-instance.json")["id"]}))
        return
    assert not list(conn.compute.servers()), "inspect existing compute before creating A9"
    flavor = next(f for f in conn.compute.flavors() if f.name == "m1.xxlarge")
    start = (datetime.now(UTC) + timedelta(minutes=2)).replace(second=0, microsecond=0)
    end = start + timedelta(hours=6)
    lease = save(
        "cpu-lease-request.json",
        {
            "name": "vlm-a9-cpu-20261106",
            "start_date": start.strftime("%Y-%m-%d %H:%M"),
            "end_date": end.strftime("%Y-%m-%d %H:%M"),
            "reservations": [
                {
                    "resource_type": "flavor:instance",
                    "flavor_id": flavor.id,
                    "amount": 1,
                    "affinity": "None",
                    "before_end": "",
                }
            ],
            "events": [],
        },
    )
    if not (ROOT / "cpu-lease.json").exists():
        response = conn.session.post(reservation + "/leases", json=lease, timeout=60)
        response.raise_for_status()
        save("cpu-lease.json", response.json()["lease"])
    live = conn.session.get(reservation + "/leases/" + read("cpu-lease.json")["id"]).json()["lease"]
    if live["status"] != "ACTIVE":
        print(json.dumps({"lease_status": live["status"], "starts_at": live["start_date"]}))
        return
    if not (ROOT / "credential.json").exists():
        access = conn.session.auth.get_access(conn.session)
        response = conn.session.post(
            IDENTITY + "/users/" + access.user_id + "/application_credentials",
            json={
                "application_credential": {
                    "name": "vlm-a9-completion-20261106",
                    "description": (
                        "Temporary A9 cloud-only completion worker; "
                        "revoke after verified preservation"
                    ),
                    "expires_at": (datetime.now(UTC) + timedelta(days=2)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "unrestricted": False,
                    "roles": [{"name": "member"}, {"name": "reader"}],
                }
            },
            timeout=60,
        )
        response.raise_for_status()
        save("credential.json", response.json()["application_credential"])
    credential = read("credential.json")
    if not (ROOT / "cpu-security-group.json").exists():
        sg = conn.network.create_security_group(
            name="vlm-a9-cpu-outbound", description="A9 CPU supervisor; outbound only"
        )
        save("cpu-security-group.json", {"id": sg.id, "name": sg.name})
    sg = read("cpu-security-group.json")
    assert all(
        r.direction == "egress"
        for r in conn.network.security_group_rules(security_group_id=sg["id"])
    )
    cfg = {
        "role": "cpu",
        "identity_endpoint": IDENTITY,
        "image_endpoint": image,
        "reservation_endpoint": reservation,
        "compute_endpoint": conn.session.get_endpoint(
            service_type="compute", interface="public"
        ).rstrip("/"),
        "server_name": "vlm-a9-cpu-20261106",
        "lease_id": live["id"],
        "credential_id": credential["id"],
        "credential_secret": credential["secret"],
        "study": STUDY,
    }
    cloudinit = {
        "write_files": [
            {"path": "/root/a9-bootstrap.json", "permissions": "0600", "content": json.dumps(cfg)},
            {
                "path": "/root/a9-worker.py",
                "permissions": "0700",
                "content": (REPO / "scripts/chameleon_a9_worker.py").read_text(),
            },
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
    spec = {
        "name": "vlm-a9-cpu-20261106",
        "flavor_id": live["reservations"][0]["flavor_id"],
        "block_device_mapping_v2": [
            {
                "boot_index": 0,
                "uuid": BOOT,
                "source_type": "image",
                "destination_type": "volume",
                "volume_size": 200,
                "delete_on_termination": False,
            }
        ],
        "config_drive": True,
        "networks": [{"uuid": NETWORK}],
        "security_groups": [{"name": sg["id"]}],
        "metadata": {"vlm_study": STUDY, "a9_role": "cpu"},
        "user_data": base64.b64encode(
            ("#cloud-config\n" + yaml.safe_dump(cloudinit)).encode()
        ).decode(),
    }
    if (ROOT / "cpu-volume.json").exists():
        spec["block_device_mapping_v2"] = [
            {
                "boot_index": 0,
                "uuid": read("cpu-volume.json")["id"],
                "source_type": "volume",
                "destination_type": "volume",
                "delete_on_termination": False,
            }
        ]
    server = conn.compute.create_server(**spec)
    save(
        "cpu-instance.json",
        {"id": server.id, "name": server.name, "created_at_utc": datetime.now(UTC).isoformat()},
    )
    save(
        "authorization.json",
        {
            "study": STUDY,
            "approved": True,
            "completion_driven": True,
            "max_h100_hours": None,
            "max_service_units": None,
            "max_simultaneous_gpus": 1,
            "local_downloads": "code and small aggregate reports only",
            "authorization_source": (
                "User explicitly requested implementation; run until finished, "
                "no fixed SU ceiling; code and small reports only on Mac."
            ),
        },
    )
    print(
        json.dumps(
            {
                "cpu_instance": server.id,
                "lease_status": live["status"],
                "initial_lease_end": live["end_date"],
                "scientific_time_cap": None,
            }
        )
    )


def repair_cpu() -> None:
    conn, _, _ = connect()
    old = read("cpu-instance.json")
    server = conn.compute.find_server(old["id"], ignore_missing=True)
    if server is not None:
        assert server.name == "vlm-a9-cpu-20261106" and server.metadata["vlm_study"] == STUDY
        console = conn.compute.get_server_console_output(server, length=120)
        save("cpu-attempt-" + old["id"] + "-console.json", console)
        owned = [
            v
            for v in conn.block_storage.volumes(details=True)
            if any(a.get("server_id") == old["id"] for a in v.attachments)
        ]
        assert len(owned) == 1 and owned[0].size == 200
        save("cpu-volume.json", {"id": owned[0].id, "size_gib": 200})
        conn.compute.delete_server(server)
        conn.compute.wait_for_delete(server, wait=55, interval=5)
    save("cpu-attempt-" + old["id"] + "-instance.json", old)
    (ROOT / "cpu-instance.json").unlink()
    boot_cpu()


def status() -> None:
    conn, _, _ = connect()
    server = conn.compute.get_server(read("cpu-instance.json")["id"])
    output = conn.compute.get_server_console_output(server, length=80)
    console = output["output"] if isinstance(output, dict) else str(output)
    events = [x for x in console.splitlines() if "A9_EVENT " in x or "A9_CONTROL " in x]
    print(json.dumps({"cpu_status": server.status, "events": events[-8:]}))


def submit(path: Path) -> None:
    conn, image, _ = connect()
    script = path.read_text()
    name = "job-" + hashlib.sha256(script.encode()).hexdigest()[:12] + ".json"
    save(name, {"script": script, "script_sha256": hashlib.sha256(script.encode()).hexdigest()})
    artifact = publish(conn, image, ROOT / name, "cpu-job")
    save("last-cpu-job.json", artifact)
    conn.compute.set_server_metadata(
        read("cpu-instance.json")["id"], a9_job_image_id=artifact["id"]
    )
    print(json.dumps({"submitted_code_job": artifact}))


def reservation_auth() -> None:
    conn, image, _ = connect()
    access = conn.session.auth.get_access(conn.session)
    save(
        "reservation-auth.json",
        {
            "token": conn.session.get_token(),
            "expires_at": access.expires.isoformat(),
            "project_id": access.project_id,
            "purpose": "A9 reservation service only; no OIDC refresh token",
        },
    )
    record = publish(conn, image, ROOT / "reservation-auth.json", "reservation-auth")
    save("reservation-auth-image.json", record)
    conn.compute.set_server_metadata(
        read("cpu-instance.json")["id"], a9_reservation_auth_image_id=record["id"]
    )
    print(
        json.dumps(
            {
                "reservation_auth_expires_at": access.expires.isoformat(),
                "temporary_private_delivery": True,
            }
        )
    )


def stage_code() -> None:
    conn, image, _ = connect()
    bundle = ROOT / "code-base.bundle"
    if not bundle.exists():
        subprocess.run(
            ["git", "bundle", "create", str(bundle), "research/experiment-a9-position-coverage"],
            cwd=REPO,
            check=True,
        )
    base = publish(conn, image, bundle, "code-base")
    paths = [
        p.relative_to(REPO).as_posix()
        for pattern in [
            "src/vlm_jspace/position*.py",
            "scripts/chameleon_a9*.py",
            "tests/test_position*.py",
        ]
        for p in sorted(REPO.glob(pattern))
    ]
    paths.append("configs/experiment-a9-v1.json")
    overlay = ROOT / "code-overlay.tar.gz"
    with tarfile.open(overlay, "w:gz") as output:
        for name in paths:
            output.add(REPO / name, arcname=name)
    code = publish(conn, image, overlay, "code-overlay")
    save(
        "code-stage.json",
        {
            "base": base,
            "overlay": code,
            "paths": paths,
            "source_hashes": {
                name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in paths
            },
        },
    )
    print(json.dumps({"source_code_staged": True, "overlay": code, "files": len(paths)}))


def engineering_results() -> None:
    conn, image, _ = connect()
    matches = [
        v
        for v in conn.image.images(is_hidden=True)
        if v.name and v.name.startswith("vlm-a9-engineering-status-")
    ]
    if not matches:
        print(json.dumps({"engineering_status": "not yet published"}))
        return
    artifact = max(matches, key=lambda v: v.created_at)
    assert artifact.visibility == "private" and artifact.is_hidden and artifact.size < 512 * 1024
    response = conn.session.get(image + "/images/" + artifact.id + "/file", timeout=60)
    response.raise_for_status()
    raw = response.content
    assert hashlib.sha512(raw).hexdigest() == artifact.hash_value
    report = json.loads(raw)
    if report.get("source_overlay_sha256") != read("code-stage.json")["overlay"]["sha256"]:
        print(json.dumps({"engineering_status": "waiting for the current source revision"}))
        return
    save("engineering-status.json", report)
    allowed = set(read("code-stage.json")["paths"])
    conflicts = []
    with tarfile.open(ROOT / "code-overlay.tar.gz", "r:gz") as source_archive:
        originals = {
            name: hashlib.sha256(source_archive.extractfile(name).read()).hexdigest()
            for name in allowed
            if name.endswith(".py")
        }
    for row in report.get("formatted_code", []):
        name = row["path"]
        assert name in allowed and name.endswith(".py") and ".." not in Path(name).parts
        metadata = conn.image.get_image(row["image_id"])
        assert (
            metadata.visibility == "private" and metadata.is_hidden and metadata.size < 256 * 1024
        )
        response = conn.session.get(image + "/images/" + metadata.id + "/file", timeout=60)
        response.raise_for_status()
        data = response.content
        assert (
            hashlib.sha256(data).hexdigest() == row["sha256"]
            and hashlib.sha512(data).hexdigest() == metadata.hash_value
        )
        if hashlib.sha256((REPO / name).read_bytes()).hexdigest() != originals[name]:
            conflicts.append(name)
            (
                ROOT / ("formatted-" + hashlib.sha256(name.encode()).hexdigest()[:12] + ".py")
            ).write_bytes(data)
        else:
            (REPO / name).write_text(data.decode("utf-8"))
    details = {
        name: value[-8000:] if not report["checks"][name] else value[-500:]
        for name, value in report.get("details", {}).items()
    }
    print(
        json.dumps(
            {
                "checks": report.get("checks"),
                "formatted_code_files": len(report.get("formatted_code", [])),
                "local_edits_preserved": conflicts,
                "details": details,
            },
            indent=2,
        )
    )


def start() -> None:
    """Deploy the remotely checked, committed producer and start a durable CPU service."""
    report = read("engineering-status.json")
    if not all(report["checks"].values()):
        raise ValueError("remote engineering checks must all pass before GPU reservation")
    for row in report["formatted_code"]:
        if hashlib.sha256((REPO / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("source changed after its remote check: " + row["path"])
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], cwd=REPO, check=True)
    producer = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    bundle = ROOT / ("frozen-" + producer + ".bundle")
    if not bundle.exists():
        subprocess.run(
            ["git", "bundle", "create", str(bundle), "research/experiment-a9-position-coverage"],
            cwd=REPO,
            check=True,
        )
    conn, image, _ = connect()
    frozen = publish(conn, image, bundle, "frozen-source")
    script = f"""#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH="/root/.local/bin:$PATH"
python3 - <<'BOOTSTRAP'
import hashlib,importlib.util,json,subprocess
from pathlib import Path
spec=importlib.util.spec_from_file_location('worker','/root/a9-worker.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
cfg=json.loads(Path('/root/a9-bootstrap.json').read_text());token,_=w.authenticate(cfg)
path=Path('/srv/vlm/frozen-source.bundle')
url=cfg['image_endpoint']+'/images/{frozen["id"]}/file'
with w.request('GET',url,token=token) as response,path.open('wb') as output:
 while block:=response.read(8*1024**2):output.write(block)
assert hashlib.sha256(path.read_bytes()).hexdigest()=='{frozen["sha256"]}'
repo=Path('/srv/vlm/repo')
if not repo.exists():
 command=['git','clone','-q','--branch','research/experiment-a9-position-coverage']
 subprocess.run([*command,str(path),str(repo)],check=True)
current=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
assert current=='{producer}'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
BOOTSTRAP
cd /srv/vlm/repo
export UV_PROJECT_ENVIRONMENT=/srv/vlm/env
export UV_CACHE_DIR=/srv/vlm/uv-cache
uv sync --locked --python 3.11.18 --extra cpu --group dev --group lens --group qwen --group demo
cp scripts/chameleon_a9_worker.py /root/a9-worker.py
cat > /etc/systemd/system/a9-supervisor.service <<'UNIT'
[Unit]
Description=A9 completion-driven experiment controller
After=network-online.target
Wants=network-online.target
[Service]
Type=simple
WorkingDirectory=/srv/vlm/repo
ExecStart=/srv/vlm/cloud-env/bin/python -u /srv/vlm/repo/scripts/chameleon_a9_supervisor.py
Restart=on-abnormal
RestartSec=20
StandardOutput=journal+console
StandardError=journal+console
UMask=0077
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now a9-supervisor.service
systemd-run --unit=a9-refresh-worker --on-active=45s systemctl restart a9-worker.service
"""
    path = ROOT / "start-frozen.sh"
    path.write_text(script)
    save("frozen-producer.json", {"producer": producer, "source": frozen})
    submit(path)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "boot-cpu",
            "start",
            "status",
            "submit",
            "repair-cpu",
            "reservation-auth",
            "stage-code",
            "engineering-results",
        ],
    )
    parser.add_argument("--script", type=Path)
    args = parser.parse_args()
    if args.action == "boot-cpu":
        boot_cpu()
    elif args.action == "status":
        status()
    elif args.action == "repair-cpu":
        repair_cpu()
    elif args.action == "reservation-auth":
        reservation_auth()
    elif args.action == "stage-code":
        stage_code()
    elif args.action == "start":
        start()
    elif args.action == "engineering-results":
        engineering_results()
    else:
        if args.script is None:
            parser.error("--script is required")
        submit(args.script)
