"""One separately authorized A11 H100 hour; reuse existing Chameleon transport."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import importlib
import io
import json
import os
import plistlib
import subprocess
import tarfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a11-20261120"
NAME = "vlm-a11-20261120"
STUDY = "experiment-a11-spatial-selectivity-v1"
CONFIG = "configs/experiment-a11-spatial-selectivity-v1.json"
FLAVOR = "e81f12f8-de06-4107-acfd-e649217036ef"
LABEL = "org.vlm-jspace.a11-20261120"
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


def now() -> datetime:
    return datetime.now(UTC)


def date(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=UTC) if result.tzinfo is None else result.astimezone(UTC)


def read(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / name).read_text()))


def save(name: str, value: dict[str, Any]) -> dict[str, Any]:
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    p = ROOT / name
    temporary = p.with_suffix(p.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.chmod(0o600)
    temporary.replace(p)
    return value


def connection() -> tuple[Any, str, str]:
    from chameleon_a9 import connect
    from chameleon_a10_auth_maintenance import cached_refresh_only

    cached_refresh_only()  # Renew existing login only; never start a device flow.
    return connect()


def transport() -> Any:
    """Bind the existing operator to isolated A11 state, never to A10's records."""
    op: Any = importlib.import_module("chameleon_a10")
    frozen = read("staged.json")
    op.ROOT, op.NAME, op.STUDY = ROOT, NAME, STUDY
    op.SOURCE, op.CONFIG = frozen["source_sha256"], frozen["config_sha256"]

    def verify_preservation(conn: Any, manifest: dict[str, Any]) -> None:
        verified_preservation(conn, manifest, op)

    op.verify_preservation = verify_preservation
    return op


def verified_preservation(conn: Any, manifest: dict[str, Any], op: Any) -> None:
    """Verify all required private copies before any owned compute disk is removed."""
    if manifest.get("status") not in ("completed", "partial"):
        raise ValueError("unknown A11 preservation status")
    if manifest.get("raw_preservation") is None:
        raise ValueError("A11 raw preservation must precede cleanup")
    if manifest["status"] == "completed" and not (
        manifest.get("scientific_workload_completed") is True
        and manifest.get("analysis_completed") is True
        and manifest.get("audited_preservation") is not None
    ):
        raise ValueError(
            "completed A11 result requires completed inference and audited preservation"
        )
    if (
        manifest["status"] == "partial"
        and manifest.get("audited_preservation") is None
        and manifest.get("partial_preservation") is None
    ):
        raise ValueError("partial A11 result requires final private failure/partial preservation")
    for key, kind in (
        ("raw_preservation", "raw-archive"),
        ("audited_preservation", "audited-archive"),
        ("partial_preservation", "partial-archive"),
    ):
        if manifest.get(key) is not None:
            op.verify_image(conn, manifest[key], kind=kind)


def request(
    conn: Any, endpoint: str, method: str, suffix: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    response = conn.session.request(
        endpoint + suffix, method, json=body, timeout=60, raise_exc=False
    )
    if response.status_code not in (200, 201, 202, 204):
        if method == "POST" and suffix == "/leases":
            save(
                "reservation-rejection.json",
                {
                    "http_status": response.status_code,
                    "request_id": response.headers.get("x-openstack-request-id"),
                    "provider_message": response.text[:1000],
                    "observed_at_utc": now().isoformat(),
                },
            )
        raise RuntimeError(f"reservation HTTP {response.status_code}")
    return dict(response.json()) if response.content else {}


def overlap(start: datetime, end: datetime, other: tuple[datetime, datetime]) -> bool:
    return start < other[1] and end > other[0]


def free_window(
    host: dict[str, Any],
    allocations: list[dict[str, Any]],
    start: datetime,
    end: datetime,
    vcpus: int,
    memory: int,
) -> bool:
    if not host.get("reservable") or host.get("disabled"):
        return False
    boundaries = {start}
    active = []
    for row in allocations:
        a, b = date(row["start_date"]), date(row["end_date"])
        if overlap(start, end, (a, b)):
            usage = row.get("usage", {})
            if any(not isinstance(usage.get(k), (int, float)) for k in ("vcpus", "memory_mb")):
                return False
            active.append((a, b, usage))
            boundaries.update(x for x in (a, b) if start <= x < end)
    return all(
        float(host["vcpus"]) - sum(u["vcpus"] for a, b, u in active if a <= t < b) >= vcpus
        and float(host["memory_mb"]) - sum(u["memory_mb"] for a, b, u in active if a <= t < b)
        >= memory
        for t in boundaries
    )


def capacity(not_before: datetime | None = None) -> dict[str, Any]:
    conn, _, endpoint = connection()
    flavor = conn.compute.get_flavor(FLAVOR)
    if flavor.name != "g1.h100.pci.1":
        raise ValueError("full H100 flavor differs")
    hosts = request(conn, endpoint, "GET", "/os-hosts")["hosts"]
    allocation = request(conn, endpoint, "GET", "/os-hosts/allocations")["allocations"]
    placement = conn.session.get_endpoint(service_type="placement", interface="public").rstrip("/")
    headers = {"OpenStack-API-Version": "placement 1.18"}
    response = conn.session.get(placement + "/resource_providers", headers=headers, timeout=60)
    response.raise_for_status()
    providers = response.json()["resource_providers"]
    response = conn.session.get(
        placement + "/resource_providers?required=CUSTOM_GPU_H100", headers=headers, timeout=60
    )
    response.raise_for_status()
    roots = {p["root_provider_uuid"] for p in response.json()["resource_providers"]}
    root_names = {p["name"] for p in providers if p["uuid"] in roots}
    selected = [
        h
        for h in hosts
        if h.get("hypervisor_hostname") in root_names or h.get("service_name") in root_names
    ]
    if len(selected) != len(roots):
        raise ValueError("H100 provider/calendar mapping incomplete")
    by_host = {a["resource_id"]: a["reservations"] for a in allocation}
    leases = request(conn, endpoint, "GET", "/leases")["leases"]
    # Keep A10's numerical environment and zero-other-server launch gate undisturbed.
    blocked = [
        (date(x["start_date"]) - timedelta(minutes=15), date(x["end_date"]) + timedelta(minutes=15))
        for x in leases
        if x["status"] not in ("TERMINATED", "DELETED", "ERROR") and x["name"] != NAME
    ]
    earliest = max(now() + timedelta(minutes=10), not_before or now())
    earliest = earliest.replace(second=0, microsecond=0) + timedelta(minutes=1)
    horizon = earliest + timedelta(days=7)
    starts = {earliest}
    for h in selected:
        for row in by_host.get(h["id"], []):
            t = date(row["end_date"]) + timedelta(minutes=5)
            starts.add(t.replace(second=0, microsecond=0) + timedelta(minutes=1))
    starts.update(b + timedelta(minutes=1) for _, b in blocked)
    candidate = None
    for start in sorted(t for t in starts if earliest <= t < horizon):
        end = start + timedelta(hours=1)
        if any(overlap(start, end, x) for x in blocked):
            continue
        if any(
            h["id"] in by_host
            and free_window(h, by_host[h["id"]], start, end, flavor.vcpus, flavor.ram)
            for h in selected
        ):
            candidate = start
            break
    return {
        "study": STUDY,
        "checked_at_utc": now().isoformat(),
        "hours": 1,
        "gpu_count": 1,
        "service_units_ceiling": 4,
        "h100_calendar_hosts": len(selected),
        "candidate_start_utc": candidate.isoformat() if candidate else None,
        "candidate_end_utc": (candidate + timedelta(hours=1)).isoformat() if candidate else None,
        "candidate_start_pacific": candidate.astimezone(ZoneInfo("America/Los_Angeles")).isoformat()
        if candidate
        else None,
        "calendar_only_not_provider_acceptance": True,
        "gpu_pci_and_disk_capacity_not_proven": True,
        "other_reservations_unchanged": True,
        "cloud_resources_created": False,
    }


def verify_stage() -> dict[str, Any]:
    value = read("staged.json")
    manifest = json.loads(
        (REPO / "results/experiment-a11-spatial-selectivity-v1/source-freeze.json").read_text()
    )
    for path, digest in manifest["files"].items():
        member = Path(path)
        if member.is_absolute() or ".." in member.parts:
            raise ValueError("unsafe A11 frozen source path")
        if hashlib.sha256((REPO / member).read_bytes()).hexdigest() != digest:
            raise ValueError("A11 frozen source changed: " + path)
    canonical = json.dumps(
        manifest["files"],
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    actual_source = hashlib.sha256(canonical).hexdigest()
    if value["source_sha256"] != actual_source or manifest["source_sha256"] != actual_source:
        raise ValueError("A11 source binding differs")
    if hashlib.sha256((REPO / CONFIG).read_bytes()).hexdigest() != value["config_sha256"]:
        raise ValueError("A11 configuration differs")
    approved = read("approval.json")
    if (
        approved.get("authorization_source") != "User: Implement it and schedukt it on the GPU"
        or approved.get("max_hours") != 1
        or approved.get("max_service_units") != 4
    ):
        raise ValueError("bounded A11 scheduling authorization required")
    return value


def reserve(start: datetime) -> dict[str, Any]:
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT / "reservation.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another operator holds the single-reservation lock") from None
        return _reserve_locked(start)


def _reserve_locked(start: datetime) -> dict[str, Any]:
    verify_stage()
    conn, _, endpoint = connection()
    leases = request(conn, endpoint, "GET", "/leases")["leases"]
    prior = [x for x in leases if x["name"] == NAME]
    if (ROOT / "reservation-intent.json").exists() or prior:
        if len(prior) == 1:
            return save("lease.json", prior[0])
        raise RuntimeError("A11 prior reservation unresolved; no automatic duplicate")
    start = start.astimezone(UTC)
    if start.second or start.microsecond or not now() + timedelta(minutes=2) < start:
        raise ValueError("future minute-aligned A11 window required")
    end = start + timedelta(hours=1)
    if any(
        overlap(
            start,
            end,
            (
                date(x["start_date"]) - timedelta(minutes=15),
                date(x["end_date"]) + timedelta(minutes=15),
            ),
        )
        for x in leases
        if x["status"] not in ("TERMINATED", "DELETED", "ERROR")
    ):
        raise ValueError("A11 window would disturb another project lease")
    body = {
        "name": NAME,
        "start_date": start.strftime("%Y-%m-%d %H:%M"),
        "end_date": end.strftime("%Y-%m-%d %H:%M"),
        "reservations": [
            {
                "resource_type": "flavor:instance",
                "flavor_id": FLAVOR,
                "amount": 1,
                "affinity": "None",
                "before_end": "",
            }
        ],
        "events": [],
    }
    save("reservation-intent.json", body)
    lease = request(conn, endpoint, "POST", "/leases", body)["lease"]
    if lease["name"] != NAME or date(lease["end_date"]) - date(lease["start_date"]) != timedelta(
        hours=1
    ):
        raise ValueError("provider accepted a different workload/window")
    return save("lease.json", lease)


def cloudinit(cfg: dict[str, Any]) -> str:
    stop = date(cfg["lease_ends_at"]) - timedelta(seconds=30)
    files = [{"path": "/root/a11-cloud.json", "permissions": "0600", "content": json.dumps(cfg)}]
    for name in ("chameleon_a11_worker.py", "chameleon_a10_worker.py"):
        files.append(
            {
                "path": "/root/" + name,
                "permissions": "0700",
                "content": (REPO / "scripts" / name).read_text(),
            }
        )
    commands = [
        ["bash", "-lc", "systemctl disable --now ssh.socket ssh.service 2>/dev/null || true"],
        [
            "systemd-run",
            "--unit=a11-hard-stop",
            "--on-calendar=" + stop.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "/usr/bin/systemctl",
            "stop",
            "a11-worker.service",
        ],
        [
            "systemd-run",
            "--unit=a11-poweroff",
            "--on-calendar=" + (stop + timedelta(seconds=25)).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "/usr/bin/systemctl",
            "poweroff",
        ],
        [
            "systemd-run",
            "--unit=a11-worker",
            "--property=Restart=no",
            "--property=KillMode=control-group",
            "--property=TimeoutStopSec=5",
            "--property=StandardOutput=journal+console",
            "--property=StandardError=journal",
            "/usr/bin/python3",
            "-u",
            "/root/chameleon_a11_worker.py",
        ],
    ]
    return base64.b64encode(
        ("#cloud-config\n" + json.dumps({"write_files": files, "runcmd": commands})).encode()
    ).decode()


def launch() -> dict[str, Any]:
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT / "launch.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another operator holds the single-launch lock") from None
        return _launch_locked()


def _launch_locked() -> dict[str, Any]:
    staged = verify_stage()
    conn, image, endpoint = connection()
    op = transport()
    lease = request(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
    if (
        lease["name"] != NAME
        or lease["status"] != "ACTIVE"
        or date(lease["end_date"]) - date(lease["start_date"]) != timedelta(hours=1)
        or not date(lease["start_date"])
        <= now()
        < date(lease["start_date"]) + timedelta(minutes=10)
    ):
        raise ValueError("A11 original one-hour lease not in its launch window")
    existing = list(conn.compute.servers())
    if (ROOT / "launch-intent.json").exists():
        owned = [
            x
            for x in existing
            if x.name == NAME
            and x.metadata.get("vlm_study") == STUDY
            and x.metadata.get("vlm_lease_id") == lease["id"]
        ]
        if len(owned) != 1:
            raise RuntimeError("A11 launch was attempted; no replacement allowed")
        return save("instance.json", {"id": owned[0].id, "name": NAME})
    if existing:
        raise ValueError("another project VM blocks A11 launch")
    current_leases = request(conn, endpoint, "GET", "/leases")["leases"]
    if any(
        x["id"] != lease["id"]
        and x["status"] not in ("TERMINATED", "DELETED", "ERROR")
        and overlap(
            date(lease["start_date"]),
            date(lease["end_date"]),
            (
                date(x["start_date"]) - timedelta(minutes=15),
                date(x["end_date"]) + timedelta(minutes=15),
            ),
        )
        for x in current_leases
    ):
        raise ValueError("another project lease now overlaps A11; preserve its launch opportunity")
    bearer, expiry = op.token(conn, date(lease["end_date"]))
    for record in (staged["code"], *staged["archives"].values()):
        op.verify_image(conn, record)
    if not (ROOT / "security-group.json").exists():
        group = conn.network.create_security_group(name=NAME + "-outbound", description=STUDY)
        save("security-group.json", {"id": group.id, "name": group.name})
    group = read("security-group.json")
    if any(
        r.direction != "egress"
        for r in conn.network.security_group_rules(security_group_id=group["id"])
    ):
        raise ValueError("A11 requires outbound-only networking")
    cfg = {
        **staged,
        "study": STUDY,
        "token": bearer,
        "token_expires_at": expiry,
        "image_endpoint": image,
        "lease_id": lease["id"],
        "lease_starts_at": date(lease["start_date"]).isoformat(),
        "lease_ends_at": date(lease["end_date"]).isoformat(),
        "authorization_source": read("approval.json")["authorization_source"],
    }
    spec = {
        "name": NAME,
        "flavor_id": op.reserved_flavor(lease, read("lease.json")),
        "block_device_mapping_v2": [
            {
                "boot_index": 0,
                "uuid": op.BOOT,
                "source_type": "image",
                "destination_type": "volume",
                "volume_size": 200,
                "delete_on_termination": False,
            }
        ],
        "config_drive": True,
        "networks": [{"uuid": op.NETWORK}],
        "security_groups": [{"name": group["id"]}],
        "metadata": {"vlm_study": STUDY, "vlm_lease_id": lease["id"]},
        "user_data": cloudinit(cfg),
    }
    save("launch-intent.json", {"lease_id": lease["id"], "source_sha256": staged["source_sha256"]})
    server = conn.compute.create_server(**spec)
    result = save("instance.json", {"id": server.id, "name": NAME})
    op.record_boot_volume(conn, server.id)
    return result


def small(conn: Any, endpoint: str, record: dict[str, Any], limit: int, *, kind: str) -> bytes:
    if kind not in ("result-manifest", "aggregate-bundle"):
        raise ValueError("only result-manifest/aggregate-bundle downloads are permitted")
    if not 0 < record["bytes"] <= limit:
        raise ValueError("aggregate/manifest exceeds export limit")
    transport().verify_image(conn, record, kind=kind)
    response = conn.session.get(endpoint + "/images/" + record["id"] + "/file", timeout=60)
    response.raise_for_status()
    content = response.content
    if (
        len(content) != record["bytes"]
        or hashlib.sha256(content).hexdigest() != record["sha256"]
        or hashlib.sha512(content).hexdigest() != record["sha512"]
    ):
        raise ValueError("aggregate transfer checksum differs")
    return bytes(content)


def collect() -> dict[str, Any]:
    conn, endpoint, _ = connection()
    lease_id = read("lease.json")["id"]
    op = transport()
    matches = [
        m
        for m in conn.image.images(is_hidden=True)
        if op.prop(m, "vlm_study") == STUDY
        and op.prop(m, "vlm_lease_id") == lease_id
        and op.prop(m, "vlm_kind") == "result-manifest"
        and m.status == "active"
    ]
    if len(matches) != 1:
        raise RuntimeError("awaiting verified A11 private preservation and aggregate manifest")
    manifest = json.loads(
        small(conn, endpoint, op.image_record(matches[0]), 1024**2, kind="result-manifest")
    )
    if (
        manifest["study"] != STUDY
        or manifest["lease_id"] != lease_id
        or manifest["raw_artifact_downloads_allowed"] is not False
        or manifest["source_sha256"] != read("staged.json")["source_sha256"]
        or manifest["config_sha256"] != read("staged.json")["config_sha256"]
        or manifest["producer_commit"] != read("staged.json")["producer_commit"]
    ):
        raise ValueError("A11 result scope/source differs")
    op.verify_preservation(conn, manifest)
    data = small(
        conn, endpoint, manifest["aggregate_bundle"], 20 * 1024**2, kind="aggregate-bundle"
    )
    files = {r["name"]: r for r in manifest["files"]}
    if len(files) != len(manifest["files"]) or not set(files).issubset(PUBLIC):
        raise ValueError("only allow-listed A11 aggregate files may reach laptop")
    payload = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if (
                not member.isfile()
                or member.name not in files
                or member.name in payload
                or member.size > 10 * 1024**2
            ):
                raise ValueError("unsafe aggregate member")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("missing aggregate payload")
            content = stream.read(10 * 1024**2 + 1)
            if (
                len(content) != member.size
                or member.size != files[member.name]["bytes"]
                or hashlib.sha256(content).hexdigest() != files[member.name]["sha256"]
            ):
                raise ValueError("aggregate member checksum differs")
            payload[member.name] = content
    if set(payload) != set(files):
        raise ValueError("incomplete aggregate bundle")
    output = REPO / "results/experiment-a11-spatial-selectivity-v1/completed"
    output.mkdir(parents=True, exist_ok=True)
    for name, content in payload.items():
        p = output / name
        if p.exists() and p.read_bytes() != content:
            raise ValueError("refusing to overwrite existing evidence")
        p.write_bytes(content)
    return save("result-manifest.json", manifest)


def supervise() -> dict[str, Any]:
    verify_stage()
    lease = read("lease.json")
    start, end = date(lease["start_date"]), date(lease["end_date"])
    if now() < start - timedelta(minutes=10):
        return {"status": "waiting", "start_utc": start.isoformat()}
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (ROOT / "supervisor.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "supervisor_already_running"}
        while now() < end + timedelta(minutes=10):
            try:
                if not (ROOT / "instance.json").exists():
                    if now() >= start + timedelta(minutes=10):
                        if (ROOT / "launch-intent.json").exists():
                            return {"status": "launch_unconfirmed", "no_replacement": True}
                        conn, _, endpoint = connection()
                        request(conn, endpoint, "DELETE", "/leases/" + lease["id"])
                        return save(
                            "supervisor-status.json", {"status": "unlaunched_lease_cancelled"}
                        )
                    if start <= now():
                        launch()
                    else:
                        staged = verify_stage()
                        conn, _, _ = connection()
                        op = transport()
                        op.token(conn, end)
                        for record in (staged["code"], *staged["archives"].values()):
                            op.verify_image(conn, record)
                if (ROOT / "instance.json").exists():
                    op = transport()
                    conn, _, _ = connection()
                    op.record_boot_volume(conn, read("instance.json")["id"])
                    try:
                        collect()
                    except RuntimeError:
                        pass
                    else:
                        result = dict(op.cleanup())
                        if result["owned_resources_remaining"] is False:
                            return result
            except Exception as exc:
                # Retry only the original lease; intent prevents replacement launches.
                save(
                    "supervisor-status.json",
                    {
                        "status": "retrying_original_lease_only",
                        "error_type": type(exc).__name__,
                        "checked_at_utc": now().isoformat(),
                    },
                )
            time.sleep(30)
    return {"status": "deadline_reached", "preservation_requires_check": True}


def install() -> dict[str, Any]:
    lease = read("lease.json")
    start, end = date(lease["start_date"]), date(lease["end_date"])
    client = Path.home() / ".local/share/vlm-jspace/chameleon-client/bin/python"
    local = (start - timedelta(minutes=10)).astimezone(ZoneInfo("America/Los_Angeles"))
    if Path("/etc/localtime").resolve().name != "Los_Angeles":
        raise ValueError("launcher requires verified Pacific system timezone")
    logs = ROOT / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    for label, argv, schedule in [
        (
            LABEL,
            ["/usr/bin/caffeinate", "-i", str(client), str(Path(__file__).resolve()), "supervise"],
            {
                "StartCalendarInterval": {
                    "Month": local.month,
                    "Day": local.day,
                    "Hour": local.hour,
                    "Minute": local.minute,
                }
            },
        ),
        (
            LABEL + ".awake",
            [
                "/usr/bin/caffeinate",
                "-i",
                "-s",
                "-t",
                str(max(1, int((end + timedelta(minutes=10) - now()).total_seconds()))),
            ],
            {},
        ),
    ]:
        p = Path.home() / "Library/LaunchAgents" / (label + ".plist")
        value = {
            "Label": label,
            "ProgramArguments": argv,
            "WorkingDirectory": str(REPO),
            "RunAtLoad": True,
            "StandardOutPath": str(logs / (label + ".log")),
            "StandardErrorPath": str(logs / (label + "-error.log")),
            "EnvironmentVariables": {"PYTHONDONTWRITEBYTECODE": "1"},
            **schedule,
        }
        data = plistlib.dumps(value)
        if p.exists() and p.read_bytes() != data:
            raise ValueError("refusing to overwrite different A11 launch agent")
        p.write_bytes(data)
        subprocess.run(["/bin/launchctl", "bootstrap", f"gui/{os.getuid()}", str(p)], check=True)
        subprocess.run(
            ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    return save(
        "launcher.json",
        {
            "installed": True,
            "label": LABEL,
            "start_pacific": start.astimezone(ZoneInfo("America/Los_Angeles")).isoformat(),
            "end_pacific": end.astimezone(ZoneInfo("America/Los_Angeles")).isoformat(),
            "mac_must_remain_logged_in_online": True,
        },
    )


def main() -> int:
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("capacity", "verify", "reserve", "supervise", "install", "collect")
    )
    p.add_argument("--start")
    args = p.parse_args()
    if args.action == "capacity":
        result = capacity(date(args.start) if args.start else None)
    elif args.action == "reserve":
        if not args.start:
            p.error("reserve requires --start")
        result = reserve(date(args.start))
    elif args.action == "verify":
        staged = verify_stage()
        result = {"source_verified": True, "producer_commit": staged["producer_commit"]}
    else:
        result = globals()[args.action]()
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
