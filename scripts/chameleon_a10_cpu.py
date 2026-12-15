"""One separately approved two-hour CPU preparation attempt; aggregate-only retrieval."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import re
import tarfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# Give the established transfer/ledger helpers their own namespace and CPU ledger.
SPEC = importlib.util.spec_from_file_location(
    "_a10_cpu_owned_helpers", Path(__file__).with_name("chameleon_a10.py")
)
assert SPEC and SPEC.loader
helpers: Any = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helpers)
GPU_ROOT = helpers.ROOT
ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a10-cpu-20261113"
NAME = "vlm-a10-cpu-20261113"
ROLE = "cpu_preparation"
ENRICHMENT_ROLE = "cpu_enrichment"
ENRICHMENT_NAME = NAME + "-enrichment"
REPAIR_ROLE = "cpu_publication_repair"
REPAIR_NAME = NAME + "-publication-repair"
EXPORT_CAPS = {"compressed_bytes": 10 * 1024**2, "uncompressed_bytes": 100 * 1024**2}
STUDY, SOURCE, CONFIG, CODE = helpers.STUDY, helpers.SOURCE, helpers.CONFIG, helpers.CODE
BOOT, NETWORK, FLAVOR = helpers.BOOT, helpers.NETWORK, "6"
ARCHIVES = {name: helpers.ARCHIVES[name] for name in ("a6", "a8", "a9")}
PUBLIC = frozenset(
    f"{name}-aggregate.{suffix}"
    for name in ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched")
    for suffix in ("json", "svg")
)
APPROVAL = {
    "study": STUDY,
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


def scoped() -> Any:
    helpers.ROOT, helpers.NAME = ROOT, NAME
    return helpers


def now() -> datetime:
    return datetime.now(UTC)


def provider_date(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=UTC) if result.tzinfo is None else result.astimezone(UTC)


def read(name: str) -> dict[str, Any]:
    return dict(scoped().read(name))


def save(name: str, value: dict[str, Any]) -> dict[str, Any]:
    return dict(scoped().save(name, value))


def connect() -> tuple[Any, str, str]:
    conn, image, reservation = helpers.connect()
    return conn, str(image), str(reservation)


def lease_api(
    conn: Any, endpoint: str, method: str, suffix: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    return dict(scoped().lease_api(conn, endpoint, method, suffix, body))


def verify_image(conn: Any, record: dict[str, Any], *, kind: str | None = None) -> Any:
    return scoped().verify_image(conn, record, kind=kind)


def small_download(
    conn: Any, endpoint: str, record: dict[str, Any], kind: str, limit: int
) -> bytes:
    return bytes(scoped().small_download(conn, endpoint, record, kind, limit))


def approval(path: Path | None = None) -> dict[str, Any]:
    value = dict(json.loads(path.read_text())) if path else read("approval.json")
    if any(value.get(key) != expected for key, expected in APPROVAL.items()) or not value.get(
        "authorization_source"
    ):
        raise ValueError("explicit separate two-hour/0.6-SU CPU approval required")
    return value


def worker_texts(staged: dict[str, Any]) -> tuple[str, str]:
    values = []
    for prefix in ("cpu_worker", "shared_worker"):
        text = Path(staged[prefix + "_path"]).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != staged[prefix + "_sha256"]:
            raise ValueError("staged CPU/helper worker changed")
        values.append(text)
    return values[0], values[1]


def stage(args: argparse.Namespace) -> dict[str, Any]:
    approved = approval(args.approval)
    gpu = dict(json.loads(args.gpu_staged.read_text()))
    code = gpu["code"]
    archives = {name: gpu["archives"][name] for name in ARCHIVES}
    if code["sha256"] != CODE or any(
        archives[name]["sha256"] != digest for name, digest in ARCHIVES.items()
    ):
        raise ValueError("reuse the exact staged source and A6/A8/A9 archives")
    shared_hash = hashlib.sha256(args.shared_worker.read_bytes()).hexdigest()
    if shared_hash != gpu["worker_sha256"]:
        raise ValueError("shared worker differs from the staged GPU helper")
    result = {
        "study": STUDY,
        "role": ROLE,
        "code": code,
        "archives": archives,
        "cpu_worker_path": str(args.worker.resolve()),
        "cpu_worker_sha256": hashlib.sha256(args.worker.read_bytes()).hexdigest(),
        "shared_worker_path": str(args.shared_worker.resolve()),
        "shared_worker_sha256": shared_hash,
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "flavor_id": FLAVOR,
    }
    if (ROOT / "staged.json").exists():
        if read("staged.json") != result or read("approval.json") != approved:
            raise ValueError("CPU staging and authorization are immutable")
        return result
    conn, _, _ = connect()
    for record in (code, *archives.values()):
        verify_image(conn, record)
    save("approval.json", approved)
    return save("staged.json", result)


def verify_flavor(conn: Any) -> None:
    flavor = conn.compute.get_flavor(FLAVOR)
    if (flavor.name, flavor.vcpus, flavor.ram, flavor.disk) != ("m1.xxlarge", 16, 32768, 40):
        raise ValueError("the verified 16-vCPU/32-GiB CPU flavor differs")


def verify_lease(lease: dict[str, Any], *, active: bool = False) -> None:
    if (
        lease["name"] != NAME
        or provider_date(lease["end_date"]) - provider_date(lease["start_date"])
        != timedelta(hours=2)
        or len(lease["reservations"]) != 1
        or (active and lease["status"] != "ACTIVE")
    ):
        raise ValueError("the original two-hour CPU reservation differs")
    reservation = lease["reservations"][0]
    properties = json.loads(reservation["resource_properties"])
    if (
        reservation.get("resource_type") != "flavor:instance"
        or reservation.get("amount") != 1
        or not reservation.get("id")
        or reservation.get("flavor_id") != reservation["id"]
        or (
            str(properties.get("id")),
            properties.get("name"),
            properties.get("vcpus"),
            properties.get("ram"),
            properties.get("disk"),
        )
        != (FLAVOR, "m1.xxlarge", 16, 32768, 40)
        or any(
            ("gpu" in str(key).lower() or "pci_passthrough" in str(key).lower())
            and (key, value) != ("trait:CUSTOM_GPU", "forbidden")
            for key, value in properties.get("extra_specs", {}).items()
        )
    ):
        raise ValueError(
            "CPU reservation must bind its generated flavor to the verified base flavor"
        )


def reserve(start_at: str | None = None) -> dict[str, Any]:
    approval()
    staged = read("staged.json")
    conn, _, endpoint = connect()
    if (ROOT / "lease.json").exists():
        saved = read("lease.json")
        result = dict(
            lease_api(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
        )
        verify_lease(result)
        verify_binding(saved, result)
        return result
    if start_at and (ROOT / "reservation-intent.json").exists():
        raise RuntimeError("reconcile the existing request; replacement is forbidden")
    leases = lease_api(conn, endpoint, "GET", "/leases")["leases"]
    matches = [lease for lease in leases if lease["name"] == NAME]
    if (ROOT / "reservation-intent.json").exists():
        if len(matches) == 1:
            verify_lease(matches[0])
            return save("lease.json", matches[0])
        raise RuntimeError("previous CPU reservation unresolved; replacement is forbidden")
    if matches or list(conn.compute.servers()):
        raise RuntimeError("existing CPU lease or project server blocks a new CPU attempt")
    requested = helpers.date(start_at) if start_at else now() + timedelta(minutes=2)
    start = requested.replace(second=0, microsecond=0)
    if start_at and start != requested:
        start += timedelta(minutes=1)
    if not now() + timedelta(minutes=1) <= start <= now() + timedelta(hours=18):
        raise ValueError("CPU start must be one minute to 18 hours from now")
    end = start + timedelta(hours=2)
    helpers.token(conn, end)
    verify_flavor(conn)
    worker_texts(staged)
    for record in (staged["code"], *staged["archives"].values()):
        verify_image(conn, record)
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
    result = save("lease.json", lease_api(conn, endpoint, "POST", "/leases", body)["lease"])
    verify_lease(result)
    return result


def reconcile_rejected(path: Path | None = None) -> dict[str, Any]:
    approval()
    if any(
        (ROOT / name).exists() for name in ("lease.json", "launch-intent.json", "instance.json")
    ):
        raise RuntimeError("an accepted CPU attempt cannot be replaced")
    intent = read("reservation-intent.json")
    proof = dict(json.loads(path.read_text())) if path else read("reservation-rejection.json")
    if (
        proof.get("method") != "POST"
        or proof.get("path") != "/leases"
        or proof.get("http_status") != 400
        or proof.get("request") != intent
        or not re.fullmatch(r"req-[A-Za-z0-9-]{1,100}", proof.get("request_id", ""))
    ):
        raise ValueError("definite HTTP400 proof for the exact rejected CPU request required")
    previous = sorted(ROOT.glob("reservation-rejected-*.json"))
    if any(
        json.loads(p.read_text())["rejection"]["request_id"] == proof["request_id"]
        for p in previous
    ):
        raise ValueError("CPU rejection was already reconciled")
    conn, _, endpoint = connect()
    leases = lease_api(conn, endpoint, "GET", "/leases")["leases"]
    if any(lease["name"] == NAME for lease in leases) or list(conn.compute.servers()):
        raise RuntimeError("fresh reconciliation requires no named CPU lease or project server")
    name = f"reservation-rejected-{len(previous) + 1:04d}.json"
    save(name, {"request": intent, "rejection": proof, "checked_at": now().isoformat()})
    (ROOT / "reservation-intent.json").unlink()
    return save(
        "reservation-reconciliation.json",
        {"record": name, "retry_permitted": True, "reservation_created": False},
    )


def cloudinit(cfg: dict[str, Any], cpu_worker: str, shared_worker: str) -> str:
    stop = helpers.date(cfg["lease_ends_at"]) - timedelta(seconds=30)
    document = {
        "write_files": [
            {"path": "/root/a10-cpu-cloud.json", "permissions": "0600", "content": json.dumps(cfg)},
            {
                "path": "/root/chameleon_a10_cpu_worker.py",
                "permissions": "0700",
                "content": cpu_worker,
            },
            {
                "path": "/root/chameleon_a10_worker.py",
                "permissions": "0700",
                "content": shared_worker,
            },
        ],
        "runcmd": [
            ["bash", "-lc", "systemctl disable --now ssh.socket ssh.service 2>/dev/null || true"],
            [
                "systemd-run",
                "--unit=a10-cpu-hard-stop",
                "--on-calendar=" + stop.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "stop",
                "a10-cpu-worker.service",
            ],
            [
                "systemd-run",
                "--unit=a10-cpu-guest-poweroff",
                "--on-calendar=" + (stop + timedelta(seconds=25)).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "poweroff",
            ],
            [
                "systemd-run",
                "--unit=a10-cpu-worker",
                "--property=Restart=no",
                "--property=KillMode=control-group",
                "--property=TimeoutStopSec=5",
                "--property=StandardOutput=journal+console",
                "--property=StandardError=journal",
                "/usr/bin/python3",
                "-u",
                "/root/chameleon_a10_cpu_worker.py",
            ],
        ],
    }
    return base64.b64encode(("#cloud-config\n" + json.dumps(document)).encode()).decode()


def owned_server(server: Any, lease_id: str) -> bool:
    return bool(
        server.name == NAME
        and server.metadata.get("vlm_study") == STUDY
        and server.metadata.get("vlm_role") == ROLE
        and server.metadata.get("vlm_lease_id") == lease_id
    )


def verify_binding(saved: dict[str, Any], live: dict[str, Any]) -> None:
    if live["id"] != saved["id"] or any(
        live["reservations"][0][key] != saved["reservations"][0][key] for key in ("id", "flavor_id")
    ):
        raise ValueError("original CPU lease/generated-flavor binding changed")


def record_boot_volume(conn: Any, server_id: str) -> bool:
    server, lease_id = conn.compute.get_server(server_id), read("lease.json")["id"]
    if server.id != server_id or not owned_server(server, lease_id):
        raise ValueError("CPU server ownership differs")
    volumes = getattr(server, "attached_volumes", []) or []
    if not volumes:
        return False
    if len(volumes) != 1:
        raise ValueError("exactly one positively owned CPU boot volume required")
    volume = conn.block_storage.get_volume(volumes[0]["id"])
    if volume.size != 200 or not any(a.get("server_id") == server_id for a in volume.attachments):
        raise ValueError("CPU boot-volume attachment differs")
    if (ROOT / "volume.json").exists() and (
        read("volume.json")["id"],
        read("volume.json")["server_id"],
    ) != (volume.id, server_id):
        raise ValueError("recorded CPU boot identity changed")
    save(
        "volume.json",
        {
            "id": volume.id,
            "server_id": server_id,
            "size": 200,
            "study": STUDY,
            "role": ROLE,
            "lease_id": lease_id,
            "ownership_proof": "live_owned_server_attachment",
        },
    )
    return True


def security_group(conn: Any) -> dict[str, Any]:
    if (ROOT / "security-group.json").exists():
        group = conn.network.get_security_group(read("security-group.json")["id"])
    elif (ROOT / "security-group-intent.json").exists():
        groups = [
            group
            for group in conn.network.security_groups(name=NAME + "-outbound")
            if group.name == NAME + "-outbound" and group.description == STUDY + ":" + ROLE
        ]
        if len(groups) != 1:
            raise RuntimeError("CPU security-group request unresolved; no duplicate creation")
        group = groups[0]
    else:
        save("security-group-intent.json", {"name": NAME + "-outbound"})
        group = conn.network.create_security_group(
            name=NAME + "-outbound", description=STUDY + ":" + ROLE
        )
    if group.name != NAME + "-outbound" or group.description != STUDY + ":" + ROLE:
        raise ValueError("CPU security-group ownership differs")
    record = save("security-group.json", {"id": group.id})
    rules = list(conn.network.security_group_rules(security_group_id=group.id))
    if not any(rule.direction == "egress" for rule in rules) or any(
        rule.direction == "ingress" for rule in rules
    ):
        raise ValueError("CPU security group must have egress and no ingress")
    return record


def launch() -> dict[str, Any]:
    approved, staged = approval(), read("staged.json")
    conn, endpoint, reservation = connect()
    saved = read("lease.json")
    lease = lease_api(conn, reservation, "GET", "/leases/" + saved["id"])["lease"]
    start, end = provider_date(lease["start_date"]), provider_date(lease["end_date"])
    verify_lease(lease, active=True)
    verify_binding(saved, lease)
    if not start <= now() < end - timedelta(minutes=30):
        raise ValueError("outside the original CPU launch window")
    servers = list(conn.compute.servers())
    owned = [server for server in servers if owned_server(server, lease["id"])]
    if (ROOT / "instance.json").exists() or (ROOT / "launch-intent.json").exists():
        if len(servers) == len(owned) == 1 and (
            not (ROOT / "instance.json").exists() or read("instance.json")["id"] == owned[0].id
        ):
            result = save("instance.json", {"id": owned[0].id, "name": NAME})
            return {**result, "boot_volume_recorded": record_boot_volume(conn, owned[0].id)}
        raise RuntimeError("CPU launch already attempted; no replacement is permitted")
    if servers:
        raise RuntimeError("existing project compute blocks the CPU launch")
    bearer, expires = helpers.token(conn, end)
    verify_flavor(conn)
    for record in (staged["code"], *staged["archives"].values()):
        verify_image(conn, record)
    if (
        conn.image.get_image(BOOT).status != "active"
        or conn.network.get_network(NETWORK).id != NETWORK
    ):
        raise ValueError("verified CPU boot image or network unavailable")
    cpu_worker, shared_worker = worker_texts(staged)
    cfg = {
        **approved,
        "token": bearer,
        "token_expires_at": expires,
        "image_endpoint": endpoint,
        "lease_id": lease["id"],
        "lease_starts_at": start.isoformat(),
        "lease_ends_at": end.isoformat(),
        "code": staged["code"],
        "archives": staged["archives"],
        "root": "/srv/a10-cpu",
    }
    group = security_group(conn)
    spec = {
        "name": NAME,
        "flavor_id": lease["reservations"][0]["flavor_id"],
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
        "security_groups": [{"name": group["id"]}],
        "metadata": {"vlm_study": STUDY, "vlm_role": ROLE, "vlm_lease_id": lease["id"]},
        "user_data": cloudinit(cfg, cpu_worker, shared_worker),
    }
    if len(spec["user_data"]) > 65535:
        raise ValueError("CPU cloud-init user data exceeds the provider's 65535-byte limit")
    save(
        "launch-intent.json",
        {
            "name": NAME,
            "lease_id": lease["id"],
            "cpu_worker_sha256": staged["cpu_worker_sha256"],
            "shared_worker_sha256": staged["shared_worker_sha256"],
        },
    )
    server = conn.compute.create_server(**spec)
    result = save("instance.json", {"id": server.id, "name": server.name})
    return {**result, "boot_volume_recorded": record_boot_volume(conn, server.id)}


def status() -> dict[str, Any]:
    conn, _, endpoint = connect()
    lease = lease_api(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
    server = (
        conn.compute.find_server(read("instance.json")["id"], ignore_missing=True)
        if (ROOT / "instance.json").exists()
        else None
    )
    if server:
        record_boot_volume(conn, server.id)
    return {
        "lease_status": lease["status"],
        "lease_ends_at": lease["end_date"],
        "server_status": server.status if server else "ABSENT",
        "extensions_allowed": False,
        "boot_volume_recorded": (ROOT / "volume.json").exists(),
    }


def verify_preservation(conn: Any, manifest: dict[str, Any]) -> None:
    if (
        manifest.get("study") != STUDY
        or manifest.get("role") != ROLE
        or manifest.get("lease_id") != read("lease.json")["id"]
        or manifest.get("producer_source_sha256") != SOURCE
        or manifest.get("config_sha256") != CONFIG
        or manifest.get("raw_artifact_downloads_allowed") is not False
        or manifest.get("model_inference_performed") is not False
        or manifest.get("gpu_count") != 0
        or manifest.get("max_cpu_hours") != 2
        or manifest.get("max_service_units") != 0.6
        or manifest.get("status") not in ("completed", "partial")
    ):
        raise ValueError("CPU result manifest scope differs")
    if manifest["status"] == "completed" and not re.fullmatch(
        r"[0-9a-f]{64}", manifest.get("prepared_manifest_sha256", "") or ""
    ):
        raise ValueError("completed CPU preparation requires its prepared manifest hash")
    verify_image(
        conn,
        manifest["derived_preservation"],
        kind="cpu-derived-archive" if manifest["status"] == "completed" else "cpu-partial-archive",
    )
    verify_image(conn, manifest["aggregate_bundle"], kind="cpu-aggregate")


def collect(output: Path) -> dict[str, Any]:
    conn, endpoint, _ = connect()
    lease_id = read("lease.json")["id"]
    matches = [
        image
        for image in conn.image.images(is_hidden=True)
        if helpers.prop(image, "vlm_study") == STUDY
        and helpers.prop(image, "vlm_lease_id") == lease_id
        and helpers.prop(image, "vlm_kind") == "cpu-derived-manifest"
        and image.status == "active"
    ]
    if len(matches) != 1:
        raise RuntimeError("one private CPU derived manifest required; raw downloads forbidden")
    manifest = dict(
        json.loads(
            small_download(
                conn,
                endpoint,
                helpers.image_record(matches[0]),
                "cpu-derived-manifest",
                10 * 1024**2,
            )
        )
    )
    verify_preservation(conn, manifest)
    files = {record["name"]: record for record in manifest["files"]}
    if len(files) != len(manifest["files"]) or not set(files).issubset(PUBLIC):
        raise ValueError("unexpected or duplicate CPU aggregate filename")
    if manifest["status"] == "completed" and set(files) != PUBLIC:
        raise ValueError("completed CPU preparation requires all eight aggregate files")
    data = small_download(
        conn, endpoint, manifest["aggregate_bundle"], "cpu-aggregate", 100 * 1024**2
    )
    payloads = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if (
                not member.isfile()
                or member.name not in files
                or member.name in payloads
                or not 0 <= member.size <= 10 * 1024**2
            ):
                raise ValueError("unsafe or private CPU aggregate member")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("missing CPU aggregate payload")
            content = handle.read(10 * 1024**2 + 1)
            record = files[member.name]
            if (
                len(content) != member.size
                or member.size != record["bytes"]
                or hashlib.sha256(content).hexdigest() != record["sha256"]
            ):
                raise ValueError("CPU aggregate member size/hash differs")
            payloads[member.name] = content
    if set(payloads) != set(files):
        raise ValueError("incomplete CPU aggregate bundle")
    for name, content in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError("refusing to overwrite different CPU evidence")
    output.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        (output / name).write_bytes(content)
    save("result-manifest.json", manifest)
    return {
        "status": manifest["status"],
        "aggregate_files": len(files),
        "raw_archives_downloaded": False,
        "model_inference_performed": False,
    }


def cleanup() -> dict[str, Any]:
    conn, _, endpoint = connect()
    manifest = read("result-manifest.json")
    verify_preservation(conn, manifest)
    staged = read("staged.json")
    for record in (staged["code"], *staged["archives"].values()):
        verify_image(conn, record)
    if not (ROOT / "instance.json").exists():
        raise RuntimeError("owned CPU server identity missing; cleanup blocked")
    server_id, lease_id = read("instance.json")["id"], read("lease.json")["id"]
    server = conn.compute.find_server(server_id, ignore_missing=True)
    if server:
        if not owned_server(server, lease_id):
            raise ValueError("server outside owned CPU scope")
        record_boot_volume(conn, server.id)
    if not (ROOT / "volume.json").exists():
        raise RuntimeError("positively owned CPU boot-volume identity unknown; cleanup blocked")
    owned = read("volume.json")
    if any(
        owned.get(key) != value
        for key, value in {
            "server_id": server_id,
            "study": STUDY,
            "role": ROLE,
            "lease_id": lease_id,
            "size": 200,
            "ownership_proof": "live_owned_server_attachment",
        }.items()
    ):
        raise ValueError("CPU boot-volume ownership proof differs")
    if server:
        conn.compute.delete_server(server)
        conn.compute.wait_for_delete(server, wait=55, interval=5)
    volume = conn.block_storage.find_volume(owned["id"], ignore_missing=True)
    if volume:
        if volume.size != 200 or volume.attachments:
            raise ValueError("only the detached owned CPU boot volume may be removed")
        if getattr(volume, "status", "") != "deleting":
            conn.block_storage.delete_volume(volume)
    response = conn.session.delete(endpoint + "/leases/" + lease_id, timeout=60, raise_exc=False)
    if response.status_code not in (200, 202, 204, 404):
        response.raise_for_status()
    if (ROOT / "security-group.json").exists():
        group = conn.network.find_security_group(
            read("security-group.json")["id"], ignore_missing=True
        )
        if group:
            if group.name != NAME + "-outbound" or group.description != STUDY + ":" + ROLE:
                raise ValueError("security group outside CPU scope")
            conn.network.delete_security_group(group, ignore_missing=True)
    remaining = bool(
        conn.compute.find_server(server_id, ignore_missing=True)
        or conn.block_storage.find_volume(owned["id"], ignore_missing=True)
    )
    if (ROOT / "security-group.json").exists():
        remaining |= bool(
            conn.network.find_security_group(read("security-group.json")["id"], ignore_missing=True)
        )
    live = conn.session.get(endpoint + "/leases/" + lease_id, timeout=60, raise_exc=False)
    if live.status_code == 404:
        inactive = True
    else:
        live.raise_for_status()
        inactive = live.json()["lease"]["status"] in ("TERMINATED", "DELETED")
    return save(
        "cleanup.json",
        {
            "owned_resources_remaining": remaining or not inactive,
            "lease_inactive": inactive,
            "private_derived_archive_preserved": True,
            "preparation_status": manifest["status"],
            "model_inference_performed": False,
            "unrelated_volumes_modified": False,
            "credentials_created_or_revoked": False,
        },
    )


def enrichment_lease(conn: Any, endpoint: str) -> dict[str, Any]:
    saved = read("lease.json")
    lease = lease_api(conn, endpoint, "GET", "/leases/" + saved["id"])["lease"]
    verify_lease(lease, active=True)
    verify_binding(saved, lease)
    if (provider_date(lease["end_date"]) - now()).total_seconds() < 900:
        raise ValueError("enrichment requires at least 15 minutes in the existing CPU lease")
    return dict(lease)


def source_publications(conn: Any, endpoint: str) -> tuple[dict[str, Any], dict[str, Any]]:
    original = read("result-manifest.json")
    if original["status"] != "completed":
        raise ValueError("enrichment requires completed original CPU preparation")
    verify_preservation(conn, original)
    images = [
        image
        for image in conn.image.images(is_hidden=True)
        if helpers.prop(image, "vlm_kind") == "cpu-derived-manifest"
        and helpers.prop(image, "vlm_study") == STUDY
        and helpers.prop(image, "vlm_lease_id") == read("lease.json")["id"]
        and image.status == "active"
    ]
    if len(images) != 1:
        raise ValueError("one original published CPU manifest required")
    record = helpers.image_record(images[0])
    published = json.loads(
        small_download(conn, endpoint, record, "cpu-derived-manifest", 10 * 1024**2)
    )
    if published != original:
        raise ValueError("original CPU manifest differs from its published bytes")
    files = {item["name"]: item for item in original["files"]}
    if len(files) != len(original["files"]) or set(files) != PUBLIC:
        raise ValueError("all eight original CPU aggregates must be preserved")
    data = small_download(
        conn, endpoint, original["aggregate_bundle"], "cpu-aggregate", 100 * 1024**2
    )
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if (
                not member.isfile()
                or member.name not in files
                or member.name in seen
                or not 0 <= member.size <= 10 * 1024**2
            ):
                raise ValueError("unsafe original CPU aggregate member")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("missing original CPU aggregate bytes")
            content = handle.read(10 * 1024**2 + 1)
            expected = files[member.name]
            if (
                len(content) != member.size
                or member.size != expected["bytes"]
                or hashlib.sha256(content).hexdigest() != expected["sha256"]
            ):
                raise ValueError("original CPU aggregate hash differs")
            seen.add(member.name)
    if seen != PUBLIC:
        raise ValueError("original CPU aggregate bundle is incomplete")
    return dict(original), dict(record)


def source_volume(conn: Any, *, attached: bool) -> dict[str, Any]:
    original, server_id, lease_id = (
        read("volume.json"),
        read("instance.json")["id"],
        read("lease.json")["id"],
    )
    expected = {
        "server_id": server_id,
        "study": STUDY,
        "role": ROLE,
        "lease_id": lease_id,
        "size": 200,
        "ownership_proof": "live_owned_server_attachment",
    }
    if any(original.get(key) != value for key, value in expected.items()):
        raise ValueError("positive original CPU boot-volume ownership is required")
    volume = conn.block_storage.get_volume(original["id"])
    if volume.size != 200:
        raise ValueError("original CPU volume size differs")
    if attached:
        server = conn.compute.get_server(server_id)
        if (
            not owned_server(server, lease_id)
            or [item["id"] for item in getattr(server, "attached_volumes", [])] != [volume.id]
            or not any(item.get("server_id") == server_id for item in volume.attachments)
        ):
            raise ValueError("original CPU volume must have its live owned attachment")
    elif volume.attachments:
        raise ValueError("the same original CPU volume must be detached")
    return dict(original)


def enrichment_texts(staged: dict[str, Any]) -> tuple[str, str]:
    texts = []
    for prefix in ("audit_worker", "label_code", "shared_worker"):
        text = Path(staged[prefix + "_path"]).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != staged[prefix + "_sha256"]:
            raise ValueError("staged enrichment code changed")
        texts.append(text)
    return texts[0], texts[2]


def enrichment_config(
    conn: Any, endpoint: str, lease: dict[str, Any], staged: dict[str, Any]
) -> dict[str, Any]:
    bearer, expires = helpers.token(conn, provider_date(lease["end_date"]))
    return {
        **approval(),
        "role": ENRICHMENT_ROLE,
        "token": bearer,
        "token_expires_at": expires,
        "image_endpoint": endpoint,
        "lease_id": lease["id"],
        "lease_starts_at": provider_date(lease["start_date"]).isoformat(),
        "lease_ends_at": provider_date(lease["end_date"]).isoformat(),
        "source_cpu_manifest": staged["source_cpu_manifest"],
        "source_cpu_archive": staged["source_cpu_archive"],
        "prepared_manifest_sha256": staged["prepared_manifest_sha256"],
        "helper_sha256": staged["label_code_sha256"],
        "label_code": staged["label_code"],
        "root": "/srv/a10-cpu",
        "python": "/srv/a10-cpu/environment/bin/python",
    }


def enrichment_cloudinit(
    cfg: dict[str, Any], audit_worker: str, shared_worker: str, *, publication_repair: bool = False
) -> str:
    stop = helpers.date(cfg["lease_ends_at"]) - timedelta(seconds=30)
    config_path = (
        "/root/a10-publication-repair.json"
        if publication_repair
        else "/root/a10-enrichment-cloud.json"
    )
    worker_path = (
        "/root/chameleon_a10_label_publish_worker.py"
        if publication_repair
        else "/root/chameleon_a10_enrichment_worker.py"
    )
    unit = "a10-publication-repair" if publication_repair else "a10-enrichment"
    document = {
        "write_files": [
            {
                "path": config_path,
                "permissions": "0600",
                "content": json.dumps(cfg),
            },
            {
                "path": worker_path,
                "permissions": "0700",
                "content": audit_worker,
            },
            {
                "path": "/root/chameleon_a10_worker.py",
                "permissions": "0700",
                "content": shared_worker,
            },
        ],
        "runcmd": [
            ["bash", "-lc", "systemctl disable --now ssh.socket ssh.service 2>/dev/null || true"],
            [
                "systemd-run",
                "--unit=" + unit + "-hard-stop",
                "--on-calendar=" + stop.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "stop",
                unit + "-worker.service",
            ],
            [
                "systemd-run",
                "--unit=" + unit + "-poweroff",
                "--on-calendar=" + (stop + timedelta(seconds=25)).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "poweroff",
            ],
            [
                "systemd-run",
                "--unit=" + unit + "-worker",
                "--property=Restart=no",
                "--property=KillMode=control-group",
                "--property=TimeoutStopSec=5",
                "--property=StandardOutput=journal+console",
                "--property=StandardError=journal",
                "/usr/bin/python3",
                "-u",
                worker_path,
                "--config",
                config_path,
            ],
        ],
    }
    # Cloud-init accepts gzip user data; the separately pinned helper code is fetched remotely.
    payload = base64.b64encode(
        gzip.compress(("#cloud-config\n" + json.dumps(document)).encode(), mtime=0)
    ).decode()
    if len(payload) > 65535:
        raise ValueError("enrichment cloud-init exceeds the provider user-data limit")
    return payload


def stage_enrichment(args: argparse.Namespace) -> dict[str, Any]:
    approval()
    conn, endpoint, reservation = connect()
    lease = enrichment_lease(conn, reservation)
    original, source_record = source_publications(conn, endpoint)
    volume = source_volume(conn, attached=True)
    staged = read("staged.json")
    result = {
        "study": STUDY,
        "role": ENRICHMENT_ROLE,
        "source_cpu_manifest": source_record,
        "source_cpu_archive": original["derived_preservation"],
        "prepared_manifest_sha256": original["prepared_manifest_sha256"],
        "volume_id": volume["id"],
        "original_server_id": read("instance.json")["id"],
        "lease_id": lease["id"],
        "generated_flavor_id": lease["reservations"][0]["flavor_id"],
    }
    for prefix, path in (
        ("audit_worker", args.audit_worker),
        ("label_code", args.label_code),
        ("shared_worker", Path(staged["shared_worker_path"])),
    ):
        result[prefix + "_path"] = str(path.resolve())
        result[prefix + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if result["shared_worker_sha256"] != staged["shared_worker_sha256"]:
        raise ValueError("enrichment requires the unchanged shared worker")
    label_record = dict(json.loads(args.label_code_record.read_text()))
    if (
        label_record["bytes"] != args.label_code.stat().st_size
        or not 0 < label_record["bytes"] <= 1024**2
        or label_record["sha256"] != result["label_code_sha256"]
        or label_record["sha512"] != hashlib.sha512(args.label_code.read_bytes()).hexdigest()
    ):
        raise ValueError("reviewed label code differs from its private publication")
    verify_image(conn, label_record, kind="label-audit-code")
    result["label_code"] = label_record
    enrichment_cloudinit(
        enrichment_config(conn, endpoint, lease, result), *enrichment_texts(result)
    )
    if (ROOT / "enrichment-staged.json").exists():
        if read("enrichment-staged.json") != result:
            raise ValueError("enrichment staging is immutable")
        return result
    if any(
        (ROOT / name).exists()
        for name in (
            "enrichment-retire-intent.json",
            "enrichment-launch-intent.json",
            "enrichment-instance.json",
        )
    ):
        raise RuntimeError("existing enrichment intent cannot be restaged")
    return save("enrichment-staged.json", result)


def enrichment_owned(server: Any, lease_id: str) -> bool:
    return bool(
        server.name == ENRICHMENT_NAME
        and server.metadata.get("vlm_study") == STUDY
        and server.metadata.get("vlm_role") == ENRICHMENT_ROLE
        and server.metadata.get("vlm_lease_id") == lease_id
    )


def record_enrichment_volume(
    conn: Any, server_id: str, *, publication_repair: bool = False
) -> bool:
    prefix = "publication-repair" if publication_repair else "enrichment"
    staged, server = read(prefix + "-staged.json"), conn.compute.get_server(server_id)
    owner_check = repair_owned if publication_repair else enrichment_owned
    if server.id != server_id or not owner_check(server, staged["lease_id"]):
        raise ValueError("enrichment server ownership differs")
    volumes = getattr(server, "attached_volumes", []) or []
    if not volumes:
        return False
    if [item["id"] for item in volumes] != [staged["volume_id"]]:
        raise ValueError("enrichment must reuse exactly the original owned CPU volume")
    volume = conn.block_storage.get_volume(staged["volume_id"])
    if volume.size != 200 or not any(
        item.get("server_id") == server_id for item in volume.attachments
    ):
        raise ValueError("enrichment volume attachment differs")
    save(
        prefix + "-volume.json",
        {
            "id": volume.id,
            "server_id": server_id,
            "size": 200,
            "study": STUDY,
            "role": REPAIR_ROLE if publication_repair else ENRICHMENT_ROLE,
            "lease_id": staged["lease_id"],
            "ownership_proof": "live_owned_server_attachment",
        },
    )
    return True


def enrich() -> dict[str, Any]:
    staged = read("enrichment-staged.json")
    if (
        staged["volume_id"] != read("volume.json")["id"]
        or staged["original_server_id"] != read("instance.json")["id"]
    ):
        raise ValueError("enrichment must retain the original CPU server/volume identity")
    conn, endpoint, reservation = connect()
    lease = enrichment_lease(conn, reservation)
    if (lease["id"], lease["reservations"][0]["flavor_id"]) != (
        staged["lease_id"],
        staged["generated_flavor_id"],
    ):
        raise ValueError("enrichment cannot rebind the accepted CPU reservation")
    servers = list(conn.compute.servers())
    existing = [server for server in servers if enrichment_owned(server, lease["id"])]
    if (ROOT / "enrichment-launch-intent.json").exists() or (
        ROOT / "enrichment-instance.json"
    ).exists():
        if len(servers) == len(existing) == 1 and (
            not (ROOT / "enrichment-instance.json").exists()
            or read("enrichment-instance.json")["id"] == existing[0].id
        ):
            result = save(
                "enrichment-instance.json", {"id": existing[0].id, "name": ENRICHMENT_NAME}
            )
            return {
                **result,
                "boot_volume_recorded": record_enrichment_volume(conn, existing[0].id),
            }
        raise RuntimeError("enrichment launch already attempted; no replacement is permitted")
    original, source_record = source_publications(conn, endpoint)
    if (
        source_record != staged["source_cpu_manifest"]
        or original["derived_preservation"] != staged["source_cpu_archive"]
        or original["prepared_manifest_sha256"] != staged["prepared_manifest_sha256"]
    ):
        raise ValueError("enrichment source publication changed")
    texts = enrichment_texts(staged)
    verify_image(conn, staged["label_code"], kind="label-audit-code")
    user_data = enrichment_cloudinit(enrichment_config(conn, endpoint, lease, staged), *texts)
    if any(server.id != staged["original_server_id"] for server in servers):
        raise RuntimeError("other project compute blocks the same-volume CPU handoff")
    old = conn.compute.find_server(staged["original_server_id"], ignore_missing=True)
    if old:
        if not owned_server(old, lease["id"]):
            raise ValueError("original CPU server ownership differs")
        source_volume(conn, attached=True)
    elif not (ROOT / "enrichment-retire-intent.json").exists():
        raise RuntimeError("original CPU disappeared before a recorded handoff")
    save(
        "enrichment-retire-intent.json",
        {
            "server_id": staged["original_server_id"],
            "volume_id": staged["volume_id"],
            "lease_id": lease["id"],
        },
    )
    if old:
        conn.compute.delete_server(old)
        conn.compute.wait_for_delete(old, wait=55, interval=5)
    if list(conn.compute.servers()):
        raise RuntimeError("all original CPU compute must be gone before enrichment launch")
    until = time.monotonic() + 55
    while True:
        volume = conn.block_storage.get_volume(staged["volume_id"])
        if volume.size != 200:
            raise ValueError("original CPU volume size changed")
        if not volume.attachments and getattr(volume, "status", "available") == "available":
            break
        if time.monotonic() >= until:
            raise RuntimeError("retained CPU volume is not detached; no replacement launched")
        time.sleep(2)
    source_volume(conn, attached=False)
    enrichment_lease(conn, reservation)
    group = conn.network.get_security_group(read("security-group.json")["id"])
    if group.name != NAME + "-outbound" or group.description != STUDY + ":" + ROLE:
        raise ValueError("only the original CPU outbound group may be reused")
    rules = list(conn.network.security_group_rules(security_group_id=group.id))
    if not any(rule.direction == "egress" for rule in rules) or any(
        rule.direction == "ingress" for rule in rules
    ):
        raise ValueError("enrichment requires the unchanged outbound-only group")
    save(
        "enrichment-retired-original.json",
        {
            "server_id": staged["original_server_id"],
            "retained_volume_id": staged["volume_id"],
            "verified_at": now().isoformat(),
        },
    )
    spec = {
        "name": ENRICHMENT_NAME,
        "flavor_id": staged["generated_flavor_id"],
        "block_device_mapping_v2": [
            {
                "boot_index": 0,
                "uuid": staged["volume_id"],
                "source_type": "volume",
                "destination_type": "volume",
                "delete_on_termination": False,
            }
        ],
        "config_drive": True,
        "networks": [{"uuid": NETWORK}],
        "security_groups": [{"name": group.id}],
        "metadata": {"vlm_study": STUDY, "vlm_role": ENRICHMENT_ROLE, "vlm_lease_id": lease["id"]},
        "user_data": user_data,
    }
    save(
        "enrichment-launch-intent.json",
        {
            "name": ENRICHMENT_NAME,
            "volume_id": staged["volume_id"],
            "lease_id": lease["id"],
            "audit_worker_sha256": staged["audit_worker_sha256"],
            "label_code_sha256": staged["label_code_sha256"],
        },
    )
    server = conn.compute.create_server(**spec)
    result = save("enrichment-instance.json", {"id": server.id, "name": server.name})
    return {**result, "boot_volume_recorded": record_enrichment_volume(conn, server.id)}


def status_enrichment() -> dict[str, Any]:
    conn, _, endpoint = connect()
    lease = lease_api(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
    server = (
        conn.compute.find_server(read("enrichment-instance.json")["id"], ignore_missing=True)
        if (ROOT / "enrichment-instance.json").exists()
        else None
    )
    if server:
        record_enrichment_volume(conn, server.id)
    return {
        "lease_status": lease["status"],
        "lease_ends_at": lease["end_date"],
        "server_status": server.status if server else "ABSENT",
        "boot_volume_recorded": (ROOT / "enrichment-volume.json").exists(),
        "new_reservation_created": False,
    }


def verify_enrichment(conn: Any, manifest: dict[str, Any]) -> None:
    staged = read("enrichment-staged.json")
    expected = {
        "study": STUDY,
        "role": ENRICHMENT_ROLE,
        "lease_id": staged["lease_id"],
        "source_cpu_manifest": staged["source_cpu_manifest"],
        "source_cpu_archive": staged["source_cpu_archive"],
        "prepared_manifest_sha256": staged["prepared_manifest_sha256"],
        "helper_sha256": staged["label_code_sha256"],
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "model_inference_performed": False,
        "raw_artifact_downloads_allowed": False,
    }
    if any(manifest.get(key) != value for key, value in expected.items()) or manifest.get(
        "status"
    ) not in ("completed", "partial"):
        raise ValueError("enrichment publication differs from the staged private source")
    verify_image(conn, manifest["private_archive"], kind="cpu-label-audit-archive")
    if manifest.get("aggregate") is not None:
        verify_image(conn, manifest["aggregate"], kind="cpu-label-audit-aggregate")
    elif manifest["status"] == "completed":
        raise ValueError("completed enrichment requires its aggregate publication")


def collect_enrichment(output: Path) -> dict[str, Any]:
    conn, endpoint, _ = connect()
    images = [
        image
        for image in conn.image.images(is_hidden=True)
        if helpers.prop(image, "vlm_kind") == "cpu-label-audit-manifest"
        and helpers.prop(image, "vlm_study") == STUDY
        and helpers.prop(image, "vlm_lease_id") == read("lease.json")["id"]
        and image.status == "active"
    ]
    if len(images) != 1:
        raise RuntimeError("one enrichment manifest required; private payload downloads forbidden")
    manifest = dict(
        json.loads(
            small_download(
                conn,
                endpoint,
                helpers.image_record(images[0]),
                "cpu-label-audit-manifest",
                10 * 1024**2,
            )
        )
    )
    verify_enrichment(conn, manifest)
    if manifest.get("aggregate") is not None:
        data = small_download(
            conn, endpoint, manifest["aggregate"], "cpu-label-audit-aggregate", 10 * 1024**2
        )
        json.loads(data)
        output.mkdir(parents=True, exist_ok=True)
        path = output / "label-audit-aggregate.json"
        if path.exists() and path.read_bytes() != data:
            raise ValueError("refusing to overwrite different enrichment evidence")
        path.write_bytes(data)
    save("enrichment-result-manifest.json", manifest)
    return {
        "status": manifest["status"],
        "aggregate_files": int(manifest.get("aggregate") is not None),
        "private_payload_downloaded": False,
        "model_inference_performed": False,
    }


def cleanup_enrichment(*, publication_repair: bool = False) -> dict[str, Any]:
    conn, endpoint, reservation = connect()
    source_publications(conn, endpoint)
    prefix = "publication-repair" if publication_repair else "enrichment"
    manifest, staged = read(prefix + "-result-manifest.json"), read(prefix + "-staged.json")
    (verify_publication_repair if publication_repair else verify_enrichment)(conn, manifest)
    if conn.compute.find_server(staged["original_server_id"], ignore_missing=True):
        raise RuntimeError("original CPU server must already be retired")
    if publication_repair and conn.compute.find_server(
        staged["retired_server_id"], ignore_missing=True
    ):
        raise RuntimeError("the first enrichment server must already be retired")
    server_id = read(prefix + "-instance.json")["id"]
    server = conn.compute.find_server(server_id, ignore_missing=True)
    if server:
        record_enrichment_volume(conn, server.id, publication_repair=publication_repair)
    if not (ROOT / (prefix + "-volume.json")).exists():
        raise RuntimeError("positive enrichment volume ownership is unknown; cleanup blocked")
    owned = read(prefix + "-volume.json")
    expected = {
        "id": staged["volume_id"],
        "server_id": server_id,
        "size": 200,
        "study": STUDY,
        "role": REPAIR_ROLE if publication_repair else ENRICHMENT_ROLE,
        "lease_id": staged["lease_id"],
        "ownership_proof": "live_owned_server_attachment",
    }
    if owned != expected:
        raise ValueError("only the same positively owned enrichment volume may be deleted")
    if server:
        conn.compute.delete_server(server)
        conn.compute.wait_for_delete(server, wait=55, interval=5)
    volume = conn.block_storage.find_volume(owned["id"], ignore_missing=True)
    if volume:
        if volume.size != 200 or volume.attachments:
            raise ValueError("enrichment cleanup requires the detached owned volume")
        if getattr(volume, "status", "") != "deleting":
            conn.block_storage.delete_volume(volume)
    response = conn.session.delete(
        reservation + "/leases/" + staged["lease_id"], timeout=60, raise_exc=False
    )
    if response.status_code not in (200, 202, 204, 404):
        response.raise_for_status()
    group_id = read("security-group.json")["id"]
    group = conn.network.find_security_group(group_id, ignore_missing=True)
    if group:
        if group.name != NAME + "-outbound" or group.description != STUDY + ":" + ROLE:
            raise ValueError("enrichment may delete only the original CPU outbound group")
        conn.network.delete_security_group(group, ignore_missing=True)
    remaining = bool(
        conn.compute.find_server(server_id, ignore_missing=True)
        or conn.block_storage.find_volume(owned["id"], ignore_missing=True)
        or conn.network.find_security_group(group_id, ignore_missing=True)
    )
    live = conn.session.get(
        reservation + "/leases/" + staged["lease_id"], timeout=60, raise_exc=False
    )
    if live.status_code == 404:
        inactive = True
    else:
        live.raise_for_status()
        inactive = live.json()["lease"]["status"] in ("TERMINATED", "DELETED")
    return save(
        prefix + "-cleanup.json",
        {
            "owned_resources_remaining": remaining or not inactive,
            "lease_inactive": inactive,
            "original_and_enriched_private_archives_preserved": True,
            "new_reservation_created": False,
            "model_inference_performed": False,
            "unrelated_volumes_modified": False,
        },
    )


def repair_owned(server: Any, lease_id: str) -> bool:
    return bool(
        server.name == REPAIR_NAME
        and server.metadata.get("vlm_study") == STUDY
        and server.metadata.get("vlm_role") == REPAIR_ROLE
        and server.metadata.get("vlm_lease_id") == lease_id
    )


def repair_source_volume(conn: Any) -> dict[str, Any]:
    source = read("enrichment-volume.json")
    server_id = read("enrichment-instance.json")["id"]
    staged = read("enrichment-staged.json")
    expected = {
        "id": staged["volume_id"],
        "server_id": server_id,
        "size": 200,
        "study": STUDY,
        "role": ENRICHMENT_ROLE,
        "lease_id": staged["lease_id"],
        "ownership_proof": "live_owned_server_attachment",
    }
    if source != expected or source["id"] != read("volume.json")["id"]:
        raise ValueError("publication repair requires the positively owned original CPU volume")
    server = conn.compute.get_server(server_id)
    volume = conn.block_storage.get_volume(source["id"])
    if (
        not enrichment_owned(server, staged["lease_id"])
        or [item["id"] for item in getattr(server, "attached_volumes", [])] != [source["id"]]
        or volume.size != 200
        or not any(item.get("server_id") == server_id for item in volume.attachments)
    ):
        raise ValueError("publication repair source attachment differs")
    return dict(source)


def repair_texts(staged: dict[str, Any]) -> tuple[str, str]:
    texts = []
    for prefix in ("publication_worker", "shared_worker"):
        text = Path(staged[prefix + "_path"]).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != staged[prefix + "_sha256"]:
            raise ValueError("staged publication-only worker changed")
        texts.append(text)
    return texts[0], texts[1]


def repair_config(
    conn: Any, endpoint: str, lease: dict[str, Any], staged: dict[str, Any]
) -> dict[str, Any]:
    return {
        **enrichment_config(conn, endpoint, lease, staged),
        "existing_private_archive": staged["existing_private_archive"],
        "export_caps": EXPORT_CAPS,
        "publication_only": True,
    }


def stage_publication_repair(args: argparse.Namespace) -> dict[str, Any]:
    conn, endpoint, reservation = connect()
    lease = enrichment_lease(conn, reservation)
    original, original_record = source_publications(conn, endpoint)
    source = repair_source_volume(conn)
    previous = read("enrichment-staged.json")
    if (
        original_record != previous["source_cpu_manifest"]
        or original["derived_preservation"] != previous["source_cpu_archive"]
    ):
        raise ValueError("original published CPU source changed")
    record = dict(json.loads(args.existing_private_record.read_text()))
    verify_image(conn, record, kind="cpu-label-audit-archive")
    result = {
        **previous,
        "role": REPAIR_ROLE,
        "existing_private_archive": record,
        "retired_server_id": source["server_id"],
        "publication_worker_path": str(args.repair_worker.resolve()),
        "publication_worker_sha256": hashlib.sha256(args.repair_worker.read_bytes()).hexdigest(),
    }
    enrichment_cloudinit(
        repair_config(conn, endpoint, lease, result), *repair_texts(result), publication_repair=True
    )
    if (ROOT / "publication-repair-staged.json").exists():
        if read("publication-repair-staged.json") != result:
            raise ValueError("publication repair staging is immutable")
        return result
    if any(
        (ROOT / name).exists()
        for name in (
            "publication-repair-retire-intent.json",
            "publication-repair-launch-intent.json",
            "publication-repair-instance.json",
        )
    ):
        raise RuntimeError("existing publication repair intent cannot be replaced")
    return save("publication-repair-staged.json", result)


def publication_repair() -> dict[str, Any]:
    staged = read("publication-repair-staged.json")
    conn, endpoint, reservation = connect()
    lease = enrichment_lease(conn, reservation)
    if (staged["lease_id"], staged["generated_flavor_id"], staged["volume_id"]) != (
        lease["id"],
        lease["reservations"][0]["flavor_id"],
        read("volume.json")["id"],
    ):
        raise ValueError("publication repair cannot rebind the existing lease or volume")
    servers = list(conn.compute.servers())
    owned = [server for server in servers if repair_owned(server, lease["id"])]
    if (ROOT / "publication-repair-launch-intent.json").exists() or (
        ROOT / "publication-repair-instance.json"
    ).exists():
        if len(servers) == len(owned) == 1 and (
            not (ROOT / "publication-repair-instance.json").exists()
            or read("publication-repair-instance.json")["id"] == owned[0].id
        ):
            result = save(
                "publication-repair-instance.json", {"id": owned[0].id, "name": REPAIR_NAME}
            )
            return {
                **result,
                "boot_volume_recorded": record_enrichment_volume(
                    conn, owned[0].id, publication_repair=True
                ),
            }
        raise RuntimeError(
            "publication repair launch already attempted; no replacement is permitted"
        )
    original, original_record = source_publications(conn, endpoint)
    if (
        original_record != staged["source_cpu_manifest"]
        or original["derived_preservation"] != staged["source_cpu_archive"]
        or original["prepared_manifest_sha256"] != staged["prepared_manifest_sha256"]
    ):
        raise ValueError("publication repair source changed")
    verify_image(conn, staged["existing_private_archive"], kind="cpu-label-audit-archive")
    user_data = enrichment_cloudinit(
        repair_config(conn, endpoint, lease, staged), *repair_texts(staged), publication_repair=True
    )
    if any(server.id != staged["retired_server_id"] for server in servers):
        raise RuntimeError("other project compute blocks publication-only repair")
    old = conn.compute.find_server(staged["retired_server_id"], ignore_missing=True)
    if old:
        repair_source_volume(conn)
    elif not (ROOT / "publication-repair-retire-intent.json").exists():
        raise RuntimeError("enrichment server disappeared before recorded publication repair")
    save(
        "publication-repair-retire-intent.json",
        {
            "server_id": staged["retired_server_id"],
            "volume_id": staged["volume_id"],
            "lease_id": lease["id"],
        },
    )
    if old:
        conn.compute.delete_server(old)
        conn.compute.wait_for_delete(old, wait=55, interval=5)
    if list(conn.compute.servers()):
        raise RuntimeError("all previous compute must be gone before publication repair")
    until = time.monotonic() + 55
    while True:
        volume = conn.block_storage.get_volume(staged["volume_id"])
        if volume.size != 200:
            raise ValueError("publication repair volume size changed")
        if not volume.attachments and getattr(volume, "status", "available") == "available":
            break
        if time.monotonic() >= until:
            raise RuntimeError("publication repair volume is not detached")
        time.sleep(2)
    enrichment_lease(conn, reservation)
    group = conn.network.get_security_group(read("security-group.json")["id"])
    rules = list(conn.network.security_group_rules(security_group_id=group.id))
    if (
        group.name != NAME + "-outbound"
        or group.description != STUDY + ":" + ROLE
        or not any(rule.direction == "egress" for rule in rules)
        or any(rule.direction == "ingress" for rule in rules)
    ):
        raise ValueError("publication repair must reuse the original outbound-only group")
    save(
        "publication-repair-retired-source.json",
        {
            "server_id": staged["retired_server_id"],
            "volume_id": staged["volume_id"],
            "verified_at": now().isoformat(),
        },
    )
    spec = {
        "name": REPAIR_NAME,
        "flavor_id": staged["generated_flavor_id"],
        "block_device_mapping_v2": [
            {
                "boot_index": 0,
                "uuid": staged["volume_id"],
                "source_type": "volume",
                "destination_type": "volume",
                "delete_on_termination": False,
            }
        ],
        "config_drive": True,
        "networks": [{"uuid": NETWORK}],
        "security_groups": [{"name": group.id}],
        "metadata": {"vlm_study": STUDY, "vlm_role": REPAIR_ROLE, "vlm_lease_id": lease["id"]},
        "user_data": user_data,
    }
    save(
        "publication-repair-launch-intent.json",
        {
            "name": REPAIR_NAME,
            "volume_id": staged["volume_id"],
            "lease_id": lease["id"],
            "worker_sha256": staged["publication_worker_sha256"],
        },
    )
    server = conn.compute.create_server(**spec)
    result = save("publication-repair-instance.json", {"id": server.id, "name": server.name})
    return {
        **result,
        "boot_volume_recorded": record_enrichment_volume(conn, server.id, publication_repair=True),
    }


def status_publication_repair() -> dict[str, Any]:
    conn, _, endpoint = connect()
    lease = lease_api(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
    server = (
        conn.compute.find_server(
            read("publication-repair-instance.json")["id"], ignore_missing=True
        )
        if (ROOT / "publication-repair-instance.json").exists()
        else None
    )
    if server:
        record_enrichment_volume(conn, server.id, publication_repair=True)
    return {
        "lease_status": lease["status"],
        "lease_ends_at": lease["end_date"],
        "server_status": server.status if server else "ABSENT",
        "boot_volume_recorded": (ROOT / "publication-repair-volume.json").exists(),
        "new_reservation_created": False,
    }


def verify_publication_repair(conn: Any, manifest: dict[str, Any]) -> None:
    staged = read("publication-repair-staged.json")
    expected = {
        "study": STUDY,
        "role": "cpu_enrichment_publication",
        "lease_id": staged["lease_id"],
        "source_cpu_manifest": staged["source_cpu_manifest"],
        "source_cpu_archive": staged["source_cpu_archive"],
        "prepared_manifest_sha256": staged["prepared_manifest_sha256"],
        "helper_sha256": staged["label_code_sha256"],
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "model_inference_performed": False,
        "new_dictionary_fitting": False,
        "test_split_used": False,
        "raw_artifact_downloads_allowed": False,
        "publication_only": True,
        "scientific_measurements_recomputed": False,
        "aggregate_encoding": "gzip",
        "export_caps": EXPORT_CAPS,
        "private_archive": staged["existing_private_archive"],
        "status": "completed",
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("publication-only result source or transport scope differs")
    verify_image(conn, manifest["private_archive"], kind="cpu-label-audit-archive")
    verify_image(conn, manifest["aggregate"], kind="cpu-label-repair-aggregate")
    uncompressed = manifest["aggregate_uncompressed"]
    if (
        not isinstance(uncompressed.get("bytes"), int)
        or not 0 < uncompressed["bytes"] <= EXPORT_CAPS["uncompressed_bytes"]
        or not re.fullmatch(r"[0-9a-f]{64}", uncompressed.get("sha256", ""))
        or not re.fullmatch(r"[0-9a-f]{128}", uncompressed.get("sha512", ""))
        or manifest.get("files")
        != [{"name": "label-audit-aggregate.json", "encoding": "gzip", **uncompressed}]
        or not 0 < manifest["aggregate"]["bytes"] <= EXPORT_CAPS["compressed_bytes"]
    ):
        raise ValueError("bounded safe aggregate encoding/size/hash declarations required")


def collect_publication_repair(output: Path) -> dict[str, Any]:
    conn, endpoint, _ = connect()
    source_publications(conn, endpoint)
    images = [
        image
        for image in conn.image.images(is_hidden=True)
        if helpers.prop(image, "vlm_kind") == "cpu-label-repair-manifest"
        and helpers.prop(image, "vlm_study") == STUDY
        and helpers.prop(image, "vlm_lease_id") == read("lease.json")["id"]
        and image.status == "active"
    ]
    if len(images) != 1:
        raise RuntimeError("one publication-only repair manifest required")
    manifest = dict(
        json.loads(
            small_download(
                conn,
                endpoint,
                helpers.image_record(images[0]),
                "cpu-label-repair-manifest",
                10 * 1024**2,
            )
        )
    )
    verify_publication_repair(conn, manifest)
    data = small_download(
        conn,
        endpoint,
        manifest["aggregate"],
        "cpu-label-repair-aggregate",
        EXPORT_CAPS["compressed_bytes"],
    )
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
        content = stream.read(EXPORT_CAPS["uncompressed_bytes"] + 1)
    expected = manifest["aggregate_uncompressed"]
    if (
        len(content) != expected["bytes"]
        or len(content) > EXPORT_CAPS["uncompressed_bytes"]
        or hashlib.sha256(content).hexdigest() != expected["sha256"]
        or hashlib.sha512(content).hexdigest() != expected["sha512"]
    ):
        raise ValueError("decompressed safe aggregate size/hash differs")
    json.loads(content)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "label-audit-aggregate.json"
    if path.exists() and path.read_bytes() != content:
        raise ValueError("refusing to overwrite different label-audit evidence")
    path.write_bytes(content)
    save("publication-repair-result-manifest.json", manifest)
    return {
        "status": "completed",
        "aggregate_files": 1,
        "uncompressed_bytes": len(content),
        "private_payload_downloaded": False,
        "scientific_measurements_recomputed": False,
    }


def cleanup_publication_repair() -> dict[str, Any]:
    return cleanup_enrichment(publication_repair=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "stage",
            "reserve",
            "reconcile-rejected",
            "launch",
            "status",
            "collect",
            "cleanup",
            "stage-enrichment",
            "enrich",
            "status-enrichment",
            "collect-enrichment",
            "cleanup-enrichment",
            "stage-publication-repair",
            "publication-repair",
            "status-publication-repair",
            "collect-publication-repair",
            "cleanup-publication-repair",
        ),
    )
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--gpu-staged", type=Path, default=GPU_ROOT / "staged.json")
    parser.add_argument(
        "--worker", type=Path, default=Path(__file__).with_name("chameleon_a10_cpu_worker.py")
    )
    parser.add_argument(
        "--shared-worker", type=Path, default=Path(__file__).with_name("chameleon_a10_worker.py")
    )
    parser.add_argument("--start-at")
    parser.add_argument("--rejection-json", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--audit-worker",
        type=Path,
        default=Path(__file__).with_name("chameleon_a10_enrichment_worker.py"),
    )
    parser.add_argument(
        "--label-code", type=Path, default=Path(__file__).with_name("chameleon_a10_label_audit.py")
    )
    parser.add_argument("--label-code-record", type=Path)
    parser.add_argument(
        "--repair-worker",
        type=Path,
        default=Path(__file__).with_name("chameleon_a10_label_publish_worker.py"),
    )
    parser.add_argument("--existing-private-record", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        result = stage(args)
    elif args.action == "stage-enrichment":
        if args.label_code_record is None:
            parser.error("stage-enrichment requires --label-code-record")
        result = stage_enrichment(args)
    elif args.action == "stage-publication-repair":
        if args.existing_private_record is None:
            parser.error("stage-publication-repair requires --existing-private-record")
        result = stage_publication_repair(args)
    elif args.action == "reserve":
        result = reserve(args.start_at)
    elif args.action == "reconcile-rejected":
        result = reconcile_rejected(args.rejection_json)
    elif args.action in ("collect", "collect-enrichment", "collect-publication-repair"):
        if args.output is None:
            parser.error("collect requires --output")
        result = {
            "collect": collect,
            "collect-enrichment": collect_enrichment,
            "collect-publication-repair": collect_publication_repair,
        }[args.action](args.output)
    else:
        result = {
            "launch": launch,
            "status": status,
            "cleanup": cleanup,
            "enrich": enrich,
            "status-enrichment": status_enrichment,
            "cleanup-enrichment": cleanup_enrichment,
            "publication-repair": publication_repair,
            "status-publication-repair": status_publication_repair,
            "cleanup-publication-repair": cleanup_publication_repair,
        }[args.action]()
    if args.action == "reserve":
        result = {
            "lease_id": result["id"],
            "status": result["status"],
            "start_date": result["start_date"],
            "end_date": result["end_date"],
        }
    elif args.action == "stage":
        result = {
            "status": "staged",
            "code_image_id": result["code"]["id"],
            "archive_ids": {name: record["id"] for name, record in result["archives"].items()},
        }
    elif args.action == "stage-enrichment":
        result = {
            "status": "enrichment-staged",
            "lease_id": result["lease_id"],
            "volume_id": result["volume_id"],
            "label_code_image_id": result["label_code"]["id"],
        }
    elif args.action == "stage-publication-repair":
        result = {
            "status": "publication-repair-staged",
            "lease_id": result["lease_id"],
            "volume_id": result["volume_id"],
            "private_archive_id": result["existing_private_archive"]["id"],
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
