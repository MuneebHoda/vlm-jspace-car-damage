"""Bounded A10 operator: one four-hour H100 attempt, aggregate-only retrieval."""

from __future__ import annotations

import argparse
import base64
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a10-20261113"
REPO = Path(__file__).resolve().parents[1]
STUDY = "experiment-a10-remainder-v1"
NAME = "vlm-a10-20261113"
FLAVOR = "e81f12f8-de06-4107-acfd-e649217036ef"
BOOT = "b3afbc7b-5723-4b9f-b27e-88503e5946e4"
NETWORK = "50073c73-5817-49c3-8e3a-69b8c357e158"
SOURCE = "bf1e60b1932de2396a230a56011515457ef1dfd58766b65f23c850d0a27fe780"
CONFIG = "282d2ad83dcf974b2dc240125335f6163735098717f1f286b80f89633cf2d78a"
CODE = "58417f51b3fa15e0e81e2c50b84b60fa1000e8c31c7b81941bb7cb99169e1962"
SUNDAY_START = "2026-11-15T23:30:00+00:00"
SUNDAY_END = "2026-11-16T03:30:00+00:00"
SHARED_WORKER_SHA256 = "0925b95e32bf4305c8acec9fad4fbb723c0d09a7c31f7d70c91e7f9cf380dde2"
READY_WRAPPER_SHA256 = "89463f3c5b34a9af6f4c091bcef8f974fdac3ea9cccd279966ebf5976006b311"
LABEL_AUDIT_SHA256 = "e43b2cefd607ce0e6655e6deef604c869a3c0425ad87fd74c9f15a6bca623538"
ARCHIVES = {
    "a6": "cbaffda87588b144803167ed38a634253017f6e98453c79f753b28e7bbacd497",
    "a8": "8da047c9dab10664364994a964e729e7c5a1ab9a76fca7def7e0ed1b4e77e48d",
    "a9": "95d8ad2a7c00779af3cd3be7f2e94ab6c44e5575113a3b94c1dc542c8f667bb7",
    "train": "d5a36d85373d3af4ff0039aec2bf527578543f15afee05283a975c02ed778cc2",
}
PUBLIC = frozenset(
    {
        f"{name}-aggregate.{suffix}"
        for name in ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched", "remainder")
        for suffix in ("json", "svg")
    }
    | {
        "execution.json",
        "provenance.json",
        "summary.md",
        "independent-audit.json",
        "label-audit-aggregate.json.gz",
    }
)
EXPECTED_AGGREGATES = frozenset(
    name for name in PUBLIC if "-aggregate." in name and name != "label-audit-aggregate.json.gz"
)


def now() -> datetime:
    return datetime.now(UTC)


def date(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timezone-aware time required")
    return result.astimezone(UTC)


def provider_date(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=UTC) if result.tzinfo is None else result.astimezone(UTC)


def read(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / name).read_text()))


def save(name: str, value: dict[str, Any]) -> dict[str, Any]:
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = ROOT / (name + ".tmp")
    with temporary.open("w") as handle:
        os.chmod(temporary, 0o600)
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(ROOT / name)
    return value


def connect() -> tuple[Any, str, str]:
    # Reuse the existing user's OIDC session and project scope; never create credentials.
    from chameleon_a9 import connect as existing_user_connection

    conn, image_endpoint, reservation_endpoint = existing_user_connection()
    return conn, str(image_endpoint), str(reservation_endpoint)


def prop(meta: Any, name: str) -> Any:
    return (getattr(meta, "properties", {}) or {}).get(name)


def verify_image(conn: Any, record: dict[str, Any], *, kind: str | None = None) -> Any:
    meta = conn.image.get_image(record["id"])
    if not (
        meta.status == "active"
        and meta.visibility == "private"
        and meta.is_hidden
        and meta.size == record["bytes"]
        and meta.hash_algo == "sha512"
        and meta.hash_value == record["sha512"]
    ):
        raise ValueError("private archive metadata/hash differs")
    if prop(meta, "vlm_sha256") != record["sha256"]:
        raise ValueError("archive SHA256 property differs")
    if kind is not None and (
        prop(meta, "vlm_kind") != kind
        or prop(meta, "vlm_study") != STUDY
        or prop(meta, "vlm_lease_id") != read("lease.json")["id"]
    ):
        raise ValueError("result publication belongs to another study/lease")
    return meta


def approval(path: Path | None = None) -> dict[str, Any]:
    value = dict(json.loads(path.read_text())) if path else read("approval.json")
    expected = {
        "study": STUDY,
        "approved": True,
        "gpu_count": 1,
        "max_h100_hours": 4,
        "max_service_units": 16,
        "max_physical_assessments": 3232,
        "h100_service_units_per_hour": 4,
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "new_dictionary_fitting": False,
        "test_split_used": False,
    }
    if any(value.get(k) != v for k, v in expected.items()) or not value.get("authorization_source"):
        raise ValueError("explicit approval must bind the fixed four-hour/16-SU workload")
    return value


def token(conn: Any, end: datetime) -> tuple[str, str]:
    access = conn.session.auth.get_access(conn.session)
    expires = date(access.expires.isoformat())
    if expires <= end + timedelta(minutes=30):
        raise ValueError("existing user token must outlive lease end by 30 minutes")
    return str(conn.session.get_token()), expires.isoformat()


def lease_api(
    conn: Any, endpoint: str, method: str, suffix: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    response = conn.session.request(
        endpoint + suffix, method, json=body, timeout=60, raise_exc=False
    )
    if response.status_code >= 400:
        diagnostic = re.sub(r"[A-Za-z0-9_-]{80,}", "[REDACTED_LONG_VALUE]", response.text[:4096])
        diagnostic = re.sub(
            r"(?i)(token|secret|password|authorization|credential)([\"'\s:=]+)([^,}\s<]+)",
            r"\1\2[REDACTED]",
            diagnostic,
        )
        request_id = response.headers.get("x-openstack-request-id") or response.headers.get(
            "x-compute-request-id"
        )
        error = {
            "method": method,
            "path": suffix,
            "http_status": response.status_code,
            "request_id": request_id,
            "provider_diagnostic": diagnostic,
            "observed_at": now().isoformat(),
            "request": body,
        }
        save("reservation-api-error.json", error)
        if method == "POST" and suffix == "/leases" and response.status_code == 400:
            save("reservation-rejection.json", error)
        raise RuntimeError(
            f"reservation HTTP {response.status_code}; request_id={request_id}; "
            "safe diagnostic saved"
        )
    response.raise_for_status()
    return dict(response.json()) if response.content else {}


def reconcile_rejected(path: Path | None = None) -> dict[str, Any]:
    """Explicitly clear a proven rejected request; never issue a reservation POST."""
    approval()
    if any(
        (ROOT / name).exists() for name in ("lease.json", "launch-intent.json", "instance.json")
    ):
        raise RuntimeError("an accepted reservation/launch must never be replaced")
    intent = read("reservation-intent.json")
    proof = dict(json.loads(path.read_text())) if path else read("reservation-rejection.json")
    if (
        proof.get("method") != "POST"
        or proof.get("path") != "/leases"
        or proof.get("http_status") != 400
        or proof.get("request") != intent
        or not isinstance(proof.get("request_id"), str)
        or not re.fullmatch(r"req-[A-Za-z0-9-]{1,100}", proof["request_id"])
    ):
        raise ValueError("definite HTTP400 evidence must identify the exact rejected request")
    previous = sorted(ROOT.glob("reservation-rejected-*.json"))
    if any(
        json.loads(p.read_text())["rejection"]["request_id"] == proof["request_id"]
        for p in previous
    ):
        raise ValueError("rejection evidence has already been reconciled")
    conn, _, endpoint = connect()
    leases = lease_api(conn, endpoint, "GET", "/leases")["leases"]
    matches = [lease for lease in leases if lease["name"] == NAME]
    servers = list(conn.compute.servers())
    if matches or servers:
        raise RuntimeError(
            "fresh reconciliation requires zero named leases and zero project servers"
        )
    name = f"reservation-rejected-{len(previous) + 1:04d}.json"
    save(
        name,
        {
            "request": intent,
            "rejection": proof,
            "fresh_reconciliation": {
                "matching_leases": 0,
                "project_servers": 0,
                "checked_at": now().isoformat(),
            },
        },
    )
    (ROOT / "reservation-intent.json").unlink()
    if (ROOT / "reservation-rejection.json").exists():
        (ROOT / "reservation-rejection.json").unlink()
    return save(
        "reservation-reconciliation.json",
        {
            "rejected_request_record": name,
            "matching_leases": 0,
            "project_servers": 0,
            "retry_permitted": True,
            "reservation_created": False,
            "new_approval_required": False,
        },
    )


def image_record(meta: Any) -> dict[str, Any]:
    return {
        "id": meta.id,
        "bytes": meta.size,
        "sha256": prop(meta, "vlm_sha256"),
        "sha512": meta.hash_value,
    }


def publish_code(conn: Any, endpoint: str, path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CODE:
        raise ValueError("code-only package differs from reviewed archive")
    intent = ROOT / "code-upload-intent.json"
    if intent.exists():
        candidates = [
            m
            for m in conn.image.images(is_hidden=True)
            if prop(m, "vlm_study") == STUDY
            and prop(m, "vlm_kind") == "code"
            and prop(m, "vlm_sha256") == CODE
        ]
        if len(candidates) != 1:
            raise RuntimeError("previous code upload unresolved; no duplicate upload attempted")
        result = image_record(candidates[0])
        verify_image(conn, result)
        return result
    save("code-upload-intent.json", {"sha256": CODE, "bytes": len(data)})
    response = conn.session.post(
        endpoint + "/images",
        json={
            "name": NAME + "-code",
            "visibility": "private",
            "os_hidden": True,
            "container_format": "bare",
            "disk_format": "raw",
            "vlm_study": STUDY,
            "vlm_kind": "code",
            "vlm_sha256": CODE,
        },
        timeout=60,
    )
    response.raise_for_status()
    identity = response.json()["id"]
    save("code-upload-created.json", {"id": identity})
    response = conn.session.put(
        endpoint + "/images/" + identity + "/file",
        data=data,
        headers={"Content-Type": "application/octet-stream"},
        timeout=120,
    )
    response.raise_for_status()
    result = {
        "id": identity,
        "sha256": CODE,
        "sha512": hashlib.sha512(data).hexdigest(),
        "bytes": len(data),
    }
    verify_image(conn, result)
    return result


def stage(args: argparse.Namespace) -> dict[str, Any]:
    approved = approval(args.approval)
    records = dict(json.loads(args.inputs_json.read_text()))
    archives = records.get("archives", records)
    if set(archives) != set(ARCHIVES) or any(
        archives[k]["sha256"] != v for k, v in ARCHIVES.items()
    ):
        raise ValueError("exact approved A6/A8/A9-audited/TRAIN archives required")
    worker_hash = hashlib.sha256(args.worker.read_bytes()).hexdigest()
    if (ROOT / "staged.json").exists():
        previous = read("staged.json")
        if (
            previous["archives"] != archives
            or previous["worker_sha256"] != worker_hash
            or read("approval.json") != approved
        ):
            raise ValueError("staged source/worker/input/approval is immutable")
        return previous
    conn, endpoint, _ = connect()
    for record in archives.values():
        verify_image(conn, record)
    record = publish_code(conn, endpoint, args.code)
    save("approval.json", approved)
    return save(
        "staged.json",
        {
            "study": STUDY,
            "code": record,
            "archives": archives,
            "worker_sha256": worker_hash,
            "worker_path": str(args.worker.resolve()),
            "producer_source_sha256": SOURCE,
            "config_sha256": CONFIG,
        },
    )


def verify_ready(conn: Any, ready: dict[str, Any] | None = None) -> dict[str, Any]:
    from chameleon_a10_ready_worker import verify_cpu_manifest

    result = ready if ready is not None else read("ready.json")
    staged = read("staged.json")
    if (
        result["study"] != STUDY
        or result["producer_source_sha256"] != SOURCE
        or result["config_sha256"] != CONFIG
        or result["worker_wrapper_sha256"] != READY_WRAPPER_SHA256
        or result["worker_shared_sha256"] != SHARED_WORKER_SHA256
        or staged["worker_sha256"] != SHARED_WORKER_SHA256
        or hashlib.sha256(Path(staged["worker_path"]).read_bytes()).hexdigest()
        != SHARED_WORKER_SHA256
    ):
        raise ValueError("CPU-ready delivery changes the frozen worker/source/config binding")
    for key in ("worker_wrapper", "worker_shared"):
        if (
            hashlib.sha256(Path(result[key + "_path"]).read_bytes()).hexdigest()
            != result[key + "_sha256"]
        ):
            raise ValueError("CPU-ready local wrapper/shared worker bytes changed")
    reuse = result["cpu_preparation"]
    if not re.fullmatch(r"[0-9a-f]{64}", reuse["prepared_manifest_sha256"]):
        raise ValueError("CPU prepared manifest checksum is missing")
    record = reuse["manifest"]
    meta = verify_image(conn, record)
    if (
        not 0 < record["bytes"] <= 10 * 1024**2
        or prop(meta, "vlm_study") != STUDY
        or prop(meta, "vlm_kind") != "cpu-derived-manifest"
    ):
        raise ValueError("only a bounded completed CPU manifest may be retrieved")
    endpoint = conn.session.get_endpoint(service_type="image", interface="public").rstrip("/")
    endpoint = endpoint if endpoint.endswith("/v2") else endpoint + "/v2"
    response = conn.session.get(endpoint + "/images/" + record["id"] + "/file", timeout=120)
    response.raise_for_status()
    content: bytes = response.content
    if (
        len(content) != record["bytes"]
        or hashlib.sha256(content).hexdigest() != record["sha256"]
        or hashlib.sha512(content).hexdigest() != record["sha512"]
    ):
        raise ValueError("CPU manifest bytes/checksum differ")
    manifest = dict(json.loads(content))
    verify_cpu_manifest(
        manifest, reuse, {"producer_source_sha256": SOURCE, "config_sha256": CONFIG}
    )
    archive = verify_image(conn, reuse["archive"])
    if (
        prop(meta, "vlm_lease_id") != manifest["lease_id"]
        or prop(archive, "vlm_lease_id") != manifest["lease_id"]
        or prop(archive, "vlm_study") != STUDY
        or prop(archive, "vlm_kind") != "cpu-derived-archive"
    ):
        raise ValueError("CPU preparation publications belong to different studies/leases")
    if result.get("label_audit_code") is not None:
        record = result["label_audit_code"]
        meta = verify_image(conn, record)
        if (
            record["sha256"] != LABEL_AUDIT_SHA256
            or not 0 < record["bytes"] <= 1024**2
            or prop(meta, "vlm_study") != STUDY
            or prop(meta, "vlm_kind") != "label-audit-code"
            or prop(meta, "vlm_lease_id") != manifest["lease_id"]
        ):
            raise ValueError("label-audit code is outside the approved source/CPU-lease binding")
    return result


def stage_ready(args: argparse.Namespace) -> dict[str, Any]:
    approval()
    result = {
        "study": STUDY,
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "worker_wrapper_path": str(args.worker_wrapper.resolve()),
        "worker_wrapper_sha256": hashlib.sha256(args.worker_wrapper.read_bytes()).hexdigest(),
        "worker_shared_path": str(args.worker_shared.resolve()),
        "worker_shared_sha256": hashlib.sha256(args.worker_shared.read_bytes()).hexdigest(),
        "cpu_preparation": dict(json.loads(args.cpu_manifest_record.read_text())),
    }
    if getattr(args, "label_audit_code_record", None) is not None:
        result["label_audit_code"] = dict(json.loads(args.label_audit_code_record.read_text()))
    if (ROOT / "ready.json").exists() and read("ready.json") != result:
        raise ValueError("staged CPU-ready delivery is immutable")
    conn, _, _ = connect()
    verify_ready(conn, result)
    return save("ready.json", result)


def schedule_approval(path: Path | None = None) -> dict[str, Any]:
    record = dict(json.loads(path.read_text())) if path else read("schedule-approval.json")
    if (
        record.get("study") != STUDY
        or record.get("approved") is not True
        or date(record["start_at"]) != date(SUNDAY_START)
        or date(record["end_at"]) != date(SUNDAY_END)
        or record.get("max_h100_hours") != 4
        or record.get("max_service_units") != 16
        or not record.get("authorization_source")
    ):
        raise ValueError("schedule approval must bind the exact selected Sunday four-hour window")
    return record


def reserved_flavor(lease: dict[str, Any], original: dict[str, Any] | None = None) -> str:
    if len(lease["reservations"]) != 1:
        raise ValueError("exactly one full-H100 reservation is required")
    reservation = lease["reservations"][0]
    properties = reservation.get("resource_properties", {})
    properties = json.loads(properties) if isinstance(properties, str) else properties
    expected = {"id": FLAVOR, "name": "g1.h100.pci.1", "vcpus": 48, "ram": 250000, "disk": 40}
    if (
        reservation.get("resource_type") != "flavor:instance"
        or reservation.get("amount") != 1
        or any(properties.get(k) != value for k, value in expected.items())
        or properties.get("extra_specs", {}).get("pci_passthrough:alias") != "h100:1"
        or properties.get("extra_specs", {}).get("trait:CUSTOM_GPU") != "required"
        or not isinstance(reservation.get("flavor_id"), str)
        or not reservation["flavor_id"]
    ):
        raise ValueError("reserved flavor is not bound to the approved original full-H100 flavor")
    if original is not None:
        previous = reserved_flavor(original)
        if (
            reservation["flavor_id"] != previous
            or reservation["id"] != original["reservations"][0]["id"]
        ):
            raise ValueError("provider reservation-specific flavor binding changed")
    return str(reservation["flavor_id"])


def lease_summary(lease: dict[str, Any]) -> dict[str, Any]:
    return {
        "study": STUDY,
        "lease_id": lease["id"],
        "status": lease["status"],
        "start_at": provider_date(lease["start_date"]).isoformat(),
        "end_at": provider_date(lease["end_date"]).isoformat(),
        "reservation_count": 1,
        "base_flavor_id": FLAVOR,
        "reserved_flavor_id": reserved_flavor(lease),
    }


def reserve(start_at: str | None = None, schedule_path: Path | None = None) -> dict[str, Any]:
    approval()
    current = now()
    requested = date(start_at) if start_at else current + timedelta(minutes=2)
    deferred = schedule_path is not None
    scheduled = schedule_approval(schedule_path) if deferred else None
    maximum = date(SUNDAY_START) if deferred else current + timedelta(hours=18)
    if deferred and requested != date(SUNDAY_START):
        raise ValueError("the future exception permits only the approved Sunday start")
    if not current + timedelta(minutes=1) <= requested <= maximum:
        raise ValueError("reservation start must be between one minute and 18 hours from now")
    start = requested.replace(second=0, microsecond=0)
    if start_at and requested != start:
        start += timedelta(minutes=1)
    if not current + timedelta(minutes=1) <= start <= maximum:
        raise ValueError("reservation start must be between one minute and 18 hours from now")
    if start_at and any(
        (ROOT / name).exists() for name in ("lease.json", "reservation-intent.json")
    ):
        raise RuntimeError(
            "reconcile a rejected intent first; accepted reservations cannot be rescheduled"
        )
    staged = read("staged.json")
    conn, _, endpoint = connect()
    if (ROOT / "lease.json").exists():
        return dict(
            lease_api(conn, endpoint, "GET", "/leases/" + read("lease.json")["id"])["lease"]
        )
    if (ROOT / "reservation-intent.json").exists():
        candidates = [
            item
            for item in lease_api(conn, endpoint, "GET", "/leases")["leases"]
            if item["name"] == NAME
        ]
        if len(candidates) != 1:
            raise RuntimeError("previous reservation unresolved; replacement is forbidden")
        return save("lease.json", candidates[0])
    if list(conn.compute.servers()):
        raise RuntimeError("project compute is present; inspect before reserving the single GPU")
    if (
        hashlib.sha256(Path(staged["worker_path"]).read_bytes()).hexdigest()
        != staged["worker_sha256"]
    ):
        raise ValueError("staged worker changed before reservation")
    for record in (staged["code"], *staged["archives"].values()):
        verify_image(conn, record)
    flavor = conn.compute.get_flavor(FLAVOR)
    if flavor.name != "g1.h100.pci.1":
        raise ValueError("full-H100 flavor differs")
    end = start + timedelta(hours=4)
    # Booking uses current user authentication; bootstrap validity is enforced again at launch.
    token(conn, current if deferred else end)
    if scheduled is not None:
        if (ROOT / "schedule-approval.json").exists() and read(
            "schedule-approval.json"
        ) != scheduled:
            raise ValueError("the accepted schedule authorization is immutable")
        save("schedule-approval.json", scheduled)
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
    return save("lease.json", lease_api(conn, endpoint, "POST", "/leases", body)["lease"])


def cancel_unlaunched() -> dict[str, Any]:
    """Cancel only the positively bound Sunday lease before any possible launch."""
    approval()
    schedule_approval()
    if any(
        (ROOT / name).exists() for name in ("launch-intent.json", "instance.json", "volume.json")
    ):
        raise RuntimeError("an existing or ambiguous launch blocks unlaunched cancellation")
    if now() >= date(SUNDAY_START):
        raise RuntimeError("unlaunched cancellation is permitted only before the selected start")
    original = read("reservation-intent.json")
    lease = read("lease.json")
    if (
        original.get("name") != NAME
        or lease.get("name") != NAME
        or provider_date(original["start_date"]) != date(SUNDAY_START)
        or provider_date(original["end_date"]) != date(SUNDAY_END)
        or provider_date(lease["start_date"]) != date(SUNDAY_START)
        or provider_date(lease["end_date"]) != date(SUNDAY_END)
        or len(original["reservations"]) != 1
        or original["reservations"][0]["flavor_id"] != FLAVOR
        or original["reservations"][0]["amount"] != 1
    ):
        raise ValueError("future lease is outside the exact owned reservation request")
    reserved_flavor(lease)
    conn, _, endpoint = connect()
    if list(conn.compute.servers()):
        raise RuntimeError("project servers are present; cancellation ownership is ambiguous")
    url = endpoint + "/leases/" + lease["id"]
    live = conn.session.get(url, timeout=60, raise_exc=False)
    if live.status_code != 404:
        live.raise_for_status()
        actual = live.json()["lease"]
        if (
            actual["id"] != lease["id"]
            or actual["name"] != NAME
            or provider_date(actual["start_date"]) != date(SUNDAY_START)
            or provider_date(actual["end_date"]) != date(SUNDAY_END)
        ):
            raise ValueError("fresh provider lease differs from owned Sunday reservation")
        reserved_flavor(actual, lease)
        save(
            "cancel-unlaunched-intent.json",
            {
                "lease_id": lease["id"],
                "project_servers": 0,
                "before_start": True,
                "checked_at": now().isoformat(),
            },
        )
        response = conn.session.delete(url, timeout=60, raise_exc=False)
        if response.status_code not in (200, 202, 204, 404):
            response.raise_for_status()
        live = conn.session.get(url, timeout=60, raise_exc=False)
    inactive = live.status_code == 404
    if not inactive:
        live.raise_for_status()
        inactive = live.json()["lease"]["status"] in ("TERMINATED", "DELETED")
    result = save(
        "cancel-unlaunched.json",
        {
            "lease_id": lease["id"],
            "lease_inactive": inactive,
            "servers_modified": False,
            "volumes_modified": False,
            "raw_archives_modified": False,
        },
    )
    if not inactive:
        raise RuntimeError("lease cancellation pending; repeat only the scoped cancellation check")
    return result


def cloudinit(cfg: dict[str, Any], worker: str, shared_worker: str | None = None) -> str:
    stop = date(cfg["lease_ends_at"]) - timedelta(seconds=30)
    document: dict[str, Any] = {
        "write_files": [
            {"path": "/root/a10-cloud.json", "permissions": "0600", "content": json.dumps(cfg)},
            {"path": "/root/a10-worker.py", "permissions": "0700", "content": worker},
        ],
        "runcmd": [
            ["bash", "-lc", "systemctl disable --now ssh.socket ssh.service 2>/dev/null || true"],
            [
                "systemd-run",
                "--unit=a10-hard-stop",
                "--on-calendar=" + stop.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "stop",
                "a10-worker.service",
            ],
            [
                "systemd-run",
                "--unit=a10-guest-poweroff",
                "--on-calendar=" + (stop + timedelta(seconds=25)).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "/usr/bin/systemctl",
                "poweroff",
            ],
            [
                "systemd-run",
                "--unit=a10-worker",
                "--property=Restart=no",
                "--property=KillMode=control-group",
                "--property=TimeoutStopSec=5",
                "--property=StandardOutput=journal+console",
                "--property=StandardError=journal",
                "/usr/bin/python3",
                "-u",
                "/root/a10-worker.py",
            ],
        ],
    }
    if shared_worker is not None:
        document["write_files"].append(
            {
                "path": "/root/chameleon_a10_worker.py",
                "permissions": "0700",
                "content": shared_worker,
            }
        )
    return base64.b64encode(("#cloud-config\n" + json.dumps(document)).encode()).decode()


def launch() -> dict[str, Any]:
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (ROOT / "launch.lock").open("a+") as lock:
        os.chmod(ROOT / "launch.lock", 0o600)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another operator already holds the single-launch lock") from None
        return _launch_locked()


def _launch_locked() -> dict[str, Any]:
    approved, staged = approval(), read("staged.json")
    conn, endpoint, reservation = connect()
    saved = read("lease.json")
    lease = lease_api(conn, reservation, "GET", "/leases/" + saved["id"])["lease"]
    start, end = provider_date(lease["start_date"]), provider_date(lease["end_date"])
    if lease["name"] != NAME or end - start != timedelta(hours=4) or lease["status"] != "ACTIVE":
        raise ValueError("the original four-hour reservation must be ACTIVE")
    flavor_id = reserved_flavor(lease, saved)
    if not start <= now() < end - timedelta(minutes=30):
        raise ValueError("outside the original launch window")
    servers = list(conn.compute.servers())
    owned = [
        s
        for s in servers
        if s.name == NAME
        and s.metadata.get("vlm_study") == STUDY
        and s.metadata.get("vlm_lease_id") == lease["id"]
    ]
    if (ROOT / "instance.json").exists() or (ROOT / "launch-intent.json").exists():
        if len(owned) == 1:
            instance = save("instance.json", {"id": owned[0].id, "name": NAME})
            return {**instance, "boot_volume_recorded": record_boot_volume(conn, owned[0].id)}
        raise RuntimeError("the single launch was already attempted; no replacement is permitted")
    if servers:
        raise RuntimeError("existing project compute blocks the single-H100 launch")
    bearer, expires = token(conn, end)
    for record in (staged["code"], *staged["archives"].values()):
        verify_image(conn, record)
    worker = Path(staged["worker_path"]).read_text()
    if hashlib.sha256(worker.encode()).hexdigest() != staged["worker_sha256"]:
        raise ValueError("staged worker changed")
    cfg = {
        "study": STUDY,
        "token": bearer,
        "token_expires_at": expires,
        "image_endpoint": endpoint,
        "lease_id": lease["id"],
        "lease_starts_at": start.isoformat(),
        "lease_ends_at": end.isoformat(),
        "producer_source_sha256": SOURCE,
        "config_sha256": CONFIG,
        "code": staged["code"],
        "archives": staged["archives"],
        "authorization_source": approved["authorization_source"],
        "max_h100_hours": 4,
        "max_service_units": 16,
        "h100_service_units_per_hour": 4,
        "gpu_count": 1,
    }
    shared_worker = None
    if (ROOT / "ready.json").exists():
        ready = verify_ready(conn)
        cfg["cpu_preparation"] = ready["cpu_preparation"]
        if ready.get("label_audit_code") is not None:
            cfg["label_audit_code"] = ready["label_audit_code"]
        shared_worker = worker
        worker = Path(ready["worker_wrapper_path"]).read_text()
    if not (ROOT / "security-group.json").exists():
        group = conn.network.create_security_group(name=NAME + "-outbound", description=STUDY)
        save("security-group.json", {"id": group.id, "name": group.name})
    group = read("security-group.json")
    if any(
        rule.direction != "egress"
        for rule in conn.network.security_group_rules(security_group_id=group["id"])
    ):
        raise ValueError("worker security group must have no ingress")
    spec = {
        "name": NAME,
        "flavor_id": flavor_id,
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
        "metadata": {"vlm_study": STUDY, "vlm_lease_id": lease["id"]},
        "user_data": cloudinit(cfg, worker, shared_worker),
    }
    save(
        "launch-intent.json",
        {"name": NAME, "lease_id": lease["id"], "worker_sha256": staged["worker_sha256"]},
    )
    server = conn.compute.create_server(**spec)
    instance = save("instance.json", {"id": server.id, "name": server.name})
    return {**instance, "boot_volume_recorded": record_boot_volume(conn, server.id)}


def record_boot_volume(conn: Any, server_id: str) -> bool:
    """Persist ownership while the exact launched server still proves its attachment."""
    actual = conn.compute.get_server(server_id)
    lease_id = read("lease.json")["id"]
    if (
        actual.id != server_id
        or actual.name != NAME
        or actual.metadata.get("vlm_study") != STUDY
        or actual.metadata.get("vlm_lease_id") != lease_id
    ):
        raise ValueError("worker server ownership differs")
    volumes = getattr(actual, "attached_volumes", []) or []
    if not volumes:
        return False
    if len(volumes) != 1:
        raise ValueError("worker must have exactly one positively owned boot volume")
    volume = conn.block_storage.get_volume(volumes[0]["id"])
    if volume.size != 200 or not any(a.get("server_id") == server_id for a in volume.attachments):
        raise ValueError("worker boot-volume ownership differs")
    if (ROOT / "volume.json").exists():
        previous = read("volume.json")
        if previous["id"] != volume.id or previous["server_id"] != server_id:
            raise ValueError("recorded worker boot-volume identity changed")
    save(
        "volume.json",
        {
            "id": volume.id,
            "server_id": server_id,
            "size": 200,
            "study": STUDY,
            "lease_id": lease_id,
            "ownership_proof": "live_owned_server_attachment",
        },
    )
    return True


def inspect() -> dict[str, Any]:
    conn, _, _ = connect()
    access = conn.session.auth.get_access(conn.session)
    return {
        "servers": [
            {"id": s.id, "name": s.name, "status": s.status} for s in conn.compute.servers()
        ],
        "volumes": [
            {"id": v.id, "size": v.size, "status": v.status} for v in conn.block_storage.volumes()
        ],
        "token_expires_at": access.expires.isoformat(),
        "new_credentials_created": False,
    }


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


def small_download(
    conn: Any, endpoint: str, record: dict[str, Any], kind: str, limit: int
) -> bytes:
    verify_image(conn, record, kind=kind)
    if not 0 < record["bytes"] <= limit:
        raise ValueError("only bounded aggregate/manifest downloads are permitted")
    response = conn.session.get(endpoint + "/images/" + record["id"] + "/file", timeout=120)
    response.raise_for_status()
    data: bytes = response.content
    if (
        len(data) != record["bytes"]
        or hashlib.sha256(data).hexdigest() != record["sha256"]
        or hashlib.sha512(data).hexdigest() != record["sha512"]
    ):
        raise ValueError("aggregate delivery bytes/hash differ")
    return data


def verify_preservation(conn: Any, manifest: dict[str, Any]) -> None:
    if manifest["status"] not in ("completed", "partial"):
        raise ValueError("unknown scientific completion status")
    verify_image(conn, manifest["raw_preservation"], kind="raw-archive")
    if manifest["status"] == "completed":
        if not (
            manifest.get("scientific_workload_completed") is True
            and manifest.get("analysis_completed") is True
        ):
            raise ValueError("completed result requires completed inference and analysis")
        verify_image(conn, manifest["audited_preservation"], kind="audited-archive")
    if manifest.get("partial_preservation") is not None:
        verify_image(conn, manifest["partial_preservation"], kind="partial-archive")


def primary_estimable(primary: dict[str, Any]) -> bool:
    photos, missing = primary["photos"], primary["missing_photos"]
    if primary["planned_photos"] != 200 or not 0 <= photos <= 200 or missing != 200 - photos:
        raise ValueError("primary photograph coverage accounting differs")
    if missing:
        if (
            primary["full_cohort_estimate"] is not False
            or primary["mean"] is not None
            or primary["ci95"] is not None
            or len(primary.get("worst_case_full_cohort_bounds", [])) != 2
        ):
            raise ValueError("unavailable comparisons require a null primary and explicit bounds")
        return False
    if primary["full_cohort_estimate"] is not True or primary["mean"] is None:
        raise ValueError("complete primary coverage accounting differs")
    return True


def required_aggregates() -> frozenset[str]:
    if (ROOT / "ready.json").exists() and read("ready.json").get("label_audit_code") is not None:
        return EXPECTED_AGGREGATES | {"label-audit-aggregate.json.gz"}
    return EXPECTED_AGGREGATES


def validate_label_audit(value: dict[str, Any]) -> None:
    ready = read("ready.json")
    if (
        value.get("study") != STUDY
        or value.get("producer_source_sha256") != SOURCE
        or value.get("config_sha256") != CONFIG
        or value.get("test_split_used") is not False
        or value.get("model_inference_performed") is not False
        or value.get("new_conditions")
        != ["natural_j", "natural_remainder", "matched_remainder", "matched_full"]
        or value.get("source_label_audit_code") != ready.get("label_audit_code")
        or value.get("source_cpu_manifest") != ready["cpu_preparation"]["manifest"]
        or set(value.get("reports", {}))
        != {"a8", "a9", "a8-on-a9-cohort", "a8-a9-matched", "remainder"}
        or any(
            report.get("model_inference_performed") is not False
            for report in value["reports"].values()
        )
    ):
        raise ValueError("label-audit result has different source/cohort/no-inference scope")


def validate_compressed_label_audit(content: bytes) -> None:
    if not 0 < len(content) <= 10 * 1024**2:
        raise ValueError("compressed label aggregate exceeds the approved export cap")
    with gzip.GzipFile(fileobj=io.BytesIO(content), mode="rb") as stream:
        uncompressed = stream.read(100 * 1024**2 + 1)
    if not 0 < len(uncompressed) <= 100 * 1024**2:
        raise ValueError("uncompressed label aggregate exceeds the approved export cap")
    validate_label_audit(dict(json.loads(uncompressed)))


def collect(output: Path) -> dict[str, Any]:
    conn, endpoint, _ = connect()
    lease_id = read("lease.json")["id"]
    matches = [
        m
        for m in conn.image.images(is_hidden=True)
        if prop(m, "vlm_study") == STUDY
        and prop(m, "vlm_lease_id") == lease_id
        and prop(m, "vlm_kind") == "result-manifest"
        and m.status == "active"
    ]
    if len(matches) != 1:
        raise RuntimeError("one verified result manifest is required; raw downloads are forbidden")
    manifest = dict(
        json.loads(
            small_download(
                conn, endpoint, image_record(matches[0]), "result-manifest", 10 * 1024**2
            )
        )
    )
    if (
        manifest["study"] != STUDY
        or manifest["raw_artifact_downloads_allowed"] is not False
        or manifest["producer_source_sha256"] != SOURCE
        or manifest["config_sha256"] != CONFIG
        or manifest["status"] not in ("completed", "partial")
    ):
        raise ValueError("result manifest scope differs")
    verify_preservation(conn, manifest)
    files = {r["name"]: r for r in manifest["files"]}
    if len(files) != len(manifest["files"]) or not set(files).issubset(PUBLIC):
        raise ValueError("aggregate delivery contains unexpected/duplicate files")
    if manifest["status"] == "completed" and not required_aggregates().issubset(files):
        raise ValueError("completed result is missing required aggregate reports")
    data = small_download(
        conn, endpoint, manifest["aggregate_bundle"], "aggregate-bundle", 100 * 1024**2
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
                raise ValueError("unsafe or non-aggregate archive member")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("missing aggregate payload")
            content = handle.read(10 * 1024**2 + 1)
            record = files[member.name]
            if (
                len(content) != member.size
                or member.size != record["bytes"]
                or hashlib.sha256(content).hexdigest() != record["sha256"]
            ):
                raise ValueError("aggregate member hash/size differs")
            payloads[member.name] = content
    if set(payloads) != set(files):
        raise ValueError("aggregate bundle is incomplete")
    estimable = None
    if manifest["status"] == "completed":
        estimable = primary_estimable(json.loads(payloads["remainder-aggregate.json"])["primary"])
    if "label-audit-aggregate.json.gz" in payloads:
        validate_compressed_label_audit(payloads["label-audit-aggregate.json.gz"])
    output.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError("refusing to overwrite different collected evidence")
        path.write_bytes(content)
    save("result-manifest.json", manifest)
    return {
        "status": manifest["status"],
        "aggregate_files": len(files),
        "raw_archives_downloaded": False,
        "scientific_primary_not_estimable": None if estimable is None else not estimable,
    }


def cleanup() -> dict[str, Any]:
    conn, _, endpoint = connect()
    manifest = read("result-manifest.json")
    verify_preservation(conn, manifest)
    server_id = read("instance.json")["id"] if (ROOT / "instance.json").exists() else None
    if server_id is None:
        raise RuntimeError("owned server identity is missing; reconcile before cleanup")
    server = conn.compute.find_server(server_id, ignore_missing=True) if server_id else None
    if server:
        if (
            server.metadata.get("vlm_study") != STUDY
            or server.metadata.get("vlm_lease_id") != read("lease.json")["id"]
        ):
            raise ValueError("server is outside owned study scope")
        record_boot_volume(conn, server.id)
    if not (ROOT / "volume.json").exists():
        raise RuntimeError("owned boot-volume identity is unknown; cleanup is blocked")
    owned = read("volume.json")
    if (
        owned["server_id"] != server_id
        or owned.get("study", STUDY) != STUDY
        or owned.get("lease_id", read("lease.json")["id"]) != read("lease.json")["id"]
    ):
        raise ValueError("recorded boot volume is outside owned study scope")
    if server:
        conn.compute.delete_server(server)
        conn.compute.wait_for_delete(server, wait=55, interval=5)
    if (ROOT / "volume.json").exists():
        owned = read("volume.json")
        volume = conn.block_storage.find_volume(owned["id"], ignore_missing=True)
        if volume:
            if volume.size != 200 or volume.attachments or owned["server_id"] != server_id:
                raise ValueError("only the detached owned 200-GiB boot volume may be removed")
            conn.block_storage.delete_volume(volume)
    lease = read("lease.json")
    response = conn.session.delete(endpoint + "/leases/" + lease["id"], timeout=60, raise_exc=False)
    if response.status_code not in (200, 202, 204, 404):
        response.raise_for_status()
    if (ROOT / "security-group.json").exists():
        group = conn.network.find_security_group(
            read("security-group.json")["id"], ignore_missing=True
        )
        if group:
            if group.name != NAME + "-outbound" or group.description != STUDY:
                raise ValueError("security group is outside owned study scope")
            conn.network.delete_security_group(group, ignore_missing=True)
    remaining = bool(server_id and conn.compute.find_server(server_id, ignore_missing=True))
    if (ROOT / "volume.json").exists():
        remaining |= bool(
            conn.block_storage.find_volume(read("volume.json")["id"], ignore_missing=True)
        )
    if (ROOT / "security-group.json").exists():
        remaining |= bool(
            conn.network.find_security_group(read("security-group.json")["id"], ignore_missing=True)
        )
    live = conn.session.get(endpoint + "/leases/" + lease["id"], timeout=60, raise_exc=False)
    if live.status_code == 404:
        lease_inactive = True
    else:
        live.raise_for_status()
        lease_inactive = live.json()["lease"]["status"] in ("TERMINATED", "DELETED")
    remaining |= not lease_inactive
    result = {
        "owned_resources_remaining": remaining,
        "private_raw_archive_preserved": True,
        "audited_archive_preserved": manifest["status"] == "completed",
        "scientific_status": manifest["status"],
        "lease_inactive": lease_inactive,
        "unrelated_volumes_modified": False,
        "credentials_created_or_revoked": False,
    }
    save("cleanup.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "inspect",
            "stage",
            "stage-ready",
            "reserve",
            "reconcile-rejected",
            "cancel-unlaunched",
            "launch",
            "status",
            "collect",
            "cleanup",
        ),
    )
    parser.add_argument("--inputs-json", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--rejection-json", type=Path)
    parser.add_argument("--schedule-approval", type=Path)
    parser.add_argument("--cpu-manifest-record", type=Path)
    parser.add_argument("--label-audit-code-record", type=Path)
    parser.add_argument(
        "--worker-wrapper", type=Path, default=REPO / "scripts/chameleon_a10_ready_worker.py"
    )
    parser.add_argument(
        "--worker-shared", type=Path, default=REPO / "scripts/chameleon_a10_worker.py"
    )
    parser.add_argument(
        "--start-at", help="timezone-aware reservation start; fixed duration four hours"
    )
    parser.add_argument(
        "--code",
        type=Path,
        default=Path("/private/tmp/a10-code-package-5r7btx1m/a10-code-only.tar.gz"),
    )
    parser.add_argument("--worker", type=Path, default=REPO / "scripts/chameleon_a10_worker.py")
    parser.add_argument(
        "--output", type=Path, default=REPO / "results/experiment-a10-remainder-v1/completed"
    )
    args = parser.parse_args()
    if args.start_at is not None and args.action != "reserve":
        parser.error("--start-at is only valid for reserve")
    if args.schedule_approval is not None and args.action != "reserve":
        parser.error("--schedule-approval is only valid for reserve")
    os.umask(0o077)
    if args.action == "stage":
        if args.inputs_json is None or args.approval is None:
            parser.error("stage requires --inputs-json and --approval")
        result = stage(args)
        result = {"staged": True, "code_sha256": result["code"]["sha256"], "archives_verified": 4}
    elif args.action == "stage-ready":
        if args.cpu_manifest_record is None:
            parser.error("stage-ready requires --cpu-manifest-record")
        ready = stage_ready(args)
        result = {
            "ready": True,
            "prepared_manifest_sha256": ready["cpu_preparation"]["prepared_manifest_sha256"],
            "raw_archives_downloaded": False,
        }
    elif args.action == "reconcile-rejected":
        result = reconcile_rejected(args.rejection_json)
    elif args.action == "collect":
        result = collect(args.output)
    elif args.action == "reserve":
        result = lease_summary(reserve(args.start_at, args.schedule_approval))
    else:
        result = {
            "inspect": inspect,
            "cancel-unlaunched": cancel_unlaunched,
            "launch": launch,
            "status": status,
            "cleanup": cleanup,
        }[args.action]()
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
