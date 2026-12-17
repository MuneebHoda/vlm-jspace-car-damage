"""Run the previously approved, unchanged A10 operator once for today's request."""

import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = Path("/Users/muneebhoda/Documents/Masters - Fall 2026/Chicago Capstone Project")
sys.path.insert(0, str(REPO / "scripts"))
import chameleon_a10 as op  # noqa: E402
from chameleon_a10_auth_maintenance import cached_refresh_only  # noqa: E402

os.umask(0o077)
op.ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a10-20261120-immediate"
op.NAME = "vlm-a10-20261120-immediate"
PUBLIC = REPO / "results/experiment-a10-remainder-v1/attempt-2026-11-20-immediate"
PUBLIC.mkdir(parents=True, exist_ok=True)


def report(**fields):
    result = dict(fields)
    result.update(study=op.STUDY, checked_at_utc=datetime.now(UTC).isoformat())
    path = PUBLIC / "launch-status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    print(json.dumps(result), flush=True)
    return result


def main():
    cached_refresh_only()
    conn, _, endpoint = op.connect()
    leases = op.lease_api(conn, endpoint, "GET", "/leases")["leases"]
    active = [x for x in leases if x["status"] not in ("TERMINATED", "DELETED")]
    servers = list(conn.compute.servers())
    if active or servers:
        report(
            status="existing_resources_require_reconciliation",
            nonterminated_leases=len(active),
            project_servers=len(servers),
            new_resources_created=False,
        )
        return
    if op.ROOT.exists():
        report(
            status="existing_attempt_directory_requires_reconciliation", new_resources_created=False
        )
        return
    previous = op.ROOT.parent / "experiment-a10-20261117"
    op.ROOT.mkdir(mode=0o700)
    for name in ("staged.json", "ready.json"):
        source = previous / name
        (op.ROOT / name).write_bytes(source.read_bytes())
        os.chmod(op.ROOT / name, 0o600)
    approved = json.loads((previous / "approval.json").read_text())
    approved.update(
        authorization_source="User: See can we run immediately, I really need results; 2026-11-20 America/Los_Angeles",  # noqa: E501
        recorded_at_utc=datetime.now(UTC).isoformat(),
        previous_attempt="experiment-a10-20261117",
    )
    op.save("approval.json", approved)
    op.approval()
    if (
        hashlib.sha256((REPO / "configs/experiment-a10-remainder-v1.json").read_bytes()).hexdigest()
        != op.CONFIG
    ):
        raise RuntimeError("frozen configuration differs")
    op.verify_ready(conn)
    report(
        status="preflight_passed_reserving_immediate_slot",
        gpu_count=1,
        max_hours=4,
        max_service_units=16,
        prior_nonterminated_leases=0,
        prior_project_servers=0,
        raw_downloads=0,
    )
    try:
        lease = op.reserve()
    except RuntimeError:
        if (op.ROOT / "reservation-rejection.json").exists():
            rejection = op.read("reservation-rejection.json")
            reconciled = op.reconcile_rejected()
            report(
                status="immediate_reservation_rejected",
                provider_http_status=rejection["http_status"],
                provider_request_id=rejection["request_id"],
                provider_diagnostic=rejection["provider_diagnostic"],
                requested_start_utc=rejection["request"]["start_date"],
                requested_end_utc=rejection["request"]["end_date"],
                rejection_reconciled=True,
                project_servers=reconciled["project_servers"],
                accepted_new_reservations=0,
                gpu_inference_started=False,
                raw_downloads=0,
            )
            return
        raise
    summary = op.lease_summary(lease)
    summary["lease_status"] = summary.pop("status")
    report(status="reservation_accepted_waiting_for_active", **summary)
    deadline = datetime.now(UTC) + timedelta(minutes=12)
    while datetime.now(UTC) < deadline:
        conn, _, endpoint = op.connect()
        live = op.lease_api(conn, endpoint, "GET", "/leases/" + lease["id"])["lease"]
        if live["status"] == "ACTIVE":
            launched = op.launch()
            report(
                status="gpu_instance_launch_recorded",
                lease_id=lease["id"],
                instance_id=launched["id"],
                boot_volume_recorded=launched["boot_volume_recorded"],
                gpu_count=1,
                max_hours=4,
                max_service_units=16,
                gpu_scientific_results_completed=False,
                raw_downloads=0,
            )
            return
        if live["status"] not in ("CREATING", "PENDING", "STARTING"):
            report(
                status="accepted_lease_requires_inspection",
                lease_id=lease["id"],
                lease_status=live["status"],
                new_launch_attempted=False,
            )
            return
        time.sleep(15)
    report(
        status="accepted_lease_still_pending_requires_supervision",
        lease_id=lease["id"],
        new_launch_attempted=False,
    )


try:
    main()
except Exception as exc:
    report(
        status="operator_stopped_requires_inspection",
        exception_type=type(exc).__name__,
        error=str(exc)[:400],
        scientific_result_status="not_established",
    )
    raise SystemExit(1)  # noqa: B904
