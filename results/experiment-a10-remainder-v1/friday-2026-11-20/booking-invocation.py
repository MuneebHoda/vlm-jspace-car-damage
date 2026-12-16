"""Reserve only the explicitly selected Friday A10 window; no GPU launch here."""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path("/Users/muneebhoda/Documents/Masters - Fall 2026/Chicago Capstone Project")
sys.path.insert(0, str(REPO / "scripts"))
import chameleon_a10 as op  # noqa: E402
from chameleon_a10_auth_maintenance import cached_refresh_only  # noqa: E402

os.umask(0o077)
op.ROOT = Path.home() / ".local/share/vlm-jspace/experiment-a10-20261120-friday"
op.NAME = "vlm-a10-20261120-friday"
op.SUNDAY_START = "2026-11-21T00:07:00+00:00"
op.SUNDAY_END = "2026-11-21T04:07:00+00:00"
PUBLIC = REPO / "results/experiment-a10-remainder-v1/friday-2026-11-20"
PUBLIC.mkdir(parents=True, exist_ok=True)


def report(**values):
    values.update(study=op.STUDY, checked_at_utc=datetime.now(UTC).isoformat())
    (PUBLIC / "booking-status.json").write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    print(json.dumps(values), flush=True)


def main():
    cached_refresh_only()
    conn, _, endpoint = op.connect()
    leases = op.lease_api(conn, endpoint, "GET", "/leases")["leases"]
    nonterminated = [x for x in leases if x["status"] not in ("TERMINATED", "DELETED")]
    servers = list(conn.compute.servers())
    if nonterminated or servers or op.ROOT.exists():
        report(
            status="existing_state_requires_reconciliation",
            nonterminated_leases=len(nonterminated),
            project_servers=len(servers),
            new_reservation_created=False,
        )
        return
    op.token(conn, op.date(op.SUNDAY_END))
    op.ROOT.mkdir(mode=0o700)
    previous = op.ROOT.parent / "experiment-a10-20261117"
    for name in ("staged.json", "ready.json"):
        (op.ROOT / name).write_bytes((previous / name).read_bytes())
        os.chmod(op.ROOT / name, 0o600)
    authorization = "User: Yes book it but what will I present for today; 2026-11-20 America/Los_Angeles; selected Friday16:07-20:07 Pacific"  # noqa: E501
    approved = json.loads((previous / "approval.json").read_text())
    approved.update(
        authorization_source=authorization,
        recorded_at_utc=datetime.now(UTC).isoformat(),
        lease_starts_at=op.SUNDAY_START,
        lease_ends_at=op.SUNDAY_END,
        previous_attempt="experiment-a10-20261120-immediate",
    )
    op.save("approval.json", approved)
    op.approval()
    schedule = op.save(  # noqa: F841
        "selected-window-approval.json",
        dict(
            study=op.STUDY,
            approved=True,
            start_at=op.SUNDAY_START,
            end_at=op.SUNDAY_END,
            max_h100_hours=4,
            max_service_units=16,
            authorization_source=authorization,
        ),
    )
    if (
        hashlib.sha256((REPO / "configs/experiment-a10-remainder-v1.json").read_bytes()).hexdigest()
        != op.CONFIG
    ):
        raise RuntimeError("frozen configuration differs")
    op.verify_ready(conn)
    report(
        status="requesting_selected_window",
        start_pacific="2026-11-20T16:07:00-08:00",
        end_pacific="2026-11-20T20:07:00-08:00",
        gpu_count=1,
        max_hours=4,
        max_service_units=16,
        raw_downloads=0,
    )
    try:
        accepted = op.reserve(op.SUNDAY_START, op.ROOT / "selected-window-approval.json")
    except RuntimeError:
        if (op.ROOT / "reservation-rejection.json").exists():
            rejected = op.read("reservation-rejection.json")
            op.reconcile_rejected()
            report(
                status="selected_window_rejected",
                provider_http_status=rejected["http_status"],
                provider_request_id=rejected["request_id"],
                provider_diagnostic=rejected["provider_diagnostic"],
                accepted_new_reservations=0,
                project_servers=0,
                gpu_inference_started=False,
                raw_downloads=0,
            )
            return
        raise
    live = op.lease_api(conn, endpoint, "GET", "/leases/" + accepted["id"])["lease"]
    op.reserved_flavor(live, accepted)
    assert live["name"] == op.NAME
    assert op.provider_date(live["start_date"]) == op.date(op.SUNDAY_START)
    assert op.provider_date(live["end_date"]) == op.date(op.SUNDAY_END)
    summary = op.lease_summary(live)
    summary["lease_status"] = summary.pop("status")
    report(
        status="provider_accepted_selected_window",
        **summary,
        gpu_count=1,
        max_hours=4,
        max_service_units=16,
        gpu_instance_launched=False,
        gpu_scientific_results_completed=False,
        raw_downloads=0,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        report(
            status="booking_stopped_requires_inspection",
            exception_type=type(exc).__name__,
            error=str(exc)[:400],
            accepted_reservation_status="must_reconcile_before_retry",
        )
        raise SystemExit(1)  # noqa: B904
