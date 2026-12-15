"""Local supervisor for the single approved Sunday A10 lease; no replacement booking."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import plistlib
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import chameleon_a10 as operator

STATE = "sunday-supervisor.json"


def now() -> datetime:
    return datetime.now(UTC)


def disable_interactive_login() -> None:
    plugin = importlib.import_module("ccauth.plugin")

    def reject_device_flow(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("interactive login is disabled for the scheduled supervisor")

    plugin.ChameleonDeviceAuth._poll_device_flow = reject_device_flow


def event(name: str, **values: int | bool | str) -> dict[str, Any]:
    result = {"event": name, **values}
    print(json.dumps(result), flush=True)
    return result


def state() -> dict[str, Any]:
    return operator.read(STATE) if (operator.ROOT / STATE).exists() else {"study": operator.STUDY}


def mark(**values: Any) -> dict[str, Any]:
    return operator.save(STATE, {**state(), **values})


def preflight() -> dict[str, Any]:
    operator.approval()
    operator.schedule_approval()
    saved, staged = operator.read("lease.json"), operator.read("staged.json")
    if (
        staged["producer_source_sha256"] != operator.SOURCE
        or staged["config_sha256"] != operator.CONFIG
    ):
        raise ValueError("frozen source binding differs")
    if (
        hashlib.sha256(Path(staged["worker_path"]).read_bytes()).hexdigest()
        != staged["worker_sha256"]
    ):
        raise ValueError("staged worker differs")
    conn, _, endpoint = operator.connect()
    operator.token(conn, operator.date(operator.SUNDAY_END))
    live = operator.lease_api(conn, endpoint, "GET", "/leases/" + saved["id"])["lease"]
    if (
        live["id"] != saved["id"]
        or live["name"] != operator.NAME
        or operator.provider_date(live["start_date"]) != operator.date(operator.SUNDAY_START)
        or operator.provider_date(live["end_date"]) != operator.date(operator.SUNDAY_END)
        or live["status"] not in ("PENDING", "STARTING", "ACTIVE")
    ):
        raise ValueError("approved lease is not ready")
    operator.reserved_flavor(live, saved)
    if list(conn.compute.servers()):
        raise ValueError("project compute must be absent before launch")
    for record in (staged["code"], *staged["archives"].values()):
        operator.verify_image(conn, record)
    if (operator.ROOT / "ready.json").exists():
        verifier = getattr(operator, "verify_ready", None)
        if verifier is None:
            raise ValueError("CPU-ready delivery requires its verified operator binding")
        verifier(conn)
    return dict(live)


def cancel_once() -> dict[str, Any]:
    if state().get("cancel_attempted"):
        return event(
            "cancellation_already_attempted", confirmed=bool(state().get("cancel_confirmed"))
        )
    mark(cancel_attempted=True)
    try:
        result = operator.cancel_unlaunched()
        confirmed = result["lease_inactive"] is True
    except Exception:
        confirmed = False
    mark(
        cancel_confirmed=confirmed,
        terminal=True,
        outcome="cancelled" if confirmed else "cancellation_unconfirmed",
    )
    return event("cancelled" if confirmed else "cancellation_unconfirmed", confirmed=confirmed)


def run(output: Path, *, poll_seconds: int = 60) -> dict[str, Any]:
    if not 1 <= poll_seconds <= 60:
        raise ValueError("poll interval must be between one and 60 seconds")
    start, end = operator.date(operator.SUNDAY_START), operator.date(operator.SUNDAY_END)
    deadline = end + timedelta(minutes=10)
    current = now()
    if current < start - timedelta(minutes=15):
        return event(
            "waiting",
            seconds_until_preflight=int((start - timedelta(minutes=15) - current).total_seconds()),
        )
    if current >= deadline:
        return event("supervisor_deadline_reached", resources_may_need_review=True)
    if state().get("terminal"):
        return event(
            "supervisor_already_finished",
            cleanup_verified=bool(state().get("cleanup_verified")),
            cancellation_confirmed=bool(state().get("cancel_confirmed")),
        )
    launched = (operator.ROOT / "instance.json").exists()
    if not launched:
        if state().get("launch_called") and not (operator.ROOT / "instance.json").exists():
            mark(terminal=True, outcome="launch_unconfirmed")
            return event("launch_unconfirmed", resources_may_need_review=True)
        while now() < start:
            try:
                preflight()
            except ValueError:
                event("preflight_invalid", cancellation_required=True)
                return cancel_once()
            except Exception:
                cutoff = start - timedelta(minutes=5)
                if now() >= cutoff:
                    event("preflight_unready_cutoff", cancellation_required=True)
                    return cancel_once()
                event(
                    "preflight_retry",
                    seconds_until_cutoff=max(0, int((cutoff - now()).total_seconds())),
                )
                time.sleep(min(poll_seconds, max(0.01, (cutoff - now()).total_seconds())))
                continue
            event(
                "preflight_ready", seconds_until_start=max(0, int((start - now()).total_seconds()))
            )
            time.sleep(min(poll_seconds, max(0.01, (start - now()).total_seconds())))
        while now() < end - timedelta(minutes=30):
            try:
                live = preflight()
            except Exception:
                mark(terminal=True, outcome="launch_preflight_unconfirmed")
                return event("launch_preflight_unconfirmed", resources_may_need_review=True)
            if live["status"] == "ACTIVE":
                mark(launch_called=True)
                try:
                    operator.launch()
                except Exception:
                    mark(terminal=True, outcome="launch_unconfirmed")
                    return event("launch_unconfirmed", resources_may_need_review=True)
                event("single_launch_recorded", server_count=1)
                launched = True
                break
            event("awaiting_active_lease", server_count=0)
            time.sleep(poll_seconds)
        if not launched:
            mark(terminal=True, outcome="launch_window_missed")
            return event("launch_window_missed", resources_may_need_review=True)
    while now() < deadline:
        collected = state().get("collected", False)
        if not collected:
            try:
                operator.status()
            except Exception:
                event("status_unavailable", resources_may_need_review=True)
            try:
                result = operator.collect(output)
            except RuntimeError:
                event("awaiting_verified_publication", raw_downloads=0)
            except Exception:
                mark(terminal=True, outcome="collection_validation_failed")
                return event("collection_validation_failed", resources_may_need_review=True)
            else:
                mark(collected=True, scientific_status=result["status"])
                event("aggregates_collected", files=int(result["aggregate_files"]), raw_downloads=0)
                collected = True
        if collected:
            try:
                result = operator.cleanup()
            except Exception:
                mark(terminal=True, outcome="cleanup_unconfirmed")
                return event("cleanup_unconfirmed", unknown_volumes_retained=True)
            if result["owned_resources_remaining"] is False:
                mark(terminal=True, outcome="cleanup_verified", cleanup_verified=True)
                return event("cleanup_verified", raw_archives_preserved=True)
            event("cleanup_pending", raw_archives_preserved=True)
        time.sleep(poll_seconds)
    mark(outcome="supervisor_deadline_reached")
    return event("supervisor_deadline_reached", resources_may_need_review=True)


def make_launch_agent(command: list[str], workdir: Path, logs: Path) -> dict[str, Any]:
    """Return a plist only; the caller verifies America/Chicago local time before installation."""
    if (
        not command
        or not Path(command[0]).is_absolute()
        or not workdir.is_absolute()
        or not logs.is_absolute()
    ):
        raise ValueError("absolute program, working directory and log paths are required")
    return {
        "Label": "org.vlm-jspace.a10-sunday",
        "ProgramArguments": command,
        "WorkingDirectory": str(workdir),
        "RunAtLoad": True,
        "StartCalendarInterval": {"Month": 11, "Day": 15, "Hour": 17, "Minute": 15},
        "StandardOutPath": str(logs / "sunday-supervisor.log"),
        "StandardErrorPath": str(logs / "sunday-supervisor-error.log"),
        "EnvironmentVariables": {"PYTHONDONTWRITEBYTECODE": "1"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=operator.REPO / "results/experiment-a10-remainder-v1/completed",
    )
    parser.add_argument("--print-plist", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--logs", type=Path, default=operator.ROOT / "logs")
    args = parser.parse_args()
    if args.print_plist:
        sys.stdout.buffer.write(
            plistlib.dumps(
                make_launch_agent(
                    [str(args.python), str(Path(__file__).resolve()), "--output", str(args.output)],
                    operator.REPO,
                    args.logs,
                )
            )
        )
        return 0
    try:
        disable_interactive_login()
        run(args.output)
    except Exception:
        event("supervisor_unconfirmed", resources_may_need_review=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
