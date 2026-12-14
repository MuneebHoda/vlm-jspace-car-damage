"""Finite UTC trigger for the existing November 20 A10/A11 supervisors only."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CLIENT = Path.home() / ".local/share/vlm-jspace/chameleon-client/bin/python"
LOCK_ROOT = Path.home() / ".local/share/vlm-jspace/nov20-bounded-triggers"
WINDOWS = {
    "a10": (datetime(2026, 11, 21, 0, 7, tzinfo=UTC), 4, 15),
    "a11": (datetime(2026, 11, 21, 4, 23, tzinfo=UTC), 1, 10),
}


def now() -> datetime:
    return datetime.now(UTC)


def status(study: str, current: datetime | None = None) -> dict[str, Any]:
    start, hours, early_minutes = WINDOWS[study]
    current = now() if current is None else current
    if current.tzinfo is None:
        raise ValueError("timezone-aware current time required")
    preflight = start - timedelta(minutes=early_minutes)
    end = start + timedelta(hours=hours)
    deadline = end + timedelta(minutes=10)
    return {
        "study": study,
        "status": "waiting"
        if current < preflight
        else "expired"
        if current >= deadline
        else "eligible",
        "preflight_utc": preflight.isoformat(),
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "deadline_utc": deadline.isoformat(),
    }


def command(study: str) -> list[str]:
    if study not in WINDOWS:
        raise ValueError("only the fixed A10/A11 November 20 windows are supported")
    script = (
        REPO / "results/experiment-a10-remainder-v1/friday-2026-11-20/friday_runtime.py"
        if study == "a10"
        else REPO / "scripts/chameleon_a11.py"
    )
    return [str(CLIENT), str(script), "supervise"]


def run(study: str, current: datetime | None = None, *, wait: bool = False) -> dict[str, Any]:
    checked = now() if current is None else current
    state = status(study, checked)
    if state["status"] == "expired" or (state["status"] == "waiting" and not wait):
        return state
    LOCK_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (LOCK_ROOT / (study + ".lock")).open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {**state, "status": "supervisor_wrapper_already_running"}
        # Recheck after acquiring the lock; a late interval must never start a child.
        checked = now() if current is None else current
        state = status(study, checked)
        while wait and state["status"] == "waiting":
            delay = (datetime.fromisoformat(state["preflight_utc"]) - checked).total_seconds()
            time.sleep(min(30.0, delay))
            checked = now()
            state = status(study, checked)
        if state["status"] != "eligible":
            return state
        remaining = (datetime.fromisoformat(state["deadline_utc"]) - checked).total_seconds()
        if remaining <= 0:
            return {**state, "status": "expired"}
        try:
            result = subprocess.run(command(study), check=False, timeout=remaining)
        except subprocess.TimeoutExpired:
            return {**state, "status": "supervisor_deadline_timeout"}
        return {**state, "status": "supervision_returned", "returncode": result.returncode}


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=tuple(WINDOWS))
    parser.add_argument("--status", action="store_true", help="read-only UTC window status")
    parser.add_argument(
        "--wait", action="store_true", help="hold one local wrapper until UTC preflight"
    )
    args = parser.parse_args()
    result = status(args.study) if args.status else run(args.study, wait=args.wait)
    print(json.dumps(result, sort_keys=True), flush=True)
    if result["status"] == "supervisor_deadline_timeout":
        return 1
    return int(result.get("returncode", 0) != 0)


if __name__ == "__main__":
    raise SystemExit(main())
