"""Bounded UTC launch trigger for the separately booked A10/A11 reruns."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

PRIVATE = Path.home() / ".local/share/vlm-jspace"
# Launch from verified private sources so concurrent workspace edits cannot alter a run.
REPO = PRIVATE / "rerun-source-20261126"
PYTHON = Path.home() / ".local/share/vlm-jspace/chameleon-client/bin/python"
RUNS = {
    "a10": {
        "name": "vlm-a10-rerun-20261126",
        "root": PRIVATE / "experiment-a10-rerun-20261126",
        "start": datetime(2026, 11, 27, 0, 9, tzinfo=UTC),
        "hours": 4,
        "preflight_minutes": 15,
    },
    "a11": {
        "name": "vlm-a11-rerun-20261126",
        "root": PRIVATE / "experiment-a11-rerun-20261126",
        "start": datetime(2026, 11, 27, 4, 25, tzinfo=UTC),
        "hours": 1,
        "preflight_minutes": 10,
    },
}


def now() -> datetime:
    return datetime.now(UTC)


def state(study: str, current: datetime | None = None) -> dict[str, Any]:
    run = RUNS[study]
    current = now() if current is None else current
    start, end = run["start"], run["start"] + timedelta(hours=run["hours"])
    deadline = end + timedelta(minutes=10)
    preflight = start - timedelta(minutes=run["preflight_minutes"])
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


def supervise(study: str) -> dict[str, Any]:
    root = RUNS[study]["root"]
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "trigger.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"study": study, "status": "trigger_already_running"}
        current = now()
        report = state(study, current)
        while report["status"] == "waiting":
            time.sleep(
                min(
                    30.0,
                    (datetime.fromisoformat(report["preflight_utc"]) - current).total_seconds(),
                )
            )
            current = now()
            report = state(study, current)
        if report["status"] != "eligible":
            return report
        deadline = datetime.fromisoformat(report["deadline_utc"])
        if study == "a10":
            runtime_path = (
                REPO / "results/experiment-a10-remainder-v1/friday-2026-11-20/friday_runtime.py"
            )
            spec = importlib.util.spec_from_file_location("a10_rerun_runtime", runtime_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("A10 frozen runtime unavailable")
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            runtime.PRIVATE = root
            runtime.OUTPUT = REPO / "results/experiment-a10-remainder-v1/rerun-2026-11-26"
            runtime.START = report["start_utc"]
            runtime.END = report["end_utc"]
            runtime.AUTH_DEADLINE = deadline
            runtime.SUPERVISOR_LABEL = "org.vlm-jspace.a10-rerun-20261126"
            runtime.AUTH_LABEL = runtime.SUPERVISOR_LABEL + "-auth"
            operator, supervisor, auth = runtime.configure()
            operator.NAME = RUNS[study]["name"]
            auth.cached_refresh_only()
            result = supervisor.run(runtime.OUTPUT)
            return {**report, "status": "supervision_returned", "result": result}
        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import chameleon_a11 as operator

        operator.ROOT = root
        operator.NAME = RUNS[study]["name"]
        result = operator.supervise()
        return {**report, "status": "supervision_returned", "result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=tuple(RUNS))
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    result = state(args.study) if args.status else supervise(args.study)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
