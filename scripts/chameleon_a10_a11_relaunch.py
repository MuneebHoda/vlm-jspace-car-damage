"""Run the two frozen studies with bounded, compressed VM startup payloads."""

from __future__ import annotations

import argparse
import base64
import fcntl
import gzip
import importlib.util
import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

BASE = Path.home() / ".local/share/vlm-jspace"
SNAPSHOT = BASE / "rerun-source-20261126"
PARITY_REPAIR = BASE / "experiment-a10-parity-repair-20261126"
ROOTS = {study: BASE / f"experiment-{study}-gzip-relaunch-20261127" for study in ("a10", "a11")}
HOURS = {"a10": 4, "a11": 1}
PREFLIGHT = {"a10": 15, "a11": 10}
NOVA_LIMIT = 65535


def compress_user_data(payload: str) -> str:
    raw = base64.b64decode(payload, validate=True)
    if not raw.startswith(b"#cloud-config\n"):
        raise ValueError("expected cloud-config user data")
    result = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    if len(result) > NOVA_LIMIT:
        raise ValueError("compressed user data exceeds Nova's 65535-byte limit")
    return result


def launch_diagnostic(error: Exception) -> dict[str, Any]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    request_id = headers.get("x-openstack-request-id") or headers.get("x-compute-request-id")
    request_id = request_id or getattr(error, "request_id", None)
    if not isinstance(request_id, str) or not re.fullmatch(r"req-[a-fA-F0-9-]{36}", request_id):
        request_id = None
    # Provider validation errors may quote the entire request, including its token.
    details = str(getattr(error, "details", "") or "").lower()
    message = str(getattr(error, "message", "") or "").lower()
    reason = next(
        (
            reason
            for phrase, reason in (
                ("user_data", "user_data_validation"),
                ("quota", "quota"),
                ("no valid host", "no_valid_host"),
                ("flavor", "flavor"),
                ("volume", "volume"),
            )
            if phrase in details or phrase in message
        ),
        "unclassified",
    )
    return {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "error_type": type(error).__name__,
        "http_status": getattr(response, "status_code", getattr(error, "status_code", None)),
        "request_id": request_id,
        "provider_reason": reason,
    }


def configure(study: str, start: datetime, end: datetime) -> tuple[Any, Any]:
    if end - start != timedelta(hours=HOURS[study]):
        raise ValueError("lease duration differs from the approved study")
    root = ROOTS[study]
    name = f"vlm-{study}-gzip-relaunch-20261127"
    sys.path.insert(0, str(SNAPSHOT / "scripts"))
    if study == "a10":
        spec = importlib.util.spec_from_file_location(
            "a10_prior_repair", PARITY_REPAIR / "launch.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("verified A10 parity repair is missing")
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        previous.ROOT, previous.NAME = root, name
        operator, supervisor = previous.configure(start, end)
        output = previous.WORKSPACE / "results/experiment-a10-remainder-v1/relaunch-2026-11-27"

        def supervise() -> dict[str, Any]:
            return supervisor.run(output, poll_seconds=30)

    else:
        import chameleon_a11 as operator

        operator.REPO, operator.ROOT, operator.NAME = SNAPSHOT, root, name
        operator.verify_stage()
        supervise = operator.supervise

    cloudinit, launch = operator.cloudinit, operator.launch

    def cloudinit_checked(*args: Any, **kwargs: Any) -> str:
        before = cloudinit(*args, **kwargs)
        after = compress_user_data(before)
        operator.save(
            "payload-size.json",
            {
                "original_bytes": len(before),
                "submitted_bytes": len(after),
                "nova_limit": NOVA_LIMIT,
            },
        )
        return after

    def launch_checked() -> dict[str, Any]:
        try:
            return launch()
        except Exception as exc:
            if not (root / "launch-error.json").exists():
                operator.save("launch-error.json", launch_diagnostic(exc))
            raise

    operator.cloudinit, operator.launch = cloudinit_checked, launch_checked
    return operator, supervise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(ROOTS))
    args = parser.parse_args()
    study = args.study
    root = ROOTS[study]
    os.umask(0o077)
    with (root / "trigger.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        lease = json.loads((root / "lease.json").read_text())
        start, end = (
            datetime.fromisoformat(lease[key]).replace(tzinfo=UTC)
            for key in ("start_date", "end_date")
        )
        if lease["name"] != f"vlm-{study}-gzip-relaunch-20261127":
            raise ValueError("lease name differs from this relaunch")
        if datetime.now(UTC) >= end + timedelta(minutes=10):
            return 0
        _, supervise = configure(study, start, end)
        preflight = start - timedelta(minutes=PREFLIGHT[study])
        print(
            json.dumps(
                {
                    "event": "waiting_for_preflight",
                    "lease_id": lease["id"],
                    "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(),
                }
            ),
            flush=True,
        )
        while (seconds := (preflight - datetime.now(UTC)).total_seconds()) > 0:
            time.sleep(min(30.0, seconds))
        print(json.dumps(supervise()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
