"""Runtime bindings for the approved Friday A10 lease; frozen modules stay unchanged."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import plistlib
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNTIME = Path(__file__).resolve()
PRIVATE = Path.home() / ".local/share/vlm-jspace/experiment-a10-20261120-friday"
OUTPUT = REPO / "results/experiment-a10-remainder-v1/completed-2026-11-20"
PYTHON = Path.home() / ".local/share/vlm-jspace/chameleon-client/bin/python"
START = "2026-11-21T00:07:00+00:00"
END = "2026-11-21T04:07:00+00:00"
AUTH_DEADLINE = datetime(2026, 11, 21, 4, 17, tzinfo=UTC)
SUPERVISOR_LABEL = "org.vlm-jspace.a10-friday-20261120"
AUTH_LABEL = "org.vlm-jspace.a10-friday-auth-20261120"
AWAKE_LABEL = "org.vlm-jspace.a10-friday-awake-20261120"


def verify_frozen(repo: Path = REPO) -> dict[str, int]:
    counts = {}
    for filename in ("source-freeze.json", "execution-source-freeze.json"):
        manifest = json.loads((repo / "results/experiment-a10-remainder-v1" / filename).read_text())
        for relative, expected in manifest["files"].items():
            if hashlib.sha256((repo / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"frozen file differs: {relative}")
        counts[filename] = len(manifest["files"])
    return counts


def configure():
    """Import and bind local modules only; no login, file writes, or cloud calls."""
    verify_frozen()
    scripts = str(REPO / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    operator = importlib.import_module("chameleon_a10")
    supervisor = importlib.import_module("chameleon_a10_schedule")
    auth = importlib.import_module("chameleon_a10_auth_maintenance")
    operator.ROOT = PRIVATE
    operator.NAME = "vlm-a10-20261120-friday"
    operator.SUNDAY_START, operator.SUNDAY_END = START, END
    supervisor.STATE = "friday-supervisor.json"
    auth.STATE = "friday-auth-state.json"
    auth.LABEL = AUTH_LABEL
    auth.LAUNCH_AGENT = Path.home() / "Library/LaunchAgents" / (AUTH_LABEL + ".plist")
    auth.NOT_BEFORE = datetime(2026, 11, 20, 16, 30, tzinfo=UTC)
    auth.DEADLINE = AUTH_DEADLINE
    auth.cleanup_owned_auth_job = cleanup_owned_auth_job
    return operator, supervisor, auth


def cleanup_owned_auth_job():
    """Remove only this wrapper's exact owned auth trigger after its deadline."""
    path = Path.home() / "Library/LaunchAgents" / (AUTH_LABEL + ".plist")
    removed = False
    try:
        if sys.platform != "darwin" or path.is_symlink() or not path.is_file():
            raise ValueError("owned auth trigger unavailable")
        data = path.read_bytes()
        value = plistlib.loads(data)
        if (
            value.get("Label") != AUTH_LABEL
            or value.get("WorkingDirectory") != str(REPO)
            or value.get("ProgramArguments") != [str(PYTHON), str(RUNTIME), "auth"]
            or path.is_symlink()
            or path.read_bytes() != data
        ):
            raise ValueError("owned auth trigger differs")
        path.unlink()
        removed = True
        done = subprocess.run(
            ["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{AUTH_LABEL}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
            start_new_session=True,
        )
        return {"auth_job_plist_removed": True, "cleanup_unconfirmed": done.returncode != 0}
    except Exception:
        return {"auth_job_plist_removed": removed, "cleanup_unconfirmed": True}


def launch_agent(mode: str) -> dict:
    if mode not in ("supervise", "auth", "awake"):
        raise ValueError("unknown job mode")
    if Path("/etc/localtime").resolve().name != "Los_Angeles":
        raise ValueError("calendar trigger requires verified America/Los_Angeles system timezone")
    label = {"supervise": SUPERVISOR_LABEL, "auth": AUTH_LABEL, "awake": AWAKE_LABEL}[mode]
    argv = [str(PYTHON), str(RUNTIME), mode]
    if mode == "supervise":
        argv = ["/usr/bin/caffeinate", "-i", *argv]
    value = {
        "Label": label,
        "ProgramArguments": argv,
        "WorkingDirectory": str(REPO),
        "RunAtLoad": True,
        "StandardOutPath": str(PRIVATE / "logs" / (mode + ".log")),
        "StandardErrorPath": str(PRIVATE / "logs" / (mode + "-error.log")),
        "EnvironmentVariables": {"PYTHONDONTWRITEBYTECODE": "1"},
    }
    if mode == "supervise":
        value["StartCalendarInterval"] = {"Month": 11, "Day": 20, "Hour": 15, "Minute": 52}
    elif mode == "auth":
        value["StartInterval"] = 3600
    return value


def keep_awake(current: datetime | None = None) -> int:
    """Hold an idle-sleep assertion only until this lease's finite collection deadline."""
    current = datetime.now(UTC) if current is None else current
    seconds = int((AUTH_DEADLINE - current).total_seconds())
    if seconds > 0:
        os.execv("/usr/bin/caffeinate", ["/usr/bin/caffeinate", "-i", "-s", "-t", str(seconds)])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "supervise",
            "auth",
            "awake",
            "plist-supervise",
            "plist-auth",
            "plist-awake",
            "verify",
        ),
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.action.startswith("plist-"):
        sys.stdout.buffer.write(plistlib.dumps(launch_agent(args.action[6:])))
        return 0
    if args.action == "verify":
        print(json.dumps(verify_frozen(), sort_keys=True))
        return 0
    if args.action == "awake":
        return keep_awake()
    _, supervisor, auth = configure()
    auth.cached_refresh_only()  # noqa: E501 -- Patches existing-login renewal; never creates credentials/device flow.
    if args.action == "auth":
        result = auth.run()
        print(json.dumps(result), flush=True)
        return int(result.get("login_required", False))
    supervisor.run(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
