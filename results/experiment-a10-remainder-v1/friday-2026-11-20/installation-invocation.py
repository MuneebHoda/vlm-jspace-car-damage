"""Install only the bounded Friday jobs, then verify the accepted lease metadata."""

import importlib.util
import json
import os
import plistlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

os.umask(0o077)
repo = Path("/Users/muneebhoda/Documents/Masters - Fall 2026/Chicago Capstone Project")
public = repo / "results/experiment-a10-remainder-v1/friday-2026-11-20"
spec = importlib.util.spec_from_file_location("friday_runtime", public / "friday_runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
operator, supervisor, auth = runtime.configure()
auth.cached_refresh_only()
live = supervisor.preflight()
assert live["id"] == "3db17ac5-1870-4391-880f-a5ca678d8039"
(runtime.PRIVATE / "logs").mkdir(mode=0o700, exist_ok=True)
folder = Path.home() / "Library/LaunchAgents"
folder.mkdir(parents=True, exist_ok=True)
domain = f"gui/{os.getuid()}"
installed = []
for mode in ("auth", "awake", "supervise"):
    value = runtime.launch_agent(mode)
    path = folder / (value["Label"] + ".plist")
    data = plistlib.dumps(value)
    if path.exists() and (path.is_symlink() or path.read_bytes() != data):
        raise RuntimeError("different existing job must not be overwritten")
    if not path.exists():
        path.write_bytes(data)
        path.chmod(0o600)
    subprocess.run(
        ["/usr/bin/plutil", "-lint", str(path)], check=True, capture_output=True, text=True
    )
    probe = subprocess.run(
        ["/bin/launchctl", "print", domain + "/" + value["Label"]], capture_output=True, text=True
    )
    if probe.returncode:
        subprocess.run(
            ["/bin/launchctl", "bootstrap", domain, str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    check = subprocess.run(
        ["/bin/launchctl", "print", domain + "/" + value["Label"]],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if check.returncode:
        raise RuntimeError("installed job not visible")
    installed.append(dict(mode=mode, label=value["Label"], registered=True))
result = dict(
    study=operator.STUDY,
    checked_at_utc=datetime.now(UTC).isoformat(),
    lease_id=live["id"],
    lease_status=live["status"],
    start_at_utc=runtime.START,
    end_at_utc=runtime.END,
    preflight_passed=True,
    frozen_files=runtime.verify_frozen(),
    jobs=installed,
    scientific_inference_started=False,
    mac_must_remain_logged_in_online_lid_open=True,
    idle_sleep_assertion_ends_at_utc=runtime.AUTH_DEADLINE.isoformat(),
    new_credentials_created=False,
)
(public / "launcher-installation.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(result), flush=True)
