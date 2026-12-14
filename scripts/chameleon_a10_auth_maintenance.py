"""One-shot existing-login renewal, bounded to the approved Sunday A10 window."""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import platform
import plistlib
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chameleon_a10 as operator
from chameleon_a10_schedule import disable_interactive_login

STATE = "auth-state.json"
LABEL = "org.vlm-jspace.a10-auth-maintenance"
LAUNCH_AGENT = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
NOT_BEFORE = datetime(2026, 11, 13, 18, 54, 56, tzinfo=UTC)
DEADLINE = datetime(2026, 11, 16, 3, 40, tzinfo=UTC)


def now() -> datetime:
    return datetime.now(UTC)


def cached_refresh_only() -> None:
    disable_interactive_login()
    plugin = importlib.import_module("ccauth.plugin")

    def refresh(self: Any, session: Any) -> Any:
        cached = plugin._load_refresh_token(plugin.REFRESH_TOKEN_CACHE)
        if not cached:
            raise RuntimeError("existing cached login required")
        token = self._get_access_token(
            session, {"grant_type": "refresh_token", "refresh_token": cached, "scope": self.scope}
        )
        plugin._save_refresh_token(
            plugin.REFRESH_TOKEN_CACHE, self._last_token_response.get("refresh_token", cached)
        )
        return plugin.access.create(resp=self._get_keystone_token(session, token))

    plugin.ChameleonDeviceAuth.get_unscoped_auth_ref = refresh


def cached_expiry() -> str | None:
    try:
        plugin = importlib.import_module("ccauth.plugin")
        token = plugin._load_refresh_token(plugin.REFRESH_TOKEN_CACHE)
        payload = str(token).split(".")[1]
        expiry = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]
        return datetime.fromtimestamp(expiry, UTC).isoformat()
    except Exception:
        return None


def run() -> dict[str, Any]:
    current = now()
    if current < NOT_BEFORE or current >= DEADLINE:
        gated = {
            "status": "waiting" if current < NOT_BEFORE else "deadline_reached",
            "authentication_attempted": False,
        }
        if current >= DEADLINE:
            gated.update(cleanup_owned_auth_job())
        return gated
    result: dict[str, Any] = {
        "study": operator.STUDY,
        "checked_at": current.isoformat(),
        "deadline": DEADLINE.isoformat(),
        "success": False,
        "login_required": True,
        "token_expires_at": None,
        "cached_login_expires_at": None,
    }
    try:
        cached_refresh_only()
        conn, _, _ = operator.connect()
        access = conn.session.auth.get_access(conn.session)
        expiry = operator.date(access.expires.isoformat())
        if not conn.session.get_token() or expiry <= current:
            raise RuntimeError("current existing-login access required")
        result.update(
            success=True,
            login_required=False,
            token_expires_at=expiry.isoformat(),
            cached_login_expires_at=cached_expiry(),
        )
    except Exception:
        pass
    return dict(operator.save(STATE, result))


def cleanup_owned_auth_job() -> dict[str, Any]:
    if platform.system() != "Darwin":
        return {"cleanup_not_applicable": True}
    removed = False
    try:
        if LAUNCH_AGENT.is_symlink() or not LAUNCH_AGENT.is_file():
            raise ValueError("owned plist unavailable")
        data = LAUNCH_AGENT.read_bytes()
        value = plistlib.loads(data)
        if (
            value.get("Label") != LABEL
            or value.get("WorkingDirectory") != str(operator.REPO)
            or value.get("ProgramArguments") != [sys.executable, str(Path(__file__).resolve())]
        ):
            raise ValueError("plist ownership differs")
        if LAUNCH_AGENT.is_symlink() or LAUNCH_AGENT.read_bytes() != data:
            raise ValueError("plist changed during verification")
        # Remove the owned future trigger before bootout can terminate this process itself.
        LAUNCH_AGENT.unlink()
        removed = True
        result = subprocess.run(
            ["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
            start_new_session=True,
        )
        return {"auth_job_plist_removed": True, "cleanup_unconfirmed": result.returncode != 0}
    except Exception:
        return {"auth_job_plist_removed": removed, "cleanup_unconfirmed": True}


def make_launch_agent(argv: list[str], workdir: Path, logs: Path) -> dict[str, Any]:
    return {
        "Label": LABEL,
        "ProgramArguments": argv,
        "WorkingDirectory": str(workdir),
        "RunAtLoad": True,
        "StartInterval": 3600,
        "StandardOutPath": str(logs / "auth-maintenance.log"),
        "StandardErrorPath": str(logs / "auth-maintenance-error.log"),
        "EnvironmentVariables": {"PYTHONDONTWRITEBYTECODE": "1"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-plist", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--logs", type=Path, default=operator.ROOT / "logs")
    args = parser.parse_args()
    if args.print_plist:
        sys.stdout.buffer.write(
            plistlib.dumps(
                make_launch_agent(
                    [str(args.python), str(Path(__file__).resolve())], operator.REPO, args.logs
                )
            )
        )
        return 0
    result = run()
    print(json.dumps(result), flush=True)
    return int(result.get("login_required", False))


if __name__ == "__main__":
    raise SystemExit(main())
