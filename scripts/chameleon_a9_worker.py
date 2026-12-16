"""Private outbound-only A9 job dispatcher; no scientific elapsed-time cutoff."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

os.umask(0o077)
ROOT = Path("/srv/vlm")
CFG_PATH = Path("/root/a9-bootstrap.json")


def event(kind: str, **values: Any) -> None:
    print(
        "A9_EVENT " + json.dumps({"kind": kind, "utc": datetime.now(UTC).isoformat(), **values}),
        flush=True,
    )


def request(method: str, url: str, *, data: bytes | None = None, token: str | None = None) -> Any:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/octet-stream" if url.endswith("/file") else "application/json",
    }
    if token:
        headers["X-Auth-Token"] = token
    return urllib.request.urlopen(
        urllib.request.Request(url, data=data, headers=headers, method=method), timeout=120
    )


def authenticate(cfg: dict[str, Any]) -> tuple[str, float]:
    body = {
        "auth": {
            "identity": {
                "methods": ["application_credential"],
                "application_credential": {
                    "id": cfg["credential_id"],
                    "secret": cfg["credential_secret"],
                },
            }
        }
    }
    with request(
        "POST", cfg["identity_endpoint"] + "/auth/tokens", data=json.dumps(body).encode()
    ) as response:
        expiry = datetime.fromisoformat(
            json.load(response)["token"]["expires_at"].replace("Z", "+00:00")
        )
        return response.headers["X-Subject-Token"], expiry.timestamp()


def metadata(cfg: dict[str, Any], token: str) -> dict[str, Any]:
    """Read only the owned server's dispatch metadata through authenticated Nova."""
    if not cfg.get("server_id"):
        with request(
            "GET", cfg["compute_endpoint"] + "/servers?name=" + cfg["server_name"], token=token
        ) as response:
            matches = [r for r in json.load(response)["servers"] if r["name"] == cfg["server_name"]]
        if len(matches) != 1:
            raise ValueError("owned worker server name is not unique")
        cfg["server_id"] = matches[0]["id"]
    with request(
        "GET", cfg["compute_endpoint"] + "/servers/" + cfg["server_id"] + "/metadata", token=token
    ) as response:
        return dict(json.load(response)["metadata"])


def reservation_token(cfg: dict[str, Any], token: str, details: dict[str, Any]) -> str:
    credential_path = Path("/root/a9-reservation-credential.json")
    if credential_path.is_file():
        credential = json.loads(credential_path.read_text())
        if (
            cfg.get("reservation_credential_id") != credential["id"]
            or time.time() > cfg.get("reservation_credential_expiry", 0) - 300
        ):
            bearer, expires = authenticate(
                {
                    **cfg,
                    "credential_id": credential["id"],
                    "credential_secret": credential["secret"],
                }
            )
            cfg.update(
                {
                    "reservation_credential_id": credential["id"],
                    "reservation_credential_token": bearer,
                    "reservation_credential_expiry": expires,
                }
            )
        return str(cfg["reservation_credential_token"])
    identity = details.get("a9_reservation_auth_image_id")
    if identity and cfg.get("reservation_auth_image_id") != identity:
        with request(
            "GET", cfg["image_endpoint"] + "/images/" + identity + "/file", token=token
        ) as response:
            auth = json.load(response)
        Path("/root/a9-reservation-auth.json").write_text(json.dumps(auth))
        cfg["reservation_auth_image_id"] = identity
        cfg["reservation_token"] = auth["token"]
    return str(cfg.get("reservation_token", token))


def record_cpu_lease(lease: dict[str, Any]) -> None:
    path = ROOT / "control/cpu-provider-ledger.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text()) if path.exists() else []
    snapshot = {key: lease[key] for key in ("id", "start_date", "end_date", "status")}
    if rows and rows[-1]["snapshot"] == snapshot:
        return
    rows.append({"observed_at_utc": datetime.now(UTC).isoformat(), "snapshot": snapshot})
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG_PATH.read_text())
    seen_path = ROOT / "dispatcher-completed.json"
    seen = set(json.loads(seen_path.read_text())) if seen_path.exists() else set()
    token, expiry = authenticate(cfg)
    event("worker_ready", role=cfg["role"])
    while True:
        try:
            if time.time() > expiry - 300:
                token, expiry = authenticate(cfg)
            details = metadata(cfg, token)
            reservation = reservation_token(cfg, token, details)
            lease_url = cfg["reservation_endpoint"] + "/leases/" + cfg["lease_id"]
            with request("GET", lease_url, token=reservation) as response:
                lease = json.load(response)["lease"]
            if cfg["role"] == "cpu":
                record_cpu_lease(lease)
            start = datetime.fromisoformat(lease["start_date"]).replace(tzinfo=UTC)
            end = datetime.fromisoformat(lease["end_date"]).replace(tzinfo=UTC)
            remaining = (end - datetime.now(UTC)).total_seconds()
            can_renew = (
                not (ROOT / "control/scientific-error.json").exists()
                and not (ROOT / "control/completed.json").exists()
            )
            if (
                cfg["role"] == "cpu"
                and can_renew
                and remaining <= 0.3 * (end - start).total_seconds()
            ):
                try:
                    with request(
                        "PUT",
                        lease_url,
                        token=reservation,
                        data=json.dumps(
                            {"end_date": (end + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")}
                        ).encode(),
                    ) as response:
                        response.read()
                    event("cpu_lease_extended", end=(end + timedelta(hours=1)).isoformat())
                    record_cpu_lease({**lease, "end_date": (end + timedelta(hours=1)).isoformat()})
                except Exception as exc:
                    event("cpu_extension_pending", error=type(exc).__name__)
            identity = details.get("a9_job_image_id")
            if not identity or identity in seen:
                time.sleep(20)
                continue
            with request(
                "GET", cfg["image_endpoint"] + "/images/" + identity + "/file", token=token
            ) as response:
                raw = response.read()
            job = json.loads(raw)
            script = job["script"]
            if hashlib.sha256(script.encode()).hexdigest() != job["script_sha256"]:
                raise ValueError("job script checksum mismatch")
            path = ROOT / ("job-" + identity + ".sh")
            path.write_text(script)
            log_path = ROOT / ("job-" + identity + ".log")
            status_path = ROOT / ("job-" + identity + "-status.json")
            if status_path.exists():
                status = json.loads(status_path.read_text())
            else:
                event("job_started", job_id=identity)
                with log_path.open("wb") as log:
                    process = subprocess.Popen(
                        ["bash", str(path)], stdout=log, stderr=subprocess.STDOUT
                    )
                    while process.poll() is None:
                        # The dispatcher stays responsive to provider leases while work continues.
                        time.sleep(20)
                        try:
                            if time.time() > expiry - 300:
                                token, expiry = authenticate(cfg)
                            reservation = reservation_token(cfg, token, metadata(cfg, token))
                            if (
                                cfg["role"] == "cpu"
                                and not (ROOT / "control/scientific-error.json").exists()
                                and not (ROOT / "control/completed.json").exists()
                            ):
                                with request("GET", lease_url, token=reservation) as response:
                                    current = json.load(response)["lease"]
                                record_cpu_lease(current)
                                a = datetime.fromisoformat(current["start_date"]).replace(
                                    tzinfo=UTC
                                )
                                b = datetime.fromisoformat(current["end_date"]).replace(tzinfo=UTC)
                                if (b - datetime.now(UTC)).total_seconds() <= (
                                    b - a
                                ).total_seconds() * 0.3:
                                    with request(
                                        "PUT",
                                        lease_url,
                                        token=reservation,
                                        data=json.dumps(
                                            {
                                                "end_date": (b + timedelta(hours=1)).strftime(
                                                    "%Y-%m-%d %H:%M"
                                                )
                                            }
                                        ).encode(),
                                    ) as response:
                                        response.read()
                                    event(
                                        "cpu_lease_extended",
                                        end=(b + timedelta(hours=1)).isoformat(),
                                    )
                                    record_cpu_lease(
                                        {
                                            **current,
                                            "end_date": (b + timedelta(hours=1)).isoformat(),
                                        }
                                    )
                        except Exception as exc:
                            event("heartbeat_retry", error=type(exc).__name__)
                        if cfg["role"] == "gpu":
                            progress_path = ROOT / "results/run-01/progress.json"
                            if progress_path.exists():
                                try:
                                    progress = json.loads(progress_path.read_text())
                                    event("scientific_progress", **progress)
                                except (OSError, ValueError):
                                    pass
                status = {
                    "job_id": identity,
                    "returncode": process.returncode,
                    "log": str(log_path),
                }
                status_path.write_text(json.dumps(status))
            if cfg["role"] == "gpu" and (ROOT / "results").exists():
                archive = ROOT / ("results-" + identity + ".tar.gz")
                if not archive.exists():
                    with tarfile.open(
                        archive.with_suffix(".tmp"), "w:gz", compresslevel=1
                    ) as output:
                        output.add(
                            ROOT / "results",
                            arcname="results",
                            filter=lambda item: None if item.name.endswith(".tmp") else item,
                        )
                        output.add(log_path, arcname="gpu-job.log")
                    archive.with_suffix(".tmp").replace(archive)
                raw = subprocess.check_output(
                    [
                        "/usr/bin/python3",
                        "/root/a9-transfer.py",
                        "publish",
                        "--path",
                        str(archive),
                        "--kind",
                        "gpu-raw",
                    ]
                )
                status["artifact"] = json.loads(raw)
            (ROOT / ("job-" + identity + "-status.json")).write_text(json.dumps(status))
            event("job_finished", **status)
            if status["returncode"]:
                event("job_error_tail", text=log_path.read_text(errors="replace")[-6000:])
            seen.add(identity)
            seen_path.write_text(json.dumps(sorted(seen)))
        except Exception as exc:
            event(
                "dispatcher_retry",
                error=type(exc).__name__,
                detail=str(exc)[:250],
                endpoint=getattr(exc, "url", None),
            )
            time.sleep(20)


if __name__ == "__main__":
    main()
