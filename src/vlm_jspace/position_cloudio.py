"""Chameleon-only private artifact transfer; raw download is impossible on the Mac."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tarfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .position_policy import STUDY


def credentials() -> dict[str, Any]:
    if platform.system() != "Linux" or not Path("/root/a9-bootstrap.json").is_file():
        raise RuntimeError("raw A9 transfers are restricted to Chameleon workers")
    cfg: dict[str, Any] = json.loads(Path("/root/a9-bootstrap.json").read_text())
    if cfg.get("study") != STUDY:
        raise ValueError("wrong cloud worker scope")
    return cfg


def token(cfg: dict[str, Any]) -> str:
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
    req = urllib.request.Request(
        cfg["identity_endpoint"] + "/auth/tokens",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return str(response.headers["X-Subject-Token"])


def api(method: str, url: str, *, data: Any = None, headers: dict[str, str] | None = None) -> Any:
    cfg = credentials()
    h = {
        "X-Auth-Token": token(cfg),
        "Accept": "application/octet-stream" if url.endswith("/file") else "application/json",
    }
    h.update(headers or {})
    return urllib.request.urlopen(
        urllib.request.Request(url, data=data, headers=h, method=method), timeout=1200
    )


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            value.update(block)
    return value.hexdigest()


def metadata(identity: str) -> dict[str, Any]:
    endpoint = credentials()["image_endpoint"]
    with api("GET", endpoint + "/images/" + identity) as response:
        result: dict[str, Any] = json.load(response)
    return result


def fetch(identity: str, expected: str, destination: Path) -> None:
    credentials()
    m = metadata(identity)
    if m["status"] != "active" or m["visibility"] != "private" or not m["os_hidden"]:
        raise ValueError("active private hidden artifact required")
    if m.get("vlm_sha256") != expected:
        raise ValueError("artifact expected SHA256 differs from cloud metadata")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        with (
            api(
                "GET", credentials()["image_endpoint"] + "/images/" + identity + "/file"
            ) as response,
            temporary.open("wb") as output,
        ):
            while block := response.read(8 * 1024**2):
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    if (
        destination.stat().st_size != m["size"]
        or digest(destination) != expected
        or m["os_hash_algo"] != "sha512"
        or digest(destination, "sha512") != m["os_hash_value"]
    ):
        raise ValueError("private archive byte count or SHA256/SHA512 mismatch")


def publish(path: Path, kind: str, **properties: Any) -> dict[str, Any]:
    cfg = credentials()
    expected = digest(path)
    identity = None
    for attempt in range(5):
        try:
            if identity is None:
                body = {
                    "name": "vlm-a9-" + kind + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S"),
                    "visibility": "private",
                    "os_hidden": True,
                    "container_format": "bare",
                    "disk_format": "raw",
                    "vlm_study": STUDY,
                    "vlm_sha256": expected,
                    "vlm_kind": kind,
                    **properties,
                }
                with api(
                    "POST",
                    cfg["image_endpoint"] + "/images",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                ) as response:
                    identity = json.load(response)["id"]
            with (
                path.open("rb") as stream,
                api(
                    "PUT",
                    cfg["image_endpoint"] + "/images/" + identity + "/file",
                    data=stream,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(path.stat().st_size),
                    },
                ) as response,
            ):
                response.read()
            m = metadata(identity)
            if (
                m["status"] != "active"
                or m["visibility"] != "private"
                or not m["os_hidden"]
                or m["os_hash_algo"] != "sha512"
                or m["os_hash_value"] != digest(path, "sha512")
            ):
                raise ValueError("published artifact verification failed")
            return {
                "image_id": identity,
                "sha256": expected,
                "sha512": m["os_hash_value"],
                "bytes": path.stat().st_size,
            }
        except (OSError, urllib.error.URLError):
            if attempt == 4:
                raise
            identity = None
            time.sleep(2**attempt)
    raise AssertionError("unreachable artifact publication state")


def extract(archive: Path, destination: Path) -> None:
    credentials()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as saved:
        saved.extractall(destination, filter="data")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "publish"])
    parser.add_argument("--image-id")
    parser.add_argument("--sha256")
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--kind", default="artifact")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.image_id, args.sha256, args.path)
        print(
            json.dumps({"remote_fetch_verified": True, "bytes": args.path.stat().st_size}),
            flush=True,
        )
    else:
        cfg = credentials()
        print(
            json.dumps(publish(args.path, args.kind, vlm_run=cfg.get("run_id", "a9-20261106"))),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
