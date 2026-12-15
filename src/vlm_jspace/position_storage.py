"""A9 numerical transactions: interrupted writes never masquerade as completed chunks."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, sha256_file
from .compact_data import save_numerical as _save_numerical


def ready(path: Path) -> bool:
    sidecar = path.with_suffix(".json")
    transaction = path.with_suffix(".transaction.json")
    if path.exists() and sidecar.exists():
        if transaction.exists():
            if sha256_file(path) != json.loads(sidecar.read_text())["sha256"]:
                raise ValueError("interrupted numerical transaction has a checksum mismatch")
            transaction.unlink()
        return True
    if transaction.exists():
        # Only a known unfinished transaction may be retried. Preserve its bytes remotely.
        recovery = path.parent / ".interrupted" / uuid.uuid4().hex
        recovery.mkdir(parents=True)
        preserved = []
        for part in (path, sidecar, transaction):
            if part.exists():
                preserved.append({"name": part.name, "sha256": sha256_file(part)})
                part.replace(recovery / part.name)
        atomic_write_json(
            recovery / "recovery.json",
            {
                "reason": "incomplete numerical transaction; recompute same frozen workload",
                "preserved": preserved,
            },
        )
        return False
    if path.exists() or sidecar.exists():
        raise ValueError("unexplained partial artifact; investigation required")
    return False


def save_numerical(path: Path, payload: dict[str, Any]) -> str:
    if ready(path):
        return _save_numerical(path, payload)
    transaction = path.with_suffix(".transaction.json")
    atomic_write_json(transaction, {"numerical_artifact": path.name, "committed": False})
    digest = _save_numerical(path, payload)
    transaction.unlink()
    return digest
