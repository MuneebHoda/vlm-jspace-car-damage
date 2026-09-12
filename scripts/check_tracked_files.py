#!/usr/bin/env python3
"""Reject tracked local artifacts, credential files, and oversized binaries."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

MAX_TRACKED_BYTES = 10 * 1024 * 1024
BLOCKED_ROOTS = {
    ".cache",
    ".huggingface",
    ".venv",
    "activations",
    "artifacts",
    "cardd",
    "checkpoints",
    "data",
    "datasets",
    "logs",
    "models",
    "outputs",
    "runs",
    "wandb",
}
BLOCKED_SUFFIXES = {".ckpt", ".key", ".npy", ".npz", ".pem", ".pt", ".pth", ".safetensors"}
BLOCKED_NAMES = {".env", "credentials.json", "secrets.json"}


def find_violations(root: Path, relative_paths: Iterable[Path]) -> list[str]:
    violations: list[str] = []
    for relative in relative_paths:
        path = root / relative
        first = relative.parts[0].lower()
        name = relative.name.lower()
        if first in BLOCKED_ROOTS or first.startswith("cardd"):
            violations.append(f"local artifact path: {relative}")
        elif (
            name in BLOCKED_NAMES
            or name.startswith(".env.")
            or path.suffix.lower() in BLOCKED_SUFFIXES
        ):
            violations.append(f"blocked file type: {relative}")
        elif path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            violations.append(f"file exceeds 10 MiB: {relative}")
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True)
    paths = [Path(value.decode()) for value in result.stdout.split(b"\0") if value]
    violations = find_violations(root, paths)
    if violations:
        print("Tracked-file policy violations:")
        print("\n".join(f"- {violation}" for violation in violations))
        return 1
    print(f"Tracked-file policy passed ({len(paths)} files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
