#!/usr/bin/env python3
"""Read-only environment check. No installs, downloads, or model execution.

Run: python scripts/environment_preflight.py [--require-cuda]
The JSON report is a diagnostic, not proof that Qwen or J-lens will fit/run.
Review environment metadata before sharing. Redirect output to a local file;
do not commit hardware reports, licensed data, weights, or credentials.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from typing import Any

PACKAGES = ("torch", "transformers", "accelerate", "qwen-vl-utils", "jlens")


def package_versions() -> dict[str, str | None]:
    """Read installed distribution metadata without installing/importing it."""
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_report() -> dict[str, Any]:
    """Collect a minimal report; absent/broken torch becomes an explicit error."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "packages": package_versions(),
        "torch_import_ok": False,
        "cuda_available": False,
        "cuda_runtime": None,
        "cuda_devices": [],
        "cpu_autograd_ok": False,
        "errors": [],
        "baseline_validated": False,
        "jlens_validated": False,
        "note": "No model loaded; memory sufficiency and VLM compatibility are untested.",
    }
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        # Avoid exception messages that may reveal local installation paths.
        report["errors"].append({"stage": "import_torch", "type": type(exc).__name__})
        return report

    report["torch_import_ok"] = True
    try:
        report["cuda_runtime"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                device = torch.cuda.get_device_properties(index)
                report["cuda_devices"].append({
                    "index": index,
                    "name": device.name,
                    "total_memory_bytes": int(device.total_memory),
                })
    except Exception as exc:
        report["errors"].append({"stage": "inspect_cuda", "type": type(exc).__name__})

    try:
        # Tiny CPU-only check. This does NOT test CUDA backward or J-lens.
        x = torch.tensor(2.0, device="cpu", requires_grad=True)
        (x * x).backward()
        report["cpu_autograd_ok"] = x.grad is not None and float(x.grad.item()) == 4.0
    except Exception as exc:
        report["errors"].append({"stage": "cpu_autograd", "type": type(exc).__name__})
    return report


def exit_code(report: dict[str, Any], require_cuda: bool) -> int:
    """Strict mode checks CUDA visibility, not model or fitting readiness."""
    if not require_cuda:
        return 0
    ok = (report["torch_import_ok"] and report["cuda_available"]
          and bool(report["cuda_devices"]) and report["cpu_autograd_ok"]
          and not report["errors"])
    return 0 if ok else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true",
                        help="Exit 2 when torch/CUDA visibility checks fail.")
    args = parser.parse_args()
    report = collect_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    return exit_code(report, args.require_cuda)


if __name__ == "__main__":
    raise SystemExit(main())
