#!/usr/bin/env python3
"""Run the approved follow-up sequentially; retain failed and completed stages."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from vlm_jspace.artifacts import atomic_write_json, sha256_file, stable_hash


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "prior-artifacts",
        "dataset-root",
        "manifest",
        "cohort",
        "protocol",
        "donors",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--started-at", required=True, help="Original study start, timezone-aware ISO"
    )
    parser.add_argument("--probe-max-iter", type=int, default=80)
    args = parser.parse_args()
    started = datetime.fromisoformat(args.started_at.replace("Z", "+00:00"))
    if started.tzinfo is None:
        parser.error("study start must have an explicit timezone")
    args.output.mkdir(parents=True, exist_ok=True)
    old = args.prior_artifacts
    lens = old / "lens-fit-20261001T222224Z-c9072f74/lens-100.pt"
    stages = [
        (
            "probes",
            7200,
            [
                "-m",
                "vlm_jspace.followup_probes",
                "--train-run",
                str(old / "baseline-20261001T214015Z-e8b2a672"),
                "--validation-run",
                str(old / "baseline-20261001T212817Z-b3557c0e"),
                "--blank-run",
                str(old / "grounding-20261001T225352Z-b018e02a"),
                "--lens",
                str(lens),
                "--max-iter",
                str(args.probe_max_iter),
                "--readout-run",
                str(old / "readouts-20261001T230843Z-efefe6ee"),
                "--readout-run",
                str(old / "readouts-20261001T233801Z-3754ead7"),
            ],
        ),
        (
            "sparse",
            10800,
            [
                "-m",
                "vlm_jspace.followup_sparse",
                "--run",
                str(old / "baseline-20261001T214015Z-e8b2a672"),
                "--cohort",
                str(args.cohort),
                "--lens",
                str(lens),
            ],
        ),
        ("regions", 14400, ["-m", "vlm_jspace.followup", "regions"]),
        (
            "restoration",
            10800,
            [
                "-m",
                "vlm_jspace.followup",
                "restoration",
                "--lens",
                str(lens),
                "--donors",
                str(args.donors),
            ],
        ),
    ]
    ledger_path = args.output / "queue-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    for name, cap, command in stages:
        cap_seconds = float(cap)
        directory = args.output / (
            "probes-refined" if name == "probes" and args.probe_max_iter != 80 else name
        )
        if name == "probes" and directory.name == "probes-refined":
            previous = args.output / "probes/manifest.json"
            if previous.exists():
                cap_seconds -= float(json.loads(previous.read_text()).get("elapsed_seconds", 0))
        if name == "regions":
            qa = args.output / "causal-training-qa.json"
            if not qa.exists():
                qa_command = [
                    sys.executable,
                    str(Path(__file__).with_name("check_followup_causal.py")),
                    "--dataset-root",
                    str(args.dataset_root),
                    "--manifest",
                    str(args.manifest),
                    "--protocol",
                    str(args.protocol),
                    "--output",
                    str(qa),
                ]
                with (args.output / "causal-training-qa.log").open("w") as log:
                    subprocess.run(qa_command, stdout=log, stderr=subprocess.STDOUT, check=True)
            qa_result = json.loads(qa.read_text())
            if qa_result["status"] != "passed":
                raise RuntimeError("real-model training causal QA did not pass")
            cap_seconds -= float(qa_result["elapsed_seconds"])
        manifest = directory / "manifest.json"
        if directory.exists():
            if not manifest.is_file() or json.loads(manifest.read_text())["status"] != "completed":
                raise RuntimeError(
                    f"{name}: existing incomplete run retained; use a new study root"
                )
            if name == "probes":
                protocol = json.loads((directory / "protocol.json").read_text())
                if protocol["solver"]["max_iter"] != args.probe_max_iter:
                    raise RuntimeError(
                        "existing probe solver differs; keep it and use a new output root"
                    )
            entry = {
                "stage": name,
                "reused_completed": True,
                "manifest_sha256": sha256_file(manifest),
            }
        else:
            remaining = 12 * 3600 - (datetime.now(UTC) - started).total_seconds()
            if remaining <= 0:
                raise TimeoutError("12-hour experiment budget reached; preserve partial work")
            budget = min(cap_seconds, remaining)
            if name in {"regions", "restoration"}:
                command += [
                    "--dataset-root",
                    str(args.dataset_root),
                    "--manifest",
                    str(args.manifest),
                    "--protocol",
                    str(args.protocol),
                ]
            command += ["--output", str(directory), "--budget-seconds", str(budget)]
            launched = datetime.now(UTC)
            entry = {
                "stage": name,
                "started_at_utc": launched.isoformat(),
                "command_sha256": stable_hash(command),
                "budget_seconds": budget,
            }
            ledger.append(entry)
            atomic_write_json(ledger_path, ledger)
            with (args.output / f"{directory.name}.log").open("w") as stream:
                result = subprocess.run(
                    [sys.executable, *command], stdout=stream, stderr=subprocess.STDOUT, check=False
                )
            entry.update(
                return_code=result.returncode, finished_at_utc=datetime.now(UTC).isoformat()
            )
            if manifest.is_file():
                entry["manifest_sha256"] = sha256_file(manifest)
            atomic_write_json(ledger_path, ledger)
            if result.returncode:
                raise RuntimeError(f"{name} stopped; durable records and log retained")
            if not manifest.is_file() or json.loads(manifest.read_text())["status"] != "completed":
                raise RuntimeError(
                    f"{name} returned without a complete workload; inspect retained records"
                )
        if entry not in ledger:
            ledger.append(entry)
        atomic_write_json(ledger_path, ledger)
        print(json.dumps(entry), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
