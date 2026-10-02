#!/usr/bin/env python3
"""One GPU process at a time, with measured forecasts and a durable run ledger."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from vlm_jspace.artifacts import atomic_write_json, stable_hash
from vlm_jspace.models import PINNED_QWEN_7B


def fits_budget(seconds: float, remaining: float, free_bytes: int) -> bool:
    """Reserve 25% of remaining time and 2 GiB for the OS and final packaging."""
    return seconds >= 0 and seconds <= remaining * 0.75 and free_bytes >= 2 * 1024**3


def run_stage(
    name: str, arguments: list[str], forecast: float, root: Path, deadline: datetime
) -> Path:
    ledger_path = root / "queue-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    previous = [entry for entry in ledger if entry["stage"] == name]
    if previous:
        if len(previous) != 1 or previous[0].get("command_sha256") != stable_hash(arguments):
            raise RuntimeError(f"{name}: existing ledger command is missing or incompatible")
        run_id = str(previous[0]["run_id"])
        if Path(run_id).name != run_id:
            raise RuntimeError(f"{name}: invalid ledger run ID")
        directory = root / run_id
        manifest = json.loads((directory / "manifest.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        if manifest["status"] != "completed" or any(
            metrics.get(field) is False
            for field in ("execution_complete", "all_requested_complete")
        ):
            raise RuntimeError(f"{name}: existing ledger run is incomplete")
        print(json.dumps({"stage": name, "reused_completed_run": directory.name}), flush=True)
        return directory
    remaining = (deadline - datetime.now(UTC)).total_seconds()
    if not fits_budget(forecast, remaining, shutil.disk_usage(root).free):
        raise RuntimeError(f"{name} does not fit the measured time/disk safety budget")
    before = set(root.glob("*/manifest.json"))
    started = time.perf_counter()
    command = [sys.executable, *arguments]
    print(json.dumps({"stage": name, "command": command, "forecast_seconds": forecast}), flush=True)
    with (root / f"queue-{name}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    candidates = []
    for path in set(root.glob("*/manifest.json")) - before:
        manifest = json.loads(path.read_text())
        if manifest["status"] == "completed" and manifest["command"][2:3] == arguments[1:2]:
            candidates.append(path.parent)
    if len(candidates) != 1:
        raise RuntimeError(f"{name}: expected one completed run, found {len(candidates)}")
    directory = candidates[0]
    metrics = json.loads((directory / "metrics.json").read_text())
    if metrics.get("execution_complete") is False or metrics.get("all_requested_complete") is False:
        raise RuntimeError(f"{name}: requested workload did not finish")
    ledger.append(
        {
            "stage": name,
            "run_id": directory.name,
            "seconds": time.perf_counter() - started,
            "command_sha256": stable_hash(arguments),
        }
    )
    atomic_write_json(ledger_path, ledger)
    print(json.dumps(ledger[-1]), flush=True)
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cohorts", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--lens-resume", required=True, type=Path)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--cell-seconds", required=True, type=float)
    parser.add_argument("--fit-seconds", required=True, type=float)
    parser.add_argument("--readout-cell-seconds", required=True, type=float)
    parser.add_argument("--prefill-seconds", required=True, type=float)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
    if (
        deadline.tzinfo is None
        or min(args.cell_seconds, args.fit_seconds, args.readout_cell_seconds, args.prefill_seconds)
        <= 0
    ):
        parser.error("timezone-aware deadline and positive measured throughput are required")
    root = args.artifact_root
    root.mkdir(parents=True, exist_ok=True)
    train = sorted(
        args.cohorts.glob("train-*-seed17.json"), key=lambda p: int(p.name.split("-")[1])
    )[-1]
    n_train = json.loads(train.read_text())["selected_count"]
    common = [
        "-m",
        "vlm_jspace.experiments",
        "--dataset-root",
        str(args.dataset_root),
        "--manifest",
        str(args.manifest),
        "--artifact-root",
        str(root),
        "--prompts",
        "2",
        "--deadline",
        args.deadline,
    ]
    baseline = run_stage(
        "validation",
        common[:2]
        + ["baseline"]
        + common[2:]
        + ["--subset", "validation", "--cohort", str(args.cohorts / "validation-810-seed17.json")],
        1620 * args.cell_seconds + 60,
        root,
        deadline,
    )
    train_run = run_stage(
        "train",
        common[:2]
        + ["baseline"]
        + common[2:]
        + ["--subset", "train_discovery", "--cohort", str(train)],
        2 * n_train * args.cell_seconds + 60,
        root,
        deadline,
    )
    fit = run_stage(
        "fit",
        [
            "-m",
            "vlm_jspace.lens.runner",
            "fit",
            "--artifact-root",
            str(root),
            "--revision",
            PINNED_QWEN_7B.model_revision,
            "--resume",
            str(args.lens_resume),
            "--dim-batch",
            "8",
            "--max-prompts",
            "100",
            "--deadline",
            args.deadline,
            "--expected-prompt-seconds",
            str(args.fit_seconds),
        ],
        100 * args.fit_seconds + 120,
        root,
        deadline,
    )
    grounding = run_stage(
        "grounding",
        common[:2]
        + ["grounding"]
        + common[2:]
        + [
            "--subset",
            "validation",
            "--cohort",
            str(args.cohorts / "validation-810-seed17.json"),
            "--reuse-run",
            str(baseline),
        ],
        1620 * args.cell_seconds + 180,
        root,
        deadline,
    )
    analysis_args = [
        "-m",
        "vlm_jspace.analysis",
        "--artifact-root",
        str(root),
        "--revision",
        PINNED_QWEN_7B.model_revision,
        "--device",
        "cuda",
        "--batch-size",
        "24",
        "--torch-threads",
        "4",
        "--bootstrap",
        "2000",
    ]
    validation_readouts = run_stage(
        "validation-readouts",
        analysis_args
        + ["--runs", str(baseline), "--lens"]
        + [str(fit / f"lens-{size:03d}.pt") for size in (1, 5, 10, 25, 50, 100)],
        3240 * args.readout_cell_seconds * 3.5 + 600,
        root,
        deadline,
    )
    for name, source, cells in (("train", train_run, n_train * 4), ("grounding", grounding, 9720)):
        run_stage(
            f"{name}-readouts",
            analysis_args + ["--runs", str(source), "--lens", str(fit / "lens-100.pt")],
            cells * args.readout_cell_seconds + 600,
            root,
            deadline,
        )
    groups = json.loads((validation_readouts / "metrics.json").read_text())["groups"]
    scores: dict[tuple[int, str], list[float]] = {}
    for row in groups:
        if (
            row["method"] == "jacobian"
            and row["lens_prompts"] == 100
            and row["protocol"] == "label_free"
            and row["condition"] == "original"
            and row["position"] in ("final_user", "pre_generation")
            and row["auroc"] is not None
        ):
            scores.setdefault((row["layer"], row["position"]), []).append(row["auroc"])
    if not scores:
        raise RuntimeError("no eligible validation readout groups for perturbation selection")
    layer, position = max(scores, key=lambda key: (sum(scores[key]) / len(scores[key]), key))
    atomic_write_json(
        root / "perturbation-selection.json",
        {
            "source_run_id": validation_readouts.name,
            "layer": layer,
            "position": position,
            "policy": "highest mean class/prompt label-free validation AUROC at lens100",
            "mean_auroc": sum(scores[(layer, position)]) / len(scores[(layer, position)]),
            "semantic_steering": False,
            "direction": "fixed coordinate 0; numerical sensitivity only",
            "strength_grid": [0.0025, 0.005, 0.01, 0.02],
            "seed": 17,
        },
    )
    run_stage(
        "perturb",
        [
            "-m",
            "vlm_jspace.experiments",
            "perturb",
            "--dataset-root",
            str(args.dataset_root),
            "--manifest",
            str(args.manifest),
            "--artifact-root",
            str(root),
            "--subset",
            "validation",
            "--cohort",
            str(args.cohorts / "validation-200-seed17.json"),
            "--prompts",
            "1",
            "--deadline",
            args.deadline,
            "--layer",
            str(layer),
            "--position",
            position,
            "--strength-grid",
            "0.0025,0.005,0.01,0.02",
            "--no-capture",
        ],
        200 * 15 * args.prefill_seconds + 180,
        root,
        deadline,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
