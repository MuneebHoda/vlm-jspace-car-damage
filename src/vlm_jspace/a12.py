"""Private A12 split, capture, CPU probe lock, and paired direct-add scoring."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .a12_capture import (
    ROLE_PROMPTS,
    A12Error,
    capture,
    load_plan,
    load_role,
    read_captures,
    read_json,
    split_plan,
)
from .a12_metrics import (
    LAMP_INDEX,
    MIN_FIRED,
    PRECISION_FLOOR,
    RESAMPLES,
    Array,
    calibrate,
    eligible_omissions,
    label_matrix,
    paired_report,
)
from .artifacts import atomic_write_json, sha256_file, stable_hash
from .experiments import SEED
from .followup_probes import REGULARIZATIONS, fit_probe, predict_probe, select_regularization
from .lens.runner import atomic_torch_save
from .reusable_run import private

MAX_ITER = 400
PROBE_TENSORS = ("weight", "bias", "mean", "scale")


def _cpu_settings() -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    return {"torch": str(torch.__version__), "numpy": np.__version__, "torch_threads": 1}


def _lamp_logits(probe: dict[str, Any], features: Tensor) -> Array:
    scores = predict_probe(probe, features)[:, LAMP_INDEX].numpy()
    if not np.isfinite(scores).all():
        raise A12Error("probe produced nonfinite lamp logits")
    return scores


def fit(plan: Path, captures: Path, output: Path) -> dict[str, Any]:
    """Fit on TRAIN and calibrate once. The scoring files are unopened in this command."""
    private(plan / "protocol.json", captures / "manifest.json", output / "lock.json")
    protocol = load_plan(plan)
    environment = _cpu_settings()
    train = load_role(plan, protocol, "train")
    calibration = load_role(plan, protocol, "calibration")
    features, _, train_digest = read_captures(captures, protocol, "train", train)
    groups = [row["photo_group"] for row in train for _ in ROLE_PROMPTS["train"]]
    truth = label_matrix([row["labels"] for row in train for _ in ROLE_PROMPTS["train"]])
    if not truth.any(axis=0).all() or truth.all(axis=0).any():
        raise A12Error("each TRAIN probe head needs both annotated outcomes")
    labels = torch.from_numpy(truth).float()
    output.mkdir(parents=True, mode=0o700)
    l2, cv = select_regularization(features, labels, groups, MAX_ITER)
    model = fit_probe(features, labels, l2, MAX_ITER)
    solver = {key: value for key, value in model.items() if key not in PROBE_TENSORS}
    converged = not solver["iteration_cap_reached"] and math.isfinite(solver["max_gradient"])
    lock = {
        "schema_version": 1,
        "protocol_sha256": stable_hash(protocol),
        "cpu": environment,
        "train_capture_sha256": train_digest,
        "train_only_cv": cv,
        "training": {
            "photos": len(train),
            "feature_rows": len(features),
            "annotation_positive_rows_in_taxonomy_order": truth.sum(axis=0).tolist(),
            "regularizations": REGULARIZATIONS,
            "cv_folds": 3,
            "cv_seed": SEED,
            "max_iter": MAX_ITER,
            "line_search": "strong_wolfe",
            "selection": "macro-AUROC, strongest L2 on ties",
            "final_solver": solver,
        },
        "gate_policy": {
            "score": "lamp broken probe logit",
            "fires": "valid baseline without lamp and score >= threshold",
            "threshold_selection": "maximum omission recall with the higher threshold on ties",
            "precision_floor": PRECISION_FLOOR,
            "min_fired_calibration": MIN_FIRED,
            "invalid_baseline": "retain verbatim, exclude from gating and count as empty sets",
            "bootstrap": {
                "unit": "original-photo/byte group",
                "seed": SEED,
                "resamples": RESAMPLES,
            },
        },
        "qualified": False,
        "threshold": None,
        "stop_reason": "final_solver_did_not_stop_before_cap",
    }
    if converged:
        cal_features, baseline, cal_digest = read_captures(
            captures, protocol, "calibration", calibration
        )
        probe = {k: model[k] for k in PROBE_TENSORS}
        scores = _lamp_logits(probe, cal_features)
        cal_truth = label_matrix([row["labels"] for row in calibration])
        eligible = eligible_omissions(baseline)
        threshold, curve = calibrate(cal_truth[eligible, LAMP_INDEX], scores[eligible])
        atomic_torch_save(output / "probe.pt", probe)
        lock.update(
            {
                "calibration_capture_sha256": cal_digest,
                "probe_sha256": sha256_file(output / "probe.pt"),
                "qualified": threshold is not None,
                "threshold": threshold,
                "stop_reason": "no_qualified_threshold" if threshold is None else None,
                "calibration_curve": curve,
                "calibration": paired_report(
                    cal_truth,
                    baseline,
                    scores,
                    [row["photo_group"] for row in calibration],
                    threshold,
                ),
            }
        )
    lock["lock_sha256"] = stable_hash(lock)
    atomic_write_json(output / "lock.json", lock)
    return {
        "qualified": lock["qualified"],
        "threshold": lock["threshold"],
        "stop_reason": lock["stop_reason"],
    }


def score(plan: Path, captures: Path, locked: Path, output: Path) -> dict[str, Any]:
    private(
        plan / "protocol.json",
        captures / "manifest.json",
        locked / "lock.json",
        output / "report.json",
    )
    protocol = load_plan(plan)
    lock = read_json(locked / "lock.json")
    digest = lock.pop("lock_sha256")
    if digest != stable_hash(lock) or lock["protocol_sha256"] != stable_hash(protocol):
        raise A12Error("probe lock changed or belongs to a different split protocol")
    if lock["qualified"] is not True or lock["threshold"] is None:
        raise A12Error("no calibration threshold qualified and scoring stays sealed")
    if lock["cpu"] != _cpu_settings() or lock["probe_sha256"] != sha256_file(locked / "probe.pt"):
        raise A12Error("locked probe or CPU runtime differs")
    for role in ("train", "calibration"):
        if (
            stable_hash(read_json(captures / role / "manifest.json"))
            != lock[f"{role}_capture_sha256"]
        ):
            raise A12Error("scoring requires the capture lineage bound by the probe lock")
    if output.exists():
        raise A12Error("scoring output already exists")
    probe = torch.load(locked / "probe.pt", map_location="cpu", weights_only=True)
    inventory = load_role(plan, protocol, "scoring")
    features, baseline, capture_digest = read_captures(captures, protocol, "scoring", inventory)
    result = paired_report(
        label_matrix([row["labels"] for row in inventory]),
        baseline,
        _lamp_logits(probe, features),
        [row["photo_group"] for row in inventory],
        float(lock["threshold"]),
        pilot=[row["pilot"] for row in inventory],
    )
    output.mkdir(parents=True, mode=0o700)
    report = {
        "scope": protocol["scope"],
        "test_split_used": False,
        "protocol_sha256": stable_hash(protocol),
        "probe_lock_sha256": digest,
        "scoring_capture_sha256": capture_digest,
        **result,
    }
    atomic_write_json(output / "report.json", report)
    return {"status": "scored", "n_photos": result["n_photos"], "gate": result["gate"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split_cli = commands.add_parser("split", help="freeze the historical development inventories")
    split_cli.add_argument("--manifest", required=True, type=Path)
    capture_cli = commands.add_parser("capture", help="record one bounded local capture attempt")
    capture_cli.add_argument("--dataset-root", required=True, type=Path)
    capture_cli.add_argument("--roles", nargs="+", choices=tuple(ROLE_PROMPTS), required=True)
    capture_cli.add_argument("--deadline", required=True, help="absolute UTC ISO 8601 deadline")
    fit_cli = commands.add_parser("fit", help="fit on TRAIN and lock the calibration gate on CPU")
    score_cli = commands.add_parser(
        "score", help="score paired baseline and locked direct-add on CPU"
    )
    for command in (capture_cli, fit_cli, score_cli):
        command.add_argument("--plan", required=True, type=Path)
    for command in (fit_cli, score_cli):
        command.add_argument("--captures", required=True, type=Path)
    score_cli.add_argument("--lock", required=True, type=Path)
    for command in (split_cli, capture_cli, fit_cli, score_cli):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "split":
            private(args.manifest)
            result = split_plan(read_json(args.manifest), args.output)
        elif args.command == "capture":
            deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
            result = capture(args.plan, args.dataset_root, args.output, args.roles, deadline)
        elif args.command == "fit":
            result = fit(args.plan, args.captures, args.output)
        else:
            result = score(args.plan, args.captures, args.lock, args.output)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except A12Error as exc:
        print(f"A12 {args.command} stopped. {exc}", file=sys.stderr)
    except (Exception, KeyboardInterrupt) as exc:
        # Third-party errors may contain private image identifiers or local paths.
        print(f"A12 {args.command} stopped ({type(exc).__name__}).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
