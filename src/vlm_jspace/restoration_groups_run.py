"""A4: fixed add-one/leave-one-out token groups on a fresh training cohort."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime, prepared_input_hash
from .models.restoration import PatchScope, RestorationSite
from .restoration_early_run import freeze, recruit
from .restoration_scope_run import (
    checked_groups as base_groups,
)
from .restoration_scope_run import (
    engineering as scope_engineering,
)
from .restoration_scope_run import (
    measure_baseline,
    measure_pair,
    verify_scope_result,
)
from .restoration_sites import FOCAL, answer_candidates, prefill
from .restoration_sites_run import (
    CellStore,
    ExecutionBudget,
    _assess,
    _once,
    _pair,
    capture_pair,
    checkpoint_preflight,
    gpu_preflight,
)

STUDY = "experiment-a4-token-groups-v1-a100"
H100_STUDY = "experiment-a4-token-groups-v1-h100"
STUDIES = (STUDY, H100_STUDY)
SCOPES = (
    "image",
    "non_image",
    "prefix",
    "image_question",
    "image_assistant_prefix",
    "image_template",
    "prefix_without_question",
    "prefix_without_assistant",
    "prefix_without_template",
)
MATCHED = ("prefix", "image_assistant_prefix")
BASES = ("image", "user_text", "assistant_prefix", "template_remainder")
A3_PRODUCER = "0e2edbcad70120d906fb82db1173fb816dbfe033"
A3_ARCHIVE = "79fa8c63bc1788211963f838d11f39008cd0007511b30efd80c60023da1aeddf"


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "schema_version": 1,
        "revision": REVISION,
        "seed": 17,
        "prompts": list(PROMPTS),
        "layer": 0,
        "scopes": list(SCOPES),
        "magnitude_matched_scopes": list(MATCHED),
        "magnitude_target": "same_pair_image_only_native_l2",
        "magnitude_relative_tolerance": 0.001,
        "cohort_images": 24,
        "max_screen_images": 200,
        "benchmark_cells": 86,
        "parity_atol": 1e-5,
        "final_logit_atol": 1e-5,
        "candidate_batch_size": 1,
        "mask_fill": 128,
        "test_split_used": False,
    }
    if config.get("study") not in STUDIES or any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError(
            "A4 groups, comparisons, cohorts, magnitude controls and tolerances are frozen"
        )
    if not 0 < config["execution_budget_seconds"] <= 14400:
        raise ValueError("A4 execution is capped at four hours")
    if config["reserve_disk_bytes"] < 2 * 1024**3 or config["forecast_buffer"] < 1.25:
        raise ValueError("A4 requires a 2 GiB reserve and at least a 25% forecast buffer")
    for key in ("exposure_source_sha256", "train_annotation_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", config[key]):
            raise ValueError("A4 requires frozen exposure/data SHA256 values")
    return config


def load_exposure(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    if sha256_file(path) != config["exposure_source_sha256"]:
        raise ValueError("verified A4 exposure material changed")
    source: dict[str, Any] = json.loads(path.read_text())
    excluded = source["excluded_original_images"]
    if (
        source["study"] != "experiment-a4-exposure-source-v1"
        or source["a3_producer_commit"] != A3_PRODUCER
        or source["a3_archive_sha256"] != A3_ARCHIVE
        or source["model_revision"] != REVISION
        or source["train_annotation_sha256"] != config["train_annotation_sha256"]
        or len(source["a3_screen_file_sha256"]) != 146
        or len(source["a3_native_state_sha256_verified"]) != 36
        or len(excluded) != len(set(excluded))
        or len(excluded) != 240
        or any(not i.startswith("train:") for i in excluded)
    ):
        raise ValueError("exposure source does not match verified A1/A2/A3 archives")
    return source


def resource_approval(path: Path, study: str = STUDY) -> dict[str, Any]:
    approval: dict[str, Any] = json.loads(path.read_text())
    if (
        study not in STUDIES
        or approval.get("study") != study
        or approval.get("approved") is not True
        or not 0 < approval.get("max_hours", 0) <= 4
        or approval.get("visible_gpu_count") != 1
        or approval.get("execution_queues") != 1
        or approval.get("physical_host_gpu_count") not in (1, 4)
        or (
            approval["physical_host_gpu_count"] == 4
            and study == STUDY
            and approval.get("allow_full_four_gpu_host") is not True
        )
        or (
            study == H100_STUDY
            and (
                approval.get("reserved_gpu_count") != 1
                or approval.get("allow_full_four_gpu_host") is not False
            )
        )
    ):
        raise ValueError(
            "fresh explicit A4 resource approval is required; previous approval is invalid"
        )
    return approval


def checked_groups(pair: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    groups = base_groups(pair)
    bases = [set(groups[k]) for k in BASES]
    if set().union(*bases) != set(groups["prefix"]) or sum(map(len, bases)) != len(
        groups["prefix"]
    ):
        raise ValueError("four token groups must exactly partition the original prefix")
    for scope in SCOPES:
        clean = RestorationSite.from_prepared(pair["clean_prepared"], 0, cast(PatchScope, scope))
        masked = RestorationSite.from_prepared(pair["corrupt_prepared"], 0, cast(PatchScope, scope))
        if clean != masked:
            raise ValueError("clean and masked intervention positions differ")
        groups[scope] = clean.positions
    return groups


def matched_state(
    clean: torch.Tensor, masked: torch.Tensor, groups: Mapping[str, Sequence[int]], scope: str
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Match total edit L2 before outcomes, then audit the actually rounded BF16 source."""
    if clean.dtype != torch.bfloat16 or masked.dtype != clean.dtype or clean.shape != masked.shape:
        raise ValueError("magnitude controls require matching native BF16 states")
    if clean.ndim != 2 or not bool(torch.isfinite(clean).all() & torch.isfinite(masked).all()):
        raise ValueError("invalid native states for magnitude control")
    if scope not in MATCHED:
        raise ValueError("magnitude control scope was not preregistered")
    c, m = clean.cpu().double(), masked.cpu().double()
    indices, image = list(groups[scope]), list(groups["image"])
    target = float((c[image] - m[image]).norm())
    original = float((c[indices] - m[indices]).norm())
    scale = target / original if original else 0.0
    source = masked.cpu().clone()
    source[indices] = (m[indices] + scale * (c[indices] - m[indices])).to(torch.bfloat16)
    actual = float((source[indices].double() - m[indices]).norm())
    relative = abs(actual - target) / target if target else (0.0 if not actual else math.inf)
    return source, {
        "scope": scope,
        "target_image_edit_norm": target,
        "unscaled_edit_norm": original,
        "scale": scale,
        "actual_edit_norm": actual,
        "relative_error": relative,
        "match_valid": target > 0 and relative <= 0.001,
        "changed_from_native_clean_positions": int(
            source[indices].ne(clean.cpu()[indices]).any(-1).sum()
        ),
        "source": "BF16-rounded interpolation; not exact native clean copying",
        "zero_target": target == 0,
    }


def search(
    runtime: ExperimentRuntime,
    root: Path,
    by_id: Mapping[str, CardDImage],
    pairs: Sequence[Mapping[str, Any]],
    output: Path,
    budget: ExecutionBudget,
    *,
    stage: str = "P",
    scopes: Sequence[str] = SCOPES,
) -> list[dict[str, Any]]:
    store, results = CellStore(output / "cells"), []
    for selected in pairs:
        identity, prompt = selected["base_image_id"], selected["prompt_id"]
        pair = _pair(runtime, root, by_id[identity], prompt)
        groups = checked_groups(pair)
        if (
            pair["image_sha256"] != selected["image_sha256"]
            or {k: list(v) for k, v in groups.items()} != selected["token_groups"]
            or any(
                prepared_input_hash(pair[p + "_prepared"]) != selected[k]["prepared_input_sha256"]
                for p, k in (("clean", "clean"), ("corrupt", "corrupted"))
            )
        ):
            raise ValueError("frozen cohort pixels, inputs or token groups changed")
        logits, states = capture_pair(
            runtime, pair, [0], output / "states", [identity, prompt, 0], budget
        )
        native = torch.load(
            output / "states" / (stable_hash([identity, prompt, 0]) + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        candidates = answer_candidates(
            selected["true_labels"], selected["clean"]["predicted_labels"]
        )
        baselines = {
            condition: _once(
                store,
                [identity, prompt, condition],
                budget,
                partial(measure_baseline, runtime, pair, selected, candidates, logits, condition),
            )
            for condition in ("clean", "corrupted")
        }
        for scope in scopes:
            site = RestorationSite.from_prepared(
                pair["corrupt_prepared"], 0, cast(PatchScope, scope)
            )
            source, diagnostic = states[0], None
            if stage == "M":
                source, diagnostic = matched_state(
                    native["clean"][0], native["corrupted"][0], groups, scope
                )

            row = _once(
                store,
                [identity, prompt, f"{stage}:0:{scope}"],
                budget,
                partial(
                    measure_with_diagnostic,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    logits,
                    site,
                    {0: source},
                    baselines["corrupted"],
                    stage,
                    diagnostic,
                ),
            )
            verify_scope_result(row, site)
            results.append(row)
    return results


def measure_with_diagnostic(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    selected: Mapping[str, Any],
    candidates: Mapping[str, str],
    logits: torch.Tensor,
    site: RestorationSite,
    states: Mapping[int, torch.Tensor],
    baseline: Mapping[str, Any],
    stage: str,
    diagnostic: Mapping[str, Any] | None,
) -> dict[str, Any]:
    row = measure_pair(runtime, pair, selected, candidates, logits, site, states, baseline, stage)
    if diagnostic is not None:
        row["magnitude_matching"] = dict(diagnostic)
        actual = row["prefill_trace"]["calls"][0]["actual_edit_norms"][0]
        if not math.isclose(actual, diagnostic["actual_edit_norm"], rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError("magnitude-control actual norm differs from frozen source")
    return row


def engineering(
    runtime: ExperimentRuntime,
    root: Path,
    annotation: CardDImage,
    config: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
) -> dict[str, Any]:
    started = time.perf_counter()
    qa = scope_engineering(
        runtime, root, annotation, {**config, "benchmark_cells": 82}, output, budget, scopes=SCOPES
    )
    # Reuse complete assessment and trace verification for the two fixed scaled sources.
    store = CellStore(output / "engineering-magnitude")
    for prompt in config["prompts"]:
        pair = _pair(runtime, root, annotation, prompt)
        groups = checked_groups(pair)
        qa["examples"][prompt]["groups"] = groups
        logits, _, _ = prefill(runtime, pair["clean_prepared"])
        native_path = (
            output / "engineering-states" / (stable_hash([annotation.identity, prompt]) + ".pt")
        )
        native = torch.load(native_path, map_location="cpu", weights_only=True)
        candidates = answer_candidates(annotation.labels, annotation.labels)
        selected = {
            "base_image_id": annotation.identity,
            "prompt_id": prompt,
            "true_labels": list(annotation.labels),
            "clean": {"predicted_labels": list(annotation.labels)},
            "corrupted": {
                "predicted_labels": [],
                "prepared_input_sha256": prepared_input_hash(pair["corrupt_prepared"]),
            },
        }
        baseline = _assess(runtime, pair, prompt, candidates, logits)
        for scope in MATCHED:
            source, diagnostic = matched_state(
                native["clean"][0], native["corrupted"][0], groups, scope
            )
            site = RestorationSite.from_prepared(
                pair["corrupt_prepared"], 0, cast(PatchScope, scope)
            )
            row = _once(
                store,
                [annotation.identity, prompt, f"M:0:{scope}"],
                budget,
                partial(
                    measure_with_diagnostic,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    logits,
                    site,
                    {0: source},
                    baseline,
                    "M",
                    diagnostic,
                ),
            )
            verify_scope_result(row, site)
            if not math.isclose(
                row["prefill_trace"]["calls"][0]["actual_edit_norms"][0],
                diagnostic["actual_edit_norm"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            ):
                raise ValueError("engineering magnitude norm verification failed")
    rows = CellStore(output / "engineering").rows() + store.rows()
    if len(rows) != config["benchmark_cells"]:
        raise ValueError("incomplete A4 engineering gate")
    return {
        **qa,
        "measured_cells": len(rows),
        "seconds_per_cell": max(sum(r["wall_seconds"] for r in rows), time.perf_counter() - started)
        / len(rows),
        "peak_vram_bytes": max(r["peak_vram_bytes"] for r in rows),
    }


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    source = load_exposure(args.exposure_source, config)
    approval = resource_approval(args.resource_approval, config["study"])
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline <= datetime.now(UTC):
        raise ValueError("a future timezone-aware lease deadline is required")
    if (deadline - datetime.now(UTC)).total_seconds() > approval["max_hours"] * 3600:
        raise ValueError("execution deadline exceeds approved duration")
    root, output = args.dataset_root.resolve(), args.output.resolve()
    if any(
        _inside_git_worktree(p.resolve())
        for p in (root, output, args.exposure_source, args.resource_approval)
    ):
        raise ValueError("dataset, private artifacts and authorization must remain outside Git")
    split = load_cardd_split(root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotations changed")
    annotations = [a for a in split.images if a.eligible and FOCAL in a.labels]
    excluded = set(source["excluded_original_images"])
    engineering_image = min(
        (a for a in annotations if a.identity not in excluded), key=lambda a: a.image_id
    )
    excluded.add(engineering_image.identity)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    code = asdict(collect_code_provenance(Path.cwd()))
    if code["git_dirty"]:
        raise ValueError("A4 GPU producer must be an immutable clean commit")
    freeze(
        output / "protocol.json",
        {
            "config": config,
            "config_sha256": sha256_file(args.config),
            "source_sha256": {
                str(p.relative_to(Path(__file__).parent)): sha256_file(p)
                for p in Path(__file__).parent.rglob("*.py")
            },
            "code": code,
            "model": asdict(PINNED_QWEN_7B),
            "prompts": PROMPTS,
            "decoding": DECODING,
            "reservation_ends_at": deadline.isoformat(),
            "resource_approval_sha256": sha256_file(args.resource_approval),
            "exposure_source_sha256": sha256_file(args.exposure_source),
            "excluded_original_images": sorted(excluded),
            "engineering_image": engineering_image.identity,
        },
    )
    freeze(output / "exposure-source.json", source)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            gpu, checkpoint = gpu_preflight(config), checkpoint_preflight()
            if checkpoint != source["a3_checkpoint"]:
                raise ValueError("checkpoint differs from frozen A3 bytes")
            freeze(output / "checkpoint.json", checkpoint)
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if runtime.architecture.num_layers != 28 or runtime.dtype != torch.bfloat16:
                raise ValueError("A4 requires the native-BF16 pinned 28-block model")
            atomic_write_json(
                output / "resources.json",
                {
                    **gpu,
                    "python": platform.python_version(),
                    "free_disk_bytes": shutil.disk_usage(output).free,
                    "model_load_seconds": runtime.model_load_seconds,
                    "native_dtype": str(runtime.dtype),
                },
            )
            qa = engineering(runtime, root, engineering_image, config, output, budget)
            atomic_write_json(output / "engineering.json", qa)
            print(
                "A4_ENGINEERING_PASSED",
                json.dumps(
                    {k: qa[k] for k in ("measured_cells", "seconds_per_cell", "peak_vram_bytes")}
                ),
                flush=True,
            )
            maximum_pairs = config["cohort_images"] * len(config["prompts"])
            budget.admit(
                "bounded-study",
                2 * config["max_screen_images"] * len(config["prompts"])
                + maximum_pairs * (4 + len(SCOPES) + 4 + len(MATCHED)),
                qa["seconds_per_cell"],
            )
            path = output / "selected.json"
            if path.exists():
                cohort = json.loads(path.read_text())
            else:
                pairs = recruit(
                    runtime,
                    root,
                    annotations,
                    excluded,
                    {**config, "replication_images": config["cohort_images"]},
                    CellStore(output / "screen"),
                    budget,
                )
                for selected in pairs:
                    pair = _pair(
                        runtime,
                        root,
                        next(a for a in annotations if a.identity == selected["base_image_id"]),
                        selected["prompt_id"],
                    )
                    if pair["image_sha256"] != selected["image_sha256"]:
                        raise ValueError("recruitment image changed before cohort freeze")
                    selected["token_groups"] = {k: list(v) for k, v in checked_groups(pair).items()}
                cohort = {
                    "pairs": pairs,
                    "original_images": len({r["base_image_id"] for r in pairs}),
                    "frozen_at": datetime.now(UTC).isoformat(),
                    "frozen_before_scientific_patches": True,
                    "excluded_original_images": sorted(excluded),
                }
                freeze(path, cohort)
            validate_cohort(cohort, annotations, excluded, config)
            if not cohort["original_images"]:
                raise ValueError("no qualifying fresh photographs within the frozen screening cap")
            by_id = {a.identity: a for a in annotations}
            budget.admit(
                "fixed-comparisons",
                len(cohort["pairs"]) * (4 + len(SCOPES)),
                qa["seconds_per_cell"],
            )
            search(runtime, root, by_id, cohort["pairs"], output, budget)
            budget.admit(
                "magnitude-diagnostics",
                len(cohort["pairs"]) * (4 + len(MATCHED)),
                qa["seconds_per_cell"],
            )
            search(runtime, root, by_id, cohort["pairs"], output, budget, stage="M", scopes=MATCHED)
            freeze(
                output / "completed.json",
                {
                    "eligible_pairs": len(cohort["pairs"]),
                    "original_images": cohort["original_images"],
                },
            )
        except BaseException as exc:
            budget.finish(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            budget.finish("completed")


def validate_cohort(
    cohort: Mapping[str, Any],
    annotations: Sequence[CardDImage],
    excluded: set[str],
    config: Mapping[str, Any],
) -> None:
    pairs = cohort["pairs"]
    keys = {(r["base_image_id"], r["prompt_id"]) for r in pairs}
    identities = {r["base_image_id"] for r in pairs}
    if (
        len(keys) != len(pairs)
        or identities & excluded
        or not identities.issubset({a.identity for a in annotations})
        or cohort["excluded_original_images"] != sorted(excluded)
        or cohort["original_images"] != len(identities)
        or len(identities) > config["cohort_images"]
        or not cohort["frozen_before_scientific_patches"]
        or any(p not in config["prompts"] for _, p in keys)
        or any(
            not r["eligible"]
            or FOCAL not in r["true_labels"]
            or not r["clean"]["parse_success"]
            or FOCAL not in r["clean"]["predicted_labels"]
            or not r["corrupted"]["parse_success"]
            or FOCAL in r["corrupted"]["predicted_labels"]
            for r in pairs
        )
    ):
        raise ValueError("incompatible or invalid frozen A4 cohort")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment-a4-v1-a100.json"))
    for name in ("exposure-source", "resource-approval", "dataset-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reservation-ends-at", required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
