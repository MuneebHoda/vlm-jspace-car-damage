"""A3: bounded fresh-image comparison of exact original-prefix token groups."""

from __future__ import annotations

import argparse
import fcntl
import json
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

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime, prepared_input_hash
from .models.restoration import PatchScope, RestorationSite, prefix_token_groups
from .restoration_early_run import freeze, measure, recruit, verify_traces
from .restoration_sites import FOCAL, answer_candidates, logit_comparison, parity_check, prefill
from .restoration_sites_run import (
    CellStore,
    ExecutionBudget,
    _assess,
    _baseline,
    _once,
    _pair,
    capture_pair,
    checkpoint_preflight,
    gpu_preflight,
)

STUDY = "experiment-a3-token-scope-v1-a100"
PRIMARY = ("image", "non_image", "prefix")
SECONDARY = ("user_text", "assistant_prefix", "image_assistant_prefix")
A2_PRODUCER = "67f1abe1f266b21a474b0050daed3426c67f51c9"


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "schema_version": 1,
        "study": STUDY,
        "revision": REVISION,
        "seed": 17,
        "prompts": list(PROMPTS),
        "layer": 0,
        "primary_scopes": list(PRIMARY),
        "secondary_scopes": list(SECONDARY),
        "secondary_trigger": "non_image_recovers_or_prefix_recovers_without_image",
        "cohort_images": 24,
        "max_screen_images": 200,
        "benchmark_cells": 58,
        "parity_atol": 1e-5,
        "final_logit_atol": 1e-5,
        "candidate_batch_size": 1,
        "mask_fill": 128,
        "test_split_used": False,
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError(
            "A3 scopes, cohorts, conditional secondary stage and tolerances are frozen"
        )
    if not 0 < config["execution_budget_seconds"] <= 14400:
        raise ValueError("A3 execution is capped at four hours")
    if config["reserve_disk_bytes"] < 2 * 1024**3 or config["forecast_buffer"] < 1.25:
        raise ValueError("A3 requires a 2 GiB reserve and at least a 25% forecast buffer")
    for key in ("exposure_source_sha256", "a2_archive_sha256", "train_annotation_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", config[key]):
            raise ValueError("A3 requires frozen exposure/data SHA256 values")
    return config


def load_exposure(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    if sha256_file(path) != config["exposure_source_sha256"]:
        raise ValueError("verified exposure material changed")
    source: dict[str, Any] = json.loads(path.read_text())
    excluded = source["excluded_original_images"]
    if (
        source["study"] != "experiment-a3-exposure-source-v1"
        or source["a2_producer_commit"] != A2_PRODUCER
        or source["model_revision"] != REVISION
        or source["train_annotation_sha256"] != config["train_annotation_sha256"]
        or source["a2_archive_sha256"] != config["a2_archive_sha256"]
        or len(source["a2_screen_file_sha256"]) != 188
        or len(source["a2_native_state_sha256_verified"]) != 53
        or len(excluded) != len(set(excluded))
        or len(excluded) != 166
        or any(not identity.startswith("train:") for identity in excluded)
    ):
        raise ValueError("exposure source does not match verified A1/A2 archives")
    return source


def resource_approval(path: Path) -> dict[str, Any]:
    approval: dict[str, Any] = json.loads(path.read_text())
    if (
        approval.get("study") != STUDY
        or approval.get("approved") is not True
        or not 0 < approval.get("max_hours", 0) <= 4
        or approval.get("visible_gpu_count") != 1
        or approval.get("execution_queues") != 1
        or approval.get("physical_host_gpu_count") not in (1, 4)
        or (
            approval["physical_host_gpu_count"] == 4
            and approval.get("allow_full_four_gpu_host") is not True
        )
    ):
        raise ValueError(
            "fresh explicit A3 resource approval is required; A1/A2 approval cannot be reused"
        )
    return approval


def checked_groups(pair: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    clean = prefix_token_groups(pair["clean_prepared"])
    if clean != prefix_token_groups(pair["corrupt_prepared"]):
        raise ValueError("clean and masked token-group maps differ")
    return clean


def label_metrics(
    generation: Mapping[str, Any], truth: Sequence[str], clean: Sequence[str], masked: Sequence[str]
) -> dict[str, Any]:
    """Distinguish clean-reference retention, annotation disagreement and newly added labels."""
    valid = bool(generation["parse_success"])
    predicted, actual, original, baseline = map(
        set, (generation["predicted_labels"], truth, clean, masked)
    )
    nonlamp = actual - {FOCAL}
    retained_reference = nonlamp & original
    values = {
        "nonlamp_true_reported": predicted & nonlamp,
        "nonlamp_true_missing": nonlamp - predicted,
        "nonlamp_clean_true_retained": retained_reference & predicted,
        "nonlamp_clean_true_lost": retained_reference - predicted,
        "nonlamp_true_added_vs_masked": (predicted & nonlamp) - baseline,
        "nonlamp_unannotated_reported": predicted - actual - {FOCAL},
        "nonlamp_unannotated_introduced_vs_masked": predicted - actual - baseline - {FOCAL},
    }
    return {
        "parse_valid": valid,
        "clean_answer_exact": valid and predicted == original,
        "annotated_answer_exact": valid and predicted == actual,
        **{name: sorted(value) if valid else None for name, value in values.items()},
        "nonlamp_annotation_disagreements": len(values["nonlamp_true_missing"])
        + len(values["nonlamp_unannotated_reported"])
        if valid
        else None,
    }


def verify_scope_result(
    result: Mapping[str, Any], site: RestorationSite, *, native_copy: bool = True
) -> None:
    verify_traces(result, site)
    traces = [result["prefill_trace"], result["generation"]["trace"]]
    traces.extend(score["trace"] for score in result["scores"].values())
    for trace in traces:
        for call in trace["calls"]:
            counts = call["changed_token_counts"]
            if (
                call["selected_position_count"] != len(site.positions)
                or call["copied_position_count"] != (len(site.positions) if native_copy else 0)
                or len(counts) != call["batch_size"]
                or any(not 0 <= n <= len(site.positions) for n in counts)
            ):
                raise ValueError("invalid independently checked copied/changed-token accounting")


def assess_scope(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    prompt: str,
    candidates: Mapping[str, str],
    logits: torch.Tensor,
    site: RestorationSite,
    states: Mapping[int, torch.Tensor] | None,
    zero: bool,
) -> dict[str, Any]:
    result = _assess(runtime, pair, prompt, candidates, logits, site, states, zero=zero)
    verify_scope_result(result, site, native_copy=states is not None)
    return result


def measure_baseline(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    selected: Mapping[str, Any],
    candidates: Mapping[str, str],
    logits: torch.Tensor,
    condition: str,
) -> dict[str, Any]:
    row = _baseline(
        runtime,
        pair,
        selected["prompt_id"],
        candidates,
        logits,
        selected["base_image_id"],
        condition,
    )
    if row["generation"]["generated_token_ids"] != selected[condition]["generated_token_ids"]:
        raise ValueError("baseline generation changed after recruitment")
    row["true_labels"] = selected["true_labels"]
    row["label_metrics"] = label_metrics(
        row["generation"],
        selected["true_labels"],
        selected["clean"]["predicted_labels"],
        selected["corrupted"]["predicted_labels"],
    )
    return row


def engineering(
    runtime: ExperimentRuntime,
    root: Path,
    annotation: CardDImage,
    config: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
    *,
    scopes: Sequence[str] = (*PRIMARY, *SECONDARY),
) -> dict[str, Any]:
    started = time.perf_counter()
    store, checks, examples, sanity_checks = CellStore(output / "engineering"), [], {}, []
    for prompt in config["prompts"]:
        pair = _pair(runtime, root, annotation, prompt)
        groups = checked_groups(pair)
        examples[prompt] = {"groups": groups, "alignment": pair["alignment"]}
        clean_logits, states = capture_pair(
            runtime,
            pair,
            [0, 27],
            output / "engineering-states",
            [annotation.identity, prompt],
            budget,
        )
        corrupt_logits, corrupt_states, _ = prefill(
            runtime, pair["corrupt_prepared"], layers=[0, 27]
        )
        candidates = answer_candidates(annotation.labels, annotation.labels)
        baseline = _once(
            store,
            ["qa", prompt, "masked"],
            budget,
            partial(_assess, runtime, pair, prompt, candidates, clean_logits),
        )
        _once(
            store,
            ["qa", prompt, "clean"],
            budget,
            partial(_assess, runtime, pair, prompt, candidates, clean_logits, clean=True),
        )
        sites = [
            RestorationSite.from_prepared(pair["corrupt_prepared"], 0, cast(PatchScope, scope))
            for scope in scopes
        ]
        sites.append(RestorationSite.from_prepared(pair["corrupt_prepared"], 27, "pre_generation"))
        for site in sites:
            modes = (
                ("no_op", "zero", "clean_state")
                if site.layer == 27
                else ("no_op", "zero", "masked_state", "clean_state")
            )
            for mode in modes:
                selected = (
                    {site.layer: states[site.layer]}
                    if mode == "clean_state"
                    else {site.layer: corrupt_states[site.layer]}
                    if mode == "masked_state"
                    else None
                )

                result = _once(
                    store,
                    ["qa", prompt, site.layer, site.scope, mode],
                    budget,
                    partial(
                        assess_scope,
                        runtime,
                        pair,
                        prompt,
                        candidates,
                        clean_logits,
                        site,
                        selected,
                        mode == "zero",
                    ),
                )
                verify_scope_result(result, site, native_copy=selected is not None)
                if mode != "clean_state":
                    parity = parity_check(baseline, result, config["parity_atol"])
                    logits, _, _ = prefill(
                        runtime,
                        pair["corrupt_prepared"],
                        site=site,
                        states=selected,
                        zero=mode == "zero",
                    )
                    error = logit_comparison(corrupt_logits, logits)["max_abs_logit_error"]
                    if error > config["parity_atol"]:
                        raise ValueError("identity control changed initial logits")
                    checks.append(
                        {
                            "prompt": prompt,
                            "layer": site.layer,
                            "scope": site.scope,
                            "mode": mode,
                            "next_token_max_abs_error": error,
                            **parity,
                        }
                    )
                elif site.layer == 27:
                    if result["next_token"]["max_abs_logit_error"] > config["final_logit_atol"]:
                        raise ValueError("final-block clean-next-logit sanity failed")
                    sanity_checks.append(result["next_token"])
    rows = store.rows()
    if (
        len(rows) != config["benchmark_cells"]
        or len(checks) != 2 * (3 * len(scopes) + 2)
        or len(sanity_checks) != 2
    ):
        raise ValueError("incomplete A3 two-prompt engineering gate")
    return {
        "passed": True,
        "base_image_id": annotation.identity,
        "examples": examples,
        "parity": checks,
        "final_next_token": sanity_checks,
        "measured_cells": len(rows),
        "seconds_per_cell": max(
            sum(row["wall_seconds"] for row in rows), time.perf_counter() - started
        )
        / len(rows),
        "peak_vram_bytes": max(row["peak_vram_bytes"] for row in rows),
    }


def measure_pair(
    runtime: ExperimentRuntime,
    pair: Mapping[str, Any],
    selected: Mapping[str, Any],
    candidates: Mapping[str, str],
    clean_logits: torch.Tensor,
    site: RestorationSite,
    states: Mapping[int, torch.Tensor],
    baseline: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    result = measure(
        runtime, pair, selected, candidates, clean_logits, site, states, baseline, stage
    )
    verify_scope_result(result, site)
    if (
        result["generation"]["prepared_input_sha256"]
        != selected["corrupted"]["prepared_input_sha256"]
    ):
        raise ValueError("patch generation did not retain the frozen masked input")
    return {
        **result,
        "label_metrics": label_metrics(
            result["generation"],
            selected["true_labels"],
            selected["clean"]["predicted_labels"],
            selected["corrupted"]["predicted_labels"],
        ),
    }


def search(
    runtime: ExperimentRuntime,
    root: Path,
    by_id: Mapping[str, CardDImage],
    pairs: Sequence[Mapping[str, Any]],
    scopes: Sequence[str],
    stage: str,
    output: Path,
    budget: ExecutionBudget,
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
            raise ValueError("frozen cohort pixels, processor input or token groups changed")
        logits, states = capture_pair(
            runtime, pair, [0], output / "states", [identity, prompt, 0], budget
        )
        candidates = answer_candidates(
            selected["true_labels"], selected["clean"]["predicted_labels"]
        )
        baselines = {}
        for condition in ("clean", "corrupted"):
            baselines[condition] = _once(
                store,
                [identity, prompt, condition],
                budget,
                partial(measure_baseline, runtime, pair, selected, candidates, logits, condition),
            )
        for scope in scopes:
            site = RestorationSite.from_prepared(
                pair["corrupt_prepared"], 0, cast(PatchScope, scope)
            )
            row = _once(
                store,
                [identity, prompt, f"{stage}:0:{scope}"],
                budget,
                partial(
                    measure_pair,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    logits,
                    site,
                    {0: states[0]},
                    baselines["corrupted"],
                    stage,
                ),
            )
            verify_scope_result(row, site)
            results.append(row)
    return results


def secondary_decision(
    rows: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    expected = {(r["base_image_id"], r["prompt_id"], scope) for r in pairs for scope in PRIMARY}
    observed = {
        (r["base_image_id"], r["prompt_id"], r["site"]["scope"])
        for r in rows
        if r["status"] == "completed"
    }
    if expected != observed or len(rows) != len(expected):
        raise ValueError("all primary scopes must complete before a secondary decision")
    lookup = {
        (r["base_image_id"], r["prompt_id"], r["site"]["scope"]): bool(r["lamp_reported"])
        for r in rows
    }
    non_image = sum(lookup[(r["base_image_id"], r["prompt_id"], "non_image")] for r in pairs)
    full_only = sum(
        lookup[(r["base_image_id"], r["prompt_id"], "prefix")]
        and not lookup[(r["base_image_id"], r["prompt_id"], "image")]
        for r in pairs
    )
    return {
        "run_secondary": bool(non_image or full_only),
        "scopes": list(SECONDARY),
        "non_image_recovered_pairs": non_image,
        "prefix_only_relative_to_image_pairs": full_only,
        "trigger": "non_image_recovers_or_prefix_recovers_without_image",
        "choices_frozen_in_initial_protocol": True,
        "interpretation": (
            "Conditional exploratory stage on the same A3 cohort; not independent confirmation."
        ),
    }


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    source = load_exposure(args.exposure_source, config)
    approval = resource_approval(args.resource_approval)
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline <= datetime.now(UTC):
        raise ValueError("a future timezone-aware lease deadline is required")
    if (deadline - datetime.now(UTC)).total_seconds() > approval["max_hours"] * 3600:
        raise ValueError("execution deadline exceeds the approved resource duration")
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
        raise ValueError("A3 GPU producer must be an immutable clean commit")
    protocol = {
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
    }
    freeze(output / "protocol.json", protocol)
    freeze(output / "exposure-source.json", source)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            gpu = gpu_preflight(config)
            checkpoint = checkpoint_preflight()
            if checkpoint != source["a2_checkpoint"]:
                raise ValueError("checkpoint files differ from the frozen A2 checkpoint")
            atomic_write_json(output / "checkpoint.json", checkpoint)
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if runtime.architecture.num_layers != 28 or runtime.dtype != torch.bfloat16:
                raise ValueError("A3 requires the native-BF16 pinned 28-block model")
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
                "A3_ENGINEERING_PASSED",
                json.dumps(
                    {k: qa[k] for k in ("measured_cells", "seconds_per_cell", "peak_vram_bytes")}
                ),
                flush=True,
            )
            # Two conservative screen units per pair and two capture units per selected pair.
            maximum_pairs = config["cohort_images"] * len(config["prompts"])
            budget.admit(
                "bounded-study",
                2 * config["max_screen_images"] * len(config["prompts"])
                + maximum_pairs * (2 + len(PRIMARY) + len(SECONDARY) + 2),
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
            if not cohort["original_images"]:
                raise ValueError(
                    "no qualifying fresh photographs within the frozen screening budget"
                )
            print(
                "A3_COHORT_FROZEN",
                json.dumps({"images": cohort["original_images"], "pairs": len(cohort["pairs"])}),
                flush=True,
            )
            by_id = {a.identity: a for a in annotations}
            budget.admit("primary", len(cohort["pairs"]) * 7, qa["seconds_per_cell"])
            primary = search(runtime, root, by_id, cohort["pairs"], PRIMARY, "P", output, budget)
            decision = secondary_decision(primary, cohort["pairs"])
            freeze(output / "secondary-decision.json", decision)
            print("A3_SECONDARY_DECISION", json.dumps(decision), flush=True)
            if decision["run_secondary"]:
                budget.admit("secondary", len(cohort["pairs"]) * 5, qa["seconds_per_cell"])
                search(runtime, root, by_id, cohort["pairs"], SECONDARY, "S", output, budget)
            atomic_write_json(
                output / "completed.json",
                {
                    "completed_at": datetime.now(UTC).isoformat(),
                    "eligible_pairs": len(cohort["pairs"]),
                    "original_images": cohort["original_images"],
                    "secondary_run": decision["run_secondary"],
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment-a3-v1-a100.json"))
    parser.add_argument("--exposure-source", type=Path, required=True)
    parser.add_argument("--resource-approval", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reservation-ends-at", required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
