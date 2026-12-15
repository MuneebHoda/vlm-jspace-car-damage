"""Experiment A2: frozen earlier-block prefix search and fresh-image replication."""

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
from statistics import mean
from typing import Any, cast

import torch

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import DECODING, PROMPTS, REVISION, ExperimentRuntime, prepared_input_hash
from .models.restoration import RestorationSite
from .restoration_sites import (
    FOCAL,
    answer_candidates,
    generate,
    logit_comparison,
    parity_check,
    prefill,
)
from .restoration_sites_run import (
    CellStore,
    ExecutionBudget,
    _assess,
    _baseline,
    _measure_patch,
    _once,
    _pair,
    capture_pair,
    checkpoint_preflight,
    gpu_preflight,
)

STUDY = "experiment-a2-earlier-prefix-v1-a100"
PRIOR_PRODUCER = "8b6b4914ba0f96be481bacc4080da7da8927d7f3"


def load_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text())
    fixed = {
        "schema_version": 1,
        "study": STUDY,
        "revision": REVISION,
        "seed": 17,
        "prompts": list(PROMPTS),
        "layers": [0, 7, 11, 19],
        "early_layers": [0, 7, 11],
        "reference_layer": 19,
        "scope": "prefix",
        "development_pairs": 16,
        "replication_images": 24,
        "minimum_replication_images": 12,
        "max_screen_images": 200,
        "benchmark_cells": 21,
        "parity_atol": 1e-5,
        "final_logit_atol": 1e-5,
        "candidate_batch_size": 1,
        "mask_fill": 128,
        "test_split_used": False,
    }
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("A2 scientific settings, sites, cohorts and tolerances are frozen")
    if not 0 < config["execution_budget_seconds"] <= 14400:
        raise ValueError("A2 active execution is capped at four hours")
    if config["reserve_disk_bytes"] < 2 * 1024**3 or config["forecast_buffer"] < 1.25:
        raise ValueError("A2 requires 2 GiB reserve and a 25% forecast buffer")
    for key in (
        "predecessor_source_sha256",
        "predecessor_archive_sha256",
        "train_annotation_sha256",
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", config[key]):
            raise ValueError("A2 requires frozen source/data SHA256 values")
    return config


def load_predecessor(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    if sha256_file(path) != config["predecessor_source_sha256"]:
        raise ValueError("verified predecessor material changed")
    source: dict[str, Any] = json.loads(path.read_text())
    pairs = source["development_pairs"]
    if (
        source["producer_commit"] != PRIOR_PRODUCER
        or source["model_revision"] != REVISION
        or source["train_annotation_sha256"] != config["train_annotation_sha256"]
        or source["archive_sha256"] != config["predecessor_archive_sha256"]
        or len(source["native_state_sha256_verified"]) != 40
        or len(source["screen_file_sha256"]) != 140
        or len(pairs) != 16
        or len({row["base_image_id"] for row in pairs}) != 13
        or any(not row["base_image_id"].startswith("train:") for row in pairs)
    ):
        raise ValueError("predecessor does not match the audited PR #38 pilot")
    return source


def freeze(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError("incompatible resume: immutable protocol or cohort changed")
    else:
        atomic_write_json(path, value)


def screen_pair(
    runtime: ExperimentRuntime, root: Path, annotation: CardDImage, prompt: str
) -> dict[str, Any]:
    try:
        pair = _pair(runtime, root, annotation, prompt)
    except ValueError as exc:
        return {
            "base_image_id": annotation.identity,
            "prompt_id": prompt,
            "eligible": False,
            "exclusion_reason": "geometry_or_alignment_failure",
            "detail": str(exc),
            "true_labels": list(annotation.labels),
        }
    clean = generate(runtime, pair["clean_prepared"])
    corrupt = generate(runtime, pair["corrupt_prepared"])
    reason = (
        "clean_parse_failure"
        if not clean["parse_success"]
        else "clean_did_not_report_lamp"
        if FOCAL not in clean["predicted_labels"]
        else "masked_parse_failure"
        if not corrupt["parse_success"]
        else "mask_did_not_remove_lamp"
        if FOCAL in corrupt["predicted_labels"]
        else None
    )
    return {
        "base_image_id": annotation.identity,
        "prompt_id": prompt,
        "eligible": reason is None,
        "exclusion_reason": reason,
        "true_labels": list(annotation.labels),
        "clean": clean,
        "corrupted": corrupt,
        "alignment": pair["alignment"],
        "mask": pair["mask"],
        "image_sha256": pair["image_sha256"],
    }


def recruit(
    runtime: ExperimentRuntime,
    root: Path,
    annotations: Sequence[CardDImage],
    excluded: set[str],
    config: Mapping[str, Any],
    store: CellStore,
    budget: ExecutionBudget,
) -> list[dict[str, Any]]:
    """Complete both prompts per image; freeze on image count, never patch outcomes."""
    selected: list[dict[str, Any]] = []
    ordered = sorted(
        (a for a in annotations if a.identity not in excluded),
        key=lambda a: stable_hash([config["seed"], a.identity]),
    )[: config["max_screen_images"]]
    for annotation in ordered:
        rows = [
            _once(
                store,
                [annotation.identity, prompt],
                budget,
                partial(screen_pair, runtime, root, annotation, prompt),
            )
            for prompt in config["prompts"]
        ]
        selected.extend(row for row in rows if row["eligible"])
        if len({row["base_image_id"] for row in selected}) >= config["replication_images"]:
            break
    return selected


def verify_traces(result: Mapping[str, Any], site: RestorationSite) -> None:
    traces = [result["prefill_trace"], result["generation"]["trace"]]
    traces.extend(score["trace"] for score in result["scores"].values())
    for trace in traces:
        if (
            not trace["calls"]
            or trace["verified_calls"] != len(trace["calls"])
            or trace["max_state_error"] != 0
            or trace["max_unselected_error"] != 0
        ):
            raise ValueError("incomplete or inexact native replacement verification")
        for call in trace["calls"]:
            if (
                call["layer"] != site.layer
                or call["positions"] != list(site.positions)
                or call["dtype"] != "torch.bfloat16"
                or call["unselected_max_state_error"] != 0
                or call["generated_positions_checked"]
                != call["sequence_length"] - site.prefix_length
            ):
                raise ValueError(
                    "wrong actual block, prefix coordinates, dtype or generated-position edit"
                )


def engineering(
    runtime: ExperimentRuntime,
    root: Path,
    annotation: CardDImage,
    config: Mapping[str, Any],
    output: Path,
    budget: ExecutionBudget,
) -> dict[str, Any]:
    started = time.perf_counter()
    prompt = config["prompts"][0]
    pair = _pair(runtime, root, annotation, prompt)
    final = runtime.architecture.num_layers - 1
    clean_logits, clean_states = capture_pair(
        runtime,
        pair,
        [*config["layers"], final],
        output / "engineering-states",
        [annotation.identity, prompt],
        budget,
    )
    corrupt_logits, corrupt_states, _ = prefill(
        runtime, pair["corrupt_prepared"], layers=config["layers"]
    )
    candidates = answer_candidates(annotation.labels, annotation.labels)
    store = CellStore(output / "engineering")
    baseline = _once(
        store,
        ["qa", "corrupted"],
        budget,
        partial(_assess, runtime, pair, prompt, candidates, clean_logits),
    )
    _once(
        store,
        ["qa", "clean"],
        budget,
        partial(_assess, runtime, pair, prompt, candidates, clean_logits, clean=True),
    )
    checks = []
    for layer in [*config["layers"], final]:
        site = RestorationSite.from_prepared(
            pair["corrupt_prepared"], layer, "pre_generation" if layer == final else "prefix"
        )
        modes = (
            ("no_op", "zero", "clean_state")
            if layer == final
            else ("no_op", "zero", "masked_state", "clean_state")
        )
        for mode in modes:
            states = (
                {layer: clean_states[layer]}
                if mode == "clean_state"
                else {layer: corrupt_states[layer]}
                if mode == "masked_state"
                else None
            )

            def assess(
                site: RestorationSite = site, states: Any = states, mode: str = mode
            ) -> dict[str, Any]:
                result = _assess(
                    runtime,
                    pair,
                    prompt,
                    candidates,
                    clean_logits,
                    site,
                    states,
                    zero=mode == "zero",
                )
                verify_traces(result, site)
                return result

            result = _once(store, ["qa", layer, site.scope, mode], budget, assess)
            verify_traces(result, site)
            if mode != "clean_state":
                parity = parity_check(baseline, result, config["parity_atol"])
                logits, _, _ = prefill(
                    runtime, pair["corrupt_prepared"], site=site, states=states, zero=mode == "zero"
                )
                error = logit_comparison(corrupt_logits, logits)["max_abs_logit_error"]
                if error > config["parity_atol"]:
                    raise ValueError("identity control changed initial logits")
                checks.append(
                    {
                        "layer": layer,
                        "scope": site.scope,
                        "mode": mode,
                        "next_token_max_abs_error": error,
                        **parity,
                    }
                )
    final_site = RestorationSite.from_prepared(pair["corrupt_prepared"], final, "pre_generation")
    patched, _, _ = prefill(
        runtime, pair["corrupt_prepared"], site=final_site, states={final: clean_states[final]}
    )
    sanity = logit_comparison(clean_logits, patched)
    if sanity["max_abs_logit_error"] > config["final_logit_atol"]:
        raise ValueError("final-block clean-next-logit sanity failed")
    rows = store.rows()
    if len(rows) != config["benchmark_cells"]:
        raise ValueError("incomplete A2 engineering gate")
    return {
        "passed": True,
        "base_image_id": annotation.identity,
        "prompt_id": prompt,
        "alignment": pair["alignment"],
        "parity": checks,
        "final_next_token": sanity,
        "measured_cells": len(rows),
        "seconds_per_cell": max(
            sum(row["wall_seconds"] for row in rows), time.perf_counter() - started
        )
        / len(rows),
        "peak_vram_bytes": max(row["peak_vram_bytes"] for row in rows),
    }


def token_partition(
    tokenizer: Any, baseline: Mapping[str, Any], changed: Mapping[str, Any]
) -> dict[str, Any]:
    """Describe only tokens whose decoded character boundaries can be audited."""
    ids, text = baseline["token_ids"], baseline["text"]
    if ids != changed["token_ids"] or text != changed["text"]:
        raise ValueError("paired scoring tokens changed")
    prefixes = [tokenizer.decode(ids[:i], skip_special_tokens=False) for i in range(len(ids) + 1)]
    if prefixes[-1] != text or any(
        not right.startswith(left) for left, right in zip(prefixes[:-1], prefixes[1:], strict=True)
    ):
        return {
            "available": False,
            "reason": "decoded token boundaries do not reconstruct canonical text",
        }
    spans = [
        (m.start(1), m.end(1)) for m in re.finditer(r'"([^"\\]*)"', text) if m.group(1) != "labels"
    ]
    gains = {"formatting": 0.0, "damage_label": 0.0, "mixed": 0.0}
    boundaries = []
    for i, (left, right) in enumerate(zip(prefixes[:-1], prefixes[1:], strict=True)):
        start, end = len(left), len(right)
        region = (
            "damage_label"
            if any(a <= start < end <= b for a, b in spans)
            else "mixed"
            if any(start < b and a < end for a, b in spans)
            else "formatting"
        )
        gain = changed["token_log_likelihoods"][i] - baseline["token_log_likelihoods"][i]
        gains[region] += gain
        boundaries.append({"start": start, "end": end, "region": region})
    if abs(sum(gains.values()) - (changed["log_likelihood"] - baseline["log_likelihood"])) > 1e-4:
        raise ValueError("token diagnostic does not sum to complete-answer score gain")
    return {"available": True, "gain_nats": gains, "boundaries": boundaries}


def measure(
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
    result = _measure_patch(
        runtime,
        pair,
        selected["prompt_id"],
        candidates,
        clean_logits,
        site,
        states,
        selected,
        baseline,
        stage,
        f"{stage}:{site.layer}:{site.scope}",
    )
    verify_traces(result, site)
    before, after = (
        set(baseline["generation"]["predicted_labels"]),
        set(result["generation"]["predicted_labels"]),
    )
    comparable = result["generation"]["parse_success"]
    result["collateral_labels_comparable"] = comparable
    result["other_labels_added"] = sorted(after - before - {FOCAL}) if comparable else []
    result["other_labels_removed"] = sorted(before - after - {FOCAL}) if comparable else []
    result["clean_report_margin_gain"] = (
        result["paired_clean_report_margin"] - baseline["paired_clean_report_margin"]
    )
    result["clean_report_ll_gain"] = (
        result["scores"]["clean_report"]["log_likelihood"]
        - baseline["scores"]["clean_report"]["log_likelihood"]
    )
    result["token_diagnostics"] = {
        name: token_partition(
            cast(Any, runtime.processor).tokenizer,
            baseline["scores"][name],
            result["scores"][name],
        )
        for name in (
            "annotated",
            "annotated_without_lamp",
            "clean_report",
            "clean_report_without_lamp",
        )
    }
    return result


def search(
    runtime: ExperimentRuntime,
    root: Path,
    by_id: Mapping[str, CardDImage],
    pairs: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
    stage: str,
    output: Path,
    budget: ExecutionBudget,
) -> list[dict[str, Any]]:
    store, results = CellStore(output / "cells"), []
    for selected in pairs:
        identity, prompt = selected["base_image_id"], selected["prompt_id"]
        pair = _pair(runtime, root, by_id[identity], prompt)
        if (
            pair["image_sha256"] != selected["image_sha256"]
            or prepared_input_hash(pair["corrupt_prepared"])
            != selected["corrupted"]["prepared_input_sha256"]
        ):
            raise ValueError("frozen selected input changed")
        clean_logits, states = capture_pair(
            runtime,
            pair,
            layers,
            output / "states",
            [stage, identity, prompt, list(layers)],
            budget,
        )
        candidates = answer_candidates(
            selected["true_labels"], selected["clean"]["predicted_labels"]
        )
        baselines = {}
        for condition in ("clean", "corrupted"):
            row = _once(
                store,
                [identity, prompt, condition],
                budget,
                partial(
                    _baseline, runtime, pair, prompt, candidates, clean_logits, identity, condition
                ),
            )
            if (
                row["generation"]["generated_token_ids"]
                != selected[condition]["generated_token_ids"]
            ):
                raise ValueError("baseline generation changed after frozen recruitment")
            baselines[condition] = row
        for layer in layers:
            site = RestorationSite.from_prepared(pair["corrupt_prepared"], layer, "prefix")
            result = _once(
                store,
                [identity, prompt, f"{stage}:{layer}:prefix"],
                budget,
                partial(
                    measure,
                    runtime,
                    pair,
                    selected,
                    candidates,
                    clean_logits,
                    site,
                    {layer: states[layer]},
                    baselines["corrupted"],
                    stage,
                ),
            )
            verify_traces(result, site)
            results.append(result)
    return results


def select_early(rows: Sequence[Mapping[str, Any]], layers: Sequence[int]) -> dict[str, Any]:
    ranking = []
    for layer in layers:
        subset = [row for row in rows if row["site"]["layer"] == layer]
        if any(row["status"] != "completed" for row in subset) or not subset:
            raise ValueError("all development sites must complete before selection")
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in subset:
            groups.setdefault(row["base_image_id"], []).append(row)
        ranking.append(
            {
                "layer": layer,
                "recovered_images": sum(
                    any(row["lamp_reported"] for row in group) for group in groups.values()
                ),
                "mean_within_image_recovery_fraction": mean(
                    mean(bool(row["lamp_reported"]) for row in group) for group in groups.values()
                ),
                "mean_image_annotation_margin_gain": mean(
                    mean(row["margin_gain"] for row in group) for group in groups.values()
                ),
            }
        )
    ranking.sort(
        key=lambda r: (
            -r["recovered_images"],
            -r["mean_within_image_recovery_fraction"],
            -r["mean_image_annotation_margin_gain"],
            r["layer"],
        )
    )
    return {
        "selected_early_layer": ranking[0]["layer"],
        "ranking": ranking,
        "rule": (
            "recovered images; within-image recovery fraction; "
            "image-mean annotated margin gain; lowest block"
        ),
    }


def run(args: argparse.Namespace) -> None:
    os.umask(0o077)
    config = load_config(args.config)
    source = load_predecessor(args.predecessor, config)
    deadline = datetime.fromisoformat(args.reservation_ends_at.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline <= datetime.now(UTC):
        raise ValueError("lease deadline must be a future timezone-aware timestamp")
    root, output = args.dataset_root.resolve(), args.output.resolve()
    if (
        _inside_git_worktree(root)
        or _inside_git_worktree(output)
        or _inside_git_worktree(args.predecessor.resolve())
    ):
        raise ValueError("dataset, predecessor and private output must remain outside Git")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    gpu = gpu_preflight(config)
    split = load_cardd_split(root, "train")
    if split.annotation_sha256 != config["train_annotation_sha256"]:
        raise ValueError("training annotation checksum mismatch")
    annotations = [a for a in split.images if a.eligible and FOCAL in a.labels]
    by_id = {a.identity: a for a in annotations}
    excluded = set(source["excluded_original_images"])
    engineering_image = min(
        (a for a in annotations if a.identity not in excluded), key=lambda a: a.image_id
    )
    excluded.add(engineering_image.identity)
    excluded.update(row["base_image_id"] for row in source["development_pairs"])
    module_root = Path(__file__).resolve().parent
    protocol = {
        "config": config,
        "config_sha256": sha256_file(args.config),
        "source_sha256": {
            str(p.relative_to(module_root)): sha256_file(p) for p in module_root.rglob("*.py")
        },
        "code": asdict(collect_code_provenance(Path.cwd())),
        "train_annotation_sha256": split.annotation_sha256,
        "model": asdict(PINNED_QWEN_7B),
        "prompts": PROMPTS,
        "decoding": DECODING,
        "reservation_ends_at": deadline.isoformat(),
        "predecessor_source_sha256": sha256_file(args.predecessor),
        "excluded_original_images": sorted(excluded),
        "engineering_image": engineering_image.identity,
    }
    freeze(output / "protocol.json", protocol)
    freeze(output / "predecessor.json", source)
    with Path("/tmp/vlm-jspace-gpu-0.lock").open("w") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ExecutionBudget(output, config, deadline)
        try:
            budget.check()
            atomic_write_json(output / "checkpoint.json", checkpoint_preflight())
            runtime = ExperimentRuntime(PINNED_QWEN_7B)
            if runtime.architecture.num_layers != 28 or runtime.dtype != torch.bfloat16:
                raise ValueError("A2 requires the pinned native-BF16 28-block model")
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
                "A2_ENGINEERING_PASSED",
                json.dumps(
                    {k: qa[k] for k in ("measured_cells", "seconds_per_cell", "peak_vram_bytes")}
                ),
                flush=True,
            )
            budget.admit(
                "cohort-screen", 16 + 2 * config["max_screen_images"], qa["seconds_per_cell"]
            )
            selected_path = output / "selected.json"
            if selected_path.exists():
                cohorts = json.loads(selected_path.read_text())
            else:
                dev_store = CellStore(output / "development-screen")
                development, changes = [], []
                for previous in source["development_pairs"]:
                    identity, prompt = previous["base_image_id"], previous["prompt_id"]
                    current = _once(
                        dev_store,
                        [identity, prompt],
                        budget,
                        partial(screen_pair, runtime, root, by_id[identity], prompt),
                    )
                    if current.get("image_sha256") != previous["image_sha256"]:
                        raise ValueError("development photograph changed from PR #38")
                    changes.append(
                        {
                            "base_image_id": identity,
                            "prompt_id": prompt,
                            "eligible_now": current["eligible"],
                            "exclusion_reason": current["exclusion_reason"],
                            "clean_tokens_equal": current.get("clean", {}).get(
                                "generated_token_ids"
                            )
                            == previous["clean"]["generated_token_ids"],
                            "masked_tokens_equal": current.get("corrupted", {}).get(
                                "generated_token_ids"
                            )
                            == previous["corrupted"]["generated_token_ids"],
                        }
                    )
                    if current["eligible"]:
                        development.append(current)
                replication = recruit(
                    runtime,
                    root,
                    annotations,
                    excluded,
                    config,
                    CellStore(output / "screen"),
                    budget,
                )
                cohorts = {
                    "development": development,
                    "replication": replication,
                    "development_recheck": changes,
                    "frozen_at": datetime.now(UTC).isoformat(),
                    "frozen_before_new_patch_outcomes": True,
                    "excluded_original_images": sorted(excluded),
                    "replication_images": len({r["base_image_id"] for r in replication}),
                }
                freeze(selected_path, cohorts)
            if cohorts["replication_images"] < config["minimum_replication_images"]:
                raise ValueError(
                    "replication below 12 distinct images; "
                    "request a revised plan before scientific patches"
                )
            if not cohorts["development"]:
                raise ValueError(
                    "no development pairs retain eligibility; request a revised selection plan"
                )
            print(
                "A2_COHORTS_FROZEN",
                json.dumps(
                    {
                        "development_pairs": len(cohorts["development"]),
                        "replication_pairs": len(cohorts["replication"]),
                        "replication_images": cohorts["replication_images"],
                    }
                ),
                flush=True,
            )
            budget.admit("development", len(cohorts["development"]) * 6, qa["seconds_per_cell"])
            development = search(
                runtime, root, by_id, cohorts["development"], config["layers"], "D", output, budget
            )
            decision = select_early(development, config["early_layers"])
            freeze(output / "selection.json", decision)
            print("A2_EARLY_SITE_SELECTED", json.dumps(decision), flush=True)
            budget.admit("replication", len(cohorts["replication"]) * 4, qa["seconds_per_cell"])
            search(
                runtime,
                root,
                by_id,
                cohorts["replication"],
                [decision["selected_early_layer"], 19],
                "R",
                output,
                budget,
            )
            atomic_write_json(
                output / "completed.json",
                {
                    "completed_at": datetime.now(UTC).isoformat(),
                    "development_pairs": len(cohorts["development"]),
                    "replication_pairs": len(cohorts["replication"]),
                    "replication_images": cohorts["replication_images"],
                    **decision,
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
    parser.add_argument("--config", type=Path, default=Path("configs/experiment-a2-v1-a100.json"))
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reservation-ends-at", required=True)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
