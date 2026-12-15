"""Run actual 7B causal-path QA on two frozen training cases before validation."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from vlm_jspace.artifacts import atomic_write_json, collect_code_provenance, stable_hash
from vlm_jspace.checkpoints import PINNED_QWEN_7B
from vlm_jspace.data.manifest import _inside_git_worktree
from vlm_jspace.experiments import PROMPTS, ExperimentRuntime, _read_image
from vlm_jspace.followup import (
    CANONICAL,
    RESERVE_BYTES,
    calibrated_delta,
    continuation_scores,
    evaluate_condition,
    parity_matches,
    position_hook,
    verified_annotations,
)
from vlm_jspace.followup_regions import focal_category, make_region_conditions


def training_qa_cases(
    manifest: Mapping[str, Any], protocol: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Use exactly the first two development cases, with explicit train-only guards."""
    identities = protocol["cohorts"]["development"]["image_ids"][:2]
    by_id = {row["identity"]: row for row in manifest["images"]}
    permitted = set(manifest["subsets"]["concept_discovery"])
    if (
        len(identities) != 2
        or len(set(identities)) != 2
        or any(
            identity not in by_id
            or by_id[identity]["split"] != "train"
            or not by_id[identity]["eligible"]
            or identity not in permitted
            for identity in identities
        )
    ):
        raise ValueError("causal QA requires two distinct eligible frozen development train images")
    return [by_id[identity] for identity in identities]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or _inside_git_worktree(args.output):
        parser.error("QA output must be a new private JSON file outside Git")
    manifest = json.loads(args.manifest.read_text())
    protocol = json.loads(args.protocol.read_text())
    expected_hash = protocol.pop("protocol_sha256")
    if stable_hash(protocol) != expected_hash:
        raise ValueError("frozen region protocol was modified")
    protocol["protocol_sha256"] = expected_hash
    selected = training_qa_cases(manifest, protocol)
    annotations = verified_annotations(args.dataset_root, manifest, ("train",))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1,
        "stage": "causal_training_qa",
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "model_id": PINNED_QWEN_7B.model_id,
        "model_revision": PINNED_QWEN_7B.model_revision,
        "processor_revision": PINNED_QWEN_7B.processor_revision,
        "source_manifest_sha256": stable_hash(manifest),
        "protocol_sha256": expected_hash,
        "code": asdict(collect_code_provenance(Path(__file__).resolve().parents[1])),
        "case_ids": [row["identity"] for row in selected],
        "selection": "first two frozen train-development IDs; no validation outcomes",
        "test_split_used": False,
        "validation_split_used": False,
        "cache": False,
        "layer": 22,
        "position": "pre_generation",
        "canonical_continuations": CANONICAL,
        "checks": [],
    }
    atomic_write_json(args.output, report)
    try:
        if shutil.disk_usage(args.output.parent).free < RESERVE_BYTES:
            raise OSError("2 GiB disk reserve is unavailable")
        runtime = ExperimentRuntime(PINNED_QWEN_7B, "cuda")
        report["gpu"] = torch.cuda.get_device_name(runtime.device)
        report["dtype"] = str(runtime.dtype)
        for record in selected:
            if shutil.disk_usage(args.output.parent).free < RESERVE_BYTES:
                raise OSError("2 GiB disk reserve was reached")
            image = _read_image(args.dataset_root, record)
            annotation = annotations[record["identity"]]
            focal = focal_category(annotation, protocol["train_class_prevalence"])
            variants, mask_metadata = make_region_conditions(image, annotation, focal)
            corrupt = variants["target_gray"]
            if corrupt is None:
                raise ValueError("frozen training case has an unusable focal mask")
            try:
                for prompt in PROMPTS:
                    cell: dict[str, Any] = {
                        "base_image_id": record["identity"],
                        "prompt_id": prompt,
                        "focal_class": focal,
                        "mask_metadata": mask_metadata,
                    }
                    report["checks"].append(cell)
                    clean, clean_source, grid = evaluate_condition(runtime, image, prompt)
                    corrupted, source, _ = evaluate_condition(
                        runtime, corrupt, prompt, expected_grid=grid
                    )
                    noop, _, _ = evaluate_condition(
                        runtime, corrupt, prompt, hook=True, expected_grid=grid
                    )
                    zero, _, _ = evaluate_condition(
                        runtime,
                        corrupt,
                        prompt,
                        hook=True,
                        delta=torch.zeros_like(source),
                        expected_grid=grid,
                    )
                    cell["assessments"] = {
                        "clean": clean,
                        "corrupted": corrupted,
                        "no_op": noop,
                        "zero": zero,
                    }
                    cell["no_op_parity"] = parity_matches(corrupted, noop)
                    cell["zero_parity"] = parity_matches(corrupted, zero)
                    if not cell["no_op_parity"] or not cell["zero_parity"]:
                        raise AssertionError("actual cache-free baseline/no-op/zero parity failed")
                    if not zero["actual_applied_norms"] or max(zero["actual_applied_norms"]) != 0:
                        raise AssertionError("zero intervention changed the BF16 source")

                    prepared = runtime.prepare(corrupt, prompt)
                    index = int(prepared.positions.pre_generation[0])
                    with position_hook(runtime, index, clean_state=clean_source) as trace:
                        with torch.inference_mode():
                            runtime.model(
                                **prepared.on(runtime.device), use_cache=False, logits_to_keep=1
                            )
                    cell["full_clean_state_max_error"] = trace["full_clean_state_max_error"]
                    cell["full_clean_state_privileged_reference"] = True
                    if trace["full_clean_state_max_error"] != 0:
                        raise AssertionError("full clean-state replacement failed exact identity")

                    singles, _ = continuation_scores(
                        runtime, corrupt, prompt, candidate_batch_size=1
                    )
                    cell["batch7_minus_batch1_log_likelihood"] = {
                        label: corrupted["continuations"][label]["log_likelihood"]
                        - singles[label]["log_likelihood"]
                        for label in CANONICAL
                    }
                    cell["batch_difference_interpretation"] = (
                        "Measured BF16 batch-kernel differences; not an assertion of zero. "
                        "Paired intervention comparisons fix the candidate batch size at seven."
                    )

                    target = 0.02 * float(source.float().norm()) / 1.011
                    seed = int(stable_hash([17, record["identity"], prompt, 101])[:12], 16)
                    direction = torch.randn(
                        source.shape, generator=torch.Generator().manual_seed(seed)
                    )
                    delta, calibration = calibrated_delta(source, direction, target)
                    cell["random_calibration"] = calibration
                    if not calibration["norm_matching_eligible"]:
                        raise AssertionError(
                            "random calibration failed the strict 1%/2% norm policy"
                        )
                    random, _, _ = evaluate_condition(
                        runtime, corrupt, prompt, hook=True, delta=delta, expected_grid=grid
                    )
                    cell["assessments"]["random_101"] = random
                    norms = random["actual_applied_norms"]
                    fractions = random["actual_applied_norm_fractions"]
                    cell["random_all_forwards_eligible"] = (
                        bool(norms)
                        and all(
                            math.isfinite(value) and abs(value - target) <= 0.01 * target
                            for value in norms
                        )
                        and all(math.isfinite(value) and value <= 0.02 for value in fractions)
                    )
                    if not cell["random_all_forwards_eligible"]:
                        raise AssertionError(
                            "a recomputed random edit violated the strict norm policy"
                        )

                    cell["scoped_hooks_removed"] = all(
                        not block._forward_hooks for block in runtime.architecture.decoder_blocks
                    )
                    if not cell["scoped_hooks_removed"]:
                        raise AssertionError("a causal hook remained installed after QA")
                    cell["status"] = "passed"
                    atomic_write_json(args.output, report)
                    print(
                        json.dumps(
                            {"qa_case": record["identity"], "prompt_id": prompt, "status": "passed"}
                        ),
                        flush=True,
                    )
            finally:
                image.close()
                for variant in variants.values():
                    if variant is not None:
                        variant.close()
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["diagnostic"] = str(exc)
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["finished_at_utc"] = datetime.now(UTC).isoformat()
        atomic_write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
