"""Cache-free region grounding and clean-reference restoration on pinned CarDD/7B."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from .artifacts import atomic_write_json, collect_code_provenance, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, load_cardd_split
from .data.manifest import _inside_git_worktree
from .experiments import (
    DECODING,
    PROMPTS,
    REVISION,
    ExperimentRuntime,
    _read_image,
    parse_prediction,
    prepared_input_hash,
    slice_generated,
)
from .followup_regions import CONDITIONS, make_region_conditions
from .jspace import (
    JSpaceError,
    build_token_dictionary,
    eligible_token_ids,
    match_actual_norm,
    nonnegative_gradient_pursuit,
)
from .models import PreparedQwenInput, ResidualHookSpec, scoped_decoder_residual_hooks
from .models.qwen_vl import prepare_qwen_input

RESTORATION_ARMS = (
    "clean",
    "corrupted",
    "no_op",
    "zero",
    "full_clean_state",
    "jspace",
    "ordinary",
    "remainder",
    "wrong_image",
    "random_101",
    "random_202",
    "random_303",
)
BOUNDED_ARMS = RESTORATION_ARMS[5:]
CANONICAL = {
    label: json.dumps({"labels": [label]}, separators=(",", ":"))
    for label in EXPECTED_DAMAGE_CLASSES
} | {"empty": '{"labels":[]}'}
RESERVE_BYTES = 2 * 1024**3


@contextmanager
def position_hook(
    runtime: ExperimentRuntime,
    index: int,
    *,
    delta: Tensor | None = None,
    clean_state: Tensor | None = None,
) -> Iterator[dict[str, Any]]:
    """Patch the same original-prefix position on every cache-free recomputation."""
    if index < 0 or (delta is not None and clean_state is not None):
        raise ValueError("one exact position and at most one edit are required")
    trace: dict[str, Any] = {
        "applied_norms": [],
        "applied_norm_fractions": [],
        "full_clean_state_max_error": 0.0,
        "source": None,
    }

    def replace(hidden: Tensor) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[1] <= index:
            raise ValueError("hook position is outside the current prefix")
        selected = hidden[:, index]
        if trace["source"] is None:
            trace["source"] = selected[0].detach().clone()
        if delta is None and clean_state is None:
            return hidden
        changed = (
            clean_state.to(selected).expand_as(selected)
            if clean_state is not None
            else selected + cast(Tensor, delta).to(selected)
        )
        trace["applied_norms"].extend(
            (changed.float() - selected.float()).norm(dim=-1).detach().cpu().tolist()
        )
        trace["applied_norm_fractions"].extend(
            ((changed.float() - selected.float()).norm(dim=-1) / selected.float().norm(dim=-1))
            .detach()
            .cpu()
            .tolist()
        )
        if clean_state is not None:
            trace["full_clean_state_max_error"] = max(
                trace["full_clean_state_max_error"],
                float((changed - clean_state.to(changed)).abs().max()),
            )
        updated = hidden.clone()
        updated[:, index] = changed
        return updated

    with scoped_decoder_residual_hooks(
        runtime.architecture.decoder_blocks,
        [ResidualHookSpec("followup_position", 22, replacement=replace, capture=False)],
    ):
        yield trace


def batch_scoring_inputs(
    prepared: Sequence[PreparedQwenInput],
    pad_id: int,
) -> tuple[dict[str, Tensor], list[Tensor], int]:
    """Right-pad complete candidates; visual tensors retain official per-image ordering."""
    if not prepared:
        raise ValueError("at least one canonical candidate is required")
    index = int(prepared[0].positions.pre_generation[0])
    prefix = prepared[0].model_inputs["input_ids"][0, : index + 1]
    width = max(item.model_inputs["input_ids"].shape[1] for item in prepared)
    fields = set(prepared[0].model_inputs)
    if fields - {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }:
        raise ValueError("unexpected processor field; explicit batching audit required")
    inputs: dict[str, Tensor] = {}
    for name in fields:
        if any(set(item.model_inputs) != fields for item in prepared):
            raise ValueError("candidate processor fields differ")
        values = [item.model_inputs[name] for item in prepared]
        if name in {"input_ids", "attention_mask", "mm_token_type_ids"}:
            inputs[name] = torch.cat(
                [
                    F.pad(
                        value,
                        (0, width - value.shape[1]),
                        value=pad_id if name == "input_ids" else 0,
                    )
                    for value in values
                ]
            )
        else:
            if any(not torch.equal(value, values[0]) for value in values[1:]):
                raise ValueError("canonical candidates changed visual preprocessing")
            inputs[name] = torch.cat(values, dim=0)
    response_positions: list[Tensor] = []
    for item in prepared:
        if int(item.positions.pre_generation[0]) != index or not torch.equal(
            item.model_inputs["input_ids"][0, : index + 1], prefix
        ):
            raise ValueError("teacher forcing changed the exact prompt prefix")
        positions = item.positions.response[0].nonzero(as_tuple=True)[0]
        if not positions.numel() or bool(positions.le(index).any()):
            raise ValueError("candidate response must follow the pre-generation source")
        response_positions.append(positions)
    return inputs, response_positions, index


@torch.inference_mode()
def continuation_scores(
    runtime: ExperimentRuntime,
    image: Image.Image,
    prompt_id: str,
    *,
    delta: Tensor | None = None,
    clean_state: Tensor | None = None,
    hook: bool = False,
    candidate_batch_size: int = 7,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    tokenizer = cast(Any, runtime.processor).tokenizer
    items = [
        prepare_qwen_input(
            runtime.processor,
            runtime.model.config,
            PROMPTS[prompt_id],
            image=image,
            teacher_response=response,
        )
        for response in CANONICAL.values()
    ]
    result: dict[str, Any] = {}
    norms: list[float] = []
    fractions: list[float] = []
    for start in range(0, len(items), candidate_batch_size):
        candidates = items[start : start + candidate_batch_size]
        inputs, response_positions, index = batch_scoring_inputs(candidates, tokenizer.pad_token_id)
        inputs = {name: value.to(runtime.device) for name, value in inputs.items()}
        predictors = torch.unique(torch.cat([positions - 1 for positions in response_positions]))
        model = cast(Any, runtime.model)
        if hook:
            with position_hook(runtime, index, delta=delta, clean_state=clean_state) as trace:
                output = model(
                    **inputs, use_cache=False, logits_to_keep=predictors.to(runtime.device)
                )
            norms.extend(trace["applied_norms"])
            fractions.extend(trace["applied_norm_fractions"])
        else:
            output = model(**inputs, use_cache=False, logits_to_keep=predictors.to(runtime.device))
        for row, positions in enumerate(response_positions):
            selected = torch.searchsorted(predictors, positions - 1).to(runtime.device)
            logits = output.logits[row, selected].float()
            tokens = inputs["input_ids"][row, positions.to(runtime.device)]
            values = F.log_softmax(logits, dim=-1).gather(1, tokens[:, None]).squeeze(1)
            label = list(CANONICAL)[start + row]
            result[label] = {
                "log_likelihood": float(values.sum()),
                "token_count": len(positions),
                "mean_token_log_likelihood": float(values.mean()),
            }
        del output, inputs
    return result, {"norms": norms, "fractions": fractions}


@torch.inference_mode()
def evaluate_condition(
    runtime: ExperimentRuntime,
    image: Image.Image,
    prompt_id: str,
    *,
    delta: Tensor | None = None,
    clean_state: Tensor | None = None,
    hook: bool = False,
    candidate_batch_size: int = 7,
    expected_grid: Tensor | None = None,
) -> tuple[dict[str, Any], Tensor, Tensor]:
    started = time.perf_counter()
    prepared = runtime.prepare(image, prompt_id)
    grid = prepared.model_inputs["image_grid_thw"]
    if expected_grid is not None and not torch.equal(grid, expected_grid):
        raise ValueError("intervention changed the processed visual-token grid")
    inputs = prepared.on(runtime.device)
    index = int(prepared.positions.pre_generation[0])
    with position_hook(
        runtime, index, delta=delta if hook else None, clean_state=clean_state if hook else None
    ) as trace:
        generated = cast(Any, runtime.model).generate(**inputs, **DECODING, use_cache=False)
    tokens = slice_generated(generated, inputs["input_ids"])
    text = cast(Any, runtime.processor).tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
    labels, parsed, error = parse_prediction(text)
    scores, norms = continuation_scores(
        runtime,
        image,
        prompt_id,
        delta=delta,
        clean_state=clean_state,
        hook=hook,
        candidate_batch_size=candidate_batch_size,
    )
    source = cast(Tensor, trace["source"])
    return (
        {
            "status": "completed",
            "generated_text": text,
            "generated_token_ids": tokens.tolist(),
            "predicted_labels": labels,
            "parse_success": parsed,
            "parse_error": error,
            "continuations": scores,
            "prepared_input_sha256": prepared_input_hash(prepared),
            "source_position": index,
            "visual_grid": grid.tolist(),
            "image_token_count": int(prepared.positions.image.sum()),
            "source_norm": float(source.float().norm()),
            "actual_applied_norms": trace["applied_norms"] + norms["norms"],
            "actual_applied_norm_fractions": trace["applied_norm_fractions"] + norms["fractions"],
            "full_clean_state_max_error": trace["full_clean_state_max_error"],
            "elapsed_seconds": time.perf_counter() - started,
        },
        source,
        grid,
    )


def parity_matches(baseline: Mapping[str, Any], changed: Mapping[str, Any]) -> bool:
    return baseline["generated_token_ids"] == changed["generated_token_ids"] and all(
        math.isclose(
            baseline["continuations"][label]["log_likelihood"],
            changed["continuations"][label]["log_likelihood"],
            abs_tol=1e-5,
            rel_tol=0,
        )
        for label in CANONICAL
    )


def calibrated_delta(
    source: Tensor, direction: Tensor, target: float
) -> tuple[Tensor, dict[str, Any]]:
    """Reject legacy-helper fallbacks outside this study's strict 1% and 2% limits."""
    delta, actual = match_actual_norm(source, direction, target)
    source_norm = float(source.float().norm())
    eligible = abs(actual - target) <= target * 0.01 and actual <= source_norm * 0.02
    return delta, {
        "requested_actual_norm": target,
        "actual_applied_norm": actual,
        "actual_norm_fraction": actual / source_norm,
        "norm_matching_eligible": eligible,
        "norm_error_fraction": abs(actual - target) / target,
    }


def j_reference_delta(source: Tensor, component: Tensor) -> tuple[Tensor, dict[str, Any]]:
    """Use J's actual post-addition BF16 norm as the reference for every control."""
    requested = min(float(component.norm()), 0.02 * float(source.float().norm()) / 1.011)
    delta, calibration = calibrated_delta(source, component, requested)
    calibration["original_requested_actual_norm"] = requested
    calibration["requested_actual_norm"] = calibration["actual_applied_norm"]
    calibration["norm_error_fraction"] = 0.0
    return delta, calibration


def restoration_pair_patches(
    source: Tensor, difference: Tensor, dictionaries: Mapping[str, Tensor], ids: Tensor
) -> dict[str, Any]:
    """A zero or unrepresentable pair excludes bounded arms, preserving oracle references."""
    plan: dict[str, Any] = {
        "decomposition": {},
        "j_delta": None,
        "j_calibration": {},
        "failures": {},
    }
    phase = "sparse_decomposition_ineligible"
    try:
        for name, dictionary in dictionaries.items():
            plan["decomposition"][name] = nonnegative_gradient_pursuit(
                difference, dictionary, ids, k=25, scan_chunk_size=len(ids)
            )
        phase = "j_reference_norm_ineligible"
        plan["j_delta"], plan["j_calibration"] = j_reference_delta(
            source, plan["decomposition"]["jspace"].component
        )
    except JSpaceError as error:
        plan["failures"] = {arm: f"{phase}: {error}" for arm in BOUNDED_ARMS}
    return plan


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()


class StageBudget:
    """One measured stage cap; preserve all rows when admission or resources fail."""

    def __init__(self, directory: Path, seconds: float, planned: int) -> None:
        self.directory, self.planned = directory, planned
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.samples: list[float] = []
        self.admitted = False

    def check(self, completed: int) -> None:
        remaining = self.deadline - time.monotonic()
        free = shutil.disk_usage(self.directory).free
        if remaining <= 0 or free < RESERVE_BYTES:
            raise TimeoutError("stage time cap or 2 GiB disk reserve reached")
        if not self.admitted and len(self.samples) >= 50:
            cell_seconds = (time.monotonic() - self.started) / completed
            projected = (self.planned - completed) * cell_seconds * 1.25
            record = {
                "measured_cells": len(self.samples),
                "completed_logical_cells": completed,
                "seconds_per_cell": cell_seconds,
                "mean_assessment_seconds": sum(self.samples) / len(self.samples),
                "forecast_unit": "wall time per logical cell, including preparation and exclusions",
                "projected_seconds_with_25pct_buffer": projected,
                "remaining_seconds": remaining,
                "free_disk_bytes": free,
                "admitted": projected <= remaining,
            }
            atomic_write_json(self.directory / "benchmark.json", record)
            if not record["admitted"]:
                raise TimeoutError("measured full stage does not fit with 25% buffer")
            self.admitted = True


def _base(identity: str, prompt: str, condition: str, focal: str) -> dict[str, Any]:
    return {
        "base_image_id": identity,
        "prompt_id": prompt,
        "condition": condition,
        "focal_class": focal,
        "split": "validation",
        "model_revision": REVISION,
        "cache": False,
        "canonical_response_contract": CANONICAL,
    }


def verified_annotations(
    root: Path,
    manifest: Mapping[str, Any],
    splits: Sequence[str],
) -> dict[str, CardDImage]:
    """Check fresh annotations against frozen metadata before constructing an edit."""
    result: dict[str, CardDImage] = {}
    for split in splits:
        if split not in {"train", "validation"}:
            raise ValueError("test annotations are prohibited in follow-up inference")
        actual = load_cardd_split(root, cast(Any, split))
        images = {image.identity: image for image in actual.images}
        for row in manifest["images"]:
            if row["split"] != split:
                continue
            image = images.get(row["identity"])
            if image is None or (
                row["source_annotation_sha256"] != actual.annotation_sha256
                or row["labels"] != list(image.labels)
                or row["relative_path"] != image.relative_path.as_posix()
                or row["original_size"] != [image.width, image.height]
                or row["eligible"] != image.eligible
            ):
                raise ValueError("frozen manifest differs from fresh CarDD annotations")
        result.update(images)
    return result


def validate_cohort_sources(protocol: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """The lamp-only cohort hashes its metadata-filtered selection manifest."""
    records = {row["identity"]: row for row in manifest["images"]}
    lamp_manifest = dict(manifest)
    lamp_manifest["images"] = [
        row
        for row in manifest["images"]
        if row["split"] == "validation" and row["eligible"] and "lamp broken" in row["labels"]
    ]
    for name, cohort in protocol["cohorts"].items():
        expected_split = "train" if name == "development" else "validation"
        expected_hash = stable_hash(lamp_manifest if name == "restoration" else manifest)
        if (
            cohort["source_manifest_sha256"] != expected_hash
            or cohort["split"] != expected_split
            or len(cohort["image_ids"]) != len(set(cohort["image_ids"]))
            or any(
                records[identity]["split"] != expected_split
                or not records[identity]["eligible"]
                or (name == "restoration" and "lamp broken" not in records[identity]["labels"])
                for identity in cohort["image_ids"]
            )
        ):
            raise ValueError("cohort differs from its frozen eligible selection manifest")


def run_regions(
    args: argparse.Namespace,
    runtime: ExperimentRuntime,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    directory: Path,
) -> None:
    selected = protocol["cohorts"]["region"]["image_ids"]
    annotations = verified_annotations(args.dataset_root, manifest, ("validation",))
    records = {row["identity"]: row for row in manifest["images"]}
    budget = StageBudget(
        directory, args.budget_seconds - (time.monotonic() - args.stage_started), len(selected) * 14
    )
    completed = 0
    for identity in selected:
        focal = protocol["region_focal_classes"][identity]
        annotation = annotations[identity]
        image = _read_image(args.dataset_root, records[identity])
        variants, metadata = make_region_conditions(image, annotation, focal)
        _append(directory / "mask-metadata.jsonl", metadata)
        for prompt in PROMPTS:
            expected_grid: Tensor | None = None
            for condition in CONDITIONS:
                budget.check(completed)
                base = _base(identity, prompt, condition, focal)
                variant = variants[condition]
                if variant is None:
                    row = {
                        **base,
                        "status": "ineligible",
                        "reason": "unmatched_annotation_negative_mask",
                    }
                else:
                    assessment, _source, grid = evaluate_condition(
                        runtime,
                        variant,
                        prompt,
                        candidate_batch_size=args.candidate_batch_size,
                        expected_grid=expected_grid,
                    )
                    if condition == "clean":
                        expected_grid = grid
                    row = {**base, **assessment, "true_labels": list(annotation.labels)}
                    budget.samples.append(assessment["elapsed_seconds"])
                _append(directory / "predictions.jsonl", row)
                completed += 1
                if completed % 50 == 0:
                    print(json.dumps({"stage": "regions", "cells": completed}), flush=True)


def _source(runtime: ExperimentRuntime, image: Image.Image, prompt: str) -> Tensor:
    prepared = runtime.prepare(image, prompt)
    with position_hook(runtime, int(prepared.positions.pre_generation[0])) as trace:
        cast(Any, runtime.model)(**prepared.on(runtime.device), use_cache=False, logits_to_keep=1)
    return cast(Tensor, trace["source"])


def run_restoration(
    args: argparse.Namespace,
    runtime: ExperimentRuntime,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    directory: Path,
) -> None:
    from jlens import JacobianLens  # type: ignore[import-untyped]

    from .followup_sparse import dictionary_provenance

    lens = JacobianLens.load(str(args.lens))
    metadata = json.loads(args.lens.with_suffix(".json").read_text())
    if (
        metadata["sha256"] != sha256_file(args.lens)
        or metadata["protocol"]["model_revision"] != REVISION
        or lens.n_prompts != 100
        or metadata["protocol_sha256"] != stable_hash(metadata["protocol"])
    ):
        raise ValueError("restoration requires the pinned unmodified J100 lens")
    head = cast(Any, runtime.model).lm_head.weight.detach().float()
    gain = cast(Tensor, runtime.architecture.final_norm.weight).detach().float()
    tokenizer = cast(Any, runtime.processor).tokenizer
    ids = eligible_token_ids(head.shape[0], len(tokenizer), set(tokenizer.all_special_ids))
    dictionaries = {
        name: build_token_dictionary(head, gain, ids, jacobian=matrix, device=runtime.device)
        for name, matrix in (("jspace", lens.jacobians[22]), ("ordinary", None))
    }
    provenance = {
        name: dictionary_provenance(
            dictionary, head, gain, ids, lens.jacobians[22] if name == "jspace" else None
        )
        for name, dictionary in dictionaries.items()
    }
    atomic_write_json(directory / "dictionary-provenance.json", provenance)
    del head, gain
    donors = json.loads(args.donors.read_text())
    donor_hash = donors.pop("donors_sha256")
    if stable_hash(donors) != donor_hash:
        raise ValueError("frozen wrong-image donor map was modified")
    if donors["region_protocol_sha256"] != protocol["protocol_sha256"] or donors[
        "source_manifest_sha256"
    ] != stable_hash(manifest):
        raise ValueError("wrong-image donor map belongs to a different frozen study")
    records = {row["identity"]: row for row in manifest["images"]}
    selected = protocol["cohorts"]["restoration"]["image_ids"]
    if set(donors["donor_by_validation_id"]) != set(selected):
        raise ValueError("donor mapping differs from the frozen restoration cohort")
    donor_ids = list(donors["donor_by_validation_id"].values())
    if len(donor_ids) != len(set(donor_ids)) or any(
        records[identity]["split"] != "train"
        or not records[identity]["eligible"]
        or "lamp broken" not in records[identity]["labels"]
        or identity not in manifest["subsets"]["concept_discovery"]
        for identity in donor_ids
    ):
        raise ValueError("donors must be distinct eligible lamp-positive training images")
    annotations = verified_annotations(args.dataset_root, manifest, ("train", "validation"))
    budget = StageBudget(
        directory, args.budget_seconds - (time.monotonic() - args.stage_started), len(selected) * 24
    )
    completed = 0
    for identity in selected:
        image = _read_image(args.dataset_root, records[identity])
        variants, mask_metadata = make_region_conditions(
            image, annotations[identity], "lamp broken"
        )
        corrupt = cast(Image.Image, variants["target_gray"])
        _append(directory / "mask-metadata.jsonl", mask_metadata)
        donor_identity = donors["donor_by_validation_id"][identity]
        donor_image = _read_image(args.dataset_root, records[donor_identity])
        donor_variants, _ = make_region_conditions(
            donor_image, annotations[donor_identity], "lamp broken"
        )
        for prompt in PROMPTS:
            budget.check(completed)
            clean, clean_source, grid = evaluate_condition(
                runtime, image, prompt, candidate_batch_size=args.candidate_batch_size
            )
            corrupted, corrupt_source, _ = evaluate_condition(
                runtime,
                corrupt,
                prompt,
                candidate_batch_size=args.candidate_batch_size,
                expected_grid=grid,
            )
            difference = clean_source.float() - corrupt_source.float()
            plan = restoration_pair_patches(corrupt_source, difference, dictionaries, ids)
            decomposition = plan["decomposition"]
            j_delta, j_calibration, failures = (
                plan["j_delta"],
                plan["j_calibration"],
                plan["failures"],
            )
            directions: dict[str, Tensor] = {}
            target_norm = j_calibration.get("actual_applied_norm", 0.0)
            donor_difference: Tensor | None = None
            donor_sparse: dict[str, Any] = {}
            if not failures:
                directions = {
                    "jspace": decomposition["jspace"].component,
                    "ordinary": decomposition["ordinary"].component,
                    "remainder": decomposition["jspace"].remainder,
                }
                donor_difference = (
                    _source(runtime, donor_image, prompt).float()
                    - _source(
                        runtime, cast(Image.Image, donor_variants["target_gray"]), prompt
                    ).float()
                )
                try:
                    donor_result = nonnegative_gradient_pursuit(
                        donor_difference,
                        dictionaries["jspace"],
                        ids,
                        k=25,
                        scan_chunk_size=len(ids),
                    )
                    directions["wrong_image"] = donor_result.component
                    donor_sparse = {
                        "component": donor_result.component,
                        "token_ids": donor_result.token_ids,
                        "coefficients": donor_result.coefficients,
                        "relative_error": donor_result.relative_error,
                        "solver_diagnostics": donor_result.solver_diagnostics,
                    }
                except JSpaceError as error:
                    failures["wrong_image"] = f"wrong_image_decomposition_ineligible: {error}"
                directions.update(
                    {
                        f"random_{seed}": torch.randn(
                            difference.shape,
                            generator=torch.Generator(device="cpu").manual_seed(
                                int(stable_hash([17, identity, prompt, seed])[:12], 16)
                            ),
                        )
                        for seed in (101, 202, 303)
                    }
                )
            private_state = {
                "clean": clean_source.cpu(),
                "corrupted": corrupt_source.cpu(),
                "difference": difference.cpu(),
                "bounded_arm_failures": failures,
                "donor_difference": donor_difference.cpu()
                if donor_difference is not None
                else None,
                "donor_sparse": donor_sparse,
                "solver_diagnostics": {
                    name: value.solver_diagnostics for name, value in decomposition.items()
                },
            }
            for name, result in decomposition.items():
                private_state["j_component" if name == "jspace" else "ordinary_component"] = (
                    result.component.cpu()
                )
                if name == "jspace":
                    private_state["remainder"] = result.remainder.cpu()
            torch.save(
                private_state, directory / "states" / f"{identity.replace(':', '-')}-{prompt}.pt"
            )
            for arm in RESTORATION_ARMS:
                budget.check(completed)
                base = _base(identity, prompt, arm, "lamp broken")
                extra: dict[str, Any] = {
                    "donor_identity": donor_identity,
                    "privileged_reference": arm == "full_clean_state",
                    "privileged_wrong_image_donor": arm == "wrong_image",
                }
                if arm in failures:
                    _append(
                        directory / "predictions.jsonl",
                        {
                            **base,
                            **extra,
                            "status": "ineligible",
                            "reason": failures[arm],
                        },
                    )
                    completed += 1
                    continue
                if arm == "clean":
                    assessment = clean
                elif arm == "corrupted":
                    assessment = corrupted
                else:
                    delta: Tensor | None = None
                    if arm == "zero":
                        delta = torch.zeros_like(corrupt_source)
                    elif arm in BOUNDED_ARMS:
                        try:
                            if arm == "jspace":
                                delta, calibration = j_delta, j_calibration
                            else:
                                delta, calibration = calibrated_delta(
                                    corrupt_source, directions[arm], target_norm
                                )
                        except JSpaceError as exc:
                            _append(
                                directory / "predictions.jsonl",
                                {**base, "status": "ineligible", "reason": str(exc)},
                            )
                            completed += 1
                            continue
                        extra.update(calibration)
                        if (
                            not calibration["norm_matching_eligible"]
                            or not j_calibration["norm_matching_eligible"]
                        ):
                            _append(
                                directory / "predictions.jsonl",
                                {
                                    **base,
                                    **extra,
                                    "status": "ineligible",
                                    "reason": "strict_BF16_norm_policy",
                                },
                            )
                            completed += 1
                            continue
                    assessment, _source_state, _ = evaluate_condition(
                        runtime,
                        corrupt,
                        prompt,
                        delta=delta,
                        hook=True,
                        clean_state=clean_source if arm == "full_clean_state" else None,
                        candidate_batch_size=args.candidate_batch_size,
                        expected_grid=grid,
                    )
                    if arm in {"no_op", "zero"} and not parity_matches(corrupted, assessment):
                        raise ValueError("baseline/no-op/zero behavioral parity failed")
                    if arm in BOUNDED_ARMS:
                        norms = assessment["actual_applied_norms"]
                        extra["all_forward_norms_eligible"] = all(
                            abs(value - target_norm) <= target_norm * 0.01 for value in norms
                        ) and all(
                            value <= 0.02 for value in assessment["actual_applied_norm_fractions"]
                        )
                        if not extra["all_forward_norms_eligible"]:
                            assessment["status"] = "ineligible"
                            assessment["reason"] = "recomputed_BF16_norm_policy"
                budget.samples.append(assessment["elapsed_seconds"])
                _append(
                    directory / "predictions.jsonl",
                    {
                        **base,
                        **assessment,
                        **extra,
                        "true_labels": list(annotations[identity].labels),
                        "clean_lamp_reported": "lamp broken" in clean["predicted_labels"],
                        "corrupted_lamp_reported": "lamp broken" in corrupted["predicted_labels"],
                        "j_token_ids": list(decomposition["jspace"].token_ids)
                        if "jspace" in decomposition
                        else [],
                        "j_coefficients": list(decomposition["jspace"].coefficients)
                        if "jspace" in decomposition
                        else [],
                        "j_relative_reconstruction_error": decomposition["jspace"].relative_error
                        if "jspace" in decomposition
                        else None,
                        "bounded_arm_failures": failures,
                        "solver_diagnostics": {
                            name: value.solver_diagnostics for name, value in decomposition.items()
                        },
                        **(
                            {
                                "component_plus_remainder_error": float(
                                    (
                                        decomposition["jspace"].component
                                        + decomposition["jspace"].remainder
                                        - difference.cpu()
                                    )
                                    .abs()
                                    .max()
                                )
                            }
                            if "jspace" in decomposition
                            else {}
                        ),
                    },
                )
                completed += 1
                if completed % 50 == 0:
                    print(json.dumps({"stage": "restoration", "cells": completed}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("regions", "restoration"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lens", type=Path)
    parser.add_argument("--donors", type=Path)
    parser.add_argument("--budget-seconds", type=float, required=True)
    parser.add_argument("--candidate-batch-size", type=int, default=7)
    args = parser.parse_args()
    args.stage_started = time.monotonic()
    if args.budget_seconds <= 0 or not 1 <= args.candidate_batch_size <= 7:
        parser.error("positive budget and candidate batch size 1..7 required")
    if args.stage == "restoration" and (args.lens is None or args.donors is None):
        parser.error("restoration requires pinned lens and frozen donor map")
    if _inside_git_worktree(args.output) or args.output.exists():
        parser.error("a new private output directory outside Git is required")
    args.output.mkdir(parents=True)
    (args.output / "states").mkdir()
    protocol = json.loads(args.protocol.read_text())
    manifest = json.loads(args.manifest.read_text())
    expected_hash = protocol.pop("protocol_sha256")
    if stable_hash(protocol) != expected_hash:
        raise ValueError("frozen region protocol was modified")
    protocol["protocol_sha256"] = expected_hash
    validate_cohort_sources(protocol, manifest)
    started = datetime.now(UTC)
    code = collect_code_provenance(Path(__file__).resolve().parents[2])
    run_manifest: dict[str, Any] = {
        "followup_schema_version": 1,
        "stage": args.stage,
        "started_at_utc": started.isoformat(),
        "deadline_utc": (started + timedelta(seconds=args.budget_seconds)).isoformat(),
        "status": "running",
        "model_revision": REVISION,
        "test_split_used": False,
        "protocol_sha256": expected_hash,
        "source_manifest_sha256": stable_hash(manifest),
        "code_revision": code.git_commit,
        "code_dirty": code.git_dirty,
        "config_sha256": sha256_file(
            Path(__file__).resolve().parents[2] / "configs/cardd-followup.json"
        ),
        "canonical_continuations": CANONICAL,
        "cache": False,
        "candidate_batch_size": args.candidate_batch_size,
    }
    atomic_write_json(args.output / "manifest.json", run_manifest)
    try:
        if shutil.disk_usage(args.output).free < RESERVE_BYTES:
            raise TimeoutError("2 GiB disk reserve is unavailable")
        runtime = ExperimentRuntime(PINNED_QWEN_7B, "cuda")
        if args.stage == "regions":
            run_regions(args, runtime, protocol, manifest, args.output)
        else:
            run_restoration(args, runtime, protocol, manifest, args.output)
        run_manifest["status"] = "completed"
    except (TimeoutError, RuntimeError, ValueError, OSError) as exc:
        run_manifest.update(status="partial", diagnostic=str(exc))
        raise
    finally:
        run_manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
        path = args.output / "predictions.jsonl"
        run_manifest["recorded_cells"] = sum(1 for _ in path.open()) if path.exists() else 0
        atomic_write_json(args.output / "manifest.json", run_manifest)
        print(json.dumps(run_manifest), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
