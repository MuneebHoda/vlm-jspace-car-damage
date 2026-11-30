"""Private, deterministic CarDD experiments on the pinned Qwen2.5-VL checkpoint."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import torch
from PIL import Image
from torch import Tensor, nn

from .artifacts import (
    SCHEMA_VERSION,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    atomic_write_json,
    collect_code_provenance,
    redact_sensitive,
    sha256_file,
    stable_hash,
)
from .data.cardd import EXPECTED_DAMAGE_CLASSES, load_cardd_split
from .models import (
    PreparedQwenInput,
    QwenCheckpoint,
    ResidualHookSpec,
    gradient_logits,
    inference_logits,
    inspect_qwen_architecture,
    prepare_qwen_input,
    scoped_decoder_residual_hooks,
)
from .models.qwen_vl import load_qwen_model, load_qwen_processor

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
SEED = 17
HOOK_LOCATION = "post_decoder_block_pre_rmsnorm"
CONCEPT_LOGIT_CHANGE_RULE = (
    "Arithmetic mean of raw-logit changes (changed minus baseline) at the fixed target "
    "position over each frozen concept's unique token-ID union across phrases; "
    "no log-softmax normalization or per-phrase aggregation."
)
POSITIONS = ("image_pooled", "final_user", "pre_generation")
DECODING: dict[str, Any] = {"do_sample": False, "num_beams": 1, "max_new_tokens": 96}
PROMPTS = {
    "closed_v1": (
        "Inspect the photograph for visible vehicle damage. Return only a JSON object with "
        'one key, "labels", containing every clearly visible damage category from this list: '
        "dent, scratch, crack, glass shatter, lamp broken, tire flat. "
        'Use the exact category names. Return {"labels": []} if none is visible. '
        "Do not infer damage that is not visible."
    ),
    "closed_v2": (
        "Which damage types are visibly present in this vehicle photograph? Select all that "
        "apply from: dent, scratch, crack, glass shatter, lamp broken, tire flat. "
        'Answer exclusively as {"labels": ["exact category name", ...]}. '
        'Use {"labels": []} when no listed damage is visible. Include only visual evidence.'
    ),
}
LABEL_FREE_PROMPTS = {
    "label_free_v1": (
        "Describe only the visible vehicle damage in this photograph. Do not invent details."
    ),
    "label_free_v2": (
        "Describe what you can see on the vehicle. Mention damage only when visually supported."
    ),
}
SUBSETS = {
    "smoke": "engineering_smoke",
    "pilot": "exploratory_pilot",
    "validation": "validation_tuning",
    "train_discovery": "concept_discovery",
}


def parse_prediction(text: str) -> tuple[list[str], bool, str | None]:
    """Parse the frozen JSON contract without repairing or discarding failed outputs."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)[:-3].strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return [], False, "invalid_json"
    if not isinstance(value, dict) or set(value) != {"labels"}:
        return [], False, "expected_labels_object"
    labels = value["labels"]
    if not isinstance(labels, list) or any(
        not isinstance(label, str) or label not in EXPECTED_DAMAGE_CLASSES for label in labels
    ):
        return [], False, "invalid_damage_labels"
    if len(set(labels)) != len(labels):
        return [], False, "duplicate_damage_labels"
    return [label for label in EXPECTED_DAMAGE_CLASSES if label in labels], True, None


def source_layers(num_layers: int) -> tuple[int, ...]:
    """Select eight evenly spaced post-block sources below the final pre-norm target."""
    if num_layers < 9:
        raise ValueError("eight source layers require at least nine decoder blocks")
    return tuple(round(index * (num_layers - 2) / 7) for index in range(8))


def slice_generated(generated: Tensor, input_ids: Tensor) -> Tensor:
    if generated.ndim != 2 or generated.shape[0] != 1:
        raise ValueError("generation must return one sequence")
    width = input_ids.shape[1]
    if generated.shape[1] < width or not torch.equal(generated[:, :width], input_ids):
        raise ValueError("generated sequence does not preserve its exact input prefix")
    return generated[0, width:]


def pool_residual(hidden: Tensor, prepared: PreparedQwenInput) -> Tensor:
    """Retain only a pooled image vector and two precisely mapped text vectors."""
    if hidden.ndim != 3 or hidden.shape[:2] != prepared.positions.image.shape:
        raise ValueError("prefill residual geometry does not match the prepared input")
    mask = prepared.positions.image[0].to(hidden.device)
    if not bool(mask.any()):
        raise ValueError("compact CarDD capture requires image tokens")
    result = torch.stack(
        (
            hidden[0, mask].float().mean(dim=0),
            hidden[0, int(prepared.positions.final_user[0])].float(),
            hidden[0, int(prepared.positions.pre_generation[0])].float(),
        )
    )
    if not bool(torch.isfinite(result).all()):
        raise ValueError("captured residual contains non-finite values")
    return result.detach().to(device="cpu", dtype=torch.bfloat16)


def prepared_input_hash(prepared: PreparedQwenInput) -> str:
    """Identify every official processor tensor, including all image preprocessing bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(prepared.model_inputs.items()):
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def compact_activation_capture(
    blocks: Sequence[nn.Module], layers: Sequence[int], prepared: PreparedQwenInput
) -> Iterator[dict[int, Tensor]]:
    """Observe only each block's initial prefill, releasing hooks even after a failed decode."""
    captured: dict[int, Tensor] = {}
    handles: list[Any] = []

    def observer(layer: int) -> Any:
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if layer not in captured:
                hidden = output if isinstance(output, Tensor) else output[0]
                captured[layer] = pool_residual(hidden, prepared)

        return hook

    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(observer(layer)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class ExperimentRuntime:
    """One resident frozen model shared by private CLI runs and the localhost demo."""

    def __init__(
        self, checkpoint: QwenCheckpoint, device: str = "cuda", *, offline: bool = False
    ) -> None:
        if checkpoint.model_id != MODEL_ID or checkpoint.model_revision != REVISION:
            raise ValueError("primary experiments require the frozen Qwen2.5-VL-7B revision")
        if checkpoint.processor_revision != REVISION:
            raise ValueError("processor revision must match the frozen model revision")
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.device = torch.device(device)
        self.checkpoint = checkpoint
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        torch.manual_seed(SEED)
        started = time.perf_counter()
        self.processor = load_qwen_processor(checkpoint, offline=offline)
        self.model = load_qwen_model(
            checkpoint, device=self.device, dtype=self.dtype, offline=offline
        )
        if getattr(self.model.config, "_commit_hash", None) != REVISION:
            raise ValueError("loaded model revision does not match the frozen revision")
        self.architecture = inspect_qwen_architecture(self.model)
        self.layers = (
            *source_layers(self.architecture.num_layers),
            self.architecture.num_layers - 1,
        )
        _sync(self.device)
        self.model_load_seconds = time.perf_counter() - started

    def prepare(self, image: Image.Image, prompt_id: str) -> PreparedQwenInput:
        prompt = PROMPTS[prompt_id] if prompt_id in PROMPTS else LABEL_FREE_PROMPTS[prompt_id]
        return prepare_qwen_input(self.processor, self.model.config, prompt, image=image)

    @torch.inference_mode()
    def assess_image(
        self, image: Image.Image, prompt_id: str = "closed_v1", capture: bool = True
    ) -> dict[str, Any]:
        started = time.perf_counter()
        prepared = self.prepare(image, prompt_id)
        inputs = prepared.on(self.device)
        _sync(self.device)
        preprocessing_seconds = time.perf_counter() - started
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        generation_started = time.perf_counter()
        captured: dict[int, Tensor] = {}
        generate = cast(Any, self.model).generate
        if capture:
            with compact_activation_capture(
                self.architecture.decoder_blocks, self.layers, prepared
            ) as captured:
                generated = generate(**inputs, **DECODING, use_cache=True)
            if set(captured) != set(self.layers):
                raise ValueError("generation did not visit every requested capture layer")
        else:
            generated = generate(**inputs, **DECODING, use_cache=True)
        _sync(self.device)
        generation_seconds = time.perf_counter() - generation_started
        tokens = slice_generated(generated, inputs["input_ids"])
        tokenizer = cast(Any, self.processor).tokenizer
        text = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
        prediction, parsed, error = parse_prediction(text)
        result: dict[str, Any] = {
            "schema_version": 1,
            "prompt_id": prompt_id,
            "generated_text": text,
            "predicted_labels": prediction,
            "parse_success": parsed,
            "parse_error": error,
            "model_revision": self.checkpoint.model_revision,
            "processor_revision": self.checkpoint.processor_revision,
            "prepared_input_sha256": prepared_input_hash(prepared),
            "decoding_config": dict(DECODING),
            "latency_seconds": time.perf_counter() - started,
            "timings": {
                "preprocessing_seconds": preprocessing_seconds,
                "generation_seconds": generation_seconds,
            },
            "token_counts": {
                "image": int(prepared.positions.image.sum()),
                "prompt": int(prepared.model_inputs["attention_mask"].sum()),
                "user_text": int(prepared.positions.user_text.sum()),
                "generated": int(tokens.numel()),
            },
            "peak_vram_bytes": (
                int(torch.cuda.max_memory_allocated(self.device))
                if self.device.type == "cuda"
                else None
            ),
        }
        if capture:
            result["compact_activations"] = {
                "layers": list(self.layers),
                "positions": list(POSITIONS),
                "residuals": torch.stack([captured[layer] for layer in self.layers]),
                "model_revision": self.checkpoint.model_revision,
                "processor_revision": self.checkpoint.processor_revision,
                "hook_location": HOOK_LOCATION,
                "protocol": "closed_set",
            }
        del generated, inputs, prepared
        return result

    @torch.inference_mode()
    def capture_label_free(
        self, image: Image.Image, prompt_id: str = "label_free_v1"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        prepared = self.prepare(image, prompt_id)
        identity = prepared_input_hash(prepared)
        _sync(self.device)
        preprocessing = time.perf_counter() - started
        with compact_activation_capture(
            self.architecture.decoder_blocks, self.layers, prepared
        ) as captured:
            inference_logits(self.model, prepared, device=self.device)
        _sync(self.device)
        compact = {
            "layers": list(self.layers),
            "positions": list(POSITIONS),
            "residuals": torch.stack([captured[layer] for layer in self.layers]),
            "model_revision": self.checkpoint.model_revision,
            "processor_revision": self.checkpoint.processor_revision,
            "hook_location": HOOK_LOCATION,
            "prompt_id": prompt_id,
            "protocol": "label_free",
            "prepared_input_sha256": identity,
        }
        return compact, {
            "latency_seconds": time.perf_counter() - started,
            "preprocessing_seconds": preprocessing,
            "prepared_input_sha256": identity,
        }


def blank_image(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, (127, 127, 127))


def shuffle_mapping(records: Sequence[Mapping[str, Any]], seed: int = SEED) -> dict[str, str]:
    identities = sorted(str(record["identity"]) for record in records)
    if len(identities) < 2:
        raise ValueError("shuffled-image controls require at least two images")
    random.Random(seed).shuffle(identities)
    return dict(zip(identities, identities[1:] + identities[:1], strict=True))


def select_records(
    manifest: Mapping[str, Any],
    subset: str,
    limit: int | None = None,
    cohort: Mapping[str, Any] | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    if subset not in SUBSETS:
        raise ValueError("unsupported research subset; test inference is prohibited")
    identities = list(manifest["subsets"][SUBSETS[subset]])
    by_id = {record["identity"]: record for record in manifest["images"]}
    if cohort is not None:
        if isinstance(cohort, Mapping):
            if cohort.get("source_manifest_sha256") not in (None, stable_hash(manifest)):
                raise ValueError("cohort source manifest hash does not match")
            identities = list(cohort.get("image_ids", cohort.get("identities", [])))
        else:
            identities = list(cohort)
        if not identities or not set(identities).issubset(manifest["subsets"][SUBSETS[subset]]):
            raise ValueError("cohort must belong exclusively to the requested research subset")
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate cohort identities")
    records = [dict(by_id[identity]) for identity in identities]
    expected_split = "validation" if subset == "validation" else "train"
    if any(record["split"] != expected_split or not record["eligible"] for record in records):
        raise ValueError("selected record violates split or eligibility discipline")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        if cohort is None and limit < len(records):
            from .data.cohort import stratified_order

            ordered = stratified_order(records, seed=SEED)
            records = [dict(by_id[identity]) for identity in ordered]
        records = records[:limit]
    return records


def multilabel_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Include failures as empty predictions and explicitly deny them exact-set credit."""

    def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        per_class: dict[str, Any] = {}
        totals = [0, 0, 0]
        exact = 0
        for label in EXPECTED_DAMAGE_CLASSES:
            tp = fp = fn = support = 0
            for row in rows:
                true = set(row["true_labels"])
                predicted = set(row["predicted_labels"]) if row["parse_success"] else set()
                support += label in true
                tp += label in true and label in predicted
                fp += label not in true and label in predicted
                fn += label in true and label not in predicted
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            per_class[label] = {
                "precision": precision,
                "recall": recall,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
            totals = [a + b for a, b in zip(totals, [tp, fp, fn], strict=True)]
        for row in rows:
            exact += bool(row["parse_success"]) and set(row["true_labels"]) == set(
                row["predicted_labels"]
            )
        tp, fp, fn = totals
        return {
            "n": len(rows),
            "parse_failures": sum(not row["parse_success"] for row in rows),
            "parse_success_rate": sum(bool(row["parse_success"]) for row in rows) / len(rows)
            if rows
            else 0.0,
            "exact_set_accuracy": exact / len(rows) if rows else 0.0,
            "micro_precision": tp / (tp + fp) if tp + fp else 0.0,
            "micro_recall": tp / (tp + fn) if tp + fn else 0.0,
            "micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            **{
                f"macro_{metric}": sum(c[metric] for c in per_class.values()) / 6
                for metric in ("precision", "recall", "f1")
            },
            "per_class": per_class,
        }

    result = summarize(records)
    result["by_label_count"] = {
        str(count): summarize([row for row in records if len(row["true_labels"]) == count])
        for count in sorted({len(row["true_labels"]) for row in records})
    }
    pairs: dict[str, list[Mapping[str, Any]]] = {}
    for row in records:
        pairs.setdefault(str(row.get("base_image_id", row.get("image_id"))), []).append(row)
    paired = [rows for rows in pairs.values() if len({row.get("prompt_id") for row in rows}) == 2]
    result["prompt_consistency"] = {
        "n_images": len(paired),
        "exact_prediction_agreement": sum(
            all(row["parse_success"] for row in rows)
            and set(rows[0]["predicted_labels"]) == set(rows[1]["predicted_labels"])
            for rows in paired
        )
        / len(paired)
        if paired
        else None,
    }
    return result


def perturbation_metrics(baseline: Tensor, changed: Tensor) -> dict[str, float]:
    left, right = baseline.float(), changed.float()
    delta = right - left
    p = left.log_softmax(dim=-1)
    q = right.log_softmax(dim=-1)
    return {
        "max_abs_logit_change": float(delta.abs().max()),
        "l2_logit_change": float(torch.linalg.vector_norm(delta)),
        "kl_baseline_to_changed": float((p.exp() * (p - q)).sum().clamp_min(0)),
    }


def calibrate_random_perturbation(
    selected: Tensor,
    direction: Tensor,
    target_norm: float,
    initial_scale: float,
    *,
    tolerance: float = 0.01,
) -> tuple[Tensor, dict[str, Any]]:
    """Match the actual quantized addition norm without another model forward."""
    if (
        not math.isfinite(target_norm)
        or target_norm < 0
        or not math.isfinite(initial_scale)
        or initial_scale <= 0
    ):
        raise ValueError("random calibration requires finite nonnegative target and positive scale")
    if (
        not 0 < tolerance < 1
        or not bool(torch.isfinite(direction).all())
        or not bool(direction.ne(0).any())
    ):
        raise ValueError(
            "random calibration requires a finite nonzero direction and valid tolerance"
        )
    vector = direction.to(device=selected.device, dtype=selected.dtype)
    best = selected
    best_scale = best_norm = 0.0
    best_error = target_norm
    evaluations = 0

    def evaluate(scale: float) -> float:
        nonlocal best, best_scale, best_norm, best_error, evaluations
        changed = selected + scale * vector
        actual = float((changed.float() - selected.float()).norm())
        error = abs(actual - target_norm)
        evaluations += 1
        if error < best_error:
            best, best_scale, best_norm, best_error = changed, scale, actual, error
        return actual

    if target_norm:
        lower, upper = 0.0, initial_scale
        actual = evaluate(upper)
        for _ in range(16):
            if actual >= target_norm or best_error <= tolerance * target_norm:
                break
            lower, upper = upper, upper * 2
            actual = evaluate(upper)
        for _ in range(32):
            if best_error <= tolerance * target_norm or not math.isfinite(actual):
                break
            midpoint = (lower + upper) / 2
            actual = evaluate(midpoint)
            if actual < target_norm:
                lower = midpoint
            else:
                upper = midpoint
    error_fraction = best_error / target_norm if target_norm else 0.0
    matched = error_fraction <= tolerance
    return best, {
        "nominal_requested_scale": initial_scale,
        "calibrated_requested_scale": best_scale,
        "target_positive_applied_norm": target_norm,
        "calibrated_applied_norm": best_norm,
        "norm_match_error_fraction": error_fraction,
        "norm_match_tolerance": tolerance,
        "norm_matched": matched,
        "usable_for_beyond_random_sensitivity": matched and target_norm > 0,
        "norm_match_failure_reason": (
            "positive perturbation rounded to zero"
            if target_norm == 0
            else None
            if matched
            else "quantized random direction could not attain tolerance"
        ),
        "calibration_tensor_evaluations": evaluations,
    }


def perturb_image(
    runtime: ExperimentRuntime,
    image: Image.Image,
    *,
    prompt_id: str = "closed_v1",
    layer: int | None = None,
    position: str = "pre_generation",
    strength: float = 0.01,
    strengths: Sequence[float] | None = None,
    concept_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure local sensitivity along a fixed coordinate versus norm-matched random control."""
    grid = list(strengths) if strengths is not None else [strength]
    if not grid or any(value <= 0 or not math.isfinite(value) for value in grid):
        raise ValueError("perturbation strength must be finite and positive")
    if len(set(grid)) != len(grid):
        raise ValueError("perturbation strength grid must not contain duplicates")
    prepared = runtime.prepare(image, prompt_id)
    layer = runtime.layers[-2] if layer is None else layer
    if not 0 <= layer < runtime.architecture.num_layers - 1:
        raise ValueError("perturbation layer must precede the final target")
    mask = torch.zeros_like(prepared.positions.image)
    if position not in ("final_user", "pre_generation"):
        raise ValueError("perturbations require one exact text position")
    index = int(getattr(prepared.positions, position)[0])
    mask[0, index] = True
    target_position = int(prepared.positions.pre_generation[0])
    baseline = inference_logits(runtime.model, prepared, device=runtime.device)[0, target_position]
    with scoped_decoder_residual_hooks(
        runtime.architecture.decoder_blocks, [ResidualHookSpec("observed", layer, mask)]
    ) as trace:
        observed = inference_logits(runtime.model, prepared, device=runtime.device)[
            0, target_position
        ]
    residual = trace.activations["observed"].float()
    width = residual.shape[-1]
    coordinate = torch.zeros(width, device=runtime.device, dtype=runtime.dtype)
    coordinate[0] = 1
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    random_direction = torch.randn(width, generator=generator).to(runtime.device)
    random_direction = (random_direction / random_direction.norm()).to(runtime.dtype)
    norm = float(residual.norm())
    controls: list[dict[str, Any]] = [
        {
            "condition": "baseline",
            **perturbation_metrics(baseline, baseline),
            "intervention_norm": 0.0,
        },
        {
            "condition": "no_op",
            **perturbation_metrics(baseline, observed),
            "intervention_norm": 0.0,
        },
    ]
    rows: list[dict[str, Any]] = []
    zero_measurement: dict[str, Any] | None = None
    for value in grid:
        amount = value * norm
        positive_norm = 0.0
        rows.extend({**control, "strength": value} for control in controls)
        for name, direction, scale in (
            ("zero_strength", coordinate, 0.0),
            ("positive", coordinate, amount),
            ("negative", coordinate, -amount),
            ("random", random_direction, amount),
        ):
            if name == "zero_strength" and zero_measurement is not None:
                rows.append({**zero_measurement, "strength": value, "reused_measurement": True})
                continue
            applied_norm: list[float] = []
            calibration: dict[str, Any] = {}

            def replace(
                selected: Tensor,
                amount: float = scale,
                vector: Tensor = direction,
                norms: list[float] = applied_norm,
                random_control: bool = name == "random",
                target_norm: float = positive_norm,
                calibration_record: dict[str, Any] = calibration,
            ) -> Tensor:
                if random_control:
                    changed, details = calibrate_random_perturbation(
                        selected, vector, target_norm, amount
                    )
                    calibration_record.update(details)
                else:
                    changed = selected + amount * vector
                norms.append(float((changed.float() - selected.float()).norm()))
                return changed

            with scoped_decoder_residual_hooks(
                runtime.architecture.decoder_blocks,
                [ResidualHookSpec(name, layer, mask, replace, capture=False)],
            ):
                changed = inference_logits(runtime.model, prepared, device=runtime.device)[
                    0, target_position
                ]
            row = {
                "condition": name,
                "strength": value,
                **perturbation_metrics(baseline, changed),
                "intervention_norm": float((scale * direction.float()).norm()),
                "actual_applied_intervention_norm": applied_norm[0],
                "actual_residual_norm_fraction": applied_norm[0] / norm if norm else 0.0,
                "requested_residual_norm_fraction": abs(scale) / norm if norm else 0.0,
            }
            if name == "positive":
                positive_norm = applied_norm[0]
            if calibration:
                row.update(calibration)
                row["intervention_norm"] = float(
                    (calibration["calibrated_requested_scale"] * direction.float()).norm()
                )
            if concept_spec is not None:
                row["concept_logit_changes"] = _concept_changes(changed - baseline, concept_spec)
            if name == "zero_strength":
                zero_measurement = dict(row)
            rows.append(row)
    parity = max(
        row["max_abs_logit_change"]
        for row in rows
        if row["condition"] in {"no_op", "zero_strength"}
    )
    if parity > 1e-3:
        raise ValueError(f"no-op/zero-strength parity {parity} exceeds 0.001")
    return {
        "layer": layer,
        "position": position,
        "source_position": index,
        "target_position": target_position,
        "residual_norm": norm,
        "coordinate": 0,
        "strength": grid[0] if len(grid) == 1 else None,
        "strength_grid": grid,
        "norm_matching_policy": "random BF16-applied norm calibrated to positive within 1%",
        "baseline_noop_zero_measured_once_per_image": True,
        "parity_atol": 1e-3,
        "evidence_scope": "fixed-coordinate sensitivity; no semantic steering claim",
        "concept_logit_change_rule": CONCEPT_LOGIT_CHANGE_RULE,
        "conditions": rows,
    }


def _concept_changes(delta: Tensor, spec: Mapping[str, Any]) -> dict[str, float]:
    groups = spec.get("concepts", {})
    result: dict[str, float] = {}
    if isinstance(groups, Mapping):
        groups = [{"class": key, **value} for key, value in groups.items()]
    for group in groups:
        token_ids = group.get("token_ids", [])
        if token_ids:
            result[str(group.get("class", group.get("label")))] = float(
                delta[token_ids].float().mean()
            )
    return result


def smoke_checks(runtime: ExperimentRuntime, image: Image.Image) -> dict[str, Any]:
    prepared = runtime.prepare(image, "closed_v1")
    blocks = runtime.architecture.decoder_blocks
    source_layer, target_layer = runtime.layers[-2:]
    mask = torch.zeros_like(prepared.positions.image)
    mask[0, int(prepared.positions.pre_generation[0])] = True
    baseline = inference_logits(runtime.model, prepared, device=runtime.device)
    with scoped_decoder_residual_hooks(
        blocks, [ResidualHookSpec("noop", source_layer, mask)]
    ) as trace:
        observed = inference_logits(runtime.model, prepared, device=runtime.device)
    parity = float((baseline - observed).abs().max())
    if parity > 1e-3:
        raise ValueError("smoke observer exceeded declared no-op parity tolerance")
    with (
        torch.enable_grad(),
        scoped_decoder_residual_hooks(
            blocks,
            [
                ResidualHookSpec("source", source_layer, mask),
                ResidualHookSpec("target", target_layer, mask),
            ],
            mode="gradient",
            gradient_root_layer=source_layer,
        ) as trace,
    ):
        gradient_logits(runtime.model, prepared, device=runtime.device)
        source = trace.activations["source"]
        target = trace.activations["target"]
        derivative = torch.autograd.grad(target[0, 0], source)[0]
        if not bool(torch.isfinite(derivative).all()) or not bool(derivative.ne(0).any()):
            raise ValueError("smoke activation backward has no finite nonzero derivative")
        coordinate = int(derivative.abs().argmax())
        analytic = float(derivative[0, coordinate])
    finite_values = []
    for sign in (1.0, -1.0):
        direction = torch.zeros(
            runtime.architecture.hidden_size, device=runtime.device, dtype=runtime.dtype
        )
        direction[coordinate] = sign * 0.5

        def replace(selected: Tensor, vector: Tensor = direction) -> Tensor:
            return selected + vector

        with scoped_decoder_residual_hooks(
            blocks,
            [
                ResidualHookSpec("source", source_layer, mask, replace, capture=False),
                ResidualHookSpec("target", target_layer, mask),
            ],
        ) as trace:
            inference_logits(runtime.model, prepared, device=runtime.device)
        finite_values.append(float(trace.activations["target"][0, 0]))
    finite = finite_values[0] - finite_values[1]
    if not math.isclose(analytic, finite, rel_tol=0.25, abs_tol=0.01):
        raise ValueError("smoke finite difference disagrees with activation gradient")
    tokenizer = cast(Any, runtime.processor).tokenizer
    from jlens.hf import from_hf  # type: ignore[import-untyped]
    from jlens.lens import JacobianLens  # type: ignore[import-untyped]

    wrapper = from_hf(runtime.model, tokenizer, compile=False, force_bos=False)
    vector = torch.randn(1, runtime.architecture.hidden_size)
    identity_lens = JacobianLens(
        {source_layer: torch.eye(runtime.architecture.hidden_size)},
        n_prompts=0,
        d_model=runtime.architecture.hidden_size,
    )
    transported = identity_lens.transport(vector, source_layer)
    identity_error = float((transported - vector).abs().max())
    ordinary = wrapper.unembed(vector)
    jacobian = wrapper.unembed(transported)
    return {
        "observer_noop_max_abs_error": parity,
        "backward_coordinate": coordinate,
        "autograd_derivative": analytic,
        "finite_difference": finite,
        "finite_difference_abs_error": abs(analytic - finite),
        "finite_difference_epsilon": 0.5,
        "finite_difference_rtol": 0.25,
        "finite_difference_atol": 0.01,
        "identity_transport_max_abs_error": identity_error,
        "identity_readout_max_abs_error": float((ordinary - jacobian).abs().max()),
        "identity_lens_is_only_plumbing_check": True,
        "hooks_remaining": sum(len(block._forward_hooks) for block in blocks),
    }


def _read_image(root: Path, record: Mapping[str, Any]) -> Image.Image:
    path = (root / str(record["relative_path"])).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("image path escapes the authorized dataset root or is missing")
    if sha256_file(path) != record["source_content_sha256"]:
        raise ValueError("image hash does not match the frozen local audit")
    with Image.open(path) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("only decoded PNG/JPEG inputs are supported")
        source.load()
        return source.convert("RGB")


def _save_compact(path: Path, compact: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(dict(compact), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _activation_name(condition: str, identity: str, prompt_id: str) -> str:
    return f"activations/{condition}-{identity.replace(':', '-')}-{prompt_id}.pt"


def _copy_capture(source: Path, destination: Path) -> str:
    """Reuse immutable exact-input bytes; the prediction cell owns its experimental context."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("cached activation destination already exists")
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}:
            raise
    temporary = destination.with_suffix(".copy.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return "copy"


def _input_fingerprint(record: Mapping[str, Any], prompt_id: str, condition: str) -> str:
    return stable_hash(
        {
            "image_sha256": record["source_content_sha256"] if condition != "blank" else None,
            "image_size": record["original_size"],
            "blank_rgb": [127, 127, 127] if condition == "blank" else None,
            "prompt": PROMPTS[prompt_id],
            "model_revision": REVISION,
            "processor_revision": REVISION,
            "decoding": DECODING,
        }
    )


def parse_strength_grid(value: str) -> list[float]:
    try:
        result = [float(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "strength grid must contain comma-separated numbers"
        ) from exc
    if any(not math.isfinite(item) or item <= 0 for item in result) or len(set(result)) != len(
        result
    ):
        raise argparse.ArgumentTypeError("strength grid must contain unique finite positive values")
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest_data = json.loads(args.manifest.read_text())
    cohort = json.loads(args.cohort.read_text()) if args.cohort else None
    limit = args.limit
    if limit is None and args.command == "benchmark":
        limit = 50
    records = select_records(manifest_data, args.subset, limit, cohort)
    if args.command == "smoke" and args.subset != "smoke":
        raise ValueError("correctness smoke must use the six-image engineering smoke subset")
    deadline = (
        datetime.fromisoformat(args.deadline.replace("Z", "+00:00")) if args.deadline else None
    )
    offset = deadline.utcoffset() if deadline else None
    if deadline and (offset is None or offset.total_seconds() != 0):
        raise ValueError("deadline must specify an explicit UTC timestamp")
    if deadline and datetime.now(UTC) >= deadline:
        raise ValueError("GPU deadline has already passed")
    root = args.dataset_root.resolve()
    args.artifact_root = args.artifact_root.expanduser().resolve()
    if any(
        parent.joinpath(".git").exists()
        for parent in (args.artifact_root, *args.artifact_root.parents)
    ):
        raise ValueError("private experiments must write outside a Git worktree")
    split = "validation" if args.subset == "validation" else "train"
    actual_split = load_cardd_split(root, cast(Literal["train", "validation"], split))
    if any(
        record["source_annotation_sha256"] != actual_split.annotation_sha256 for record in records
    ):
        raise ValueError("annotation hash does not match the frozen local audit")
    actual_by_id = {image.identity: image for image in actual_split.images}
    for record in records:
        actual = actual_by_id.get(record["identity"])
        if actual is None or (
            list(actual.labels) != record["labels"]
            or str(actual.relative_path) != record["relative_path"]
            or [actual.width, actual.height] != list(record["original_size"])
        ):
            raise ValueError("manifest image metadata disagrees with verified annotations")
    checkpoint = QwenCheckpoint(args.model_id, args.revision, args.revision)
    runtime = ExperimentRuntime(checkpoint, args.device)
    from .concepts import freeze_concepts

    concept_spec = freeze_concepts(
        cast(Any, runtime.processor).tokenizer, args.revision, processor_revision=args.revision
    )
    prompts = list(PROMPTS)[: args.prompts]
    config = {
        "stage": args.command,
        "subset": args.subset,
        "seed": SEED,
        "requested_images": len(records),
        "record_inventory_sha256": stable_hash([record["identity"] for record in records]),
        "prompts": {key: PROMPTS[key] for key in prompts},
        "decoding": DECODING,
        "label_free_prompts": LABEL_FREE_PROMPTS,
        "capture": args.capture,
        "hook_location": HOOK_LOCATION,
        "concept_spec_sha256": concept_spec["spec_sha256"],
        "deadline_utc": args.deadline,
        "perturbation_strength": args.strength,
        "perturbation_strength_grid": getattr(args, "strength_grid", None) or [args.strength],
        "position": args.position,
        "layer": args.layer,
    }
    now = datetime.now(UTC).isoformat()
    run_id = f"{args.command}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    manifest = RunManifest(
        SCHEMA_VERSION,
        run_id,
        (),
        "engineering_smoke" if args.command == "smoke" else "exploratory",
        now,
        now,
        ("python", "-m", "vlm_jspace.experiments", args.command),
        config,
        stable_hash(config),
        collect_code_provenance(Path(__file__).resolve().parents[2]),
        ResourceProvenance(
            args.model_id,
            args.revision,
            args.revision,
            args.revision,
            None,
            None,
            None,
            None,
            stable_hash(manifest_data),
            actual_split.annotation_sha256,
        ),
        ExecutionProvenance(
            SEED,
            str(runtime.dtype).removeprefix("torch."),
            f"pytorch-{torch.__version__}",
            str(runtime.device),
            tuple(runtime.layers[:-1]),
            runtime.layers[-1],
            POSITIONS,
        ),
        None,
        None,
        "running",
        None,
    )
    store = RunStore(args.artifact_root)
    run_dir = store.create(manifest)
    atomic_write_json(run_dir / "concept-spec.json", concept_spec)
    by_id = {record["identity"]: record for record in records}
    donors = shuffle_mapping(records) if args.command == "grounding" else {}
    conditions = ("original", "blank", "shuffled") if donors else ("original",)
    reused: dict[tuple[str, str], dict[str, Any]] = {}
    if args.reuse_run:
        for line in (args.reuse_run / "predictions.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("condition") == "original" and row.get("error") is None:
                reused[(row["image_id"], row["prompt_id"])] = row
    output: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    elapsed_started = time.perf_counter()
    stopped = False
    status: Literal["completed", "failed", "interrupted"] = "completed"
    diagnostic: str | None = None
    try:
        for condition in conditions:
            for base in records:
                displayed = by_id[donors[base["identity"]]] if condition == "shuffled" else base
                for prompt_id in prompts:
                    if deadline and datetime.now(UTC) >= deadline:
                        stopped = True
                        break
                    fingerprint = _input_fingerprint(displayed, prompt_id, condition)
                    cell_started = time.perf_counter()
                    cell: dict[str, Any] = {
                        "schema_version": 1,
                        "run_id": run_id,
                        "image_id": displayed["identity"],
                        "base_image_id": base["identity"],
                        "split": displayed["split"],
                        "true_labels": displayed["labels"] if condition != "blank" else [],
                        "replaced_true_labels": base["labels"],
                        "reference_labels": base["labels"],
                        "prompt_id": prompt_id,
                        "condition": condition,
                        "input_fingerprint": fingerprint,
                        "image_sha256": displayed["source_content_sha256"]
                        if condition != "blank"
                        else None,
                        "concept_spec_sha256": concept_spec["spec_sha256"],
                    }
                    image = _read_image(root, displayed)
                    try:
                        if condition == "blank":
                            transformed = blank_image(image)
                            image.close()
                            image = transformed
                        cached = reused.get((displayed["identity"], prompt_id))
                        if args.command == "perturb":
                            result = perturb_image(
                                runtime,
                                image,
                                prompt_id=prompt_id,
                                layer=args.layer,
                                position=args.position,
                                strength=args.strength,
                                strengths=getattr(args, "strength_grid", None),
                                concept_spec=concept_spec,
                            )
                            cell.update(result)
                            cell.update(
                                {
                                    "parse_success": False,
                                    "predicted_labels": [],
                                    "model_revision": REVISION,
                                    "exact_set_correct": False,
                                }
                            )
                        elif (
                            cached
                            and condition != "blank"
                            and cached.get("input_fingerprint") == fingerprint
                            and cached.get("prepared_input_sha256")
                            == prepared_input_hash(runtime.prepare(image, prompt_id))
                            and (
                                not args.capture
                                or (
                                    cached.get("activation_file")
                                    and cached.get("label_free_activation_file")
                                    and (cached.get("label_free_timings") or {}).get(
                                        "prepared_input_sha256"
                                    )
                                    == prepared_input_hash(
                                        runtime.prepare(image, f"label_free_{prompt_id[-2:]}")
                                    )
                                )
                            )
                        ):
                            cell.update(
                                {
                                    key: value
                                    for key, value in cached.items()
                                    if key
                                    not in {
                                        "run_id",
                                        "condition",
                                        "base_image_id",
                                        "true_labels",
                                        "replaced_true_labels",
                                        "reference_labels",
                                        "activation_file",
                                        "label_free_activation_file",
                                        "label_free_timings",
                                        "pipeline_seconds",
                                        "image_id",
                                        "concept_spec_sha256",
                                        "exact_set_correct",
                                    }
                                }
                            )
                            cell["reused_from_run_id"] = cached["run_id"]
                            cell["reused_computation"] = True
                            source_dir = args.reuse_run if cached["run_id"] != run_id else run_dir
                            if args.capture and cached.get("activation_file"):
                                original = (source_dir / cached["activation_file"]).resolve()
                                if not original.is_relative_to(source_dir.resolve()):
                                    raise ValueError(
                                        "cached activation path escapes its run directory"
                                    )
                                relative = _activation_name(condition, base["identity"], prompt_id)
                                destination = run_dir / relative
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                cell["activation_storage"] = _copy_capture(original, destination)
                                cell["activation_file"] = relative
                            if args.capture and cached.get("label_free_activation_file"):
                                original = (
                                    source_dir / cached["label_free_activation_file"]
                                ).resolve()
                                if not original.is_relative_to(source_dir.resolve()):
                                    raise ValueError("cached label-free capture escapes its run")
                                relative = _activation_name(
                                    condition, base["identity"], f"label_free_{prompt_id[-2:]}"
                                )
                                cell["label_free_activation_storage"] = _copy_capture(
                                    original, run_dir / relative
                                )
                                cell["label_free_activation_file"] = relative
                                cell["label_free_timings"] = cached.get("label_free_timings")
                        else:
                            result = runtime.assess_image(
                                image, prompt_id=prompt_id, capture=args.capture
                            )
                            compact = result.pop("compact_activations", None)
                            cell.update(result)
                            if compact is not None:
                                relative = _activation_name(condition, base["identity"], prompt_id)
                                compact.update(
                                    {
                                        key: cell[key]
                                        for key in (
                                            "image_id",
                                            "base_image_id",
                                            "prompt_id",
                                            "condition",
                                            "concept_spec_sha256",
                                            "input_fingerprint",
                                        )
                                    }
                                )
                                _save_compact(run_dir / relative, compact)
                                cell["activation_file"] = relative
                            if args.capture:
                                label_free_id = f"label_free_{prompt_id[-2:]}"
                                label_free, capture_times = runtime.capture_label_free(
                                    image, label_free_id
                                )
                                relative = _activation_name(
                                    condition, base["identity"], label_free_id
                                )
                                label_free.update(
                                    {
                                        key: cell[key]
                                        for key in (
                                            "image_id",
                                            "base_image_id",
                                            "condition",
                                            "concept_spec_sha256",
                                        )
                                    }
                                )
                                label_free["behavior_prompt_id"] = prompt_id
                                _save_compact(run_dir / relative, label_free)
                                cell["label_free_activation_file"] = relative
                                cell["label_free_timings"] = capture_times
                        if args.command != "perturb":
                            cell["exact_set_correct"] = bool(cell["parse_success"]) and set(
                                cell["predicted_labels"]
                            ) == set(cell["true_labels"])
                            if condition == "blank":
                                cell["unsupported_damage_claims"] = cell["predicted_labels"]
                                cell["abstained"] = (
                                    bool(cell["parse_success"]) and not cell["predicted_labels"]
                                )
                                cell["exact_set_correct"] = None
                            if condition == "shuffled":
                                cell["retained_replaced_labels"] = sorted(
                                    set(cell["predicted_labels"]).intersection(base["labels"])
                                )
                            if condition != "original":
                                original = reused.get((base["identity"], prompt_id))
                                cell["prediction_changed_from_original"] = (
                                    set(cell["predicted_labels"])
                                    != set(original["predicted_labels"])
                                    if original
                                    and cell["parse_success"]
                                    and original["parse_success"]
                                    else None
                                )
                            if condition == "original":
                                reused[(displayed["identity"], prompt_id)] = dict(cell)
                        if args.command == "smoke":
                            checks.append(
                                {"image_id": base["identity"], **smoke_checks(runtime, image)}
                            )
                            expected = runtime.prepare(image, prompt_id)
                            with compact_activation_capture(
                                runtime.architecture.decoder_blocks, runtime.layers, expected
                            ) as explicit:
                                inference_logits(runtime.model, expected, device=runtime.device)
                            compact = torch.load(
                                run_dir / cell["activation_file"], weights_only=True
                            )
                            error = float(
                                (
                                    compact["residuals"].float()
                                    - torch.stack(
                                        [explicit[layer] for layer in runtime.layers]
                                    ).float()
                                )
                                .abs()
                                .max()
                            )
                            checks[-1]["generation_prefill_capture_max_abs_error"] = error
                            if error > 0.001:
                                raise ValueError(
                                    "generation prefill capture differs from explicit forward"
                                )
                        if args.command == "benchmark":
                            cell["baseline_pipeline_seconds"] = time.perf_counter() - cell_started
                            uncaptured = runtime.assess_image(
                                image, prompt_id=prompt_id, capture=False
                            )
                            cell["without_capture_seconds"] = uncaptured["latency_seconds"]
                            cell["capture_overhead_seconds"] = (
                                (cell["latency_seconds"] - uncaptured["latency_seconds"])
                                if args.capture
                                else None
                            )
                    except torch.OutOfMemoryError:
                        cell.update(
                            {
                                "error": "gpu_out_of_memory",
                                "parse_success": False,
                                "predicted_labels": [],
                                "exact_set_correct": False,
                                "model_revision": REVISION,
                            }
                        )
                        stopped = True
                        if runtime.device.type == "cuda":
                            torch.cuda.empty_cache()
                    finally:
                        image.close()
                    cell["pipeline_seconds"] = time.perf_counter() - cell_started
                    output.append(cell)
                    with (run_dir / "predictions.jsonl").open("a") as stream:
                        stream.write(json.dumps(cell, allow_nan=False, sort_keys=True) + "\n")
                        stream.flush()
                    print(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "cells_completed": len(output),
                                "requested_images": len(records),
                                "condition": condition,
                                "image_id": base["identity"],
                            }
                        ),
                        flush=True,
                    )
                    if stopped:
                        break
                if stopped:
                    break
            if stopped:
                break
        if stopped:
            status = "interrupted"
            diagnostic = "deadline reached or GPU out of memory; partial cells preserved"
    except KeyboardInterrupt:
        status, diagnostic = "interrupted", "KeyboardInterrupt; partial cells preserved"
        raise
    except Exception as exc:
        status, diagnostic = "failed", f"{type(exc).__name__}: {redact_sensitive(str(exc))}"
        raise
    finally:
        metrics: dict[str, Any] = {
            "requested_images": len(records),
            "n_base_images": len({r["base_image_id"] for r in output}),
            "cells_completed": len(output),
            "execution_complete": status == "completed",
            "elapsed_seconds": time.perf_counter() - elapsed_started,
            "model_load_seconds": runtime.model_load_seconds,
            "model_revision": REVISION,
            "split": split,
            "concept_spec_sha256": concept_spec["spec_sha256"],
            "hooks_remaining": sum(
                len(block._forward_hooks) for block in runtime.architecture.decoder_blocks
            ),
        }
        for condition in conditions:
            rows = [row for row in output if row["condition"] == condition]
            if condition != "blank" and args.command != "perturb":
                metrics[condition] = multilabel_metrics(rows)
            elif condition == "blank":
                parsed_rows = [row for row in rows if row["parse_success"]]
                metrics[condition] = {
                    "n": len(rows),
                    "classification_accuracy_applicable": False,
                    "parse_failures": sum(not row["parse_success"] for row in rows),
                    "unsupported_claim_rate_lower_bound_all_cells": sum(
                        bool(row["predicted_labels"]) for row in rows
                    )
                    / len(rows)
                    if rows
                    else None,
                    "unsupported_claim_rate_parsed_only": sum(
                        bool(row["predicted_labels"]) for row in parsed_rows
                    )
                    / len(parsed_rows)
                    if parsed_rows
                    else None,
                    "parsed_only_denominator": len(parsed_rows),
                    "abstention_rate": sum(bool(row.get("abstained")) for row in rows) / len(rows)
                    if rows
                    else None,
                }
            if condition in ("blank", "shuffled"):
                comparable = [
                    row for row in rows if row.get("prediction_changed_from_original") is not None
                ]
                metrics[condition]["output_change_rate"] = (
                    sum(bool(row["prediction_changed_from_original"]) for row in comparable)
                    / len(comparable)
                    if comparable
                    else None
                )
                metrics[condition]["output_change_denominator"] = len(comparable)
        if checks:
            atomic_write_json(run_dir / "smoke-checks.json", checks)
        if args.command == "benchmark":
            seconds = [
                row["baseline_pipeline_seconds"] for row in output if "latency_seconds" in row
            ]
            average = sum(seconds) / len(seconds) if seconds else None
            metrics["throughput"] = {
                "n_representative_cells": len(seconds),
                "seconds_per_image": average,
                "images_per_minute": 60 / average if average else None,
                "estimated_810_seconds": 810 * average if average else None,
                "pipeline_includes_paired_uncaptured_benchmark": False,
                "mean_generation_seconds": sum(
                    row["timings"]["generation_seconds"] for row in output if "timings" in row
                )
                / len(seconds)
                if seconds
                else None,
                "mean_preprocessing_seconds": sum(
                    row["timings"]["preprocessing_seconds"] for row in output if "timings" in row
                )
                / len(seconds)
                if seconds
                else None,
                "mean_label_free_capture_seconds": sum(
                    row.get("label_free_timings", {}).get("latency_seconds", 0) for row in output
                )
                / len(seconds)
                if seconds
                else None,
                "buffer_fraction": 0.25,
                "batch_sizes": {
                    "1": "measured",
                    "2": "unsupported: one-image adapter",
                    "4": "unsupported: one-image adapter",
                    "8": "unsupported: one-image adapter",
                },
                "mean_capture_overhead_seconds": sum(
                    row["capture_overhead_seconds"]
                    for row in output
                    if row.get("capture_overhead_seconds") is not None
                )
                / len(seconds)
                if seconds and args.capture
                else None,
                "peak_vram_bytes": max(
                    (row.get("peak_vram_bytes") or 0 for row in output), default=0
                ),
            }
        store.write_metrics(run_id, metrics)
        store.finish(run_id, status, diagnostic=diagnostic)
    return {"run_id": run_id, "status": status, "metrics": metrics}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("baseline", "benchmark", "grounding", "perturb", "smoke")
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset", choices=tuple(SUBSETS), default="validation")
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--prompts", type=int, choices=(1, 2), default=1)
    parser.add_argument("--deadline")
    parser.add_argument("--capture", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse-run", type=Path)
    parser.add_argument("--layer", type=int)
    parser.add_argument(
        "--position", choices=("final_user", "pre_generation"), default="pre_generation"
    )
    parser.add_argument("--strength", type=float, default=0.01)
    parser.add_argument(
        "--strength-grid",
        type=parse_strength_grid,
        help="Comma-separated positive strengths, e.g. 0.0025,0.005,0.01,0.02",
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), allow_nan=False, sort_keys=True))
        return 0
    except (ValueError, OSError) as exc:
        print(f"error: {redact_sensitive(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
