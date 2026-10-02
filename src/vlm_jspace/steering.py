"""Bounded paired additive-steering experiment for the recorded demo."""

from __future__ import annotations

import math
import os
import resource
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from .artifacts import (
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    collect_code_provenance,
    redact_sensitive,
    stable_hash,
)
from .checkpoints import PINNED_QWEN_3B
from .data.cardd import CardDImage, DamageClass, load_cardd_split
from .models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from .models.qwen_vl import (
    PreparedQwenInput,
    QwenArchitecture,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)
from .steering_demo import (
    PROMPT,
    DemoConfig,
    DemoError,
    parse_canonical_label,
    select_target,
    summarize_records,
)

PROXY_WORDS: Mapping[DamageClass, str] = {
    "dent": " dent",
    "scratch": " scratch",
    "crack": " crack",
    "glass shatter": " shattered",
    "lamp broken": " broken",
    "tire flat": " flat",
}
HOOK_LOCATION = "zero-indexed post-decoder-block residual before the next block/final norm"


class SteeringError(DemoError):
    """Raised when a paired intervention is not mathematically usable."""


@dataclass
class AppliedAddition:
    """Add one fixed vector at one absolute token and measure every actual change."""

    position: int
    delta: Tensor
    actual_norms: list[float]

    def __call__(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[0] != 1:
            raise SteeringError("intervention requires one [1, sequence, hidden] residual")
        if self.position < 0 or self.position >= hidden.shape[1]:
            raise SteeringError("selected token position is outside the current residual")
        selected = hidden[:, self.position, :]
        delta = self.delta.to(device=selected.device, dtype=selected.dtype)
        if delta.shape != selected.shape or not bool(torch.isfinite(delta).all()):
            raise SteeringError("intervention delta must be finite and match the selected residual")
        changed = selected + delta
        actual = changed - selected
        norm = float(torch.linalg.vector_norm(actual.float()).item())
        if not math.isfinite(norm):
            raise SteeringError("actual intervention norm is nonfinite")
        self.actual_norms.append(norm)
        result = hidden.clone()
        result[:, self.position, :] = changed
        return result


def unit_direction(direction: Tensor) -> Tensor:
    if direction.ndim not in {1, 2} or (direction.ndim == 2 and direction.shape[0] != 1):
        raise SteeringError("direction must have shape [hidden] or [1, hidden]")
    value = direction.reshape(1, -1).float()
    if not bool(torch.isfinite(value).all()):
        raise SteeringError("direction must be finite")
    norm = torch.linalg.vector_norm(value)
    if not bool(torch.isfinite(norm)) or float(norm.item()) <= 0:
        raise SteeringError("direction must have nonzero finite norm")
    return cast(Tensor, value / norm)


def additive_delta(source: Tensor, direction: Tensor, strength: float) -> tuple[Tensor, float]:
    """Return a dtype-aware fixed delta and its actual L2 change at ``source``."""
    if not math.isfinite(strength) or strength < 0:
        raise SteeringError("strength must be finite and non-negative")
    source_row = _source_row(source)
    delta = (unit_direction(direction) * strength).to(source_row.dtype)
    actual_norm = _actual_norm(source_row, delta)
    if strength > 0 and actual_norm <= 0:
        raise SteeringError("additive change rounded to zero at the model dtype")
    return delta, actual_norm


def matched_random_delta(source: Tensor, target_norm: float, seed: int) -> tuple[Tensor, float]:
    """Create a seeded random delta matched to the targeted delta's actual L2 norm."""
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise SteeringError("target perturbation norm must be positive and finite")
    source_row = _source_row(source)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(source_row.shape, generator=generator, dtype=torch.float32)
    unit = unit_direction(direction)
    scale = target_norm
    delta = unit.to(source_row.dtype) * scale
    for _ in range(5):
        actual = _actual_norm(source_row, delta)
        if actual <= 0 or not math.isfinite(actual):
            raise SteeringError("random perturbation rounded to an invalid change")
        if math.isclose(actual, target_norm, rel_tol=0.01, abs_tol=1e-4):
            return delta, actual
        scale *= target_norm / actual
        delta = (unit * scale).to(source_row.dtype)
    actual = _actual_norm(source_row, delta)
    if not math.isclose(actual, target_norm, rel_tol=0.02, abs_tol=1e-4):
        raise SteeringError("could not match the random perturbation to the targeted actual norm")
    return delta, actual


def local_proxy_gradient_direction(
    model: nn.Module,
    architecture: QwenArchitecture,
    prepared: PreparedQwenInput,
    *,
    layer: int,
    source_position: int,
    score_position: int,
    proxy_token_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Differentiate one proxy-token logit at score_position from one source residual."""
    mask = torch.zeros_like(prepared.model_inputs["attention_mask"], dtype=torch.bool)
    mask[0, source_position] = True
    with (
        torch.enable_grad(),
        scoped_decoder_residual_hooks(
            architecture.decoder_blocks,
            [ResidualHookSpec("source", layer, mask)],
            mode="gradient",
            gradient_root_layer=layer,
        ) as trace,
    ):
        logits = gradient_logits(model, prepared, device=device)
        source = trace.activations["source"]
        if score_position < 0 or score_position >= logits.shape[1]:
            raise SteeringError("score position is outside model logits")
        gradient = torch.autograd.grad(logits[0, score_position, proxy_token_id], source)[0]
        if gradient.shape != source.shape:
            raise SteeringError("gradient shape does not match the selected activation")
        direction = unit_direction(gradient.detach().cpu())
        source_value = source.detach().cpu()
    return direction, source_value


def run_experiment(
    config: DemoConfig,
    *,
    limit: int | None = None,
    command: Sequence[str] = ("python", "-m", "vlm_jspace.steering_demo", "run"),
) -> str:
    """Run the fixed validation pilot and return its traceable run ID."""
    if config.device == "cuda" and not torch.cuda.is_available():
        raise SteeringError("CUDA is unavailable; use a CPU float32 config or replay mode")
    cardd_value = os.environ.get("CARDD_ROOT")
    if not cardd_value:
        raise SteeringError("set CARDD_ROOT to the authorized local CarDD copy")
    split = load_cardd_split(cardd_value, config.split)
    selected_ids = config.image_ids[:limit] if limit is not None else config.image_ids
    by_id = {image.image_id: image for image in split.images}
    missing = [image_id for image_id in selected_ids if image_id not in by_id]
    if missing:
        raise SteeringError(f"configured validation image IDs are missing: {missing}")
    selected = tuple(by_id[image_id] for image_id in selected_ids)
    public_config = config.public_dict()
    cast(dict[str, object], public_config["dataset"])["image_ids"] = list(selected_ids)
    run_id = f"demo-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    now = datetime.now(UTC).isoformat()
    manifest = RunManifest(
        schema_version=1,
        run_id=run_id,
        parent_run_ids=(),
        run_kind="exploratory",
        created_at_utc=now,
        updated_at_utc=now,
        command=tuple(redact_sensitive(part) for part in command),
        config=public_config,
        config_hash=stable_hash(public_config),
        code=collect_code_provenance(Path.cwd()),
        resources=ResourceProvenance(
            model_id=PINNED_QWEN_3B.model_id,
            model_revision=PINNED_QWEN_3B.model_revision,
            tokenizer_revision=PINNED_QWEN_3B.processor_revision,
            processor_revision=PINNED_QWEN_3B.processor_revision,
            lens_id=None,
            lens_hash=None,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=None,
            dataset_annotation_hash=split.annotation_sha256,
        ),
        execution=ExecutionProvenance(
            seed=config.run_seed,
            dtype=config.dtype,
            backend=f"pytorch-{torch.__version__}",
            device=config.device,
            source_layers=config.layers,
            target_layer=None,
            positions=(config.source_position, config.score_position),
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(config.artifact_root)
    records: list[dict[str, object]] = []
    started = time.perf_counter()
    with store.track(manifest):
        torch.manual_seed(config.run_seed)
        device = torch.device(config.device)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.run_seed)
            torch.cuda.reset_peak_memory_stats()
        feasibility = _cpu_preflight() if device.type == "cpu" else None
        if feasibility is not None and feasibility["feasible"] is not True:
            reason = str(feasibility["reason"])
            for sample_index, image_record in enumerate(selected):
                for record in _not_run_records(image_record, config, sample_index, reason):
                    _append_record(store, run_id, records, record, started, device)
            store.write_metrics(
                run_id,
                _runtime_metrics(
                    records,
                    started,
                    device,
                    execution_status="blocked_by_memory_preflight",
                    memory_feasibility=feasibility,
                ),
            )
            return run_id
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[config.dtype]
        processor = load_qwen_processor(
            PINNED_QWEN_3B,
            min_pixels=config.image_min_pixels,
            max_pixels=config.image_max_pixels,
        )
        model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
        architecture = inspect_qwen_architecture(model)
        invalid_layers = [layer for layer in config.layers if layer >= architecture.num_layers]
        if invalid_layers:
            raise SteeringError(
                f"layer(s) {invalid_layers} are invalid for "
                f"{architecture.num_layers} decoder blocks"
            )
        tokenizer = _member(processor, "tokenizer")

        def persist(record: dict[str, object]) -> None:
            _append_record(store, run_id, records, record, started, device)

        for sample_index, image_record in enumerate(selected):
            _run_image(
                model,
                processor,
                tokenizer,
                architecture,
                image_record,
                Path(cardd_value),
                config,
                sample_index,
                device,
                on_record=persist,
            )
        store.write_metrics(
            run_id,
            _runtime_metrics(
                records,
                started,
                device,
                execution_status="completed",
                memory_feasibility=feasibility,
            ),
        )
    return run_id


def cpu_memory_feasibility(
    checkpoint_bytes: int, physical_memory_bytes: int
) -> dict[str, int | bool]:
    """Conservatively bound a float32 load before allocating model memory."""
    if checkpoint_bytes <= 0 or physical_memory_bytes <= 0:
        raise SteeringError("memory feasibility inputs must be positive")
    estimated_model_bytes = checkpoint_bytes * 2
    # ponytail: fixed headroom is a laptop-safe ceiling; profile components if larger hosts need it.
    reserve_bytes = max(3 * 1024**3, physical_memory_bytes // 5)
    required_bytes = estimated_model_bytes + reserve_bytes
    return {
        "checkpoint_bytes": checkpoint_bytes,
        "estimated_float32_model_bytes": estimated_model_bytes,
        "reserve_bytes": reserve_bytes,
        "required_bytes": required_bytes,
        "physical_memory_bytes": physical_memory_bytes,
        "feasible": required_bytes <= physical_memory_bytes,
    }


def _cpu_preflight() -> dict[str, object]:
    checkpoint_bytes = _cached_qwen_checkpoint_bytes()
    physical_memory_bytes = _physical_memory_bytes()
    if checkpoint_bytes is None or physical_memory_bytes is None:
        return {
            "feasible": False,
            "checkpoint_bytes": checkpoint_bytes,
            "physical_memory_bytes": physical_memory_bytes,
            "reason": "could not verify cached checkpoint size and physical memory safely",
        }
    result: dict[str, object] = dict(
        cpu_memory_feasibility(checkpoint_bytes, physical_memory_bytes)
    )
    result["reason"] = (
        "estimated float32 model plus required headroom exceeds physical memory"
        if result["feasible"] is False
        else "estimated float32 model plus required headroom fits physical memory"
    )
    return result


def _cached_qwen_checkpoint_bytes() -> int | None:
    cache_root = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub",
        )
    )
    snapshot = (
        cache_root
        / f"models--{PINNED_QWEN_3B.model_id.replace('/', '--')}"
        / "snapshots"
        / PINNED_QWEN_3B.model_revision
    )
    shards = tuple(snapshot.glob("*.safetensors"))
    return sum(path.stat().st_size for path in shards) if shards else None


def _physical_memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, TypeError, ValueError):
        return None


def _peak_process_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _runtime_metrics(
    records: Sequence[Mapping[str, object]],
    started: float,
    device: torch.device,
    *,
    execution_status: str,
    memory_feasibility: Mapping[str, object] | None = None,
) -> dict[str, object]:
    is_cuda = device.type == "cuda"
    return {
        "summary": summarize_records(records),
        "execution_status": execution_status,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_process_rss_bytes": _peak_process_rss_bytes(),
        "mps_available": torch.backends.mps.is_available(),
        "memory_feasibility": dict(memory_feasibility) if memory_feasibility else None,
        "cuda_device_name": torch.cuda.get_device_name(device) if is_cuda else None,
        "cuda_peak_memory_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if is_cuda else None
        ),
        "cuda_peak_memory_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if is_cuda else None
        ),
    }


def _append_record(
    store: RunStore,
    run_id: str,
    records: list[dict[str, object]],
    record: dict[str, object],
    started: float,
    device: torch.device,
) -> None:
    records.append(record)
    store.write_jsonl(run_id, "predictions", records)
    store.write_metrics(
        run_id,
        _runtime_metrics(records, started, device, execution_status="running"),
    )


def _base_record(
    image_record: CardDImage,
    config: DemoConfig,
    target: DamageClass,
    target_presence: str,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "image_identity": image_record.identity,
        "image_relative_path": image_record.relative_path.as_posix(),
        "dataset_split": image_record.split,
        "annotated_labels": list(image_record.labels),
        "original_image_size": [image_record.width, image_record.height],
        "target_label": target,
        "target_presence": target_presence,
        "prompt": PROMPT,
        "prediction_protocol": "single-label forced choice",
        "direction_type": "local gradient of one proxy token; not a fitted J-Lens",
        "hook_location": HOOK_LOCATION,
        "source_position_name": config.source_position,
        "score_position_name": config.score_position,
        "strength_l2": config.strength,
    }


def _not_run_records(
    image_record: CardDImage, config: DemoConfig, sample_index: int, reason: str
) -> list[dict[str, object]]:
    target, presence = select_target(image_record.labels, sample_index)
    base = _base_record(image_record, config, target, presence)
    specs: list[tuple[str, int | None, int | None]] = [("baseline", None, None)]
    for layer in config.layers:
        specs.extend(
            [("no_op", layer, None), ("targeted", layer, None)],
        )
        specs.extend(("random", layer, seed) for seed in config.random_seeds)
    return [
        {**base, **_not_run_condition(condition, layer, seed, reason)}
        for condition, layer, seed in specs
    ]


def _run_image(
    model: nn.Module,
    processor: object,
    tokenizer: object,
    architecture: QwenArchitecture,
    image_record: CardDImage,
    cardd_root: Path,
    config: DemoConfig,
    sample_index: int,
    device: torch.device,
    on_record: Callable[[dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    target, target_presence = select_target(image_record.labels, sample_index)
    base = _base_record(image_record, config, target, target_presence)
    records: list[dict[str, object]] = []

    def emit(record: dict[str, object]) -> None:
        records.append(record)
        if on_record is not None:
            on_record(record)

    try:
        with Image.open(cardd_root / image_record.relative_path) as opened:
            image = opened.convert("RGB")
        prepared = prepare_qwen_input(processor, cast(Any, model).config, PROMPT, image=image)
        scoring = prepare_qwen_input(
            processor, cast(Any, model).config, PROMPT, image=image, teacher_response=target
        )
        source_position = _position(prepared, config.source_position)
        score_position = _position(prepared, config.score_position)
        if source_position != _position(scoring, config.source_position):
            raise SteeringError("source position changed between generation and scoring templates")
        metadata = {
            **base,
            "original_image_size": [image_record.width, image_record.height],
            "processor_image_grid_thw": _optional_tensor_list(
                prepared.model_inputs.get("image_grid_thw")
            ),
            "processor_pixel_values_shape": _optional_tensor_shape(
                prepared.model_inputs.get("pixel_values")
            ),
            "language_image_token_count": int(prepared.positions.image.sum().item()),
            "source_position_index": source_position,
            "score_position_index": score_position,
            "source_token_id": _token_id(prepared, source_position),
            "source_token_text": _decode_token(tokenizer, _token_id(prepared, source_position)),
            "score_token_id": _token_id(prepared, score_position),
            "score_token_text": _decode_token(tokenizer, _token_id(prepared, score_position)),
            "target_proxy": PROXY_WORDS[target],
        }
        baseline = _condition_record(
            model,
            processor,
            architecture,
            prepared,
            scoring,
            tokenizer,
            config,
            metadata,
            condition="baseline",
            layer=None,
            source_position=source_position,
            delta=None,
            random_seed=None,
            device=device,
        )
    except Exception as exc:
        emit({**base, **_failed_condition("baseline", None, None, exc)})
        for layer in config.layers:
            emit({**base, **_failed_condition("no_op", layer, None, exc)})
            emit({**base, **_failed_condition("targeted", layer, None, exc)})
            for seed in config.random_seeds:
                emit({**base, **_failed_condition("random", layer, seed, exc)})
        return records

    emit(baseline)
    if baseline["error"] is not None:
        error = SteeringError(str(baseline["error"]))
        for layer in config.layers:
            emit({**metadata, **_failed_condition("no_op", layer, None, error)})
            emit({**metadata, **_failed_condition("targeted", layer, None, error)})
            for seed in config.random_seeds:
                emit({**metadata, **_failed_condition("random", layer, seed, error)})
        return records
    baseline_label = baseline["parsed_label"]
    for layer in config.layers:
        no_op = _condition_record(
            model,
            processor,
            architecture,
            prepared,
            scoring,
            tokenizer,
            config,
            metadata,
            condition="no_op",
            layer=layer,
            source_position=source_position,
            delta=torch.zeros(1, architecture.hidden_size),
            random_seed=None,
            device=device,
            baseline_label=baseline_label,
        )
        emit(no_op)
        if not _noop_matches(baseline, no_op):
            error = SteeringError(
                "no-op did not exactly reproduce baseline tokens and target score"
            )
            emit({**metadata, **_failed_condition("targeted", layer, None, error)})
            for seed in config.random_seeds:
                emit({**metadata, **_failed_condition("random", layer, seed, error)})
            continue
        try:
            proxy_token_id = _single_token_id(tokenizer, PROXY_WORDS[target])
            direction, source = local_proxy_gradient_direction(
                model,
                architecture,
                prepared,
                layer=layer,
                source_position=source_position,
                score_position=score_position,
                proxy_token_id=proxy_token_id,
                device=device,
            )
            target_delta, expected_target_norm = additive_delta(source, direction, config.strength)
            targeted = _condition_record(
                model,
                processor,
                architecture,
                prepared,
                scoring,
                tokenizer,
                config,
                metadata,
                condition="targeted",
                layer=layer,
                source_position=source_position,
                delta=target_delta,
                random_seed=None,
                device=device,
                baseline_label=baseline_label,
            )
            emit(targeted)
            if targeted["error"] is not None:
                raise SteeringError(str(targeted["error"]))
            applied_target_norm = targeted["actual_delta_l2"]
            if not isinstance(applied_target_norm, float) or applied_target_norm <= 0:
                raise SteeringError("targeted intervention did not record a positive actual norm")
            if not math.isclose(
                applied_target_norm, expected_target_norm, rel_tol=0.01, abs_tol=1e-4
            ):
                raise SteeringError("targeted actual norm changed from its precomputed value")
            for seed in config.random_seeds:
                random_delta, matched_norm = matched_random_delta(source, applied_target_norm, seed)
                random_record = _condition_record(
                    model,
                    processor,
                    architecture,
                    prepared,
                    scoring,
                    tokenizer,
                    config,
                    metadata,
                    condition="random",
                    layer=layer,
                    source_position=source_position,
                    delta=random_delta,
                    random_seed=seed,
                    device=device,
                    baseline_label=baseline_label,
                )
                random_record["matched_target_delta_l2"] = applied_target_norm
                random_record["precomputed_random_delta_l2"] = matched_norm
                emit(random_record)
        except Exception as exc:
            if not any(
                record.get("condition") == "targeted" and record.get("layer") == layer
                for record in records
            ):
                emit({**metadata, **_failed_condition("targeted", layer, None, exc)})
            existing_seeds = {
                record.get("random_seed")
                for record in records
                if record.get("condition") == "random" and record.get("layer") == layer
            }
            for seed in config.random_seeds:
                if seed not in existing_seeds:
                    emit({**metadata, **_failed_condition("random", layer, seed, exc)})
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return records


def _condition_record(
    model: nn.Module,
    processor: object,
    architecture: QwenArchitecture,
    prepared: PreparedQwenInput,
    scoring: PreparedQwenInput,
    tokenizer: object,
    config: DemoConfig,
    metadata: Mapping[str, object],
    *,
    condition: str,
    layer: int | None,
    source_position: int,
    delta: Tensor | None,
    random_seed: int | None,
    device: torch.device,
    baseline_label: object = None,
) -> dict[str, object]:
    started = time.perf_counter()
    tracker = AppliedAddition(source_position, delta, []) if delta is not None else None
    try:
        context = (
            scoped_decoder_residual_hooks(
                architecture.decoder_blocks,
                [
                    ResidualHookSpec(
                        condition,
                        cast(int, layer),
                        replacement=cast(Callable[[Tensor], Tensor], tracker),
                        capture=False,
                    )
                ],
            )
            if tracker is not None
            else nullcontext()
        )
        with context:
            generated_ids, generation_seconds = _generate(
                model, prepared, config.max_new_tokens, device
            )
            log_likelihood, score_seconds, target_token_count = _continuation_log_likelihood(
                model, scoring, device
            )
        raw_response = _decode_generated(tokenizer, generated_ids)
        parsed = parse_canonical_label(raw_response)
        target = metadata["target_label"]
        actual_norms = tracker.actual_norms if tracker is not None else [0.0]
        if tracker is not None and not actual_norms:
            raise SteeringError("intervention hook was never applied")
        return {
            **metadata,
            "status": "completed",
            "condition": condition,
            "layer": layer,
            "random_seed": random_seed,
            "generated_token_ids": generated_ids,
            "raw_response": raw_response,
            "parsed_label": parsed,
            "output_valid": parsed is not None,
            "target_hit": parsed == target,
            "prediction_changed": (
                None if baseline_label is None or parsed is None else parsed != baseline_label
            ),
            "non_target_prediction_changed": (
                None
                if baseline_label is None or parsed is None
                else parsed != baseline_label and parsed != target
            ),
            "target_continuation_log_likelihood": log_likelihood,
            "target_continuation_token_count": target_token_count,
            "actual_delta_l2": actual_norms[0],
            "actual_delta_l2_min": min(actual_norms),
            "actual_delta_l2_max": max(actual_norms),
            "intervention_applications": len(actual_norms),
            "generation_seconds": generation_seconds,
            "score_seconds": score_seconds,
            "total_seconds": time.perf_counter() - started,
            "error": None,
        }
    except Exception as exc:
        return {**metadata, **_failed_condition(condition, layer, random_seed, exc)}


def _generate(
    model: nn.Module, prepared: PreparedQwenInput, max_new_tokens: int, device: torch.device
) -> tuple[list[int], float]:
    inputs = prepared.on(device)
    started = time.perf_counter()
    with torch.no_grad():
        generated = cast(
            Tensor,
            cast(Any, model).generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                use_cache=False,
                max_new_tokens=max_new_tokens,
            ),
        )
    _synchronize(device)
    elapsed = time.perf_counter() - started
    if generated.ndim != 2 or generated.shape[0] != 1:
        raise SteeringError("generation must return one token sequence")
    input_length = inputs["input_ids"].shape[1]
    return cast(list[int], generated[0, input_length:].detach().cpu().tolist()), elapsed


def _continuation_log_likelihood(
    model: nn.Module, scoring: PreparedQwenInput, device: torch.device
) -> tuple[float, float, int]:
    inputs = scoring.on(device)
    response_positions = scoring.positions.response[0].nonzero(as_tuple=True)[0].to(device)
    if response_positions.numel() == 0 or bool(response_positions.eq(0).any()):
        raise SteeringError("target continuation must contain scoreable response tokens")
    started = time.perf_counter()
    with torch.no_grad():
        output = cast(Any, model)(**inputs, use_cache=False, return_dict=True)
        logits = cast(Tensor, output.logits)
        token_ids = inputs["input_ids"][0, response_positions]
        predictors = logits[0, response_positions - 1].float()
        value = F.log_softmax(predictors, dim=-1).gather(1, token_ids.unsqueeze(1)).sum()
    _synchronize(device)
    return float(value.item()), time.perf_counter() - started, int(response_positions.numel())


def _noop_matches(baseline: Mapping[str, object], no_op: Mapping[str, object]) -> bool:
    baseline_score = baseline.get("target_continuation_log_likelihood")
    no_op_score = no_op.get("target_continuation_log_likelihood")
    return (
        no_op.get("error") is None
        and no_op.get("generated_token_ids") == baseline.get("generated_token_ids")
        and isinstance(baseline_score, float)
        and isinstance(no_op_score, float)
        and math.isclose(baseline_score, no_op_score, rel_tol=0, abs_tol=1e-6)
        and no_op.get("actual_delta_l2") == 0.0
    )


def _failed_condition(
    condition: str, layer: int | None, random_seed: int | None, exc: Exception
) -> dict[str, object]:
    return {
        "status": "failed",
        "condition": condition,
        "layer": layer,
        "random_seed": random_seed,
        "generated_token_ids": [],
        "raw_response": None,
        "parsed_label": None,
        "output_valid": False,
        "target_hit": False,
        "prediction_changed": None,
        "non_target_prediction_changed": None,
        "target_continuation_log_likelihood": None,
        "target_continuation_token_count": None,
        "actual_delta_l2": None,
        "actual_delta_l2_min": None,
        "actual_delta_l2_max": None,
        "intervention_applications": 0,
        "generation_seconds": None,
        "score_seconds": None,
        "total_seconds": None,
        "error": redact_sensitive(f"{type(exc).__name__}: {exc}"),
    }


def _not_run_condition(
    condition: str, layer: int | None, random_seed: int | None, reason: str
) -> dict[str, object]:
    record = _failed_condition(condition, layer, random_seed, SteeringError(reason))
    record.update({"status": "not_run", "reason": reason})
    return record


def _single_token_id(tokenizer: object, proxy: str) -> int:
    values = cast(Any, tokenizer).encode(proxy, add_special_tokens=False)
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], int):
        raise SteeringError(f"proxy {proxy!r} must encode to exactly one token")
    return values[0]


def _position(prepared: PreparedQwenInput, name: str) -> int:
    value = getattr(prepared.positions, name, None)
    if not isinstance(value, Tensor) or value.numel() != 1:
        raise SteeringError(f"position {name!r} must resolve to one token")
    return int(value.item())


def _token_id(prepared: PreparedQwenInput, position: int) -> int:
    return int(prepared.model_inputs["input_ids"][0, position].item())


def _decode_token(tokenizer: object, token_id: int) -> str:
    return str(cast(Any, tokenizer).decode([token_id], skip_special_tokens=False))


def _decode_generated(tokenizer: object, token_ids: Sequence[int]) -> str:
    return str(cast(Any, tokenizer).decode(token_ids, skip_special_tokens=True)).strip()


def _optional_tensor_list(value: object) -> object:
    return value.detach().cpu().tolist() if isinstance(value, Tensor) else None


def _optional_tensor_shape(value: object) -> object:
    return list(value.shape) if isinstance(value, Tensor) else None


def _source_row(source: Tensor) -> Tensor:
    value = source.detach().cpu()
    if value.ndim not in {1, 2} or (value.ndim == 2 and value.shape[0] != 1):
        raise SteeringError("source activation must have shape [hidden] or [1, hidden]")
    value = value.reshape(1, -1)
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise SteeringError("source activation must be finite and floating point")
    return value


def _actual_norm(source: Tensor, delta: Tensor) -> float:
    if delta.shape != source.shape:
        raise SteeringError("delta shape must match source activation")
    return float(torch.linalg.vector_norm(((source + delta) - source).float()).item())


def _member(value: object, name: str) -> object:
    try:
        return getattr(value, name)
    except AttributeError as exc:
        raise SteeringError(f"missing required member {name!r}") from exc


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
