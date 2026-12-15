#!/usr/bin/env python3
"""Run opt-in engineering checks against one pinned Qwen2.5-VL checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import resource
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from transformers import AutoConfig

from vlm_jspace.artifacts import (
    SCHEMA_VERSION,
    ExecutionProvenance,
    ResourceProvenance,
    RunManifest,
    RunStore,
    collect_code_provenance,
    stable_hash,
)
from vlm_jspace.models import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenCheckpoint,
    ResidualHookSpec,
    gradient_logits,
    inference_logits,
    inspect_qwen_architecture,
    prepare_qwen_input,
    scoped_decoder_residual_hooks,
)
from vlm_jspace.models.qwen_vl import load_qwen_model, load_qwen_processor

ROOT = Path(__file__).resolve().parents[1]
PARITY_ATOL = 1e-3
PERTURBATION = 0.25
FINITE_DIFFERENCE_EPSILON = 0.5
FINITE_DIFFERENCE_RTOL = 0.25
FINITE_DIFFERENCE_ATOL = 0.01
REVISION = re.compile(r"[0-9a-f]{40}\Z")


def _authored_images() -> list[tuple[str, Image.Image]]:
    """Create two deterministic project-authored local inputs with different geometry."""
    square = Image.new("RGB", (112, 112), "#d8e5ef")
    square_draw = ImageDraw.Draw(square)
    square_draw.rectangle((18, 34, 94, 78), fill="#55768c")
    square_draw.line((40, 42, 72, 67), fill="#b84444", width=5)
    wide = Image.new("RGB", (168, 84), "#eadfd1")
    wide_draw = ImageDraw.Draw(wide)
    wide_draw.rounded_rectangle((20, 20, 148, 67), radius=12, fill="#746b66")
    wide_draw.ellipse((105, 31, 128, 54), fill="#bd4e42")
    return [("project-authored-square", square), ("project-authored-wide", wide)]


def _image_identity(name: str, image: Image.Image) -> dict[str, object]:
    digest = hashlib.sha256()
    digest.update(image.mode.encode())
    digest.update(str(image.size).encode())
    digest.update(image.tobytes())
    return {
        "id": name,
        "origin": "project-authored deterministic engineering fixture",
        "license": "project Apache-2.0",
        "content_sha256": digest.hexdigest(),
        "original_width": image.width,
        "original_height": image.height,
    }


def _single_position_mask(shape: torch.Size, position: int) -> Tensor:
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[0, position] = True
    return mask


def _max_abs(left: Tensor, right: Tensor) -> float:
    if left.shape != right.shape:
        raise RuntimeError(f"logit shape mismatch: {tuple(left.shape)} != {tuple(right.shape)}")
    return float((left - right).abs().max().float().cpu())


def _perturb_coordinate(coordinate: int, amount: float) -> Callable[[Tensor], Tensor]:
    def replace(selected: Tensor) -> Tensor:
        basis = torch.nn.functional.one_hot(
            torch.tensor(coordinate, device=selected.device), selected.shape[-1]
        ).to(selected.dtype)
        return selected + amount * basis

    return replace


def _forward_with_hook(
    model: torch.nn.Module,
    prepared: PreparedQwenInput,
    blocks: tuple[torch.nn.Module, ...],
    spec: ResidualHookSpec,
    device: torch.device,
) -> tuple[Tensor, int]:
    with scoped_decoder_residual_hooks(blocks, [spec]) as trace:
        logits = inference_logits(model, prepared, device=device)
        captured_count = int(trace.activations[spec.name].shape[0]) if spec.capture else 0
    if any(block._forward_hooks for block in blocks):
        raise RuntimeError("decoder hooks remained installed after forward")
    return logits, captured_count


def _parity_and_perturbation(
    model: torch.nn.Module,
    prepared: PreparedQwenInput,
    blocks: tuple[torch.nn.Module, ...],
    source_layer: int,
    source_mask: Tensor,
    device: torch.device,
) -> tuple[dict[str, object], Tensor]:
    baseline = inference_logits(model, prepared, device=device)
    observed, captured_count = _forward_with_hook(
        model,
        prepared,
        blocks,
        ResidualHookSpec("observer", source_layer, source_mask),
        device,
    )
    zero, _ = _forward_with_hook(
        model,
        prepared,
        blocks,
        ResidualHookSpec(
            "zero-intervention",
            source_layer,
            source_mask,
            replacement=lambda selected: selected + 0,
        ),
        device,
    )
    observer_error = _max_abs(baseline, observed)
    zero_error = _max_abs(baseline, zero)
    if max(observer_error, zero_error) > PARITY_ATOL:
        raise RuntimeError(
            f"no-op parity exceeded {PARITY_ATOL}: observer={observer_error}, zero={zero_error}"
        )
    return {
        "observer_logits_max_abs_error": observer_error,
        "zero_intervention_logits_max_abs_error": zero_error,
        "captured_residual_count": captured_count,
    }, baseline


def _gradient_check(
    model: torch.nn.Module,
    prepared: PreparedQwenInput,
    blocks: tuple[torch.nn.Module, ...],
    source_layer: int,
    target_layer: int,
    source_position: int,
    logit_target_position: int,
    target_token_id: int,
    baseline: Tensor,
    device: torch.device,
) -> dict[str, object]:
    sequence_shape = prepared.positions.image.shape
    source_mask = _single_position_mask(sequence_shape, source_position)
    gradient_target_position = source_position
    target_mask = _single_position_mask(sequence_shape, gradient_target_position)
    with (
        torch.enable_grad(),
        scoped_decoder_residual_hooks(
            blocks,
            [
                ResidualHookSpec("gradient-source", source_layer, source_mask),
                ResidualHookSpec("gradient-target", target_layer, target_mask),
            ],
            mode="gradient",
            gradient_root_layer=source_layer,
        ) as trace,
    ):
        logits = gradient_logits(model, prepared, device=device)
        source = trace.activations["gradient-source"]
        target = trace.activations["gradient-target"]
        if source.shape != (1, source.shape[-1]) or target.shape != (1, target.shape[-1]):
            raise RuntimeError("gradient masks must each select exactly one residual vector")
        if not logits.requires_grad:
            raise RuntimeError("gradient forward did not preserve a downstream logit graph")
        gradient_target_coordinate = 0
        scalar = target[0, gradient_target_coordinate]
        gradient = torch.autograd.grad(scalar, source)[0][0]
        coordinate = int(gradient.abs().argmax().item())
        autograd_value = float(gradient[coordinate].float().cpu())
        if not torch.isfinite(gradient).all() or autograd_value == 0:
            raise RuntimeError("selected source has no finite nonzero downstream gradient")

    finite_values: list[float] = []
    for sign in (1.0, -1.0):
        with scoped_decoder_residual_hooks(
            blocks,
            [
                ResidualHookSpec(
                    f"finite-source-{sign:+g}",
                    source_layer,
                    source_mask,
                    replacement=_perturb_coordinate(coordinate, sign * FINITE_DIFFERENCE_EPSILON),
                    capture=False,
                ),
                ResidualHookSpec("finite-target", target_layer, target_mask),
            ],
        ) as trace:
            inference_logits(model, prepared, device=device)
            finite_values.append(
                float(trace.activations["finite-target"][0, gradient_target_coordinate])
            )
    finite_difference = (finite_values[0] - finite_values[1]) / (2 * FINITE_DIFFERENCE_EPSILON)
    if not torch.isclose(
        torch.tensor(finite_difference),
        torch.tensor(autograd_value),
        rtol=FINITE_DIFFERENCE_RTOL,
        atol=FINITE_DIFFERENCE_ATOL,
    ):
        raise RuntimeError(
            f"finite difference {finite_difference} disagrees with autograd {autograd_value}"
        )

    perturbed, _ = _forward_with_hook(
        model,
        prepared,
        blocks,
        ResidualHookSpec(
            "nonzero-intervention",
            source_layer,
            source_mask,
            replacement=_perturb_coordinate(coordinate, PERTURBATION),
            capture=False,
        ),
        device,
    )
    changed = _max_abs(baseline, perturbed)
    if changed == 0 or not torch.isfinite(perturbed).all():
        raise RuntimeError("nonzero residual perturbation did not change finite downstream logits")
    return {
        "source_position": source_position,
        "gradient_target_position": gradient_target_position,
        "gradient_target_coordinate": gradient_target_coordinate,
        "logit_target_position": logit_target_position,
        "target_token_id": target_token_id,
        "selected_source_coordinate": coordinate,
        "autograd_derivative": autograd_value,
        "central_finite_difference": finite_difference,
        "finite_difference_abs_error": abs(finite_difference - autograd_value),
        "perturbation_norm": PERTURBATION,
        "perturbed_logits_max_abs_change": changed,
    }


def _peak_process_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def run(
    checkpoint: QwenCheckpoint,
    artifact_root: Path,
    device: torch.device,
    *,
    source_layer: int | None,
    target_layer: int | None,
) -> RunManifest:
    if not REVISION.fullmatch(checkpoint.model_revision) or not REVISION.fullmatch(
        checkpoint.processor_revision
    ):
        raise ValueError("model and processor revisions must be immutable 40-character Git SHAs")
    started = time.perf_counter()
    config_loader = cast(Any, AutoConfig.from_pretrained)
    config = config_loader(checkpoint.model_id, revision=checkpoint.model_revision)
    num_layers = int(config.text_config.num_hidden_layers)
    source_layer = num_layers - 2 if source_layer is None else source_layer
    target_layer = num_layers - 1 if target_layer is None else target_layer
    images = _authored_images()
    identities = [_image_identity(name, image) for name, image in images]
    dtype = torch.bfloat16
    run_config = {
        "evidence_scope": "engineering integration; no scientific J-Space claim",
        "model": {
            "id": checkpoint.model_id,
            "revision": checkpoint.model_revision,
            "processor_revision": checkpoint.processor_revision,
            "checkpoint_license": (
                "Apache-2.0"
                if checkpoint.model_id == "Qwen/Qwen2.5-VL-7B-Instruct"
                else "Qwen Research License; non-commercial research only"
            ),
        },
        "execution": {
            "device": str(device),
            "dtype": str(dtype).removeprefix("torch."),
            "source_layer": source_layer,
            "target_layer": target_layer,
            "use_cache": False,
            "parity_atol": PARITY_ATOL,
            "perturbation": PERTURBATION,
            "finite_difference_epsilon": FINITE_DIFFERENCE_EPSILON,
            "finite_difference_rtol": FINITE_DIFFERENCE_RTOL,
            "finite_difference_atol": FINITE_DIFFERENCE_ATOL,
        },
        "images": identities,
    }
    created_at = datetime.now(UTC).isoformat()
    manifest = RunManifest(
        schema_version=SCHEMA_VERSION,
        run_id=f"qwen-adapter-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}",
        parent_run_ids=(),
        run_kind="engineering_smoke",
        created_at_utc=created_at,
        updated_at_utc=created_at,
        command=(
            "venv/bin/python",
            "scripts/verify_qwen_adapter.py",
            "--model-id",
            checkpoint.model_id,
            "--model-revision",
            checkpoint.model_revision,
            "--processor-revision",
            checkpoint.processor_revision,
            "--device",
            str(device),
            "--source-layer",
            str(source_layer),
            "--target-layer",
            str(target_layer),
        ),
        config=run_config,
        config_hash=stable_hash(run_config),
        code=collect_code_provenance(ROOT),
        resources=ResourceProvenance(
            model_id=checkpoint.model_id,
            model_revision=checkpoint.model_revision,
            tokenizer_revision=checkpoint.processor_revision,
            processor_revision=checkpoint.processor_revision,
            lens_id=None,
            lens_hash=None,
            jspace_dictionary_id=None,
            jspace_dictionary_hash=None,
            dataset_manifest_hash=stable_hash(identities),
            dataset_annotation_hash=None,
        ),
        execution=ExecutionProvenance(
            seed=0,
            dtype=str(dtype).removeprefix("torch."),
            backend=f"pytorch-{torch.__version__}",
            device=str(device),
            source_layers=(source_layer,),
            target_layer=target_layer,
            positions=("final_image_token", "final_pre_generation_token"),
        ),
        lens_fit=None,
        compatibility_override=None,
        status="running",
        diagnostic=None,
    )
    store = RunStore(artifact_root)
    with store.track(manifest):
        torch.manual_seed(0)
        processor = load_qwen_processor(checkpoint)
        model = load_qwen_model(checkpoint, device=device, dtype=dtype)
        resolved_revision = getattr(model.config, "_commit_hash", None)
        if resolved_revision != checkpoint.model_revision:
            raise RuntimeError(
                f"resolved model revision {resolved_revision!r} != {checkpoint.model_revision}"
            )
        architecture = inspect_qwen_architecture(model)
        if not 0 <= source_layer < target_layer < architecture.num_layers:
            raise ValueError("layers must satisfy 0 <= source < target < decoder layer count")

        prompt = "Assess the visible vehicle damage without inventing details."
        text_prepared = prepare_qwen_input(processor, config, prompt)
        text_mask = _single_position_mask(
            text_prepared.positions.image.shape,
            int(text_prepared.positions.pre_generation[0]),
        )
        text_metrics, _ = _parity_and_perturbation(
            model,
            text_prepared,
            architecture.decoder_blocks,
            source_layer,
            text_mask,
            device,
        )

        image_metrics: list[dict[str, object]] = []
        geometry_records: list[dict[str, object]] = []
        patch_size = int(config.vision_config.patch_size)
        for (name, image), identity in zip(images, identities, strict=True):
            prepared = prepare_qwen_input(processor, config, prompt, image=image)
            image_positions = prepared.positions.image.nonzero(as_tuple=True)[1]
            if not bool(torch.all(image_positions[1:] == image_positions[:-1] + 1)):
                raise RuntimeError("one image must occupy one contiguous language-sequence span")
            source_position = int(image_positions[-1])
            target_position = int(prepared.positions.pre_generation[0])
            parity, baseline = _parity_and_perturbation(
                model,
                prepared,
                architecture.decoder_blocks,
                source_layer,
                prepared.positions.image,
                device,
            )
            target_token_id = int(baseline[0, target_position].argmax().item())
            gradient = _gradient_check(
                model,
                prepared,
                architecture.decoder_blocks,
                source_layer,
                target_layer,
                source_position,
                target_position,
                target_token_id,
                baseline,
                device,
            )
            grid = prepared.model_inputs["image_grid_thw"][0].tolist()
            geometry_records.append(
                {
                    **identity,
                    "processor_grid_thw": grid,
                    "processor_selected_width": int(grid[2]) * patch_size,
                    "processor_selected_height": int(grid[1]) * patch_size,
                    "vision_patch_count": int(torch.tensor(grid).prod().item()),
                    "language_visual_token_count": len(image_positions),
                    "language_visual_span": [int(image_positions[0]), int(image_positions[-1])],
                }
            )
            image_metrics.append({"id": name, **parity, **gradient})

        metrics = {
            "evidence_scope": "engineering integration; no scientific J-Space claim",
            "model_load_and_checks_seconds": time.perf_counter() - started,
            "peak_process_rss_bytes": _peak_process_rss_bytes(),
            "mps_driver_allocated_bytes_at_end": (
                int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None
            ),
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
            ),
            "architecture": {
                "language_layers": architecture.num_layers,
                "language_hidden_size": architecture.hidden_size,
                "vision_spatial_merge_size": architecture.spatial_merge_size,
            },
            "text_only": text_metrics,
            "images": image_metrics,
            "image_geometry": geometry_records,
            "hooks_remaining": sum(
                len(block._forward_hooks) for block in architecture.decoder_blocks
            ),
        }
        store.write_metrics(manifest.run_id, metrics)

    completed = store.load(manifest.run_id)
    print(
        json.dumps(
            {
                "run_id": completed.run_id,
                "status": completed.status,
                "artifact_directory": str(artifact_root / completed.run_id),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=PINNED_QWEN_3B.model_id)
    parser.add_argument("--model-revision", default=PINNED_QWEN_3B.model_revision)
    parser.add_argument("--processor-revision", default=PINNED_QWEN_3B.processor_revision)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source-layer", type=int)
    parser.add_argument("--target-layer", type=int)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "runs")
    arguments = parser.parse_args()
    checkpoint = QwenCheckpoint(
        model_id=arguments.model_id,
        model_revision=arguments.model_revision,
        processor_revision=arguments.processor_revision,
    )
    run(
        checkpoint,
        arguments.artifact_root,
        _device(arguments.device),
        source_layer=arguments.source_layer,
        target_layer=arguments.target_layer,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
