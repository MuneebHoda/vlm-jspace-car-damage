"""Stage 4a: damage-region localization. Tests whether the MLP neurons
stage3f already found causally important for each CarDD damage class are
spatially grounded -- do they respond to the real damage location in a
photo, or would masking any region move them just as much? For each
class's stage3f stable neurons at layer 34: read each neuron's activation
on the original image, on a copy with the real annotated damage region
masked out, and on a copy with a same-size random region masked out
instead, then compare how much each masking moves the neurons versus the
other. Runs on Colab or locally.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenArchitecture,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

LOCALIZATION_LAYER = 34
IMAGES_PER_CLASS = 5
RANDOM_SEED = 0


def mask_region(
    image: Image.Image,
    bbox_xywh: tuple[float, float, float, float],
    fill: tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Returns a NEW image with the rectangle `[x, y, x+w, y+h)` filled
    with `fill` -- does not mutate `image`."""
    x, y, w, h = bbox_xywh
    masked = image.copy()
    ImageDraw.Draw(masked).rectangle([round(x), round(y), round(x + w), round(y + h)], fill=fill)
    return masked


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def select_random_control_region(
    *,
    image_width: int,
    image_height: int,
    region_size: tuple[float, float],
    exclude_bboxes: Sequence[tuple[float, float, float, float]],
    rng: random.Random,
    max_attempts: int = 100,
) -> tuple[float, float, float, float]:
    """A random `(x, y, w, h)` of exactly `region_size`, fully inside the
    image, that does not overlap ANY box in `exclude_bboxes` -- a single-
    label image can carry several regions of the same class, and the
    control must avoid all of them, not just the first one named (a
    control that lands on a second, unmasked region of the same damage
    isn't a control at all). Raises ValueError if no such placement
    exists (region too big for the image) or none is found within
    `max_attempts` draws (the excluded area is too large a share of the
    image)."""
    w, h = region_size
    if w > image_width or h > image_height:
        raise ValueError(
            f"region_size {region_size} does not fit in a {image_width}x{image_height} image"
        )
    for _ in range(max_attempts):
        x = rng.uniform(0, image_width - w)
        y = rng.uniform(0, image_height - h)
        candidate = (x, y, w, h)
        if not any(_overlaps(candidate, exclude) for exclude in exclude_bboxes):
            return candidate
    raise ValueError(
        f"no non-overlapping {region_size} placement found in "
        f"{max_attempts} attempts (exclude_bboxes={list(exclude_bboxes)!r} may be too large)"
    )


def compute_region_deltas(
    baseline: dict[int, float],
    masked_real: dict[int, float],
    masked_control: dict[int, float],
) -> dict[int, dict[str, float]]:
    """For each neuron in `baseline`: how much masking the real damage
    region moved its activation vs. how much masking the random control
    region did. Absolute difference (never relative/percentage), so a
    neuron that happens to read exactly 0.0 at baseline never divides by
    zero."""
    return {
        neuron: {
            "real_region_delta": abs(masked_real[neuron] - baseline[neuron]),
            "control_region_delta": abs(masked_control[neuron] - baseline[neuron]),
        }
        for neuron in baseline
    }


def summarize_localization_comparison(
    real_deltas: list[float], control_deltas: list[float]
) -> dict[str, float]:
    """Mean real-region delta vs. mean control-region delta, and their
    gap -- a positive `real_minus_control` is the causal signal this
    stage exists to find (mirrors
    stage3a_neuron_attribution.summarize_ablation_comparison's shape)."""
    mean_real = sum(real_deltas) / len(real_deltas) if real_deltas else 0.0
    mean_control = sum(control_deltas) / len(control_deltas) if control_deltas else 0.0
    return {
        "mean_real_region_delta": mean_real,
        "mean_control_region_delta": mean_control,
        "real_minus_control": mean_real - mean_control,
    }


def read_neuron_activations(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: Sequence[int],
    device: torch.device,
) -> dict[int, float]:
    """Each requested neuron's raw activation at the position right after
    the forced-choice prompt ends, before any answer token exists.
    Deliberately does NOT take target_token_ids (unlike
    joint_neuron_gradients/joint_ablate_neurons_logprob): the model is
    causal, so this position's activations depend only on positions at or
    before it -- nothing teacher-forced onto later positions could change
    it, so there is nothing to extend the input with. Forward-only, no
    backward pass."""
    answer_position = prepared.model_inputs["input_ids"].shape[1] - 1
    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    index_tensor = torch.tensor(list(neuron_indices), dtype=torch.long)
    captured: dict[int, float] = {}

    def capture_activations(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
        values = args[0][0, answer_position, index_tensor]
        for neuron, value in zip(neuron_indices, values.tolist(), strict=True):
            captured[neuron] = value

    handle = down_proj.register_forward_pre_hook(capture_activations)
    try:
        with torch.no_grad():
            model(**prepared.on(device))
    finally:
        handle.remove()
    return captured


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage3f_corrected_neuron_attribution.resolve_results_dir
    (redefined here per this project's own convention of each stage
    staying self-contained): `default`, unless the `STAGE4_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE4_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage4a-damage-localization-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 4a damage-localization pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    neuron_data = load_merged_neuron_lists()

    # Must match stage3f's own label order exactly (CLASS_PROXY_WORDS, not
    # TARGET_TOKEN_SEQUENCES -- the two dicts hold the same 6 classes in a
    # different order) so the forced-choice prompt is byte-identical to the
    # one these neurons were originally characterized under.
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    rng = random.Random(RANDOM_SEED)

    summary: dict[str, object] = {}

    for cls in TARGET_TOKEN_SEQUENCES:
        stable_neurons = (
            neuron_data.get(cls, {}).get(str(LOCALIZATION_LAYER), {}).get("stable_neurons", [])
        )
        if not stable_neurons:
            print(f"##### {cls}: no stable neurons at layer {LOCALIZATION_LAYER}, skipping #####")
            continue

        candidate_images = [
            image
            for image in split.images
            if image.eligible
            and image.labels == (cls,)
            and any(r.category == cls for r in image.regions)
        ]
        if not candidate_images:
            print(f"##### {cls}: no eligible images with a matching region, skipping #####")
            continue

        image_records: list[dict[str, object]] = []
        skipped_images: list[dict[str, object]] = []
        real_deltas: list[float] = []
        control_deltas: list[float] = []
        candidates_considered = 0

        for image_info in candidate_images:
            if len(image_records) >= IMAGES_PER_CLASS:
                break
            candidates_considered += 1

            # A single-label image can carry several regions of this same
            # class -- mask and exclude ALL of them, not just the first, or
            # the "control" can land on a second, unmasked region of the
            # same damage (a real run confirmed this happening) and the
            # "real" condition leaves other real damage visible.
            real_bboxes = [r.bbox_xywh for r in image_info.regions if r.category == cls]

            # Compute the control placement FIRST, before any forward pass --
            # a real run found images whose annotated bbox(es) cover most of
            # the frame, leaving no room for a non-overlapping same-size
            # control region. select_random_control_region correctly raises
            # for that case (by design); skip just this one image rather than
            # losing the whole class's run to it.
            try:
                control_bbox = select_random_control_region(
                    image_width=image_info.width,
                    image_height=image_info.height,
                    region_size=real_bboxes[0][2:],
                    exclude_bboxes=real_bboxes,
                    rng=rng,
                )
            except ValueError as exc:
                print(f"  {cls}: image={image_info.identity} skipped -- {exc}")
                skipped_images.append(
                    {
                        "identity": image_info.identity,
                        "real_bboxes": [list(b) for b in real_bboxes],
                        "reason": str(exc),
                    }
                )
                continue

            pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")

            baseline_prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
            baseline = read_neuron_activations(
                model,
                baseline_prepared,
                architecture,
                layer=LOCALIZATION_LAYER,
                neuron_indices=stable_neurons,
                device=device,
            )

            real_masked_image = pil_image
            for bbox in real_bboxes:
                real_masked_image = mask_region(real_masked_image, bbox)
            real_masked_prepared = prepare_qwen_input(
                processor, model.config, prompt, image=real_masked_image
            )
            masked_real = read_neuron_activations(
                model,
                real_masked_prepared,
                architecture,
                layer=LOCALIZATION_LAYER,
                neuron_indices=stable_neurons,
                device=device,
            )

            control_masked_image = mask_region(pil_image, control_bbox)
            control_masked_prepared = prepare_qwen_input(
                processor, model.config, prompt, image=control_masked_image
            )
            masked_control = read_neuron_activations(
                model,
                control_masked_prepared,
                architecture,
                layer=LOCALIZATION_LAYER,
                neuron_indices=stable_neurons,
                device=device,
            )

            deltas = compute_region_deltas(baseline, masked_real, masked_control)
            for per_neuron in deltas.values():
                real_deltas.append(per_neuron["real_region_delta"])
                control_deltas.append(per_neuron["control_region_delta"])

            image_records.append(
                {
                    "identity": image_info.identity,
                    "real_bboxes": [list(b) for b in real_bboxes],
                    "control_bbox": list(control_bbox),
                    "deltas": {str(n): d for n, d in deltas.items()},
                }
            )
            print(f"  {cls}: image={image_info.identity} done")

        comparison = summarize_localization_comparison(real_deltas, control_deltas)
        if image_records:
            print(
                f"{cls}: {len(image_records)} image(s) used "
                f"({candidates_considered} candidate(s) considered, "
                f"{len(skipped_images)} skipped), "
                f"real_minus_control={comparison['real_minus_control']:.4f}"
            )
        else:
            print(
                f"##### {cls}: every one of {candidates_considered} candidate(s) was "
                "skipped, nothing to summarize #####"
            )

        summary[cls] = {
            "neurons": stable_neurons,
            "images": image_records,
            "skipped_images": skipped_images,
            "candidates_considered": candidates_considered,
            "summary": comparison,
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w") as file:
            json.dump(summary, file, indent=2, sort_keys=True)
        print(
            f"  wrote partial summary ({len(summary)}/{len(TARGET_TOKEN_SEQUENCES)} "
            f"classes done) to {RESULTS_PATH}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
