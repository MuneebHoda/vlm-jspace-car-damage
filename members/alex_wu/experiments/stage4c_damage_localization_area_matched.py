"""Stage 4c: damage-region localization, area-matched. Fixes one real
methodological gap a fresh review found in stage4b_damage_localization_
expanded.py: on an image with 2+ regions of the target damage class, the
"real" condition masked every region, but each control draw was only
ever sized to match the FIRST region alone -- so the real condition
covered more pixels than the control did on multi-region images,
confounding "the real location matters" with "we just covered more
area." This stage places one control box PER real region, each
individually sized to match that region, so the real and control
conditions always cover the same total area and the same number of
separate patches -- location is the only variable left to differ. Runs
on Colab or locally.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
)
from members.alex_wu.experiments.stage4a_damage_localization import (
    compute_region_deltas,
    mask_region,
    read_neuron_activations,
    select_random_control_region,
    summarize_localization_comparison,
)
from members.alex_wu.experiments.stage4b_damage_localization_expanded import (
    average_control_region_deltas,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

LOCALIZATION_LAYER = 34
IMAGES_PER_CLASS = 10
CONTROL_DRAWS_PER_IMAGE = 5
RANDOM_SEED = 0


def select_area_matched_control_regions(
    *,
    image_width: int,
    image_height: int,
    real_bboxes: Sequence[tuple[float, float, float, float]],
    rng: random.Random,
    max_attempts: int = 100,
) -> list[tuple[float, float, float, float]]:
    """One control box per entry in `real_bboxes`, each individually
    sized to match that region's own (w, h) -- not a single box sized to
    the combined total area. Each successive placement excludes every
    real bbox plus every control box already placed earlier in this same
    call, so the result never overlaps itself or any real region.
    Propagates select_random_control_region's ValueError uncaught if any
    one region can't be placed."""
    placed: list[tuple[float, float, float, float]] = []
    for bbox in real_bboxes:
        placed.append(
            select_random_control_region(
                image_width=image_width,
                image_height=image_height,
                region_size=bbox[2:],
                exclude_bboxes=list(real_bboxes) + placed,
                rng=rng,
                max_attempts=max_attempts,
            )
        )
    return placed


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage4b_damage_localization_expanded.resolve_results_dir
    (redefined here per this project's own convention of each stage
    staying self-contained): `default`, unless the `STAGE4C_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE4C_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage4c-damage-localization-area-matched-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 4c damage-localization run")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    neuron_data = load_merged_neuron_lists()

    # Must match stage3f's own label order exactly (CLASS_PROXY_WORDS, not
    # TARGET_TOKEN_SEQUENCES's key order, which swaps "lamp broken"/"tire
    # flat" relative to stage3f's own prompt) so the forced-choice prompt is
    # byte-identical to the one these neurons were originally characterized
    # under.
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    # One rng, shared across the whole run (every image, every draw, every
    # region within a draw) -- not a fresh random.Random anywhere inside the
    # loop, or the run stops being reproducible from a fixed RANDOM_SEED.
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

            real_bboxes = [r.bbox_xywh for r in image_info.regions if r.category == cls]

            # Draw all CONTROL_DRAWS_PER_IMAGE area-matched placements BEFORE
            # any forward pass. If any one draw fails (can't place a
            # matching box for every real region), skip the whole image --
            # don't keep partial draws.
            draws: list[list[tuple[float, float, float, float]]] = []
            skip_reason: str | None = None
            for _ in range(CONTROL_DRAWS_PER_IMAGE):
                try:
                    draws.append(
                        select_area_matched_control_regions(
                            image_width=image_info.width,
                            image_height=image_info.height,
                            real_bboxes=real_bboxes,
                            rng=rng,
                        )
                    )
                except ValueError as exc:
                    skip_reason = str(exc)
                    break

            if skip_reason is not None:
                print(f"  {cls}: image={image_info.identity} skipped -- {skip_reason}")
                skipped_images.append(
                    {
                        "identity": image_info.identity,
                        "real_bboxes": [list(b) for b in real_bboxes],
                        "reason": skip_reason,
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

            control_draws: list[dict[int, float]] = []
            for draw in draws:
                control_masked_image = pil_image
                for bbox in draw:
                    control_masked_image = mask_region(control_masked_image, bbox)
                control_masked_prepared = prepare_qwen_input(
                    processor, model.config, prompt, image=control_masked_image
                )
                control_draws.append(
                    read_neuron_activations(
                        model,
                        control_masked_prepared,
                        architecture,
                        layer=LOCALIZATION_LAYER,
                        neuron_indices=stable_neurons,
                        device=device,
                    )
                )

            # compute_region_deltas needs a `masked_control` dict to run at
            # all, but only its "real_region_delta" half is used below --
            # the real control figure comes from averaging all
            # CONTROL_DRAWS_PER_IMAGE draws via average_control_region_deltas,
            # not from control_draws[0] alone.
            real_only_deltas = compute_region_deltas(baseline, masked_real, control_draws[0])
            averaged_control = average_control_region_deltas(baseline, control_draws)

            per_neuron: dict[str, dict[str, float]] = {}
            for neuron in stable_neurons:
                real_delta = real_only_deltas[neuron]["real_region_delta"]
                control_delta = averaged_control[neuron]
                real_deltas.append(real_delta)
                control_deltas.append(control_delta)
                per_neuron[str(neuron)] = {
                    "real_region_delta": real_delta,
                    "control_region_delta": control_delta,
                }

            # control_bboxes is now list[list[list[float]]] -- one list of
            # boxes per draw (one box per real region) -- NOT the flat
            # list[list[float]] stage4b used (one box per draw, total).
            image_records.append(
                {
                    "identity": image_info.identity,
                    "real_bboxes": [list(b) for b in real_bboxes],
                    "control_bboxes": [[list(box) for box in draw] for draw in draws],
                    "deltas": per_neuron,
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
