"""Stage 4b: damage-region localization, expanded. Same method as
stage4a_damage_localization.py, rerun bigger and steadier -- mirrors this
project's own stage3a -> stage3c precedent (same method, larger sample,
a new file rather than editing the pilot in place). Two changes from the
pilot: 5 random control-region draws averaged per image instead of 1
(stage4a's own plan named this as an accepted limitation), and 10 images
per class instead of 5, now that the method's correctness is validated.
glass shatter gets no special-casing -- stage4a's real run already
scanned its full candidate pool and found only 1 image where a
non-overlapping control placement exists at all, a structural property
of that class's annotations, not a sampling-depth problem; this stage
reruns the identical method on it and reports whatever results. Layer
scope stays at 34 only. Runs on Colab or locally.
"""

from __future__ import annotations

import json
import os
import random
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


def average_control_region_deltas(
    baseline: dict[int, float], control_draws: list[dict[int, float]]
) -> dict[int, float]:
    """For each neuron in `baseline`, the mean |delta| across several
    independent random control-region draws (instead of stage4a's single
    draw), which cuts the noise one unlucky random placement would add.
    0.0 for every neuron if `control_draws` is empty, same empty-input
    convention as summarize_localization_comparison."""
    return {
        neuron: (
            sum(abs(draw[neuron] - baseline_value) for draw in control_draws) / len(control_draws)
            if control_draws
            else 0.0
        )
        for neuron, baseline_value in baseline.items()
    }


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage4a_damage_localization.resolve_results_dir (redefined
    here per this project's own convention of each stage staying
    self-contained): `default`, unless the `STAGE4B_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE4B_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage4b-damage-localization-expanded-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 4b damage-localization run")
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
    # One rng, shared across the whole run (every image, every draw) -- not
    # a fresh random.Random per image or per draw, or the run stops being
    # reproducible from a fixed RANDOM_SEED.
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

        # Up to IMAGES_PER_CLASS x (2 + CONTROL_DRAWS_PER_IMAGE) forward
        # passes for a well-supplied class, plus up to CONTROL_DRAWS_PER_IMAGE
        # placement attempts for every candidate scanned, including skipped
        # ones -- cost grows with both constants, not just IMAGES_PER_CLASS.
        for image_info in candidate_images:
            if len(image_records) >= IMAGES_PER_CLASS:
                break
            candidates_considered += 1

            # A single-label image can carry several regions of this same
            # class -- mask and exclude ALL of them, not just the first, or
            # the "control" can land on a second, unmasked region of the
            # same damage and the "real" condition leaves other real damage
            # visible (stage4a's own fix, reused as-is here).
            real_bboxes = [r.bbox_xywh for r in image_info.regions if r.category == cls]

            # Draw all CONTROL_DRAWS_PER_IMAGE control placements BEFORE any
            # forward pass. If any one of the draws fails, skip the whole
            # image -- don't keep a partial set of draws from before the
            # failure.
            control_bboxes: list[tuple[float, float, float, float]] = []
            skip_reason: str | None = None
            for _ in range(CONTROL_DRAWS_PER_IMAGE):
                try:
                    control_bboxes.append(
                        select_random_control_region(
                            image_width=image_info.width,
                            image_height=image_info.height,
                            region_size=real_bboxes[0][2:],
                            exclude_bboxes=real_bboxes,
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
            for control_bbox in control_bboxes:
                control_masked_image = mask_region(pil_image, control_bbox)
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

            image_records.append(
                {
                    "identity": image_info.identity,
                    "real_bboxes": [list(b) for b in real_bboxes],
                    "control_bboxes": [list(b) for b in control_bboxes],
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
