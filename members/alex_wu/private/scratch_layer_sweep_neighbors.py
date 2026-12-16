"""One-off follow-up (not a project stage, no TDD needed -- GPU-bound main(),
same precedent as every other scratch_*.py in this directory): re-runs
stage3f's exact Phase 1 (gradient x activation ranking) + Phase 2 (ablation
vs. random-baseline verification) methodology at layers NEIGHBORING layer
34, to check whether 34 is a true isolated outlier or whether nearby layers
are also clean across all 6 classes (stable_minus_control > 0 for all 6).

Reuses stage3f's own functions and TARGET_TOKEN_SEQUENCES unmodified --
only the layer list differs. stage3a/stage3f themselves are NOT modified
(frozen, per this project's convention); this is a new file, not an edit.

Qwen2.5-VL-3B's text decoder has 36 layers (0-35, confirmed against the
cached config.json). Layer 34 was already tested in stage3f; this tests
its untested neighbors: 30, 31, 32, 33, 35.

Usage:
    uv run python -m members.alex_wu.private.scratch_layer_sweep_neighbors
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    IMAGES_PER_CLASS,
    RANDOM_SEED,
    STABILITY_MIN_IMAGES,
    TOP_K,
    select_random_control_neurons,
    stable_neurons_across_images,
    summarize_ablation_comparison,
    top_k_neuron_indices,
)
from members.alex_wu.experiments.stage3e_two_word_neuron_attribution import (
    joint_ablate_neurons_logprob,
    joint_neuron_gradients,
)
from members.alex_wu.experiments.stage3f_corrected_neuron_attribution import (
    TARGET_TOKEN_SEQUENCES,
    download_to_local_machine,
    release_cuda_cache,
    resolve_results_dir,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Layer 34 already covered by stage3f; these are its untested neighbors.
# Valid range for this model is 0-35 (36 decoder layers).
LAYERS_TO_TEST = [30, 31, 32, 33, 35]

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

RESULTS_PATH = resolve_results_dir(Path(__file__).parent.parent / "experiments" / "results") / (
    "layer-sweep-neighbors-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the layer sweep")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    # Different seed offset from stage3a (0) and stage3f (200) so this run's
    # random control draws are independent, not a replay of either.
    rng_seed_offset = 300
    rng = random.Random(RANDOM_SEED + rng_seed_offset)

    summary: dict[str, object] = {}

    for cls in TARGET_TOKEN_SEQUENCES:
        target_token_ids = TARGET_TOKEN_SEQUENCES[cls]

        class_images = [
            image for image in split.images if image.eligible and image.labels == (cls,)
        ][:IMAGES_PER_CLASS]
        if len(class_images) < IMAGES_PER_CLASS:
            print(
                f"##### {cls}: only found {len(class_images)} single-label eligible images "
                f"(wanted {IMAGES_PER_CLASS}) -- proceeding with what's available #####"
            )
        if not class_images:
            print(f"##### {cls}: no eligible images found, skipping class entirely #####")
            continue

        print(
            f"##### class={cls!r}: {len(class_images)} images, "
            f"target_token_ids={target_token_ids} #####"
        )
        prepared_per_image = []
        for image in class_images:
            pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
            prepared_per_image.append((image, prepared))

        class_summary: dict[str, object] = {}
        for layer in LAYERS_TO_TEST:
            per_image_top_k: list[list[int]] = []
            for image, prepared in prepared_per_image:
                with torch.enable_grad():
                    gradients = joint_neuron_gradients(
                        model,
                        prepared,
                        architecture,
                        layer=layer,
                        target_token_ids=target_token_ids,
                        device=device,
                    )
                top_k = top_k_neuron_indices(gradients, TOP_K)
                per_image_top_k.append(top_k)
                release_cuda_cache()
                print(f"  layer {layer} image={image.identity}: top-{TOP_K} neurons = {top_k}")

            stable = stable_neurons_across_images(per_image_top_k, min_images=STABILITY_MIN_IMAGES)
            print(f"  layer {layer}: {len(stable)} stable neurons = {stable}")

            if not stable:
                class_summary[str(layer)] = {
                    "stable_neurons": [],
                    "summary": summarize_ablation_comparison(0.0, [], []),
                }
                summary[cls] = class_summary
                RESULTS_PATH.parent.mkdir(exist_ok=True)
                with RESULTS_PATH.open("w") as file:
                    json.dump(summary, file, indent=2, sort_keys=True)
                print(
                    f"  wrote partial summary (class {cls!r}, "
                    f"{len(class_summary)}/{len(LAYERS_TO_TEST)} layers done) to {RESULTS_PATH}"
                )
                continue

            control = select_random_control_neurons(
                exclude=stable,
                intermediate_size=11008,
                count=len(stable),
                rng=rng,
            )

            image, prepared = prepared_per_image[0]
            baseline_logprob = joint_ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=layer,
                neuron_indices=[],
                target_token_ids=target_token_ids,
                device=device,
            )
            release_cuda_cache()

            stable_drops = []
            for neuron in stable:
                ablated = joint_ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_ids=target_token_ids,
                    device=device,
                )
                stable_drops.append(baseline_logprob - ablated)
                release_cuda_cache()

            control_drops = []
            for neuron in control:
                ablated = joint_ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_ids=target_token_ids,
                    device=device,
                )
                control_drops.append(baseline_logprob - ablated)
                release_cuda_cache()

            comparison = summarize_ablation_comparison(
                baseline_logprob, stable_drops, control_drops
            )
            print(
                f"  layer {layer}: mean stable drop={comparison['mean_stable_drop']:.4f} "
                f"mean control drop={comparison['mean_control_drop']:.4f} "
                f"(stable - control = {comparison['stable_minus_control']:.4f})"
            )

            class_summary[str(layer)] = {
                "stable_neurons": stable,
                "control_neurons": control,
                "baseline_logprob": baseline_logprob,
                "stable_drops": stable_drops,
                "control_drops": control_drops,
                "summary": comparison,
            }
            summary[cls] = class_summary
            RESULTS_PATH.parent.mkdir(exist_ok=True)
            with RESULTS_PATH.open("w") as file:
                json.dump(summary, file, indent=2, sort_keys=True)
            print(
                f"  wrote partial summary (class {cls!r}, "
                f"{len(class_summary)}/{len(LAYERS_TO_TEST)} layers done) to {RESULTS_PATH}"
            )
        summary[cls] = class_summary
        print(f"##### {cls!r} complete ({len(summary)}/6 classes done) #####")
        download_to_local_machine(RESULTS_PATH)

    print(f"wrote summary to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
