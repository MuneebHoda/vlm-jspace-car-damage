"""Stage 3c: expanded-sample neuron attribution. The same two-phase method
as Stage 3a (gradient ranking, then ablation verification), rerun with a
much larger per-class image sample and a proportionally stricter stability
threshold -- Stage 3a's own real results showed some (class, layer) cells
with EVERY one of their top-20 gradient-ranked neurons surviving the
"stable" filter, a plausible sign that 3 images and a 2-of-3 threshold were
too permissive to tell a real class-specific signal apart from neurons
whose gradient is just generically large. Reuses Stage 3a's tested
primitives without modifying them. Intended to run overnight on Colab,
unattended.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    TOP_K,
    ablate_neurons_logprob,
    neuron_gradients,
    select_random_control_neurons,
    stable_neurons_across_images,
    summarize_ablation_comparison,
    top_k_neuron_indices,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    gradient_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, so redefined here --
# same convention every prior stage in this project already follows).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

IMAGES_PER_CLASS = 12  # 4x stage3a's 3 -- the direct fix for the small-sample concern
RANDOM_SEED = 1  # different from stage3a's 0 -- an independent control draw


def resolve_results_dir(default: Path) -> Path:
    """`default`, unless the `STAGE3_RESULTS_DIR` environment variable is
    set, in which case that path wins -- a real Colab disconnect recycles
    the WHOLE VM, wiping the default local-disk results directory
    completely (not just killing the Python process), so writing partial
    results there alone cannot survive it. Pointing this at a mounted
    Google Drive path (e.g. `/content/drive/MyDrive/...`) is what actually
    survives a disconnect: Drive persists across a VM recycle, the VM's
    local disk does not. Duplicated from stage3b_cross_class_ablation's
    identical helper rather than imported, matching this project's own
    established convention of redefining small local helpers per stage
    file instead of cross-importing between sibling stages.
    """
    override = os.environ.get("STAGE3_RESULTS_DIR")
    return Path(override) if override else default


def stability_threshold(n_images: int) -> int:
    """The minimum number of images a neuron must appear in to count as
    "stable", for a class that actually has `n_images` eligible images --
    the SAME 2/3 proportion as Stage 3a's 2-of-3 bar, computed per class
    instead of hardcoded to 8 (which assumes every class reaches the full
    `IMAGES_PER_CLASS = 12`). A class short on eligible images still gets a
    2/3 bar on what it actually has, not an accidentally near-impossible
    8-of-9 or an accidentally looser bar. Rounds UP (`math.ceil`), since
    rounding down would let a neuron count as "stable" while appearing in
    fewer than 2/3 of that class's images.
    """
    return math.ceil(2 * n_images / 3)


def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation`, NOT `positions.final_user`. Same
    convention, same reasoning, as stage3a_neuron_attribution._final_position
    (redefined locally per this project's underscore-import convention; this
    exact bug -- reading final_user instead of pre_generation -- has already
    recurred once across two prior stages, hence the dedicated test above).
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3c expanded attribution experiment"
        )
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)
    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            print(f"##### {cls}: proxy word {word!r} is not single-token, skipping #####")

    rng = random.Random(RANDOM_SEED)
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    summary: dict[str, object] = {}

    results_dir = resolve_results_dir(Path(__file__).parent / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "stage3c-expanded-neuron-attribution-summary.json"

    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            continue
        target_token_id = candidates[word]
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

        print(f"##### class={cls!r}: {len(class_images)} images #####")
        min_images = stability_threshold(len(class_images))
        print(
            f"##### class={cls!r}: stability threshold = {min_images} of "
            f"{len(class_images)} images (2/3 proportion) #####"
        )
        prepared_per_image = []
        for image in class_images:
            pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
            final_position = _final_position(prepared)
            prepared_per_image.append((image, prepared, final_position))

        class_summary: dict[str, object] = {}
        for layer in NEURON_ATTRIBUTION_LAYERS:
            per_image_top_k: list[list[int]] = []
            for image, prepared, final_position in prepared_per_image:
                with torch.enable_grad():
                    gradients = neuron_gradients(
                        model,
                        prepared,
                        architecture,
                        layer=layer,
                        target_token_id=target_token_id,
                        final_position=final_position,
                        device=device,
                    )
                top_k = top_k_neuron_indices(gradients, TOP_K)
                per_image_top_k.append(top_k)
                print(f"  layer {layer} image={image.identity}: top-{TOP_K} neurons = {top_k}")

            stable = stable_neurons_across_images(per_image_top_k, min_images=min_images)
            print(f"  layer {layer}: {len(stable)} stable neurons = {stable}")

            if not stable:
                class_summary[str(layer)] = {
                    "stable_neurons": [],
                    "n_images": len(prepared_per_image),
                    "stability_min_images": min_images,
                    "summary": summarize_ablation_comparison(0.0, [], []),
                }
                continue

            control = select_random_control_neurons(
                exclude=stable,
                intermediate_size=11008,
                count=len(stable),
                rng=rng,
            )

            # Ablation uses the first image for this class as the real
            # context to measure against -- the stable set was already
            # validated for cross-image consistency in Phase 1, so Phase 2
            # checks the causal effect on one concrete, real example.
            image, prepared, final_position = prepared_per_image[0]
            with torch.enable_grad():
                baseline_logits = gradient_logits(model, prepared, device=device)
            baseline_logprob = float(
                F.log_softmax(baseline_logits[0, final_position].float(), dim=-1)[
                    target_token_id
                ].item()
            )

            stable_drops = []
            for neuron in stable:
                ablated = ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_id=target_token_id,
                    final_position=final_position,
                    device=device,
                )
                stable_drops.append(baseline_logprob - ablated)

            control_drops = []
            for neuron in control:
                ablated = ablate_neurons_logprob(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=[neuron],
                    target_token_id=target_token_id,
                    final_position=final_position,
                    device=device,
                )
                control_drops.append(baseline_logprob - ablated)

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
                "n_images": len(prepared_per_image),
                "stability_min_images": min_images,
                "summary": comparison,
            }
        summary[cls] = class_summary

        # Write after every CLASS, not only at the very end -- this is the
        # expensive, overnight-unattended stage, so a disconnect or crash
        # mid-run keeps every class finished so far instead of losing all
        # of them.
        with output_path.open("w") as file:
            json.dump(summary, file, indent=2, sort_keys=True)
        print(f"wrote partial summary ({len(summary)}/6 classes) to {output_path}")

    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
