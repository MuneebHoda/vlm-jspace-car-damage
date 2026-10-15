"""Stage 3f: the corrected, final neuron attribution for all 6 damage
classes. Stage 3a ranked every class's neurons by their effect on a single
proxy word's log-probability, assuming the proxy word was a single token
the model actually produces at the answer position. Two separate bugs
were found in that assumption, confirmed via real generation on real CarDD
images (not assumed from CLASS_PROXY_WORDS):

- A leading-space mismatch: CLASS_PROXY_WORDS stores every proxy word with
  a leading space (e.g. " dent"), but the model's real first generated
  token at the answer position is usually the NO-SPACE version.
- Several classes are not single-token at all even once the space is
  fixed: "crack" splits into "cr"+"ack", and the three two-word classes'
  real answers are multi-token sequences across two different words
  (e.g. "lamp"+" broken"), not the single incomplete proxy word Stage
  3a/3c/3d used for them.

This stage re-derives EVERY class's neuron ranking and ablation comparison
from scratch, uniformly, using each class's real, generation-verified
token sequence (see TARGET_TOKEN_SEQUENCES below) and Stage 3e's joint
teacher-forced machinery (which already generalizes correctly to a
sequence of any length, including length 1 -- there is no separate
single-token code path here). This result supersedes both Stage 3a's and
Stage 3e's probability-based findings for all 6 classes; nothing from
either of those files is reused as data, only their tested primitives.
Runs on Colab or locally.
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
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    IMAGES_PER_CLASS,
    NEURON_ATTRIBUTION_LAYERS,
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
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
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

# The REAL token sequence the model generates for each class under the
# forced-choice prompt, confirmed by running actual generation on real
# CarDD images and decoding token-by-token. Every class is handled the
# same way -- as a sequence of 1-3 tokens read via joint teacher-forcing --
# instead of giving crack/dent/scratch a single-token shortcut and
# glass-shatter/lamp-broken/tire-flat a separate two-word path.
TARGET_TOKEN_SEQUENCES: dict[str, list[int]] = {
    "crack": [5082, 473],  # "cr" + "ack" -- no-space "crack" isn't in-vocab as one token
    "dent": [54823],  # "dent"
    "scratch": [54055],  # "scratch"
    "glass shatter": [58436, 557, 1650],  # "glass" + " sh" + "atter"
    "lamp broken": [94757, 10865],  # "lamp" + " broken"
    "tire flat": [83, 554, 10063],  # "t" + "ire" + " flat"
}


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage3b_cross_class_ablation.resolve_results_dir /
    stage3c_expanded_attribution.resolve_results_dir (redefined here per
    this project's own convention of each stage staying self-contained):
    `default`, unless the `STAGE3_RESULTS_DIR` environment variable is
    set, in which case that path wins -- a real Colab disconnect recycles
    the WHOLE VM, wiping the default local-disk results directory
    completely, so writing partial results there alone cannot survive it.
    Pointing this at a mounted Google Drive path is what actually
    survives a disconnect.
    """
    override = os.environ.get("STAGE3_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage3f-corrected-neuron-attribution-summary.json"
)


def release_cuda_cache() -> None:
    """Frees PyTorch's cached (but currently unused) CUDA allocations back
    to the allocator pool. Each gradient/ablation call below allocates a
    differently-shaped computation graph (sequence length varies by
    target_token_ids length and by image), and on a memory-tight GPU like
    Colab's T4 (~15.6GB, a 3B-param bf16 model already uses ~6GB of that)
    repeated alloc/free of varying shapes fragments the cache badly enough
    to OOM well before the GPU is actually full -- confirmed by a real
    Colab run that died on the 3rd image of the very first layer with
    hundreds of MB still nominally free. A no-op off CUDA (e.g. local MPS
    runs).
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def download_to_local_machine(path: Path) -> None:
    """Triggers a browser download of `path` on Colab -- a no-op (just a
    printed note) anywhere else. Called once per completed class (not
    once per layer, and not only at the very end) so a multi-hour run is
    split into several downloadable checkpoints instead of one all-or-
    nothing download at the finish line.
    """
    try:
        from google.colab import files

        files.download(str(path))
        print(f"  triggered a browser download of {path} to your local machine")
    except ImportError:
        print("  not running on Colab -- skipping the automatic browser download")


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3f corrected neuron attribution experiment"
        )
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    rng_seed_offset = 200  # independent of stage3a's and stage3e's own control draws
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
        for layer in NEURON_ATTRIBUTION_LAYERS:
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
                    f"{len(class_summary)}/{len(NEURON_ATTRIBUTION_LAYERS)} layers done) "
                    f"to {RESULTS_PATH}"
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
                f"{len(class_summary)}/{len(NEURON_ATTRIBUTION_LAYERS)} layers done) "
                f"to {RESULTS_PATH}"
            )
        summary[cls] = class_summary
        print(f"##### {cls!r} complete ({len(summary)}/6 classes done) #####")
        download_to_local_machine(RESULTS_PATH)

    print(f"wrote summary to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
