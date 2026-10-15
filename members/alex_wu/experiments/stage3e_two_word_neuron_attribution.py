"""Stage 3e: neuron attribution for the three two-word classes (glass
shatter, lamp broken, tire flat), done correctly this time. Stage 3a/3c
ranked neurons by their effect on a SINGLE proxy word's log-probability
(" shattered", " flat", " broken") -- half of each two-word concept.
This stage reuses Stage 2e's joint teacher-forced log-probability
machinery (already validated there) and applies it at the neuron level,
the same way Stage 3a applied Stage 1's single-token VJP machinery at the
neuron level. Produces a results JSON in the exact same shape as Stage
3a's, so it can be merged with Stage 3a's (crack/dent/scratch, already
correct) to form one complete, correct 6-class dataset. Runs on Colab or
locally.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage2d_proxy_validity import SECONDARY_PROXY_WORDS
from members.alex_wu.experiments.stage2e_multi_token_target import (
    TWO_WORD_TARGET_CLASSES,
    extend_prepared_input,
)
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    RANDOM_SEED,
    STABILITY_MIN_IMAGES,
    TOP_K,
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
    QwenArchitecture,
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

IMAGES_PER_CLASS = 3  # matches stage3a's scope exactly, for the same 3 classes' worth of cost
RESULTS_PATH = (
    Path(__file__).parent / "results" / "stage3e-two-word-neuron-attribution-summary.json"
)


def _teacher_forcing_start(prepared: PreparedQwenInput) -> int:
    """Mirrors stage2e_multi_token_target._teacher_forcing_start (private
    there, so redefined here per this project's underscore-import
    convention): the position whose logits predict the FIRST token
    extend_prepared_input appends -- NOT positions.final_user, which sits
    several positions before the chat template's real end.
    """
    return int(prepared.model_inputs["input_ids"].shape[1]) - 1


def joint_neuron_gradients(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    target_token_ids: Sequence[int],
    device: torch.device,
) -> Tensor:
    """The neuron-level sibling of stage2e_multi_token_target's
    joint_teacher_forced_direction, the same way
    stage3a_neuron_attribution.neuron_gradients is the neuron-level sibling
    of stage1_jlens_pilot.jacobian_vjp_sensitivity. Teacher-forces
    `target_token_ids` (e.g. ["glass", "shattered"]'s token ids, in that
    order) onto the end of `prepared`, sums each token's real log-probability
    at its own position into one joint log-probability, and backprops that
    SINGLE joint log-probability to the captured [11008] neuron activation
    at `layer` -- one real backward pass, same cost as the single-token
    version, regardless of how many target tokens there are.
    """
    extended = extend_prepared_input(prepared, target_token_ids)
    teacher_forcing_start = _teacher_forcing_start(prepared)

    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    captured: dict[str, Tensor] = {}

    def capture_and_require_grad(
        _module: nn.Module, args: tuple[Tensor, ...]
    ) -> tuple[Tensor, ...]:
        neuron_activation = args[0].detach().requires_grad_(True)
        captured["neurons"] = neuron_activation
        return (neuron_activation, *args[1:])

    handle = down_proj.register_forward_pre_hook(capture_and_require_grad)
    try:
        logits = gradient_logits(model, extended, device=device)
        log_probability = cast(Tensor, 0.0)
        for offset, token_id in enumerate(target_token_ids):
            position_logits = logits[0, teacher_forcing_start + offset].float()
            log_probability = log_probability + F.log_softmax(position_logits, dim=-1)[token_id]
        (gradient,) = torch.autograd.grad(log_probability, captured["neurons"])
        activation = captured["neurons"].detach()
    finally:
        handle.remove()
    importance = gradient * activation
    return importance[0, teacher_forcing_start].detach().float().cpu()


def joint_ablate_neurons_logprob(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    target_token_ids: Sequence[int],
    device: torch.device,
) -> float:
    """The neuron-level sibling of joint_neuron_gradients for Phase 2:
    zeroes `neuron_indices` in `layer`'s MLP activation across the whole
    sequence (same convention as stage3a's ablate_neurons_logprob), then
    teacher-forces `target_token_ids` and reads the JOINT log-probability
    of the full two-word sequence -- not a single word's probability.
    Forward-only, no backward pass.
    """
    extended = extend_prepared_input(prepared, target_token_ids)
    teacher_forcing_start = _teacher_forcing_start(prepared)

    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    index_tensor = torch.tensor(neuron_indices, dtype=torch.long)

    def zero_neurons(_module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        ablated = args[0].clone()
        ablated[..., index_tensor] = 0.0
        return (ablated, *args[1:])

    handle = down_proj.register_forward_pre_hook(zero_neurons)
    try:
        with torch.enable_grad():
            logits = gradient_logits(model, extended, device=device)
    finally:
        handle.remove()

    log_probability = 0.0
    for offset, token_id in enumerate(target_token_ids):
        position_logits = logits[0, teacher_forcing_start + offset].float()
        log_probability += float(F.log_softmax(position_logits, dim=-1)[token_id].item())
    return log_probability


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Mirrors stage2_lens_swap._generate (private there, redefined here
    per this project's underscore-import convention). Unused by main()
    directly but kept for parity/debugging against the forced-choice setup
    every prior stage shares.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3e two-word neuron attribution experiment"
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
    secondary_words = tuple(SECONDARY_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words + secondary_words)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    rng_seed_offset = 100  # independent of stage3a's RANDOM_SEED, different control draw
    rng = random.Random(RANDOM_SEED + rng_seed_offset)

    summary: dict[str, object] = {}

    for cls in TWO_WORD_TARGET_CLASSES:
        primary_word = CLASS_PROXY_WORDS[cls]
        secondary_word = SECONDARY_PROXY_WORDS[cls]
        if primary_word not in candidates or secondary_word not in candidates:
            print(f"##### {cls}: proxy word not single-token, skipping class entirely #####")
            continue
        target_token_ids = [candidates[secondary_word], candidates[primary_word]]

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
                print(f"  layer {layer} image={image.identity}: top-{TOP_K} neurons = {top_k}")

            stable = stable_neurons_across_images(per_image_top_k, min_images=STABILITY_MIN_IMAGES)
            print(f"  layer {layer}: {len(stable)} stable neurons = {stable}")

            if not stable:
                class_summary[str(layer)] = {
                    "stable_neurons": [],
                    "summary": summarize_ablation_comparison(0.0, [], []),
                }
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
        print(f"wrote partial summary ({len(summary)}/3 classes) to {RESULTS_PATH}")

    print(f"wrote summary to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
