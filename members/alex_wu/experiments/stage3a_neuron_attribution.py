"""Stage 3a: neuron-level attribution. For each of CarDD's 6 damage
classes, find which individual MLP neurons (not full hidden-state
directions) most causally drive that class's forced-choice prediction, at
several layers spanning the model's full depth. Reuses Stage 1 and Stage
2's tested primitives without modifying them. Runs on Colab.
"""

from __future__ import annotations

import json
import random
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

NEURON_ATTRIBUTION_LAYERS = [4, 10, 16, 22, 28, 34]
IMAGES_PER_CLASS = 3
TOP_K = 20
STABILITY_MIN_IMAGES = 2
RANDOM_SEED = 0


def top_k_neuron_indices(gradients: Tensor, k: int) -> list[int]:
    """The indices of the k neurons with the largest |gradient|, ties broken
    by lowest index first (torch.topk's own tie-break behavior).
    """
    _, indices = torch.topk(gradients.abs(), k)
    return [int(i) for i in indices.tolist()]


def neuron_gradients(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The per-neuron IMPORTANCE score (gradient x activation, not raw
    gradient alone) of `target_token_id`'s log-probability at
    `final_position`, for every one of the 11008 MLP neurons at `layer`, in
    one real backward pass -- the neuron-level sibling of
    stage1_jlens_pilot.jacobian_vjp_sensitivity, which does the same thing
    for the 2048-dim residual stream direction instead. Hooks
    `architecture.decoder_blocks[layer].mlp.down_proj` directly: the shared
    residual-stream hook helper in src/vlm_jspace/models/hooks.py only
    supports whole-decoder-block [batch, seq, hidden] outputs, not an
    internal MLP submodule's activation, so this stage writes its own hook
    instead of stretching or modifying that shared abstraction.

    Multiplying by the actual activation (not just ranking by |gradient|)
    matters: a neuron can have a large gradient while contributing almost
    nothing to the forward pass, because its activation is near zero --
    ranking such a neuron highly in Phase 1 would send Phase 2 to ablate a
    neuron that was never going to show much of a drop anyway, since
    zeroing an already-near-zero value changes little. gradient x
    activation is the standard first-order (Taylor) approximation of how
    much the log-probability would actually change if this neuron's
    activation were zeroed -- it is a cheap, non-circular proxy for exactly
    what Phase 2's real ablation measures, not an unrelated quantity.
    """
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
        logits = gradient_logits(model, prepared, device=device)
        log_probability = F.log_softmax(logits[0, final_position].float(), dim=-1)[target_token_id]
        (gradient,) = torch.autograd.grad(log_probability, captured["neurons"])
        activation = captured["neurons"].detach()
    finally:
        handle.remove()
    importance = gradient * activation
    return importance[0, final_position].detach().float().cpu()


def stable_neurons_across_images(per_image_top_k: list[list[int]], *, min_images: int) -> list[int]:
    """Neurons that appear in at least `min_images` of the per-image top-k
    lists -- the Phase 1 -> Phase 2 handoff: a cheap per-image gradient
    ranking is noisy, so only neurons that show up consistently across
    several real images become ablation candidates.
    """
    counts: dict[int, int] = {}
    for image_list in per_image_top_k:
        for neuron in set(image_list):
            counts[neuron] = counts.get(neuron, 0) + 1
    return sorted(neuron for neuron, count in counts.items() if count >= min_images)


def select_random_control_neurons(
    exclude: list[int], *, intermediate_size: int, count: int, rng: random.Random
) -> list[int]:
    """`count` neuron indices drawn from [0, intermediate_size), excluding
    `exclude` -- the control set Phase 2 ablates alongside the stable
    candidates, so "did ablating this neuron hurt the answer" can be
    compared against "does ablating ANY neuron hurt the answer about this
    much by chance".
    """
    candidates = [i for i in range(intermediate_size) if i not in set(exclude)]
    return rng.sample(candidates, count)


def ablate_neurons_logprob(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    target_token_id: int,
    final_position: int,
    device: torch.device,
) -> float:
    """The log-probability of `target_token_id` at `final_position`, after
    zeroing `neuron_indices` in `layer`'s MLP activation across the WHOLE
    sequence (a neuron is a persistent computation unit, not specific to one
    position -- zeroing it only at final_position would not test "this
    neuron never fires", it would test a different and less meaningful
    question). Forward-only, no backward pass -- but still wrapped in
    `torch.enable_grad()` because `gradient_logits` itself requires a
    grad-enabled context to run at all (confirmed this session), even
    though nothing here ever calls `.backward()`.
    """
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
            logits = gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
    log_probability = F.log_softmax(logits[0, final_position].float(), dim=-1)[target_token_id]
    return float(log_probability.item())


def summarize_ablation_comparison(
    baseline_logprob: float, stable_drops: list[float], control_drops: list[float]
) -> dict[str, float]:
    """Mean log-probability drop for the stable candidate neurons vs. an
    equal-sized random control set, and their difference -- a positive
    `stable_minus_control` means the stable neurons hurt the answer more
    than ablating random neurons does, the causal signal Phase 2 exists to
    check for. `stable_drops`/`control_drops` are ALREADY-computed drops
    (`baseline_logprob - ablate_neurons_logprob(...)`, computed by the
    caller -- see main()'s own call site), so this function is a plain
    mean of each list; `baseline_logprob` is accepted for interface
    symmetry with the caller's own bookkeeping but not used in the
    computation itself.
    """
    mean_stable = sum(stable_drops) / len(stable_drops) if stable_drops else 0.0
    mean_control = sum(control_drops) / len(control_drops) if control_drops else 0.0
    return {
        "mean_stable_drop": mean_stable,
        "mean_control_drop": mean_control,
        "stable_minus_control": mean_stable - mean_control,
    }


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation` (the last assistant-prefix index),
    NOT `positions.final_user` (the last user-text index). The two differ
    by several positions once the chat template's assistant-prefix
    boilerplate ("<|im_end|>\\n<|im_start|>assistant\\n") is counted;
    reading at final_user would measure what predicts the FIRST boilerplate
    token, not the real answer -- the same category of position bug Stage
    2e hit and fixed earlier in this project.
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 3a neuron attribution experiment")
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
                "summary": comparison,
            }
        summary[cls] = class_summary

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage3a-neuron-attribution-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
