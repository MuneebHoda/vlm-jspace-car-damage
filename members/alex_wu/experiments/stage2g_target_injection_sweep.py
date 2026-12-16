"""Stage 2g: now that Stage 2e's joint-teacher-forced target injection is
confirmed to work (63.0%/57.4% strict at layers 32/34, vs Stage 2c's 0%
baseline), where else -- and how strong an injection -- does it work best?
Sweeps a wider layer range and a range of injection magnitudes (the target
direction scaled above its own unit length before the swap), on the same
18-image, three-two-word-target design Stage 2e used. Reuses Stage 1,
Stage 2, and Stage 2e's tested primitives without modifying any of them.
Runs locally on this machine's MPS backend, not on Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    jacobian_vjp_sensitivity,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import (
    FORCED_CHOICE_PROMPT_TEMPLATE,
    partial_success,
    scoped_swap_hooks,
    swap_succeeded,
)
from members.alex_wu.experiments.stage2d_proxy_validity import SECONDARY_PROXY_WORDS
from members.alex_wu.experiments.stage2e_multi_token_target import (
    KNOWN_EASY_SOURCE_IMAGES,
    TWO_WORD_TARGET_CLASSES,
    joint_teacher_forced_direction,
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

# Candidate layers to sweep -- filtered against the real model's
# architecture.num_layers at runtime (skip-and-print if out of range,
# rather than assuming this model build has at least this many layers).
SWEEP_LAYERS = [20, 24, 28, 30, 32, 34]

# Injection magnitude: the target unit direction is scaled by this factor
# before the swap (apply_swap's formula is
# h <- h - coefficient*src_hat + coefficient*tgt_hat, so scaling tgt_hat
# scales only the injected component, not the removed one). 1.0 matches
# Stage 2e's own un-scaled result exactly, included here as a reference
# point inside this same sweep.
MAGNITUDE_SCALES = [1.0, 1.5, 2.0, 3.0]


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


class TargetSweepTrial(NamedTuple):
    """One (image, layer, target_class, magnitude) trial's outcome."""

    source_class: str
    layer: int
    target_class: str
    magnitude: float
    succeeded: bool
    partial_succeeded: bool


def aggregate_target_sweep(
    trials: list[TargetSweepTrial], layers: list[int], magnitudes: list[float]
) -> dict[str, dict[str, dict[str, float]]]:
    """Strict and partial success rate per layer per magnitude, pooled
    across every (source, target) pair.
    """
    counts = {
        layer: {
            magnitude: {"total": 0, "succeeded": 0, "partial_succeeded": 0}
            for magnitude in magnitudes
        }
        for layer in layers
    }
    for trial in trials:
        bucket = counts[trial.layer][trial.magnitude]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            str(magnitude): {
                "total": counts[layer][magnitude]["total"],
                "success_rate": (
                    counts[layer][magnitude]["succeeded"] / counts[layer][magnitude]["total"]
                    if counts[layer][magnitude]["total"]
                    else 0.0
                ),
                "partial_success_rate": (
                    counts[layer][magnitude]["partial_succeeded"]
                    / counts[layer][magnitude]["total"]
                    if counts[layer][magnitude]["total"]
                    else 0.0
                ),
            }
            for magnitude in magnitudes
        }
        for layer in layers
    }


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2g sweep experiment")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images_by_id = {image.image_id: image for image in split.images}

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    layers = [layer for layer in SWEEP_LAYERS if layer < architecture.num_layers]
    skipped_layers = [layer for layer in SWEEP_LAYERS if layer >= architecture.num_layers]
    if skipped_layers:
        print(
            f"##### skipping layers {skipped_layers}: out of range for this "
            f"model's {architecture.num_layers} layers #####"
        )
    magnitudes = MAGNITUDE_SCALES

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    secondary_words = tuple(SECONDARY_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words + secondary_words)
    for target_class in TWO_WORD_TARGET_CLASSES:
        for word in (CLASS_PROXY_WORDS[target_class], SECONDARY_PROXY_WORDS[target_class]):
            if word not in candidates:
                print(
                    f"##### {target_class}: proxy word {word!r} is not single-token, "
                    "trials for this target will be skipped #####"
                )

    trials: list[TargetSweepTrial] = []
    results: list[dict[str, object]] = []

    for image_id, source_class in KNOWN_EASY_SOURCE_IMAGES:
        image = images_by_id[image_id]
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")

        source_word = CLASS_PROXY_WORDS[source_class]
        if source_word not in candidates:
            print(f"##### image={image.identity}: source proxy word not single-token, skipping")
            continue

        labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
        prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = int(prepared.positions.final_user[0].item())

        print(f"##### image={image.identity}: source={source_class!r} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "per_layer": per_layer,
        }
        for layer in layers:
            with torch.enable_grad():
                source_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[source_word],
                    final_position=final_position,
                    device=device,
                )
            source_unit = (source_direction / source_direction.norm()).to(
                device=device, dtype=dtype
            )
            layer_module = architecture.decoder_blocks[layer]

            per_target: dict[str, object] = {}
            for target_class in TWO_WORD_TARGET_CLASSES:
                primary_word = CLASS_PROXY_WORDS[target_class]
                secondary_word = SECONDARY_PROXY_WORDS[target_class]
                if primary_word not in candidates or secondary_word not in candidates:
                    print(
                        f"  layer {layer} target={target_class!r}: proxy word not "
                        "single-token, skipping"
                    )
                    continue
                target_token_ids = [candidates[secondary_word], candidates[primary_word]]

                # Computed ONCE per (image, layer, target) -- the backward
                # pass doesn't depend on magnitude, only the swap's scale
                # does, so reusing this across every magnitude in the sweep
                # avoids a redundant backward pass per scale.
                with torch.enable_grad():
                    target_direction = joint_teacher_forced_direction(
                        model,
                        prepared,
                        architecture,
                        source_layer=layer,
                        target_token_ids=target_token_ids,
                        device=device,
                    )
                target_unit = (target_direction / target_direction.norm()).to(
                    device=device, dtype=dtype
                )

                per_magnitude: dict[str, object] = {}
                for magnitude in magnitudes:
                    scaled_target = target_unit * magnitude
                    with scoped_swap_hooks({layer_module: (source_unit, scaled_target)}):
                        with torch.no_grad():
                            swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                    input_length = prepared.on(device)["input_ids"].shape[1]
                    swapped_answer = tokenizer.batch_decode(
                        swapped_ids[:, input_length:], skip_special_tokens=True
                    )[0].strip()
                    succeeded = swap_succeeded(swapped_answer, target_class)
                    partially_succeeded = partial_success(swapped_answer, primary_word)

                    print(
                        f"  layer {layer} target={target_class!r} magnitude={magnitude}: "
                        f"swapped_answer={swapped_answer!r} succeeded={succeeded} "
                        f"partial={partially_succeeded}"
                    )
                    per_magnitude[str(magnitude)] = {
                        "swapped_answer": swapped_answer,
                        "succeeded": succeeded,
                        "partial_succeeded": partially_succeeded,
                    }
                    trials.append(
                        TargetSweepTrial(
                            source_class=source_class,
                            layer=layer,
                            target_class=target_class,
                            magnitude=magnitude,
                            succeeded=succeeded,
                            partial_succeeded=partially_succeeded,
                        )
                    )
                per_target[target_class] = per_magnitude
            per_layer[str(layer)] = per_target
        results.append(image_result)

    summary_by_layer_magnitude = aggregate_target_sweep(trials, layers, magnitudes)

    print(f"\n##### summary over {len(results)} images, {len(trials)} total trials #####")
    for layer in layers:
        for magnitude in magnitudes:
            stats = summary_by_layer_magnitude[str(layer)][str(magnitude)]
            total = int(stats["total"])
            print(
                f"  layer {layer} magnitude {magnitude}: {stats['success_rate']:.1%} strict, "
                f"{stats['partial_success_rate']:.1%} partial, over {total} trials"
            )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "magnitudes": magnitudes,
        "summary_by_layer_magnitude": summary_by_layer_magnitude,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2g-target-injection-sweep-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
