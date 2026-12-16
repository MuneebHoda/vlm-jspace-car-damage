"""Stage 2f: Stage 2d found that avoiding the "favored" primary proxy word
dramatically improves multi-word-source swap-away success (condition 1 ->
2/3), but found no consistent winner between using the secondary word alone
(condition 2) and Gram-projecting both words together (condition 3) -- so
Stage 2d never actually validated a GOOD way to represent a two-word
concept jointly, only "avoid the bad word". This stage asks: does
Stage 2e's now-fixed joint-teacher-forced mechanism (one real backward
pass on the two words' joint log-probability, correctly tapped) make a
better two-word SOURCE direction than Stage 2d's two approaches, when used
to swap AWAY FROM a two-word source class instead of INTO a two-word
target class? Reuses Stage 1, Stage 2, Stage 2d, and Stage 2e's tested
primitives without modifying any of them. Designed to run on Colab,
matching Stage 2d's exact experimental scope for a direct comparison.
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
    other_classes,
    partial_success,
    scoped_swap_hooks,
    swap_succeeded,
)
from members.alex_wu.experiments.stage2d_proxy_validity import (
    KNOWN_MULTI_WORD_SOURCE_IMAGES,
    PROXY_VALIDITY_LAYERS,
    SECONDARY_PROXY_WORDS,
)
from members.alex_wu.experiments.stage2e_multi_token_target import joint_teacher_forced_direction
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

# Stage 2d's own condition 1 (primary-proxy-word-only, Stage 2c's original
# method), 2 (secondary word alone), and 3 (Gram-projected combined) --
# quoted from the real Colab run recorded in
# members/alex_wu/plans/2026-09-30-stage2d-proxy-validity-test.md's Outcome
# section, not re-derived. Strict success rate per class per layer.
STAGE_2D_BASELINE = {
    "glass shatter": {
        "32": {"condition_1": 0.10, "condition_2": 0.386, "condition_3": 0.457},
        "34": {"condition_1": 0.229, "condition_2": 0.614, "condition_3": 0.50},
    },
    "lamp broken": {
        "32": {"condition_1": 0.0, "condition_2": 0.55, "condition_3": 0.50},
        "34": {"condition_1": 0.15, "condition_2": 0.60, "condition_3": 0.60},
    },
    "tire flat": {
        "32": {"condition_1": 0.0, "condition_2": 0.20, "condition_3": 0.133},
        "34": {"condition_1": 0.067, "condition_2": 0.267, "condition_3": 0.60},
    },
}


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


class JointSourceTrial(NamedTuple):
    """One (image, layer, target_class) trial's outcome using the new joint
    source direction -- condition 4, to compare directly against Stage 2d's
    condition 1/2/3 for the same source class and layer.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def aggregate_joint_source_trials(
    trials: list[JointSourceTrial], source_classes: list[str], layers: list[int]
) -> dict[str, dict[str, dict[str, float]]]:
    """Strict and partial success rate per source class per layer, pooled
    across every target class -- the same shape Stage 2d's
    aggregate_proxy_validity uses for condition 1/2/3, so condition 4's
    numbers line up directly against STAGE_2D_BASELINE.
    """
    counts = {
        source_class: {
            layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers
        }
        for source_class in source_classes
    }
    for trial in trials:
        bucket = counts[trial.source_class][trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        source_class: {
            str(layer): {
                "total": counts[source_class][layer]["total"],
                "success_rate": (
                    counts[source_class][layer]["succeeded"] / counts[source_class][layer]["total"]
                    if counts[source_class][layer]["total"]
                    else 0.0
                ),
                "partial_success_rate": (
                    counts[source_class][layer]["partial_succeeded"]
                    / counts[source_class][layer]["total"]
                    if counts[source_class][layer]["total"]
                    else 0.0
                ),
            }
            for layer in layers
        }
        for source_class in source_classes
    }


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2f joint-source experiment")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images_by_id = {image.image_id: image for image in split.images}

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    secondary_words = tuple(SECONDARY_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words + secondary_words)

    source_classes = list(SECONDARY_PROXY_WORDS)
    layers = PROXY_VALIDITY_LAYERS
    trials: list[JointSourceTrial] = []
    results: list[dict[str, object]] = []

    for image_id, source_class in KNOWN_MULTI_WORD_SOURCE_IMAGES:
        image = images_by_id[image_id]
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")

        primary_word = CLASS_PROXY_WORDS[source_class]
        secondary_word = SECONDARY_PROXY_WORDS[source_class]
        if primary_word not in candidates or secondary_word not in candidates:
            print(f"##### image={image.identity}: a proxy word is not single-token, skipping")
            continue

        labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
        prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = int(prepared.positions.final_user[0].item())
        targets = other_classes(source_class)

        # Audit the hardcoded source_class against a fresh unswapped
        # forced-choice query -- same precedent as stage2d_proxy_validity.py
        # and stage2e_multi_token_target.py: recorded, never acted on, but
        # must be visible rather than silently baked in.
        with torch.no_grad():
            baseline_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
        baseline_input_length = prepared.on(device)["input_ids"].shape[1]
        baseline_answer = tokenizer.batch_decode(
            baseline_ids[:, baseline_input_length:], skip_special_tokens=True
        )[0].strip()
        baseline_matches_known = baseline_answer.strip().lower() == source_class.strip().lower()
        if not baseline_matches_known:
            print(
                f"##### image={image.identity}: WARNING baseline answer "
                f"{baseline_answer!r} does not match the known source class "
                f"{source_class!r} -- trials below are still recorded under "
                "the known class, but this mismatch should be investigated #####"
            )

        print(f"##### image={image.identity}: source={source_class!r} targets={targets} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "baseline_answer": baseline_answer,
            "baseline_matches_known_source_class": baseline_matches_known,
            "source_class": source_class,
            "targets": targets,
            "per_layer": per_layer,
        }
        # Natural label word order (e.g. "glass shatter" = secondary word
        # "glass" first, primary word "shattered" second) -- same convention
        # Stage 2e's main() uses for target_token_ids.
        source_token_ids = [candidates[secondary_word], candidates[primary_word]]

        for layer in layers:
            with torch.enable_grad():
                joint_source_direction = joint_teacher_forced_direction(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_ids=source_token_ids,
                    device=device,
                )
            joint_source_unit = (joint_source_direction / joint_source_direction.norm()).to(
                device=device, dtype=dtype
            )
            layer_module = architecture.decoder_blocks[layer]

            per_target: dict[str, object] = {}
            for target_class in targets:
                target_word = CLASS_PROXY_WORDS[target_class]
                if target_word not in candidates:
                    print(
                        f"  layer {layer} target={target_class!r}: proxy word not "
                        "single-token, skipping"
                    )
                    continue
                with torch.enable_grad():
                    target_direction = jacobian_vjp_sensitivity(
                        model,
                        prepared,
                        architecture,
                        source_layer=layer,
                        target_token_id=candidates[target_word],
                        final_position=final_position,
                        device=device,
                    )
                target_unit = (target_direction / target_direction.norm()).to(
                    device=device, dtype=dtype
                )

                with scoped_swap_hooks({layer_module: (joint_source_unit, target_unit)}):
                    with torch.no_grad():
                        swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                swapped_answer = tokenizer.batch_decode(
                    swapped_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                succeeded = swap_succeeded(swapped_answer, target_class)
                partially_succeeded = partial_success(swapped_answer, target_word)

                print(
                    f"  layer {layer} target={target_class!r}: swapped_answer={swapped_answer!r} "
                    f"succeeded={succeeded} partial={partially_succeeded}"
                )
                per_target[target_class] = {
                    "swapped_answer": swapped_answer,
                    "succeeded": succeeded,
                    "partial_succeeded": partially_succeeded,
                }
                trials.append(
                    JointSourceTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        succeeded=succeeded,
                        partial_succeeded=partially_succeeded,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    summary_by_class = aggregate_joint_source_trials(trials, source_classes, layers)

    print(f"\n##### summary over {len(results)} images, {len(trials)} total trials #####")
    for source_class in source_classes:
        for layer in layers:
            new_stats = summary_by_class[source_class][str(layer)]
            baseline_stats = STAGE_2D_BASELINE[source_class][str(layer)]
            new_total = int(new_stats["total"])
            print(
                f"  {source_class} layer {layer}: condition 4 (joint) "
                f"{new_stats['success_rate']:.1%} strict over {new_total} trials -- "
                f"Stage 2d: condition 1 {baseline_stats['condition_1']:.1%}, "
                f"condition 2 {baseline_stats['condition_2']:.1%}, "
                f"condition 3 {baseline_stats['condition_3']:.1%}"
            )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "summary_by_class": summary_by_class,
        "stage_2d_baseline": STAGE_2D_BASELINE,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2f-joint-source-direction-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
