"""Stage 2: scaled-up, bug-fixed causal lens-coordinate swap on Qwen2.5-VL-3B for
CarDD, reusing Stage 1's tested primitives. Fixes two concrete issues found in
teammate Chenxin's exploratory notebook (qwen_vl_cardd_demo.ipynb, read-only
reference, not modified): a malformed multi-token swap target, and testing only
one fixed late layer instead of a depth sweep. Runs at bf16, never 4-bit
quantized, to avoid a quantization confound in the exact-gradient computation.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    ALREADY_USED_IMAGES,
    CLASS_PROXY_WORDS,
    jacobian_vjp_sensitivity,
    single_token_candidates,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, CardDSplit, load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage0_cardd_baseline._TORCH_DTYPES / stage1_jlens_pilot._TORCH_DTYPES
# (both private, so redefined here rather than importing an underscore-prefixed
# name across modules).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

NUM_IMAGES = 40

# Same fractional depths Stage 1 uses, for direct comparability with the
# discovery-controls layer choice.
LAYER_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)

# Stage 2b: every layer from the last confirmed 0%-success point (27) through
# the practical ceiling (34 -- this project's sweep_layers clamps to
# num_layers - 2, so 34 is as deep as the hooking convention reaches, not 35)
# -- localizes Stage 2's sharp 0%->50% jump instead of guessing where it is.
LOCALIZATION_LAYERS = [27, 28, 29, 30, 31, 32, 33, 34]

# Stage 2c: run at layer 32 (where strict success first plateaus in Stage 2b)
# and layer 34 (deepest reachable layer, where the repetition-loop artifact
# appeared) -- not the full Stage 2b depth sweep, since Stage 2c spends its
# larger compute budget on covering every target per source class instead.
PAIRING_LAYERS = [32, 34]

# Stage 1's check-4-confound analysis found these words anomalously
# favored/disfavored by the Step-B gradient method regardless of image
# content (see members/alex_wu/plans/2026-09-22-stage2b-layer-localization.md,
# Finding 4). Stage 2c tests whether a "favored" SOURCE class resists being
# swapped away from regardless of target, not just resists the one fixed
# target Stage 2b happened to test it against.
FAVORED_SOURCE_CLASSES = frozenset({"lamp broken", "tire flat"})
DISFAVORED_SOURCE_CLASSES = frozenset({"dent", "scratch"})

FORCED_CHOICE_PROMPT_TEMPLATE = (
    "Look at the damage on the car in this image. Choose exactly ONE label "
    "from this list that best describes it: {labels}. Respond with ONLY that "
    "exact label, copied verbatim from the list -- no extra words, no "
    "punctuation, no explanation."
)


def pick_distinct_images(
    split: CardDSplit, *, count: int, exclude: frozenset[str]
) -> list[CardDImage]:
    """Return the first `count` eligible images (any label), skipping any whose
    identity is in `exclude`. Unlike Stage 1's pick_distinct_labeled_images, not
    restricted to one class -- Stage 2's "source class" is whatever the model
    itself answers, not a class chosen in advance.
    """
    matching = [image for image in split.images if image.eligible and image.identity not in exclude]
    if len(matching) < count:
        raise ValueError(f"only {len(matching)} eligible unused images, need {count}")
    return matching[:count]


def determine_target_class(source_class: str) -> str:
    """The next class after `source_class` in EXPECTED_DAMAGE_CLASSES order,
    wrapping around -- deterministic, never the source class itself, so a run
    is exactly reproducible rather than depending on a random target pick.
    """
    ordered = list(EXPECTED_DAMAGE_CLASSES)
    if source_class not in ordered:
        raise ValueError(f"{source_class!r} is not a recognized CarDD class")
    index = ordered.index(source_class)
    return ordered[(index + 1) % len(ordered)]


def swap_succeeded(swapped_answer: str, target_class: str) -> bool:
    """Whether the swapped generation's forced-choice answer matches the target
    class label exactly, ignoring case and surrounding whitespace.
    """
    return swapped_answer.strip().lower() == target_class.strip().lower()


def partial_success(swapped_answer: str, target_proxy_word: str) -> bool:
    """True if the target class's single-token proxy word (its distinctive
    substring, e.g. "flat" for "tire flat") appears anywhere in the swapped
    answer, case-insensitively -- catches blended answers like "lamp flat" or
    "tire dent" that swap_succeeded's exact match records as plain failures.
    """
    return target_proxy_word.strip().lower() in swapped_answer.lower()


def other_classes(source_class: str) -> list[str]:
    """Every CarDD class except `source_class`, in EXPECTED_DAMAGE_CLASSES
    order -- the full candidate-target set for testing whether a source class
    resists being swapped away from regardless of which target it's pushed
    toward (Stage 2b's favored/disfavored-source hypothesis), rather than
    just resisting the one fixed next-in-rotation target determine_target_class
    would pick.
    """
    ordered = list(EXPECTED_DAMAGE_CLASSES)
    if source_class not in ordered:
        raise ValueError(f"{source_class!r} is not a recognized CarDD class")
    return [candidate for candidate in ordered if candidate != source_class]


class SwapTrial(NamedTuple):
    """One (image, layer, target_class) swap trial's outcome -- the unit both
    aggregation functions below group and count.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def classify_source_group(source_class: str) -> str:
    """ "favored", "disfavored", or "neither", per Stage 1's check-4-confound
    finding -- the grouping aggregate_success_by_source_group splits on.
    """
    if source_class in FAVORED_SOURCE_CLASSES:
        return "favored"
    if source_class in DISFAVORED_SOURCE_CLASSES:
        return "disfavored"
    return "neither"


def _rate_bucket(total: int, succeeded: int, partial_succeeded: int) -> dict[str, float]:
    return {
        "total": total,
        "success_rate": succeeded / total if total else 0.0,
        "partial_success_rate": partial_succeeded / total if total else 0.0,
    }


def aggregate_success_by_layer(
    trials: Sequence[SwapTrial], layers: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Strict and partial success rate per layer, pooled across every target
    and source class -- comparable in shape to Stage 2/2b's existing
    success_rate_by_layer summary field, now pooling every target per source.
    """
    counts = {layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers}
    for trial in trials:
        bucket = counts[trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): _rate_bucket(
            counts[layer]["total"], counts[layer]["succeeded"], counts[layer]["partial_succeeded"]
        )
        for layer in layers
    }


def aggregate_success_by_source_group(
    trials: Sequence[SwapTrial], layers: Sequence[int]
) -> dict[str, dict[str, dict[str, float]]]:
    """Strict and partial success rate per layer, split by whether the
    SOURCE class is Stage 1's "favored" set, "disfavored" set, or neither --
    the direct test of the Stage 2b hypothesis: a "favored" source resisting
    swaps regardless of target should show a low rate here across all 5
    targets, not just against one fixed one.
    """
    groups = ("favored", "disfavored", "neither")
    counts = {
        layer: {group: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for group in groups}
        for layer in layers
    }
    for trial in trials:
        bucket = counts[trial.layer][classify_source_group(trial.source_class)]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            group: _rate_bucket(
                counts[layer][group]["total"],
                counts[layer][group]["succeeded"],
                counts[layer][group]["partial_succeeded"],
            )
            for group in groups
        }
        for layer in layers
    }


def apply_swap(tensor: Tensor, src_direction: Tensor, tgt_direction: Tensor) -> Tensor:
    """h <- h - (h.s_hat)*s_hat + (h.s_hat)*t_hat -- project out the source
    direction's component and replace it with the same-magnitude component
    along the target direction, broadcasting src/tgt (last-dim unit vectors)
    across every position in `tensor`. Same formula as Chenxin's apply_swap in
    qwen_vl_cardd_demo.ipynb, written independently here.
    """
    coefficient = (tensor * src_direction).sum(dim=-1, keepdim=True)
    return tensor - coefficient * src_direction + coefficient * tgt_direction


@contextmanager
def scoped_swap_hooks(swaps: Mapping[nn.Module, tuple[Tensor, Tensor]]) -> Iterator[None]:
    """Install a forward hook on every module key in `swaps`, applying
    apply_swap with that module's own (src_direction, tgt_direction) pair, for
    as long as this context manager is active -- covers prefill and every
    generated token during a model.generate() call, matching Chenxin's
    vlm_jlens_swap structure (one direction pair per layer, computed once
    before generation starts).
    """

    def make_hook(src: Tensor, tgt: Tensor) -> Callable[[nn.Module, object, object], object]:
        def _hook(_module: nn.Module, _inputs: object, output: object) -> object:
            hidden = cast(Tensor, output[0] if isinstance(output, tuple) else output)
            swapped = apply_swap(hidden, src, tgt)
            return (swapped, *output[1:]) if isinstance(output, tuple) else swapped

        return _hook

    handles = [
        module.register_forward_hook(make_hook(src, tgt)) for module, (src, tgt) in swaps.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() (not part of nn.Module's static
    interface, so dynamically dispatched like inference_logits/gradient_logits
    in vlm_jspace.models.qwen_vl)."""
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def _forced_choice_answer(
    model: nn.Module,
    processor: object,
    image: Image.Image,
    device: torch.device,
) -> tuple[str, PreparedQwenInput]:
    """Ask the forced-choice question via real model.generate(); returns the
    decoded answer and the PreparedQwenInput used (reused for the swapped
    regeneration so the prompt is identical).
    """
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)
    prepared = prepare_qwen_input(processor, model.config, prompt, image=image)
    with torch.no_grad():
        generated = _generate(model, **prepared.on(device), max_new_tokens=16)
    input_length = prepared.on(device)["input_ids"].shape[1]
    new_tokens = generated[:, input_length:]
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    answer = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    return answer, prepared


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2 lens-swap pilot")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images = pick_distinct_images(split, count=NUM_IMAGES, exclude=frozenset(ALREADY_USED_IMAGES))

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)

    layers = PAIRING_LAYERS
    print(f"layer set: {layers}, targets per image: all other classes")

    trials: list[SwapTrial] = []
    results: list[dict[str, object]] = []

    for image in images:
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        baseline_answer, prepared = _forced_choice_answer(model, processor, pil_image, device)
        source_class = baseline_answer.strip().lower()
        if source_class not in CLASS_PROXY_WORDS:
            print(
                f"##### image={image.identity}: baseline answer {baseline_answer!r} "
                "not a CarDD class, skipping"
            )
            continue
        source_word = CLASS_PROXY_WORDS[source_class]
        if source_word not in candidates:
            print(f"##### image={image.identity}: source proxy word not single-token, skipping")
            continue
        final_position = int(prepared.positions.final_user[0].item())
        targets = other_classes(source_class)

        print(f"##### image={image.identity}: baseline={source_class!r} targets={targets} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "source_class": source_class,
            "targets": targets,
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

                with scoped_swap_hooks({layer_module: (source_unit, target_unit)}):
                    with torch.no_grad():
                        swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                swapped_answer = tokenizer.batch_decode(
                    swapped_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                succeeded = swap_succeeded(swapped_answer, target_class)
                partially_succeeded = partial_success(swapped_answer, target_word)
                print(
                    f"  layer {layer} target={target_class!r}: swapped_answer="
                    f"{swapped_answer!r} succeeded={succeeded} partial={partially_succeeded}"
                )
                per_target[target_class] = {
                    "swapped_answer": swapped_answer,
                    "succeeded": succeeded,
                    "partial_succeeded": partially_succeeded,
                }
                trials.append(
                    SwapTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        succeeded=succeeded,
                        partial_succeeded=partially_succeeded,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    n_evaluated = len(results)
    print(
        f"\n##### summary over {n_evaluated} evaluated images, "
        f"{len(trials)} total swap trials #####"
    )

    success_rate_by_layer = aggregate_success_by_layer(trials, layers)
    success_by_source_group = aggregate_success_by_source_group(trials, layers)

    summary: dict[str, object] = {
        "num_images_requested": NUM_IMAGES,
        "num_images_evaluated": n_evaluated,
        "num_trials": len(trials),
        "layers": layers,
        "success_rate_by_layer": success_rate_by_layer,
        "success_by_source_group": success_by_source_group,
        "results": results,
    }
    for layer in layers:
        layer_stats = success_rate_by_layer[str(layer)]
        print(
            f"  layer {layer}: {layer_stats['success_rate']:.0%} strict, "
            f"{layer_stats['partial_success_rate']:.0%} partial, "
            f"over {int(layer_stats['total'])} trials"
        )
        for group in ("favored", "disfavored", "neither"):
            group_stats = success_by_source_group[str(layer)][group]
            print(
                f"    source group={group}: {group_stats['success_rate']:.0%} strict, "
                f"{group_stats['partial_success_rate']:.0%} partial, "
                f"over {int(group_stats['total'])} trials"
            )

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2c-favored-source-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
