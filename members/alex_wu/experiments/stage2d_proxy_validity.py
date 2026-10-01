"""Stage 2d: does the single-token proxy word fully represent a two-word CarDD
class, or is Stage 2c's "resistant source class" finding really an artifact
of an incomplete proxy direction? Tests "lamp broken", "tire flat", and
"glass shatter" -- the only three classes whose label needs two words --
by also computing a direction for each class's SECOND word (never used
anywhere before this stage) and comparing three swap conditions: removing
only the existing single proxy-word direction (condition 1, already measured
in Stage 2c, not re-run here), removing only the second word's direction
(condition 2), and removing both at once (condition 3). Reuses Stage 1 and
Stage 2/2b/2c's tested primitives without modifying either file.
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
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Mirrors stage0_cardd_baseline._TORCH_DTYPES / stage1_jlens_pilot._TORCH_DTYPES
# / stage2_lens_swap._TORCH_DTYPES (all private, so redefined here rather than
# importing an underscore-prefixed name across modules -- same convention
# those modules already follow with each other).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# The single-token proxy word CLASS_PROXY_WORDS already uses for each class
# covers only HALF of the three two-word labels' meaning. This is the other
# half -- the word CLASS_PROXY_WORDS does not already represent.
SECONDARY_PROXY_WORDS: dict[str, str] = {
    "lamp broken": " lamp",
    "tire flat": " tire",
    "glass shatter": " glass",
}

# The exact 21 Stage 2c images whose baseline (source) class was one of the
# three two-word classes, read directly from the real Stage 2c Colab run
# transcript -- hardcoded rather than re-derived via a forced-choice query,
# since Stage 2c already established these images' baseline classification
# and re-querying risks a different answer on a non-deterministic rerun.
KNOWN_MULTI_WORD_SOURCE_IMAGES: list[tuple[int, str]] = [
    (38, "lamp broken"),
    (47, "lamp broken"),
    (136, "lamp broken"),
    (192, "lamp broken"),
    (58, "tire flat"),
    (60, "tire flat"),
    (80, "tire flat"),
    (35, "glass shatter"),
    (89, "glass shatter"),
    (91, "glass shatter"),
    (102, "glass shatter"),
    (103, "glass shatter"),
    (159, "glass shatter"),
    (166, "glass shatter"),
    (167, "glass shatter"),
    (176, "glass shatter"),
    (177, "glass shatter"),
    (186, "glass shatter"),
    (187, "glass shatter"),
    (193, "glass shatter"),
    (205, "glass shatter"),
]

PROXY_VALIDITY_LAYERS = [32, 34]


def apply_multi_source_swap(
    tensor: Tensor, src_directions: Sequence[Tensor], tgt_direction: Tensor
) -> Tensor:
    """h <- h - proj_span(h) + (sum of proj coefficients) * t_hat -- the
    natural generalization of stage2_lens_swap.apply_swap to more than one
    source direction. `proj_span(h)` is the TRUE projection of h onto the
    subspace spanned by all of `src_directions`, found by solving the Gram
    system `(S^T S) c = S^T h` for the joint coefficients `c` -- not by
    subtracting each direction's own dot-product independently, which
    double-counts (or, for correlated directions, can sign-flip) whatever
    component the directions share. With exactly one source direction the
    Gram system is the 1x1 identity and this reduces to the identical
    formula apply_swap already uses; with orthogonal source directions the
    Gram system is already diagonal and the joint solve gives the same
    per-direction coefficients independent subtraction would have.
    """
    stacked = torch.stack(list(src_directions), dim=0)  # (K, D)
    # torch.linalg.solve's LU factorization has no bf16 kernel on CPU or CUDA
    # -- every direction/hidden-state tensor in this project runs in bf16, so
    # solve in float32 and cast the coefficients back to the caller's dtype.
    gram = (stacked @ stacked.mT).to(torch.float32)  # (K, K)
    projections = torch.stack([(tensor * src).sum(dim=-1) for src in src_directions], dim=-1).to(
        torch.float32
    )  # (..., K)
    coefficients = (
        torch.linalg.solve(gram, projections.unsqueeze(-1)).squeeze(-1).to(tensor.dtype)
    )  # (..., K)
    removed = torch.zeros_like(tensor)
    for i, src in enumerate(src_directions):
        removed = removed + coefficients[..., i : i + 1] * src
    total_coefficient = coefficients.sum(dim=-1, keepdim=True)
    return cast(Tensor, tensor - removed + total_coefficient * tgt_direction)


@contextmanager
def scoped_multi_source_swap_hooks(
    swaps: Mapping[nn.Module, tuple[Sequence[Tensor], Tensor]],
) -> Iterator[None]:
    """Install a forward hook on every module key in `swaps`, applying
    apply_multi_source_swap with that module's own (src_directions, tgt)
    pair, for as long as this context manager is active -- the multi-source
    sibling of stage2_lens_swap.scoped_swap_hooks, same hook-per-module
    contract, same tuple-output handling.
    """

    def make_hook(
        src_directions: Sequence[Tensor], tgt: Tensor
    ) -> Callable[[nn.Module, object, object], object]:
        def _hook(_module: nn.Module, _inputs: object, output: object) -> object:
            hidden = cast(Tensor, output[0] if isinstance(output, tuple) else output)
            swapped = apply_multi_source_swap(hidden, src_directions, tgt)
            return (swapped, *output[1:]) if isinstance(output, tuple) else swapped

        return _hook

    handles = [
        module.register_forward_hook(make_hook(src_directions, tgt))
        for module, (src_directions, tgt) in swaps.items()
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


class ProxyValidityTrial(NamedTuple):
    """One (image, layer, target_class, condition) trial's outcome -- the
    unit aggregate_proxy_validity groups and counts. `condition` is
    "secondary_only" (removed only the class's second word's direction) or
    "combined" (removed both the existing proxy word's direction and the
    second word's direction together).
    """

    source_class: str
    layer: int
    target_class: str
    condition: str
    succeeded: bool
    partial_succeeded: bool


_PROXY_VALIDITY_CONDITIONS = ("secondary_only", "combined")


def _rate_bucket(total: int, succeeded: int, partial_succeeded: int) -> dict[str, float]:
    return {
        "total": total,
        "success_rate": succeeded / total if total else 0.0,
        "partial_success_rate": partial_succeeded / total if total else 0.0,
    }


def aggregate_proxy_validity(
    trials: Sequence[ProxyValidityTrial], layers: Sequence[int], source_classes: Sequence[str]
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Strict and partial success rate per source class, per layer, per
    condition -- the direct comparison that answers whether removing both
    word directions (condition "combined") recovers meaningfully more
    success than removing only the second word alone (condition
    "secondary_only"), for each of the three two-word classes.
    """
    counts = {
        cls: {
            layer: {
                cond: {"total": 0, "succeeded": 0, "partial_succeeded": 0}
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }
    for trial in trials:
        bucket = counts[trial.source_class][trial.layer][trial.condition]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        cls: {
            str(layer): {
                cond: _rate_bucket(
                    counts[cls][layer][cond]["total"],
                    counts[cls][layer][cond]["succeeded"],
                    counts[cls][layer][cond]["partial_succeeded"],
                )
                for cond in _PROXY_VALIDITY_CONDITIONS
            }
            for layer in layers
        }
        for cls in source_classes
    }


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() (not part of nn.Module's static
    interface, so dynamically dispatched) -- mirrors
    stage2_lens_swap._generate, redefined here per this codebase's own
    convention of not importing underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2d proxy-validity test")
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
    for source_class, word in SECONDARY_PROXY_WORDS.items():
        if word not in candidates:
            print(
                f"##### {source_class}: secondary proxy word {word!r} is not "
                "single-token, trials for this class will be skipped #####"
            )

    layers = PROXY_VALIDITY_LAYERS
    trials: list[ProxyValidityTrial] = []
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
        # forced-choice query -- recorded, never acted on. If this model
        # build/environment classifies the image differently than the real
        # Stage 2c run did, every trial for this image is still labeled
        # with the ORIGINAL (possibly stale) source_class below; this is a
        # deliberate choice (re-deriving and acting on a new classification
        # risks silently changing which images qualify), but the mismatch
        # must be visible in the output rather than silently baked in.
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
                f"{source_class!r} from the Stage 2c run -- trials below are "
                "still recorded under the known class, but this mismatch "
                "should be investigated before trusting them #####"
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
        for layer in layers:
            with torch.enable_grad():
                primary_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[primary_word],
                    final_position=final_position,
                    device=device,
                )
                secondary_direction = jacobian_vjp_sensitivity(
                    model,
                    prepared,
                    architecture,
                    source_layer=layer,
                    target_token_id=candidates[secondary_word],
                    final_position=final_position,
                    device=device,
                )
            primary_unit = (primary_direction / primary_direction.norm()).to(
                device=device, dtype=dtype
            )
            secondary_unit = (secondary_direction / secondary_direction.norm()).to(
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

                # Condition 2: secondary word's direction only.
                with scoped_swap_hooks({layer_module: (secondary_unit, target_unit)}):
                    with torch.no_grad():
                        secondary_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                secondary_answer = tokenizer.batch_decode(
                    secondary_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                secondary_succeeded = swap_succeeded(secondary_answer, target_class)
                secondary_partial = partial_success(secondary_answer, target_word)

                # Condition 3: primary and secondary directions combined.
                with scoped_multi_source_swap_hooks(
                    {layer_module: ([primary_unit, secondary_unit], target_unit)}
                ):
                    with torch.no_grad():
                        combined_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                combined_answer = tokenizer.batch_decode(
                    combined_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                combined_succeeded = swap_succeeded(combined_answer, target_class)
                combined_partial = partial_success(combined_answer, target_word)

                print(
                    f"  layer {layer} target={target_class!r}: "
                    f"secondary_only={secondary_answer!r} (succeeded={secondary_succeeded}) "
                    f"combined={combined_answer!r} (succeeded={combined_succeeded})"
                )
                per_target[target_class] = {
                    "secondary_only": {
                        "swapped_answer": secondary_answer,
                        "succeeded": secondary_succeeded,
                        "partial_succeeded": secondary_partial,
                    },
                    "combined": {
                        "swapped_answer": combined_answer,
                        "succeeded": combined_succeeded,
                        "partial_succeeded": combined_partial,
                    },
                }
                trials.append(
                    ProxyValidityTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        condition="secondary_only",
                        succeeded=secondary_succeeded,
                        partial_succeeded=secondary_partial,
                    )
                )
                trials.append(
                    ProxyValidityTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        condition="combined",
                        succeeded=combined_succeeded,
                        partial_succeeded=combined_partial,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    source_classes = list(SECONDARY_PROXY_WORDS)
    summary_by_class = aggregate_proxy_validity(trials, layers, source_classes)

    print(f"\n##### summary over {len(results)} images, {len(trials)} total new trials #####")
    for source_class in source_classes:
        for layer in layers:
            for condition in ("secondary_only", "combined"):
                stats = summary_by_class[source_class][str(layer)][condition]
                print(
                    f"  {source_class} layer {layer} [{condition}]: "
                    f"{stats['success_rate']:.0%} strict, {stats['partial_success_rate']:.0%} "
                    f"partial, over {int(stats['total'])} trials"
                )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "summary_by_class": summary_by_class,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2d-proxy-validity-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
