"""Stage 2e: can a multi-token TARGET direction -- computed via a joint
teacher-forced log-probability, one real backward pass -- recover any of
the swap-into success Stage 2c found to be exactly 0% for CarDD's three
two-word classes (lamp broken, tire flat, glass shatter) under the
existing single-proxy-word injection? Reuses Stage 1, Stage 2, and
Stage 2d's tested primitives without modifying any of them. Runs locally
on this machine's MPS backend, not on Colab.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
import torch.nn.functional as F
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
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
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

# The 18 Stage 2c images whose baseline (source) class is dent or scratch --
# both already shown by Stage 2c's own data to swap away easily regardless
# of target, so isolating the target side of the multi-token question here
# doesn't get confounded by source-side resistance. Hardcoded from the real
# Stage 2c run transcript, same precedent Stage 2d already established.
KNOWN_EASY_SOURCE_IMAGES: list[tuple[int, str]] = [
    (54, "dent"),
    (59, "dent"),
    (83, "dent"),
    (84, "dent"),
    (86, "dent"),
    (130, "dent"),
    (149, "dent"),
    (156, "dent"),
    (157, "dent"),
    (17, "scratch"),
    (24, "scratch"),
    (25, "scratch"),
    (97, "scratch"),
    (105, "scratch"),
    (107, "scratch"),
    (109, "scratch"),
    (110, "scratch"),
    (137, "scratch"),
]

TWO_WORD_TARGET_CLASSES = ["lamp broken", "tire flat", "glass shatter"]
TARGET_INJECTION_LAYERS = [32, 34]

# Stage 2c's own baseline for this exact slice of its data (source class in
# {dent, scratch}, target class one of the three two-word classes) -- quoted
# here, not re-derived, so the comparison in this stage's own printed output
# doesn't require looking anything up separately.
STAGE_2C_BASELINE = {
    "32": {"total": 54, "success_rate": 0.0, "partial_success_rate": 6 / 54},
    "34": {"total": 54, "success_rate": 0.0, "partial_success_rate": 36 / 54},
}


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Call the model's own .generate() -- mirrors stage2_lens_swap._generate,
    redefined here per this codebase's own convention of not importing
    underscore-prefixed names across modules.
    """
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def extend_prepared_input(
    prepared: PreparedQwenInput, target_token_ids: Sequence[int]
) -> PreparedQwenInput:
    """Append `target_token_ids` to the end of `input_ids` (and extend
    `attention_mask` with 1s, and `mm_token_type_ids` with 0s -- text-token
    type -- if that field is present), leaving every other `model_inputs`
    key untouched. This simulates the model having just been handed those
    tokens as the next ones in the sequence (teacher forcing), so a
    downstream forward pass's logits at each new position are the model's
    real next-token predictions conditioned on everything before them,
    including any earlier appended target tokens.
    """
    targets = torch.tensor(
        [list(target_token_ids)],
        device=prepared.model_inputs["input_ids"].device,
        dtype=prepared.model_inputs["input_ids"].dtype,
    )
    extended = dict(prepared.model_inputs)
    extended["input_ids"] = torch.cat([extended["input_ids"], targets], dim=1)
    extended["attention_mask"] = torch.cat(
        [
            extended["attention_mask"],
            torch.ones_like(targets, dtype=extended["attention_mask"].dtype),
        ],
        dim=1,
    )
    if "mm_token_type_ids" in extended:
        type_ids = extended["mm_token_type_ids"]
        extended["mm_token_type_ids"] = torch.cat(
            [type_ids, torch.zeros_like(targets, dtype=type_ids.dtype)], dim=1
        )
    return PreparedQwenInput(model_inputs=extended, positions=prepared.positions)


def _teacher_forcing_start(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the FIRST token extend_prepared_input
    appends -- the last index of `prepared`'s ORIGINAL sequence, before any
    tokens are appended. This is deliberately NOT `final_position`
    (`positions.final_user`, the last user-text token): this project's chat
    template always inserts assistant-prefix/closing tokens (e.g. "<|im_end|>
    \\n<|im_start|>assistant\\n") between the final user token and the real
    end of the prepared sequence, so the appended target tokens land several
    positions after final_user, not right after it. Using final_user here
    would silently read logits from the wrong, pre-boilerplate position.
    """
    return int(prepared.model_inputs["input_ids"].shape[1]) - 1


def joint_teacher_forced_direction(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    source_layer: int,
    target_token_ids: Sequence[int],
    device: torch.device,
) -> Tensor:
    """The multi-token sibling of stage1_jlens_pilot.jacobian_vjp_sensitivity:
    one real backward pass of the TEACHER-FORCED JOINT log-probability of
    generating `target_token_ids` in sequence right after `prepared`'s
    original end, with respect to the hidden state at `source_layer`,
    position `_teacher_forcing_start(prepared)`. For
    target_token_ids = [t1, t2, ...], the logit predicting t1 is at that
    position (conditioned on everything up to and including the original
    prompt), the logit predicting t2 is at that position + 1 (conditioned
    on t1 now being in context, via teacher forcing), and so on -- the sum
    of each token's real log-probability at its own position is the joint
    sequence log-probability.

    The gradient is extracted at the SAME position
    (`_teacher_forcing_start`), not at `positions.final_user` as an earlier
    version of this function did. Tapping at `final_user` measured a real
    gradient norm about 400x smaller than tapping here (0.0014 vs 0.55 on a
    real prompt, confirmed empirically) -- `final_user` sits several
    positions before the sequence's real end once chat-template/assistant-
    prefix boilerplate is counted, so the gradient had to cross that
    boilerplate span and arrived heavily attenuated. Tapping at
    `_teacher_forcing_start` instead means the readout and the tap are the
    same position for t1 (the gradient is just the standard single-position
    classifier gradient jacobian_vjp_sensitivity also uses, generalized to
    a summed joint log-probability for t2, t3, ... which additionally
    depend on t1 through later positions' causal attention). With a
    single-token target this degenerates to exactly
    jacobian_vjp_sensitivity's own computation in spirit (a log-probability
    rather than a raw logit, same position for both tap and readout).
    """
    teacher_forcing_start = _teacher_forcing_start(prepared)
    extended = extend_prepared_input(prepared, target_token_ids)
    spec = ResidualHookSpec(name="source", layer=source_layer)
    with scoped_decoder_residual_hooks(
        architecture.decoder_blocks, [spec], mode="gradient", gradient_root_layer=source_layer
    ) as trace:
        logits = gradient_logits(model, extended, device=device)
        log_probability = cast(Tensor, 0.0)
        for offset, token_id in enumerate(target_token_ids):
            position_logits = logits[0, teacher_forcing_start + offset].float()
            log_probability = log_probability + F.log_softmax(position_logits, dim=-1)[token_id]
        (gradient,) = torch.autograd.grad(log_probability, trace.activations["source"])
    return gradient[0, teacher_forcing_start].detach().float().cpu()


class TargetInjectionTrial(NamedTuple):
    """One (image, layer, target_class) trial's outcome using the new
    joint-teacher-forced target direction. Every trial in this stage has a
    source class in {dent, scratch} (chosen because Stage 2c already shows
    these swap away easily regardless of target) and a target class in the
    three two-word classes -- so, unlike Stage 2c/2d, there is no separate
    per-source-class or per-condition breakdown here; aggregate_target_injection
    pools across source and target class, keeping only layer as a dimension.
    """

    source_class: str
    layer: int
    target_class: str
    succeeded: bool
    partial_succeeded: bool


def aggregate_target_injection(
    trials: Sequence[TargetInjectionTrial], layers: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Strict and partial success rate per layer, pooled across every
    (source, target) pair -- the number to compare directly against Stage
    2c's known baseline for this same slice of the data (dent/scratch
    sources, two-word targets): 0% strict at both layers, 11.1%/66.7%
    partial at layers 32/34.
    """
    counts = {layer: {"total": 0, "succeeded": 0, "partial_succeeded": 0} for layer in layers}
    for trial in trials:
        bucket = counts[trial.layer]
        bucket["total"] += 1
        bucket["succeeded"] += int(trial.succeeded)
        bucket["partial_succeeded"] += int(trial.partial_succeeded)
    return {
        str(layer): {
            "total": counts[layer]["total"],
            "success_rate": (
                counts[layer]["succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
            "partial_success_rate": (
                counts[layer]["partial_succeeded"] / counts[layer]["total"]
                if counts[layer]["total"]
                else 0.0
            ),
        }
        for layer in layers
    }


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 2e target-injection experiment")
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
    for target_class in TWO_WORD_TARGET_CLASSES:
        for word in (CLASS_PROXY_WORDS[target_class], SECONDARY_PROXY_WORDS[target_class]):
            if word not in candidates:
                print(
                    f"##### {target_class}: proxy word {word!r} is not single-token, "
                    "trials for this target will be skipped #####"
                )

    layers = TARGET_INJECTION_LAYERS
    trials: list[TargetInjectionTrial] = []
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

        # Audit the hardcoded source_class against a fresh unswapped
        # forced-choice query -- recorded, never acted on. Same precedent as
        # stage2d_proxy_validity.py: a different model build/environment
        # (this stage runs locally on MPS, unlike Stage 2c/2d's Colab/CUDA
        # runs) could classify the image differently than the transcript
        # these IDs were hardcoded from, and that mismatch must be visible
        # in the output rather than silently baked in.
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

        print(f"##### image={image.identity}: source={source_class!r} #####")
        per_layer: dict[str, object] = {}
        image_result: dict[str, object] = {
            "image": image.identity,
            "baseline_answer": baseline_answer,
            "baseline_matches_known_source_class": baseline_matches_known,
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

                with scoped_swap_hooks({layer_module: (source_unit, target_unit)}):
                    with torch.no_grad():
                        swapped_ids = _generate(model, **prepared.on(device), max_new_tokens=16)
                input_length = prepared.on(device)["input_ids"].shape[1]
                swapped_answer = tokenizer.batch_decode(
                    swapped_ids[:, input_length:], skip_special_tokens=True
                )[0].strip()
                succeeded = swap_succeeded(swapped_answer, target_class)
                partially_succeeded = partial_success(swapped_answer, primary_word)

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
                    TargetInjectionTrial(
                        source_class=source_class,
                        layer=layer,
                        target_class=target_class,
                        succeeded=succeeded,
                        partial_succeeded=partially_succeeded,
                    )
                )
            per_layer[str(layer)] = per_target
        results.append(image_result)

    summary_by_layer = aggregate_target_injection(trials, layers)

    partial_metric_note = (
        "strict and partial are NOT nested: partial_success() checks for "
        "CLASS_PROXY_WORDS's primary word (e.g. ' shattered' for glass "
        "shatter) as a substring, which is not a substring of the full "
        "class label itself for stem-mismatched classes (e.g. 'glass "
        "shatter' does not contain 'shattered') -- a trial can succeed "
        "strictly without counting as partial. A drop in partial rate "
        "alongside a rise in strict rate is this metric artifact, not a "
        "regression."
    )
    print(f"\n##### summary over {len(results)} images, {len(trials)} total trials #####")
    print(f"  note: {partial_metric_note}")
    for layer in layers:
        new_stats = summary_by_layer[str(layer)]
        baseline_stats = STAGE_2C_BASELINE[str(layer)]
        new_total = int(new_stats["total"])
        baseline_total = int(baseline_stats["total"])
        print(
            f"  layer {layer}: NEW method {new_stats['success_rate']:.1%} strict, "
            f"{new_stats['partial_success_rate']:.1%} partial, over {new_total} trials "
            f"-- Stage 2c baseline was {baseline_stats['success_rate']:.1%} strict, "
            f"{baseline_stats['partial_success_rate']:.1%} partial, over {baseline_total} trials"
        )

    summary: dict[str, object] = {
        "num_images": len(results),
        "num_trials": len(trials),
        "layers": layers,
        "summary_by_layer": summary_by_layer,
        "stage_2c_baseline": STAGE_2C_BASELINE,
        "partial_metric_note": partial_metric_note,
        "results": results,
    }
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "stage2e-multi-token-target-summary.json"
    with output_path.open("w") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(f"wrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
