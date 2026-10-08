"""Stage 3d: grouped ablation. Tests whether a (class, layer) cell's
stable neurons contribute INDEPENDENTLY or REDUNDANTLY when removed
together, by comparing the REAL grouped-ablation drop (all stable neurons
zeroed at once, one forward pass) against the SUM of each neuron's own
individual drop -- already recorded in Stage 3a's saved JSON, since Stage
3a ablated each stable neuron one at a time. If the grouped drop matches
the sum, the neurons act independently; smaller in magnitude than the sum
means they overlap (redundant -- removing all of them doesn't cost as
much as removing each alone would suggest); larger means synergistic. The
same comparison is run on the random control set as a baseline: a real
(grouped != additive) gap that only shows up for the STABLE neurons, not
the control set, is the actual finding -- if random neurons show the same
gap, grouped ablation is just a generic property of removing ~20 neurons
from an MLP, not something special about the neurons Stage 3a identified.
Reuses Stage 3a and Stage 3b's tested primitives without modifying them.
Runs on Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    CLASS_PROXY_WORDS,
    single_token_candidates,
)
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    ablate_neurons_logprob,
)
from members.alex_wu.experiments.stage3b_cross_class_ablation import (
    extract_neuron_sets,
    resolve_results_dir,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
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

STAGE3A_IMAGES_PER_CLASS = 3
SUMMARY_INPUT_PATH = Path(__file__).parent / "results" / "stage3a-neuron-attribution-summary.json"
SUMMARY_OUTPUT_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage3d-grouped-ablation-summary.json"
)


def sum_individual_drops(stable_drops: list[float]) -> float:
    """The additive-independence prediction for a grouped ablation -- if
    each neuron contributed independently, the combined drop would be
    exactly this sum. Trivial on its own, but named and tested so the
    comparison in main() reads as a real claim, not an inline expression.
    """
    return sum(stable_drops)


def compare_grouped_to_additive(grouped_drop: float, stable_drops: list[float]) -> dict[str, float]:
    """`additive_prediction` = sum of each neuron's own individual drop
    (already measured by Stage 3a, one neuron ablated at a time).
    `grouped_minus_additive` > 0 means ablating them all together hurts
    MORE than independence predicts (synergistic/compounding); < 0 means
    less (redundant/overlapping -- the neurons are doing some of the same
    job, so removing all of them doesn't cost as much as removing each
    alone would suggest).
    """
    additive = sum_individual_drops(stable_drops)
    return {
        "grouped_drop": grouped_drop,
        "additive_prediction": additive,
        "grouped_minus_additive": grouped_drop - additive,
    }


def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation`, NOT `positions.final_user`. Same
    convention, same reasoning, as stage3a_neuron_attribution._final_position.
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 3d grouped ablation experiment")
    cardd_root = Path(config.paths.cardd_root)

    if not SUMMARY_INPUT_PATH.exists():
        raise SystemExit(
            f"stage 3d needs stage 3a's results JSON at {SUMMARY_INPUT_PATH} -- "
            "upload your downloaded stage3a-neuron-attribution-summary.json to that "
            "exact path on this Colab instance before running stage 3d"
        )
    with SUMMARY_INPUT_PATH.open() as file:
        stage3a_summary: dict[str, Any] = json.load(file)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)
    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    results: dict[str, object] = {}

    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            print(f"##### {cls}: proxy word {word!r} is not single-token, skipping #####")
            continue
        target_token_id = candidates[word]

        # Same first image Stage 3a used for its own Phase 2 ablation check
        # for this class -- reusing it means the baseline_logprob already
        # recorded in Stage 3a's JSON is valid to reuse as-is.
        class_images = [
            image for image in split.images if image.eligible and image.labels == (cls,)
        ][:STAGE3A_IMAGES_PER_CLASS]
        if not class_images:
            print(f"##### {cls}: no eligible images found, skipping class entirely #####")
            continue

        pil_image = Image.open(cardd_root / class_images[0].relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = _final_position(prepared)

        class_results: dict[str, object] = {}
        for layer in NEURON_ATTRIBUTION_LAYERS:
            stable, control = extract_neuron_sets(stage3a_summary, cls, layer)
            if not stable:
                print(f"##### {cls} layer {layer}: no stable neurons, skipping #####")
                continue

            layer_entry = stage3a_summary[cls][str(layer)]
            baseline_logprob = float(layer_entry["baseline_logprob"])
            stable_drops = [float(drop) for drop in layer_entry["stable_drops"]]
            control_drops = [float(drop) for drop in layer_entry["control_drops"]]

            stable_grouped_ablated = ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=layer,
                neuron_indices=stable,
                target_token_id=target_token_id,
                final_position=final_position,
                device=device,
            )
            stable_grouped_drop = baseline_logprob - stable_grouped_ablated
            stable_comparison = compare_grouped_to_additive(stable_grouped_drop, stable_drops)

            control_grouped_ablated = ablate_neurons_logprob(
                model,
                prepared,
                architecture,
                layer=layer,
                neuron_indices=control,
                target_token_id=target_token_id,
                final_position=final_position,
                device=device,
            )
            control_grouped_drop = baseline_logprob - control_grouped_ablated
            control_comparison = compare_grouped_to_additive(control_grouped_drop, control_drops)

            print(
                f"  {cls} layer {layer}: stable grouped-minus-additive="
                f"{stable_comparison['grouped_minus_additive']:.4f} "
                f"control grouped-minus-additive="
                f"{control_comparison['grouped_minus_additive']:.4f}"
            )

            class_results[str(layer)] = {
                "stable_neurons": stable,
                "control_neurons": control,
                "stable": stable_comparison,
                "control": control_comparison,
            }

        results[cls] = class_results

        SUMMARY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SUMMARY_OUTPUT_PATH.open("w") as file:
            json.dump(results, file, indent=2, sort_keys=True)
        print(f"wrote partial summary ({len(results)}/6 classes) to {SUMMARY_OUTPUT_PATH}")

    print(f"wrote summary to {SUMMARY_OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
