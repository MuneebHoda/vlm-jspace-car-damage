"""Stage 3b: cross-class ablation. Tests whether neurons identified as
"stable" for one damage class in Stage 3a also causally affect OTHER
classes' probabilities when ablated -- the follow-up to a real finding
from Stage 3a's own results: several neurons showed up as "stable" for
nearly every one of the 6 classes independently, suggesting a possible
shared/generic damage signal rather than 6 separate class-specific
circuits. Reuses Stage 3a's tested primitives without modifying them.
Runs on Colab.
"""

from __future__ import annotations

import json
import os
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
from members.alex_wu.experiments.stage3a_neuron_attribution import (
    NEURON_ATTRIBUTION_LAYERS,
    summarize_ablation_comparison,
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

STAGE3A_IMAGES_PER_CLASS = 3  # must match stage3a_neuron_attribution.IMAGES_PER_CLASS,
# so Stage 3b's "new" images never overlap the ones Stage 3a already used.
NEW_IMAGES_PER_CLASS = 10
SUMMARY_INPUT_PATH = Path(__file__).parent / "results" / "stage3a-neuron-attribution-summary.json"


def resolve_results_dir(default: Path) -> Path:
    """`default`, unless the `STAGE3_RESULTS_DIR` environment variable is
    set, in which case that path wins -- a real Colab disconnect recycles
    the WHOLE VM, wiping the default local-disk results directory
    completely (not just killing the Python process), so writing partial
    results there alone cannot survive it. Pointing this at a mounted
    Google Drive path (e.g. `/content/drive/MyDrive/...`) is what actually
    survives a disconnect: Drive persists across a VM recycle, the VM's
    local disk does not.
    """
    override = os.environ.get("STAGE3_RESULTS_DIR")
    return Path(override) if override else default


SUMMARY_OUTPUT_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage3b-cross-class-ablation-summary.json"
)


def resolve_layers(default: list[int]) -> list[int]:
    """`default`, unless the `STAGE3B_LAYERS` environment variable is set to
    a comma-separated list of layer numbers, in which case only those
    layers run -- lets a resumed run do just the layers that didn't finish
    before a disconnect, instead of redoing layers whose results are
    already safely in hand.
    """
    override = os.environ.get("STAGE3B_LAYERS")
    if not override:
        return default
    return [int(layer.strip()) for layer in override.split(",")]


def load_existing_results(path: Path) -> dict[str, Any]:
    """The JSON already at `path`, or `{}` if nothing is there yet -- a
    resumed run (e.g. `STAGE3B_LAYERS=28,34` after earlier layers already
    finished and were saved) merges its newly-run layers into this instead
    of overwriting whatever finished before.
    """
    if not path.exists():
        return {}
    with path.open() as file:
        return cast(dict[str, Any], json.load(file))


def extract_neuron_sets(
    summary: dict[str, Any], cls: str, layer: int
) -> tuple[list[int], list[int]]:
    """The (stable_neurons, control_neurons) index lists Stage 3a already
    found for (cls, layer), read back out of its saved summary JSON -- layer
    is looked up by its string form, matching json.dump's own
    key-stringification of the int layer numbers Stage 3a used. Returns
    ([], []) if the class or layer is missing, or if Stage 3a found no
    stable neurons for that cell (both real, valid outcomes, not errors --
    Stage 3a's own saved data already contains some empty cells).
    """
    class_entry = summary.get(cls, {})
    layer_entry = class_entry.get(str(layer), {})
    return (
        list(layer_entry.get("stable_neurons", [])),
        list(layer_entry.get("control_neurons", [])),
    )


def renormalize_over_classes(logits: Tensor, target_token_ids: list[int]) -> Tensor:
    """Log-probabilities for `target_token_ids`, renormalized so they sum to
    1 among THEMSELVES (not the whole vocabulary) -- `log_softmax` computed
    on the subset, not sliced out of a full-vocabulary `log_softmax`. This
    is what tells "ablation moved probability mass BETWEEN the 6 classes"
    apart from "ablation just suppressed the whole answer generically,
    which drags every class's whole-vocabulary log-probability down
    together and would look identical to a shared causal signal without
    being one." Returns a tensor the same length as `target_token_ids`, in
    the same order.
    """
    return torch.log_softmax(logits[target_token_ids], dim=-1)


def ablate_neurons_logits(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    neuron_indices: list[int],
    final_position: int,
    device: torch.device,
) -> Tensor:
    """The full logits vector at `final_position`, after zeroing
    `neuron_indices` in `layer`'s MLP activation across the whole sequence --
    the same ablation stage3a_neuron_attribution.ablate_neurons_logprob
    performs, but returning the whole vocabulary distribution instead of one
    token's log-probability, so a single ablated forward pass can be read
    out for several different target classes at once (this stage's whole
    point: checking whether one class's neurons move OTHER classes'
    probabilities too, not just their own). An empty `neuron_indices` list
    ablates nothing -- indexing a tensor's last dimension with an empty
    index tensor is a documented no-op in PyTorch, so this same function
    also serves as the "no ablation" baseline read when called with `[]`.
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
    return logits[0, final_position].detach().float().cpu()


def _final_position(prepared: PreparedQwenInput) -> int:
    """The position whose logits predict the forced-choice answer's first
    token -- `positions.pre_generation`, NOT `positions.final_user`. Same
    convention, same reasoning, as stage3a_neuron_attribution._final_position
    (redefined locally per this project's underscore-import convention).
    """
    return int(prepared.positions.pre_generation[0].item())


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit(
            "set CARDD_ROOT before running the stage 3b cross-class ablation experiment"
        )
    cardd_root = Path(config.paths.cardd_root)

    if not SUMMARY_INPUT_PATH.exists():
        raise SystemExit(
            f"stage 3b needs stage 3a's results JSON at {SUMMARY_INPUT_PATH} -- "
            "upload your downloaded stage3a-neuron-attribution-summary.json to that "
            "exact path on this Colab instance before running stage 3b"
        )
    with SUMMARY_INPUT_PATH.open() as file:
        stage3a_summary = json.load(file)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    proxy_words = tuple(CLASS_PROXY_WORDS.values())
    candidates = single_token_candidates(tokenizer, proxy_words)
    target_token_ids = {
        cls: candidates[word] for cls, word in CLASS_PROXY_WORDS.items() if word in candidates
    }
    for cls, word in CLASS_PROXY_WORDS.items():
        if word not in candidates:
            print(
                f"##### {cls}: proxy word {word!r} is not single-token, "
                "dropping as a target class #####"
            )

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    # Pool NEW test images across every class -- the whole point of the
    # cross-class test is to see whether ablating one class's neurons moves
    # OTHER classes' probabilities, so every image is scored against all 6
    # target classes regardless of the image's own true label.
    test_images = []
    for cls in CLASS_PROXY_WORDS:
        class_images = [
            image for image in split.images if image.eligible and image.labels == (cls,)
        ][STAGE3A_IMAGES_PER_CLASS : STAGE3A_IMAGES_PER_CLASS + NEW_IMAGES_PER_CLASS]
        if len(class_images) < NEW_IMAGES_PER_CLASS:
            print(
                f"##### {cls}: only found {len(class_images)} new eligible images "
                f"(wanted {NEW_IMAGES_PER_CLASS}) -- proceeding with what's available #####"
            )
        test_images.extend(class_images)
    print(f"##### pooled {len(test_images)} test images across all classes #####")

    # Ordered once, reused for every renormalize_over_classes call so the
    # subset log-probabilities always line up with target_classes by index.
    target_classes = list(target_token_ids.keys())
    target_ids_list = [target_token_ids[cls] for cls in target_classes]

    prepared_per_image = []
    for image in test_images:
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
        final_position = _final_position(prepared)
        with torch.enable_grad():
            baseline_logits_raw = gradient_logits(model, prepared, device=device)
        baseline_logits = baseline_logits_raw[0, final_position].float().detach().cpu()
        baseline_log_probs = F.log_softmax(baseline_logits, dim=-1)
        baseline_log_probs_renorm = renormalize_over_classes(baseline_logits, target_ids_list)
        prepared_per_image.append(
            (image, prepared, final_position, baseline_log_probs, baseline_log_probs_renorm)
        )

    SUMMARY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = cast(dict[str, object], load_existing_results(SUMMARY_OUTPUT_PATH))
    if results:
        print(
            f"##### resuming: {len(results)} layer(s) already in "
            f"{SUMMARY_OUTPUT_PATH} will be kept #####"
        )

    layers_to_run = resolve_layers(NEURON_ATTRIBUTION_LAYERS)
    print(f"##### running layers: {layers_to_run} #####")

    for layer in layers_to_run:
        layer_results: dict[str, object] = {}

        for source_cls in CLASS_PROXY_WORDS:
            stable, control = extract_neuron_sets(stage3a_summary, source_cls, layer)
            if not stable:
                print(
                    f"##### layer {layer} source={source_cls!r}: no stable neurons in "
                    "stage 3a's data, skipping #####"
                )
                continue

            stable_drops: dict[str, list[float]] = {cls: [] for cls in target_classes}
            control_drops: dict[str, list[float]] = {cls: [] for cls in target_classes}
            stable_drops_renorm: dict[str, list[float]] = {cls: [] for cls in target_classes}
            control_drops_renorm: dict[str, list[float]] = {cls: [] for cls in target_classes}
            per_image: list[dict[str, object]] = []

            for (
                image,
                prepared,
                final_position,
                baseline_log_probs,
                baseline_log_probs_renorm,
            ) in prepared_per_image:
                stable_logits = ablate_neurons_logits(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=stable,
                    final_position=final_position,
                    device=device,
                )
                stable_log_probs = F.log_softmax(stable_logits, dim=-1)
                stable_log_probs_renorm = renormalize_over_classes(stable_logits, target_ids_list)

                control_logits = ablate_neurons_logits(
                    model,
                    prepared,
                    architecture,
                    layer=layer,
                    neuron_indices=control,
                    final_position=final_position,
                    device=device,
                )
                control_log_probs = F.log_softmax(control_logits, dim=-1)
                control_log_probs_renorm = renormalize_over_classes(control_logits, target_ids_list)

                image_stable_drops: dict[str, float] = {}
                image_control_drops: dict[str, float] = {}
                image_stable_drops_renorm: dict[str, float] = {}
                image_control_drops_renorm: dict[str, float] = {}
                for i, target_cls in enumerate(target_classes):
                    target_token_id = target_token_ids[target_cls]
                    baseline_lp = float(baseline_log_probs[target_token_id].item())
                    stable_lp = float(stable_log_probs[target_token_id].item())
                    control_lp = float(control_log_probs[target_token_id].item())
                    stable_drops[target_cls].append(baseline_lp - stable_lp)
                    control_drops[target_cls].append(baseline_lp - control_lp)
                    image_stable_drops[target_cls] = baseline_lp - stable_lp
                    image_control_drops[target_cls] = baseline_lp - control_lp

                    baseline_lp_renorm = float(baseline_log_probs_renorm[i].item())
                    stable_lp_renorm = float(stable_log_probs_renorm[i].item())
                    control_lp_renorm = float(control_log_probs_renorm[i].item())
                    stable_drops_renorm[target_cls].append(baseline_lp_renorm - stable_lp_renorm)
                    control_drops_renorm[target_cls].append(baseline_lp_renorm - control_lp_renorm)
                    image_stable_drops_renorm[target_cls] = baseline_lp_renorm - stable_lp_renorm
                    image_control_drops_renorm[target_cls] = baseline_lp_renorm - control_lp_renorm

                per_image.append(
                    {
                        "image_id": image.identity,
                        "true_labels": list(image.labels),
                        "stable_drops": image_stable_drops,
                        "control_drops": image_control_drops,
                        "stable_drops_renorm": image_stable_drops_renorm,
                        "control_drops_renorm": image_control_drops_renorm,
                    }
                )

            target_summaries: dict[str, object] = {}
            for target_cls in target_classes:
                comparison = summarize_ablation_comparison(
                    0.0, stable_drops[target_cls], control_drops[target_cls]
                )
                comparison_renorm = summarize_ablation_comparison(
                    0.0, stable_drops_renorm[target_cls], control_drops_renorm[target_cls]
                )
                target_summaries[target_cls] = {
                    **comparison,
                    "n_images": len(prepared_per_image),
                    "mean_stable_drop_renorm": comparison_renorm["mean_stable_drop"],
                    "mean_control_drop_renorm": comparison_renorm["mean_control_drop"],
                    "stable_minus_control_renorm": comparison_renorm["stable_minus_control"],
                }
                print(
                    f"  layer {layer} source={source_cls!r} target={target_cls!r}: "
                    f"stable-control={comparison['stable_minus_control']:.4f} "
                    f"(renorm={comparison_renorm['stable_minus_control']:.4f})"
                )

            layer_results[source_cls] = {
                "stable_neurons": stable,
                "control_neurons": control,
                "targets": target_summaries,
                "per_image": per_image,
            }

        results[str(layer)] = layer_results

        # Write after every layer, not only at the very end -- an overnight
        # Colab disconnect or crash mid-run loses nothing finished so far,
        # instead of losing the whole experiment's output.
        with SUMMARY_OUTPUT_PATH.open("w") as file:
            json.dump(results, file, indent=2, sort_keys=True)
        print(
            f"wrote partial summary ({len(results)} layer(s) total, this run covers "
            f"{layers_to_run}) to {SUMMARY_OUTPUT_PATH}"
        )

    print(f"wrote summary to {SUMMARY_OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
