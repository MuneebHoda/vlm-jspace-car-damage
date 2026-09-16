"""Stage 1 broad scan: first-emergence layer for each of the six CarDD damage
classes, using only the cheap Step A logit-lens readout (no gradients) --
a breadth-first complement to stage1_jlens_pilot.py's deep, control-checked
dive on a single concept (crack), which found the layer-9 signal there was
mostly prompt-specific rather than concept-specific. This scan is meant to
surface which (if any) class/layer combination is worth that same deep
control treatment next -- it does not itself validate anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_labeled_image,
    resolve_device,
)
from members.alex_wu.experiments.stage1_jlens_pilot import (
    readout_logits,
    single_token_candidates,
    sweep_layers,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES, load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# One single-token proxy word per official CarDD class (docs/milestones.md's
# own tokenizer-audit language: "one-token targets for dent, scratch, and
# crack, and attribute/part pairs for glass shatter, tire flat, and lamp
# broken" -- these are exactly that kind of proxy, not the literal class name).
CLASS_PROXY_WORDS: dict[str, str] = {
    "crack": " crack",
    "dent": " dent",
    "scratch": " scratch",
    "glass shatter": " shattered",
    "tire flat": " flat",
    "lamp broken": " broken",
}

# Mirrors stage1_jlens_pilot._TORCH_DTYPES (private there, so redefined here
# rather than importing another module's underscore-prefixed name).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _require_module(value: object, label: str) -> nn.Module:
    """Narrow a dynamically-fetched attribute, mirroring stage1_jlens_pilot's helper."""
    if not isinstance(value, nn.Module):
        raise TypeError(f"{label} must be a torch module")
    return value


def first_emergence_layer(
    scores_by_layer: dict[str, dict[str, float]], target_word: str, *, top_k: int = 1
) -> int | None:
    """Return the smallest layer (by numeric value) where `target_word` ranks in
    the top `top_k` scores, or None if it never does.
    """
    for layer in sorted(scores_by_layer, key=int):
        scores = scores_by_layer[layer]
        if target_word not in scores:
            raise ValueError(f"target word {target_word!r} missing from layer {layer} scores")
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_words = [word for word, _ in ranked[:top_k]]
        if target_word in top_words:
            return int(layer)
    return None


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the class scan")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    lm_head = _require_module(model.lm_head, "model.lm_head")

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    candidates = single_token_candidates(tokenizer, tuple(CLASS_PROXY_WORDS.values()))
    print(f"single-token proxy candidates: {candidates}")

    layers = sweep_layers(
        architecture.num_layers,
        fractions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    )

    results: dict[str, object] = {}
    for damage_class in EXPECTED_DAMAGE_CLASSES:
        proxy_word = CLASS_PROXY_WORDS[damage_class]
        if proxy_word not in candidates:
            print(f"skip {damage_class!r}: proxy word {proxy_word!r} is not single-token")
            continue

        image = pick_labeled_image(split, damage_class)
        pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
        prepared = prepare_qwen_input(processor, model.config, LABEL_FREE_PROMPT, image=pil_image)
        final_position = int(prepared.positions.final_user[0].item())

        specs = [ResidualHookSpec(name=f"layer_{layer}", layer=layer) for layer in layers]
        with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
            model(**prepared.on(device), use_cache=False, return_dict=True)

        scores_by_layer: dict[str, dict[str, float]] = {}
        for layer in layers:
            hidden = trace.activations[f"layer_{layer}"][0, final_position].to(device, dtype=dtype)
            logits = readout_logits(hidden, architecture.final_norm, lm_head).float()
            scores_by_layer[str(layer)] = {
                word: float(logits[token_id]) for word, token_id in candidates.items()
            }

        top1 = first_emergence_layer(scores_by_layer, proxy_word, top_k=1)
        top3 = first_emergence_layer(scores_by_layer, proxy_word, top_k=3)
        print(
            f"class={damage_class!r} image={image.identity} proxy={proxy_word!r} "
            f"first_top1={top1} first_top3={top3}"
        )
        for layer in layers:
            ranked = sorted(
                scores_by_layer[str(layer)].items(), key=lambda item: item[1], reverse=True
            )
            print(f"  layer {layer}: {ranked}")

        results[damage_class] = {
            "image": image.identity,
            "image_labels": list(image.labels),
            "proxy_word": proxy_word,
            "first_emergence_top1": top1,
            "first_emergence_top3": top3,
            "scores_by_layer": scores_by_layer,
        }

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "class-scan.json"
    with output_path.open("w") as file:
        json.dump(results, file, indent=2, sort_keys=True)
    print(f"wrote results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
