"""Stage 1 scale-up: does lamp broken's near-tie with weather (see
plans/2026-09-17-stage1-remaining-classes.md's check-4 confound update --
validation:35 lost by 0.8%, validation:38 by 0.2%) hold up with more images,
or was it a 2-image coincidence? Reuses every piece of stage1_jlens_pilot.py
unchanged -- only the target class and sample count differ from the
original 4-class run.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import (
    ALREADY_USED_IMAGES,
    CLASS_PROXY_WORDS,
    DAMAGE_WORD_CANDIDATES,
    DECISION_RULE_LAYER,
    RANDOM_LABEL_CANDIDATES,
    evaluate_decision_rule,
    pick_distinct_labeled_images,
    run_image,
    single_token_candidates,
    sweep_layers,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
)

TARGET_CLASS = "lamp broken"
PROXY_WORD = CLASS_PROXY_WORDS[TARGET_CLASS]

# lamp broken's own two images from the remaining-classes round (validation:35,
# validation:38) are already collected and scored -- excluded here so this
# run picks genuinely new images to add to that sample, not repeats.
ALREADY_USED_FOR_LAMP_BROKEN: frozenset[str] = ALREADY_USED_IMAGES | {
    "validation:35",
    "validation:38",
}

# Brings the total lamp-broken sample from 2 to 8 images.
NEW_SAMPLE_COUNT = 6

# Mirrors stage0_cardd_baseline._TORCH_DTYPES / stage1_jlens_pilot._TORCH_DTYPES
# (both private, so redefined here rather than importing an underscore-prefixed
# name across modules -- same reasoning as those two files use for each other).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _require_module(value: object, label: str) -> nn.Module:
    """Narrow a dynamically-fetched attribute to a Module, mirroring
    stage1_jlens_pilot._require_module."""
    if not isinstance(value, nn.Module):
        raise TypeError(f"{label} must be a torch module")
    return value


def _require_tensor(value: object, label: str) -> torch.Tensor:
    """Narrow a dynamically-fetched attribute to a Tensor, mirroring
    stage1_jlens_pilot._require_tensor."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a tensor")
    return value


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the lamp-broken scale-up")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    images = pick_distinct_labeled_images(
        split,
        TARGET_CLASS,
        count=NEW_SAMPLE_COUNT,
        exclude=frozenset(ALREADY_USED_FOR_LAMP_BROKEN),
    )

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    lm_head = _require_module(model.lm_head, "model.lm_head")
    lm_head_weight = _require_tensor(lm_head.weight, "lm_head.weight")

    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    all_words = DAMAGE_WORD_CANDIDATES + RANDOM_LABEL_CANDIDATES
    candidates = single_token_candidates(tokenizer, all_words)
    print(f"single-token candidates: {candidates}")

    layers = sweep_layers(architecture.num_layers, fractions=(0.1, 0.25, 0.5, 0.75, 0.9))
    print(
        f"##### class={TARGET_CLASS!r} proxy={PROXY_WORD!r} "
        f"images={[i.identity for i in images]} #####"
    )

    for image in images:
        record = run_image(
            image,
            cardd_root,
            model=model,
            processor=processor,
            architecture=architecture,
            lm_head=lm_head,
            lm_head_weight=lm_head_weight,
            layers=layers,
            candidates=candidates,
            device=device,
            dtype=dtype,
        )
        outcome = evaluate_decision_rule(record, PROXY_WORD, layer=DECISION_RULE_LAYER)
        print(f"  decision rule for {image.identity}: passed={outcome.passed_count}/4 {outcome}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
