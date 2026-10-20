"""Demo prep (not a project stage, no TDD needed): for each of the 6
classes, check a handful of candidate photos via REAL GENERATION (not a
logit readout -- immune to the leading-space tokenization issue) and
report which ones the model answers cleanly and correctly, so the live
demo uses photos that are known, in advance, to work -- not a live gamble.
Independent of stage3e/stage3a, runs on Colab or locally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

CANDIDATES_PER_CLASS = 4

# The final, verified-safe photo pool for live demos: every identity below
# answered correctly 5/5 times on repeated generation (not just once), run
# on Colab via this script plus a 5x-repeat follow-up. crack is the weak
# link -- only one candidate out of its pool was ever safe at all, matching
# how hard this class already showed itself to be during pre-screening.
SAFE_DEMO_PHOTOS: dict[str, list[str]] = {
    "crack": ["validation:146"],
    "dent": ["validation:423", "validation:454", "validation:475"],
    "scratch": ["validation:17", "validation:24", "validation:25", "validation:97"],
    "glass shatter": ["validation:91", "validation:166", "validation:167", "validation:176"],
    "tire flat": ["validation:58", "validation:60", "validation:354"],
    "lamp broken": ["validation:136", "validation:192"],
}


def _generate(model: nn.Module, **inputs: object) -> Tensor:
    """Mirrors stage2_lens_swap._generate (private there, redefined here
    per this project's underscore-import convention)."""
    generate = cast(Any, model.generate)
    return cast(Tensor, generate(**inputs))


def main() -> int:
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this prescreen")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    inspect_qwen_architecture(model)  # not used here, but confirms the model loaded cleanly
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    labels = ", ".join(f'"{lbl}"' for lbl in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    safe_photos: dict[str, list[str]] = {}

    for cls in CLASS_PROXY_WORDS:
        class_images = [img for img in split.images if img.eligible and img.labels == (cls,)][
            :CANDIDATES_PER_CLASS
        ]
        print(f"##### class={cls!r}: testing {len(class_images)} candidates #####")
        safe_photos[cls] = []
        for image in class_images:
            pil_image = Image.open(cardd_root / image.relative_path).convert("RGB")
            prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
            with torch.no_grad():
                generated = _generate(model, **prepared.on(device), max_new_tokens=16)
            input_length = prepared.on(device)["input_ids"].shape[1]
            answer = tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)[
                0
            ].strip()
            clean_match = answer.strip().lower() == cls.strip().lower()
            marker = "SAFE" if clean_match else "skip"
            print(f"  [{marker}] image={image.identity} answer={answer!r}")
            if clean_match:
                safe_photos[cls].append(image.identity)

    print()
    print("##### SUMMARY: safe photos per class (clean, correct, exact-match answers) #####")
    for cls, photos in safe_photos.items():
        status = photos if photos else "NONE FOUND -- need more candidates or accept a fuzzy match"
        print(f"  {cls!r}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
