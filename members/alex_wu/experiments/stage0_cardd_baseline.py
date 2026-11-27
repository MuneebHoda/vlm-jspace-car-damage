"""Stage 0 sanity check: load Qwen2.5-VL-3B and run one real CarDD image through it."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import CardDImage, CardDSplit, load_cardd_split
from vlm_jspace.models.hooks import ResidualHookSpec, scoped_decoder_residual_hooks
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inference_logits,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

# Label-free protocol (docs/milestones.md): no damage-class name may appear here.
LABEL_FREE_PROMPT = "Describe anything unusual or damaged you notice about this vehicle."

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def pick_sample_image(split: CardDSplit, *, index: int = 0) -> CardDImage:
    """Return the `index`-th eligible (labeled) image in deterministic split order."""
    eligible = [image for image in split.images if image.eligible]
    if not eligible:
        raise ValueError(f"no eligible images in {split.split} split")
    if index >= len(eligible):
        raise ValueError(f"index {index} out of range for {len(eligible)} eligible images")
    return eligible[index]


def pick_labeled_image(split: CardDSplit, label: str, *, index: int = 0) -> CardDImage:
    """Return the `index`-th eligible image whose labels include `label`."""
    matching = [image for image in split.images if image.eligible and label in image.labels]
    if not matching:
        raise ValueError(f"no eligible images with label {label!r} in {split.split} split")
    if index >= len(matching):
        raise ValueError(
            f"index {index} out of range for {len(matching)} images with label {label!r}"
        )
    return matching[index]


def resolve_device(name: str) -> torch.device:
    """Resolve config device strings, including CUDA/MPS auto-detection."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main() -> int:
    config_path = Path(__file__).parent / "dev-alex.toml"
    config = load_config(config_path)
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the Stage 0 sanity check")

    split = load_cardd_split(config.paths.cardd_root, "validation")
    image = pick_sample_image(split)
    image_path = Path(config.paths.cardd_root) / image.relative_path
    pil_image = Image.open(image_path).convert("RGB")

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]

    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    prepared = prepare_qwen_input(processor, model.config, LABEL_FREE_PROMPT, image=pil_image)

    specs = [
        ResidualHookSpec(name=f"layer_{layer}", layer=layer)
        for layer in config.capture.source_layers
    ]
    with scoped_decoder_residual_hooks(architecture.decoder_blocks, specs) as trace:
        logits = inference_logits(model, prepared, device=device)

    print(f"image={image.identity} labels={image.labels}")
    print(f"logits.shape={tuple(logits.shape)}")
    for name, activation in trace.activations.items():
        print(f"{name}.shape={tuple(activation.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
