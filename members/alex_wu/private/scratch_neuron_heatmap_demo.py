"""Demo prototype (not a project stage, no TDD needed -- presentation
tooling): INTERACTIVE version. Takes any photo (not a pre-chosen class),
asks the model what it thinks the damage is, auto-loads that predicted
class's already-verified neuron list, then visualizes which neurons "light
up" -- like a brain activation map -- and shows the before/after effect on
class probabilities of ablating the verified-important ones. Pure PIL +
numpy, no matplotlib, so it doesn't touch the project's dependencies.

Usage:
    uv run python members/alex_wu/private/scratch_neuron_heatmap_demo.py [image_path]

With no argument, picks the first eligible CarDD validation image whose
label isn't known in advance to this script (still a real, un-cherry-picked
photo -- just defaults to something on hand for a dry run).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage3a_neuron_attribution import top_k_neuron_indices
from members.alex_wu.experiments.stage3e_two_word_neuron_attribution import (
    joint_ablate_neurons_logprob,
    joint_neuron_gradients,
)
from members.alex_wu.private.scratch_photo_prescreen import SAFE_DEMO_PHOTOS
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    gradient_logits,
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

DEMO_LAYER = 34
GRID_SHAPE = (86, 128)  # 86 * 128 = 11008, exact

# The REAL token sequence the model generates for each class under the
# forced-choice prompt -- confirmed by running actual generation on real
# CarDD images and decoding token-by-token (not assumed from
# CLASS_PROXY_WORDS, which turned out to be wrong in two different ways:
# dent/scratch/crack's proxy word carried a leading space the model never
# actually produces at the answer position, and glass shatter's proxy word
# was "shattered" when the model actually answers "shatter", copying the
# forced-choice label text verbatim). Every class is handled the same way
# here -- as a sequence of 1-3 tokens read via joint teacher-forcing --
# instead of crack/dent/scratch taking a single-token shortcut and
# glass-shatter/lamp-broken/tire-flat needing a separate two-word path.
TARGET_TOKEN_SEQUENCES: dict[str, list[int]] = {
    "crack": [5082, 473],  # "cr" + "ack" -- no-space "crack" isn't in-vocab as one token
    "dent": [54823],  # "dent"
    "scratch": [54055],  # "scratch"
    "glass shatter": [58436, 557, 1650],  # "glass" + " sh" + "atter"
    "lamp broken": [94757, 10865],  # "lamp" + " broken"
    "tire flat": [83, 554, 10063],  # "t" + "ire" + " flat"
}
STAGE3A_PATH = Path.home() / "Desktop" / "stage3a-neuron-attribution-summary.json"
STAGE3E_PATH = (
    Path(__file__).parent.parent
    / "experiments"
    / "results"
    / "stage3e-two-word-neuron-attribution-summary.json"
)
STAGE3F_PATH = (
    Path(__file__).parent.parent
    / "experiments"
    / "results"
    / "stage3f-corrected-neuron-attribution-summary.json"
)
OUT_DIR = Path(__file__).parent / "demo-output"


def _generate(model: nn.Module, **inputs: object) -> torch.Tensor:
    """Mirrors stage2_lens_swap._generate (private there, redefined here
    per this project's underscore-import convention)."""
    from typing import Any

    generate = cast(Any, model.generate)
    return cast(torch.Tensor, generate(**inputs))


def predict_class(model, processor, tokenizer, prepared, device) -> str:
    """Ask the model the SAME forced-choice question the whole project
    uses, via real generation (not a logit readout) -- this is the model's
    actual free-form answer, immune to the proxy-word tokenization issue,
    exactly like swap_succeeded's own comparison elsewhere in the project.
    Returns the raw stripped/lowercased answer string; caller matches it
    against CLASS_PROXY_WORDS' keys.
    """
    with torch.no_grad():
        generated = _generate(model, **prepared.on(device), max_new_tokens=16)
    input_length = prepared.on(device)["input_ids"].shape[1]
    answer = tokenizer.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0]
    return answer.strip().lower()


def load_merged_neuron_lists() -> dict[str, dict]:
    """Stage 3f is the final, corrected neuron attribution for all 6
    classes (re-derived with each class's real, generation-verified token
    sequence -- see TARGET_TOKEN_SEQUENCES) and supersedes both Stage 3a's
    and Stage 3e's probability-based findings. Falls back to the old
    Stage 3a + Stage 3e merge if Stage 3f hasn't been run yet, and says so
    loudly -- that combination is known to be flawed for 4 of 6 classes
    (crack, glass shatter, lamp broken, tire flat).
    """
    if STAGE3F_PATH.exists():
        with STAGE3F_PATH.open() as f:
            corrected = json.load(f)
        print(f"loaded the final corrected neuron data from {STAGE3F_PATH}")
        return corrected

    print(
        "##### WARNING: stage3f (the final corrected run) not found yet -- "
        "falling back to the old stage3a + stage3e merge, which is KNOWN to "
        "be wrong for crack/glass shatter/lamp broken/tire flat (wrong "
        "tokens). Only trustworthy for dent/scratch until stage3f exists. #####"
    )
    with STAGE3A_PATH.open() as f:
        merged = json.load(f)
    if STAGE3E_PATH.exists():
        with STAGE3E_PATH.open() as f:
            two_word = json.load(f)
        for cls, data in two_word.items():
            merged[cls] = data
    return merged


def capture_activation(
    model: nn.Module,
    prepared,
    architecture,
    *,
    layer: int,
    final_position: int,
    device: torch.device,
) -> np.ndarray:
    """Forward-only. The real [11008] activation vector at final_position --
    no backward pass needed, this is just a read, not a gradient."""
    mlp = cast(nn.Module, architecture.decoder_blocks[layer].mlp)
    down_proj = cast(nn.Module, mlp.down_proj)
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, args: tuple) -> tuple:
        captured["neurons"] = args[0].detach()
        return args

    handle = down_proj.register_forward_pre_hook(hook)
    try:
        with torch.enable_grad():
            gradient_logits(model, prepared, device=device)
    finally:
        handle.remove()
    return captured["neurons"][0, final_position].float().cpu().numpy()


def to_heatmap_image(
    values: np.ndarray, grid_shape: tuple[int, int], highlight_indices=None
) -> Image.Image:
    grid = np.abs(values).reshape(grid_shape)
    vmax = np.percentile(grid, 99) + 1e-8
    norm = np.clip(grid / vmax, 0, 1)
    r = np.clip(norm * 3, 0, 1)
    g = np.clip(norm * 3 - 1, 0, 1)
    b = np.clip(norm * 3 - 2, 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    scale = 6
    img = img.resize((grid_shape[1] * scale, grid_shape[0] * scale), Image.NEAREST)
    if highlight_indices:
        draw = ImageDraw.Draw(img)
        for idx in highlight_indices:
            row, col = divmod(idx, grid_shape[1])
            cx, cy = col * scale + scale // 2, row * scale + scale // 2
            rad = scale * 2
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(0, 220, 255), width=2)
    return img


def draw_probability_bars(
    baseline: dict[str, float], ablated: dict[str, float], predicted_class: str
) -> Image.Image:
    classes = list(baseline.keys())
    w, h = 900, 420
    img = Image.new("RGB", (w, h), (247, 248, 250))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        font_small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 11)
    except OSError:
        font = ImageFont.load_default()
        font_small = font

    margin_bottom = 60
    plot_h = h - margin_bottom - 20
    bar_group_w = w / len(classes)
    bar_w = 28
    for i, cls in enumerate(classes):
        group_x = i * bar_group_w + bar_group_w / 2
        b_h = int(baseline[cls] * plot_h)
        a_h = int(ablated[cls] * plot_h)
        draw.rectangle(
            [group_x - bar_w - 4, h - margin_bottom - b_h, group_x - 4, h - margin_bottom],
            fill=(15, 42, 85),
        )
        draw.rectangle(
            [group_x + 4, h - margin_bottom - a_h, group_x + 4 + bar_w, h - margin_bottom],
            fill=(242, 103, 34),
        )
        label = cls + ("  *" if cls == predicted_class else "")
        draw.text(
            (group_x, h - margin_bottom + 8),
            label,
            fill=(74, 85, 102),
            font=font_small,
            anchor="ma",
        )
        draw.text(
            (group_x - bar_w - 4 + bar_w / 2, h - margin_bottom - b_h - 14),
            f"{baseline[cls]:.2f}",
            fill=(15, 42, 85),
            font=font_small,
            anchor="ma",
        )
        draw.text(
            (group_x + 4 + bar_w / 2, h - margin_bottom - a_h - 14),
            f"{ablated[cls]:.2f}",
            fill=(242, 103, 34),
            font=font_small,
            anchor="ma",
        )
    caption = (
        f"navy = baseline (no ablation)   orange = after ablating "
        f"{predicted_class!r}'s layer-{DEMO_LAYER} neurons   (* = model's own prediction)"
    )
    draw.text((20, 15), caption, fill=(74, 85, 102), font=font)
    return img


def main() -> int:
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this demo")
    cardd_root = Path(config.paths.cardd_root)

    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]

    neuron_data = load_merged_neuron_lists()

    labels = ", ".join(f'"{lbl}"' for lbl in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    # ---- INPUT: any photo, not a pre-chosen class ----
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
        print(f"using provided photo: {image_path}")
    else:
        split = load_cardd_split(config.paths.cardd_root, "validation")
        default_identity = next(iter(SAFE_DEMO_PHOTOS["glass shatter"]))
        image_info = next(img for img in split.images if img.identity == default_identity)
        image_path = cardd_root / image_info.relative_path
        print(f"no photo given -- defaulting to a verified-safe photo: {image_info.identity}")

    pil_image = Image.open(image_path).convert("RGB")
    prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
    final_position = int(prepared.positions.pre_generation[0].item())

    # ---- Step 1: ask the model what IT thinks this is ----
    predicted_raw = predict_class(model, processor, tokenizer, prepared, device)
    predicted_class = next((cls for cls in CLASS_PROXY_WORDS if cls == predicted_raw), None)
    if predicted_class is None:
        # loose match: the model's free-text answer didn't exactly equal a
        # known label string -- fall back to whichever label is a substring,
        # same spirit as stage2_lens_swap.partial_success.
        predicted_class = next((cls for cls in CLASS_PROXY_WORDS if cls in predicted_raw), None)
    print(f"model's raw answer: {predicted_raw!r} -> matched class: {predicted_class!r}")
    if predicted_class is None:
        raise SystemExit(
            f"model's answer {predicted_raw!r} didn't match any known class label -- "
            "pick a different photo for this demo"
        )
    if predicted_class not in neuron_data or str(DEMO_LAYER) not in neuron_data[predicted_class]:
        raise SystemExit(f"no neuron data available for predicted class {predicted_class!r}")
    verified = set(neuron_data[predicted_class][str(DEMO_LAYER)]["stable_neurons"])
    print(
        f"predicted class={predicted_class!r}, layer={DEMO_LAYER}, "
        f"verified neurons ({len(verified)}): {sorted(verified)}"
    )

    # ---- Step 2: LIVE ranking for THIS new photo -- not a lookup, a real backward pass ----
    target_token_ids = TARGET_TOKEN_SEQUENCES[predicted_class]
    with torch.enable_grad():
        live_gradients = joint_neuron_gradients(
            model,
            prepared,
            architecture,
            layer=DEMO_LAYER,
            target_token_ids=target_token_ids,
            device=device,
        )
    live_top20 = top_k_neuron_indices(live_gradients, 20)
    overlap = set(live_top20) & verified
    jaccard = len(overlap) / len(set(live_top20) | verified) if (live_top20 or verified) else 0.0
    print(f"LIVE top-20 for this photo: {live_top20}")
    print(
        f"overlap with pre-verified list: {len(overlap)}/{len(verified)} "
        f"(jaccard={jaccard:.2f}) -- shared: {sorted(overlap)}"
    )

    # ---- Step 3: read this photo's activation, highlight the LIVE top-20 (not an old list) ----
    activation = capture_activation(
        model,
        prepared,
        architecture,
        layer=DEMO_LAYER,
        final_position=final_position,
        device=device,
    )
    heatmap = to_heatmap_image(activation, GRID_SHAPE, highlight_indices=live_top20)

    # ---- Steps 4+5: for each class, the JOINT probability of the model generating
    # that class's real (possibly multi-token) answer, before and after ablating
    # the LIVE top-20 (what's actually highlighted above). Each class needs its
    # own teacher-forced forward pass since the sequences differ in length/content.
    baseline: dict[str, float] = {}
    ablated: dict[str, float] = {}
    for cls, tok_ids in TARGET_TOKEN_SEQUENCES.items():
        baseline_logprob = joint_ablate_neurons_logprob(
            model,
            prepared,
            architecture,
            layer=DEMO_LAYER,
            neuron_indices=[],
            target_token_ids=tok_ids,
            device=device,
        )
        ablated_logprob = joint_ablate_neurons_logprob(
            model,
            prepared,
            architecture,
            layer=DEMO_LAYER,
            neuron_indices=live_top20,
            target_token_ids=tok_ids,
            device=device,
        )
        baseline[cls] = math.exp(baseline_logprob)
        ablated[cls] = math.exp(ablated_logprob)

    print("baseline:", {k: round(v, 4) for k, v in baseline.items()})
    print("ablated: ", {k: round(v, 4) for k, v in ablated.items()})
    print(
        f"predicted class {predicted_class!r} probability: "
        f"{baseline[predicted_class]:.4f} -> {ablated[predicted_class]:.4f}"
    )

    OUT_DIR.mkdir(exist_ok=True)
    stem = Path(image_path).stem
    heatmap_path = (
        OUT_DIR / f"heatmap-{predicted_class.replace(' ', '-')}-layer{DEMO_LAYER}-{stem}.png"
    )
    bars_path = OUT_DIR / f"probs-{predicted_class.replace(' ', '-')}-layer{DEMO_LAYER}-{stem}.png"
    heatmap.save(heatmap_path)
    draw_probability_bars(baseline, ablated, predicted_class).save(bars_path)
    print(f"wrote {heatmap_path}")
    print(f"wrote {bars_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
