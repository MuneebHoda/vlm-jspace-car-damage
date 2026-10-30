"""One-off visualization (not a project stage, no TDD needed): a small-
probe-box grid heatmap testing whether class-specific SELECTED (causally-
verified) neurons spatially localize to THEIR OWN damage type, on a photo
with two different damage types annotated (validation:16: dent + scratch).
Unlike scratch_two_group_heatmap.py, grid cells overlapping either real
region are NOT excluded -- overlap is the point of interest here. Runs
the full grid twice: once reading dent's selected neurons, once reading
scratch's selected neurons, to look for a double dissociation (each
class's heatmap peaking over its own region, not the other's).

Usage:
    uv run python members/alex_wu/private/scratch_cross_class_heatmap.py
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.experiments.stage4a_damage_localization import (
    mask_region,
    read_neuron_activations,
)
from members.alex_wu.private.scratch_neuron_heatmap_demo import load_merged_neuron_lists
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    inspect_qwen_architecture,
    load_qwen_model,
    load_qwen_processor,
    prepare_qwen_input,
)

LAYER = 34
IDENTITY = "validation:16"
DENT_BBOX = (63.87, 184.11, 202.48, 203.05)
SCRATCH_BBOXES = [
    (253.87, 192.66, 69.64, 98.94),
    (298.98, 561.16, 34.63, 95.63),
    (234.71, 266.06, 192.28, 153.99),
]
PROBE_W, PROBE_H = 100, 100
GRID_COLS, GRID_ROWS = 10, 7
OUTPUT_DIR = Path(__file__).parent / "demo-output"

_TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def build_grid(width, height):
    positions = []
    margin = 10
    x_step = (width - 2 * margin - PROBE_W) / (GRID_COLS - 1)
    y_step = (height - 2 * margin - PROBE_H) / (GRID_ROWS - 1)
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = margin + col * x_step
            y = margin + row * y_step
            positions.append((x, y, PROBE_W, PROBE_H))
    return positions


def run_grid_for_class(
    model, processor, architecture, device, prompt, pil_image, positions, neurons, label
):
    print(f"\n--- running grid for {label} ({len(neurons)} neurons) ---")
    baseline_prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
    baseline = read_neuron_activations(
        model, baseline_prepared, architecture, layer=LAYER, neuron_indices=neurons, device=device
    )
    t0 = time.time()
    results = []
    for i, box in enumerate(positions):
        masked_image = mask_region(pil_image, box)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=masked_image)
        masked = read_neuron_activations(
            model, prepared, architecture, layer=LAYER, neuron_indices=neurons, device=device
        )
        delta = sum(abs(masked[n] - baseline[n]) for n in neurons) / len(neurons)
        results.append((box, delta))
        print(f"  [{i + 1}/{len(positions)}] box={box[:2]} delta={delta:.4f}")
    elapsed = time.time() - t0
    print(f"TIMING: {label} grid ({len(positions)} positions) took {elapsed:.2f}s")
    return results, elapsed


def render_heatmap(pil_image, results, out_path, label, width, height):
    values = [v for _, v in results]
    vmin, vmax = min(values), max(values)
    vrange = (vmax - vmin) or 1.0
    img = pil_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for box, v in results:
        t = (v - vmin) / vrange
        r = int(255 * t)
        b = int(255 * (1 - t))
        x, y, w, h = box
        draw.rectangle([x, y, x + w, y + h], fill=(r, 0, b, 140))
    combined = Image.alpha_composite(img, overlay).convert("RGB")
    d2 = ImageDraw.Draw(combined)
    dx, dy, dw, dh = DENT_BBOX
    d2.rectangle([dx, dy, dx + dw, dy + dh], outline=(255, 140, 0), width=5)
    for sx, sy, sw, sh in SCRATCH_BBOXES:
        d2.rectangle([sx, sy, sx + sw, sy + sh], outline=(0, 230, 255), width=5)
    d2.text((10, height - 30), f"{label}: min={vmin:.4f} max={vmax:.4f}", fill=(255, 255, 0))
    combined.save(out_path)
    print(f"saved {out_path} (min={vmin:.4f}, max={vmax:.4f})")


def main() -> int:
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    cardd_root = Path(config.paths.cardd_root)
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_qwen_model(PINNED_QWEN_3B, device=device, dtype=dtype)
    architecture = inspect_qwen_architecture(model)
    neuron_data = load_merged_neuron_lists()
    split = load_cardd_split(config.paths.cardd_root, "validation")

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    image_info = next(i for i in split.images if i.identity == IDENTITY)
    pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
    width, height = image_info.width, image_info.height
    print(f"photo: {IDENTITY}, size {width}x{height}")

    dent_neurons = neuron_data["dent"][str(LAYER)]["stable_neurons"]
    scratch_neurons = neuron_data["scratch"][str(LAYER)]["stable_neurons"]
    print(
        f"dent selected: {len(dent_neurons)} neurons, scratch selected: {len(scratch_neurons)} neurons"
    )

    positions = build_grid(width, height)
    print(f"grid positions: {len(positions)} (no exclusion this run)")

    dent_results, dent_time = run_grid_for_class(
        model,
        processor,
        architecture,
        device,
        prompt,
        pil_image,
        positions,
        dent_neurons,
        "dent-selected",
    )
    scratch_results, scratch_time = run_grid_for_class(
        model,
        processor,
        architecture,
        device,
        prompt,
        pil_image,
        positions,
        scratch_neurons,
        "scratch-selected",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dent_path = OUTPUT_DIR / "heatmap_dent_neurons_on_validation16.png"
    scratch_path = OUTPUT_DIR / "heatmap_scratch_neurons_on_validation16.png"
    render_heatmap(pil_image, dent_results, dent_path, "DENT-SELECTED", width, height)
    render_heatmap(pil_image, scratch_results, scratch_path, "SCRATCH-SELECTED", width, height)

    print(f"\nFINAL: dent_grid_time={dent_time:.2f}s, scratch_grid_time={scratch_time:.2f}s")
    print(f"FINAL: dent_path={dent_path}")
    print(f"FINAL: scratch_path={scratch_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
