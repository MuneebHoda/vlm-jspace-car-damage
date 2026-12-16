"""One-off visualization (not a project stage, no TDD needed): a small-
probe-box grid heatmap comparing the SELECTED (causally-verified) neuron
group's spatial sensitivity against the RANDOM (non-causal) neuron
group's, on dent/validation:423. Deliberately uses a probe box (100x100)
much smaller than the real damage bbox (426x222) -- the prior grid-scan
attempt used a probe box the SAME size as the real bbox and found the
apparent "gradient" was just geometric overlap scaling smoothly with %
overlap, not true spatial sensitivity. With a probe this much smaller
than the real bbox, that confound doesn't reproduce: a grid position is
either essentially fully inside the real region or essentially fully
outside it, not gradually partial -- so, unlike the first version of
this script, grid cells over the real bbox are NOT excluded here. The
whole point of a heatmap is to see whether it lights up at the real
damage location; excluding that location from the scan would make that
impossible to show either way. Grid density doubled (10x7=70 positions,
up from 7x5=35) so probes tile the image with little visible gap between
them, instead of each small probe floating in open space.

Usage:
    uv run python members/alex_wu/private/scratch_two_group_heatmap.py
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
IDENTITY = "validation:423"
CLS = "dent"
REAL_BBOX = (471.1, 357.1, 426.52, 221.76)
PROBE_W, PROBE_H = 100, 100
GRID_COLS, GRID_ROWS = 10, 7
OUTPUT_DIR = Path(__file__).parent / "demo-output"

_TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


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

    selected = neuron_data[CLS][str(LAYER)]["stable_neurons"]
    random_group = neuron_data[CLS][str(LAYER)]["control_neurons"]
    all_neurons = list(dict.fromkeys([*selected, *random_group]))
    print(f"selected: {len(selected)} neurons, random: {len(random_group)} neurons")

    print("running baseline forward pass...")
    baseline_prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)
    baseline_all = read_neuron_activations(
        model,
        baseline_prepared,
        architecture,
        layer=LAYER,
        neuron_indices=all_neurons,
        device=device,
    )
    baseline_sel = {n: baseline_all[n] for n in selected}
    baseline_rand = {n: baseline_all[n] for n in random_group}

    # Build grid positions covering the whole image -- no exclusion, so the
    # scan can actually show whether it lights up over the real bbox or not.
    positions = []
    margin = 10
    x_step = (width - 2 * margin - PROBE_W) / (GRID_COLS - 1)
    y_step = (height - 2 * margin - PROBE_H) / (GRID_ROWS - 1)
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = margin + col * x_step
            y = margin + row * y_step
            positions.append((x, y, PROBE_W, PROBE_H))
    print(f"grid positions: {len(positions)} (no exclusion)")

    # --- Step 1: time one position ---
    t0 = time.time()
    test_box = positions[0]
    masked_image = mask_region(pil_image, test_box)
    prepared = prepare_qwen_input(processor, model.config, prompt, image=masked_image)
    _ = read_neuron_activations(
        model, prepared, architecture, layer=LAYER, neuron_indices=all_neurons, device=device
    )
    one_position_time = time.time() - t0
    print(f"STEP1 TIMING: one grid position took {one_position_time:.2f}s")

    # --- Step 2: run the full grid (reuse the already-computed first position) ---
    t_grid_start = time.time()
    results = []
    for i, box in enumerate(positions):
        if i == 0:
            masked_all = read_neuron_activations(
                model,
                prepared,
                architecture,
                layer=LAYER,
                neuron_indices=all_neurons,
                device=device,
            )
        else:
            masked_image = mask_region(pil_image, box)
            prepared_i = prepare_qwen_input(processor, model.config, prompt, image=masked_image)
            masked_all = read_neuron_activations(
                model,
                prepared_i,
                architecture,
                layer=LAYER,
                neuron_indices=all_neurons,
                device=device,
            )
        sel_delta = sum(abs(masked_all[n] - baseline_sel[n]) for n in selected) / len(selected)
        rand_delta = sum(abs(masked_all[n] - baseline_rand[n]) for n in random_group) / len(
            random_group
        )
        results.append((box, sel_delta, rand_delta))
        print(
            f"  [{i + 1}/{len(positions)}] box={box[:2]} selected={sel_delta:.4f} random={rand_delta:.4f}"
        )
    grid_time = time.time() - t_grid_start
    print(f"STEP2 TIMING: full grid ({len(positions)} positions) took {grid_time:.2f}s total")

    # --- Step 3: render heatmaps ---
    def render_heatmap(results, value_idx, out_path, label):
        values = [r[value_idx] for r in results]
        vmin, vmax = min(values), max(values)
        vrange = (vmax - vmin) or 1.0
        img = pil_image.copy().convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for box, sel_d, rand_d in results:
            v = sel_d if value_idx == 1 else rand_d
            t = (v - vmin) / vrange
            r = int(255 * t)
            b = int(255 * (1 - t))
            x, y, w, h = box
            draw.rectangle([x, y, x + w, y + h], fill=(r, 0, b, 140))
        combined = Image.alpha_composite(img, overlay).convert("RGB")
        d2 = ImageDraw.Draw(combined)
        rx, ry, rw, rh = REAL_BBOX
        d2.rectangle([rx, ry, rx + rw, ry + rh], outline=(0, 255, 0), width=5)
        d2.text((10, height - 30), f"{label}: min={vmin:.4f} max={vmax:.4f}", fill=(255, 255, 0))
        combined.save(out_path)
        print(f"saved {out_path} (min={vmin:.4f}, max={vmax:.4f})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sel_path = OUTPUT_DIR / "heatmap_selected_group.png"
    rand_path = OUTPUT_DIR / "heatmap_random_group.png"
    render_heatmap(results, 1, sel_path, "SELECTED")
    render_heatmap(results, 2, rand_path, "RANDOM")

    print(f"\nFINAL: one_position_time={one_position_time:.2f}s, grid_time={grid_time:.2f}s")
    print(f"FINAL: sel_path={sel_path}")
    print(f"FINAL: rand_path={rand_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
