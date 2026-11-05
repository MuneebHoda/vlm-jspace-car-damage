"""Stage 6a: does the model's own attention weight localize to real damage
the same way the neuron-activation heatmap does? Owns the shared 70-cell
probe grid geometry (promoted here from the private heatmap scripts, where
it had been duplicated), the overlap-fraction classification used to
compare localization quality, the vision-token-to-pixel-grid coordinate
mapping, and the attention-extraction + rendering + comparison
orchestration. Runs on Colab; nothing GPU-bound here runs locally.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn

from members.alex_wu.experiments.stage0_cardd_baseline import resolve_device
from members.alex_wu.experiments.stage1_jlens_pilot import CLASS_PROXY_WORDS
from members.alex_wu.experiments.stage2_lens_swap import FORCED_CHOICE_PROMPT_TEMPLATE
from members.alex_wu.private.scratch_shared_scale_heatmap_test1 import (
    CELL_VALUES as TEST1_CELL_VALUES,
)
from members.alex_wu.private.scratch_shared_scale_heatmap_test1 import (
    REAL_BBOX as TEST1_REAL_BBOX,
)
from members.alex_wu.private.scratch_shared_scale_heatmap_test2 import (
    CELL_VALUES as TEST2_CELL_VALUES,
)
from members.alex_wu.private.scratch_shared_scale_heatmap_test2 import (
    DENT_BBOX,
    SCRATCH_BBOXES,
)
from vlm_jspace.config import load_config
from vlm_jspace.data.cardd import load_cardd_split
from vlm_jspace.models.qwen_vl import (
    PINNED_QWEN_3B,
    PreparedQwenInput,
    QwenArchitecture,
    inspect_qwen_architecture,
    load_qwen_processor,
    prepare_qwen_input,
)

GRID_COLS = 10
GRID_ROWS = 7
PROBE_W = 100
PROBE_H = 100
MARGIN = 10


def build_probe_grid(width: int, height: int) -> list[tuple[float, float, float, float]]:
    """The established 70-cell probe grid (10 cols x 7 rows, 100x100px
    cells, margin 10), row-major -- identical formula to the one already
    duplicated in scratch_shared_scale_heatmap_test1.py/test2.py's own
    build_grid functions, promoted here into one tested, importable
    place."""
    positions: list[tuple[float, float, float, float]] = []
    x_step = (width - 2 * MARGIN - PROBE_W) / (GRID_COLS - 1)
    y_step = (height - 2 * MARGIN - PROBE_H) / (GRID_ROWS - 1)
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = MARGIN + col * x_step
            y = MARGIN + row * y_step
            positions.append((x, y, float(PROBE_W), float(PROBE_H)))
    return positions


def cell_overlap_fraction(
    cell: tuple[float, float, float, float], bbox: tuple[float, float, float, float]
) -> float:
    """The rectangular-intersection area between `cell` and `bbox`, as a
    fraction of `cell`'s own area, in [0.0, 1.0]."""
    cx, cy, cw, ch = cell
    bx, by, bw, bh = bbox
    overlap_w = max(0.0, min(cx + cw, bx + bw) - max(cx, bx))
    overlap_h = max(0.0, min(cy + ch, by + bh) - max(cy, by))
    return (overlap_w * overlap_h) / (cw * ch)


def map_vision_tokens_to_pixel_grid(
    *,
    image_grid_thw: tuple[int, int, int],
    spatial_merge_size: int,
    patch_size: int,
    image_width: int,
    image_height: int,
    probe_cells: Sequence[tuple[float, float, float, float]],
) -> list[int]:
    """For each merged vision token, in the row-major raster order they
    reach the LLM (confirmed from transformers' Qwen2.5-VL source: the
    vision tower's window-attention permutation is explicitly reversed --
    `reverse_indices = argsort(window_index)` -- before merging, so merged
    tokens leave in plain raster order), returns the index into
    `probe_cells` whose center is nearest the token's pixel-space center.

    `image_grid_thw` describes the PROCESSOR-RESIZED image (T, H, W
    pre-merge patch counts); that image's pixel size is `H * patch_size` x
    `W * patch_size`, which is not necessarily `image_width`/`image_height`
    (the ORIGINAL image `probe_cells` is defined in) -- token positions are
    rescaled by the ratio between the two before matching against
    `probe_cells`.
    """
    frames, height_patches, width_patches = image_grid_thw
    if frames != 1:
        raise ValueError(f"expected a single-frame image grid (T=1), got T={frames}")

    merged_h = height_patches // spatial_merge_size
    merged_w = width_patches // spatial_merge_size
    scale_x = image_width / (width_patches * patch_size)
    scale_y = image_height / (height_patches * patch_size)
    token_w = spatial_merge_size * patch_size * scale_x
    token_h = spatial_merge_size * patch_size * scale_y

    cell_centers = [(x + w / 2, y + h / 2) for x, y, w, h in probe_cells]

    result: list[int] = []
    for mr in range(merged_h):
        for mc in range(merged_w):
            token_x = mc * spatial_merge_size * patch_size * scale_x
            token_y = mr * spatial_merge_size * patch_size * scale_y
            center_x = token_x + token_w / 2
            center_y = token_y + token_h / 2
            best_index = min(
                range(len(cell_centers)),
                key=lambda i: (cell_centers[i][0] - center_x) ** 2
                + (cell_centers[i][1] - center_y) ** 2,
            )
            result.append(best_index)
    return result


# Mirrors stage2_lens_swap._TORCH_DTYPES (private there, redefined here per
# this project's own underscore-import convention).
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

LAYER = 34
VISION_PATCH_SIZE = 14
OUTPUT_DIR = Path(__file__).parent.parent / "private" / "demo-output"
# (identity, class, real_bboxes, neuron_heatmap_values) -- the same 3 test
# points as the deck's existing Test 1 (dent@validation:423) and Test 2
# (dent@validation:16, scratch@validation:16), so this comparison is on
# exactly the images/classes already shown there.
TARGETS: list[tuple[str, str, list[tuple[float, float, float, float]], list[float]]] = [
    ("validation:423", "dent", [TEST1_REAL_BBOX], [v[0] for v in TEST1_CELL_VALUES]),
    ("validation:16", "dent", [DENT_BBOX], [v[0] for v in TEST2_CELL_VALUES]),
    ("validation:16", "scratch", list(SCRATCH_BBOXES), [v[1] for v in TEST2_CELL_VALUES]),
]


def load_eager_attention_model(device: torch.device | str, dtype: torch.dtype) -> nn.Module:
    """Loads the pinned checkpoint with attn_implementation="eager" directly
    (the one place this stage does not go through
    vlm_jspace.models.qwen_vl.load_qwen_model, since that helper does not
    expose attn_implementation) -- only the eager attention path
    materializes real attention weights; sdpa/flash paths return None,
    confirmed from transformers' Qwen2_5_VLAttention.forward."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    load = cast(Any, Qwen2_5_VLForConditionalGeneration.from_pretrained)
    model = cast(
        nn.Module,
        load(
            PINNED_QWEN_3B.model_id,
            revision=PINNED_QWEN_3B.model_revision,
            dtype=dtype,
            device_map=device,
            attn_implementation="eager",
        ),
    )
    model.eval().requires_grad_(False)
    return model


def extract_layer_attention_to_image_tokens(
    model: nn.Module,
    prepared: PreparedQwenInput,
    architecture: QwenArchitecture,
    *,
    layer: int,
    device: torch.device,
) -> list[float]:
    """Mean (over attention heads) attention weight FROM the answer
    position (the position read_neuron_activations also reads) TO each
    image-token position, in sequence order. Requires the model to have
    been loaded via load_eager_attention_model; raises RuntimeError
    otherwise, rather than silently returning a wrong map."""
    answer_position = prepared.model_inputs["input_ids"].shape[1] - 1
    image_positions = prepared.positions.image[0].nonzero(as_tuple=True)[0]
    self_attn = cast(nn.Module, architecture.decoder_blocks[layer].self_attn)
    captured: dict[str, Tensor] = {}

    def capture_attn_weights(_module: nn.Module, _args: tuple, output: tuple) -> None:
        captured["attn_weights"] = output[1]

    handle = self_attn.register_forward_hook(capture_attn_weights)
    try:
        with torch.no_grad():
            model(**prepared.on(device))
    finally:
        handle.remove()

    attn_weights = captured.get("attn_weights")
    if attn_weights is None:
        raise RuntimeError(
            "attn_weights is None -- model must be loaded with attn_implementation='eager'"
        )
    return attn_weights[0, :, answer_position, image_positions].mean(dim=0).tolist()


def render_attention_heatmap(
    pil_image: Image.Image,
    probe_cells: Sequence[tuple[float, float, float, float]],
    values: Sequence[float | None],
    real_bboxes: Sequence[tuple[float, float, float, float]],
    out_path: Path,
) -> None:
    """Same overlay-box visual style as the existing shared-scale heatmap
    renderers, but normalized on its OWN min/max (deliberately different
    from the Test 1/2 shared-scale fix: attention weight and neuron-
    activation delta are different physical units compared by spatial
    PATTERN here, not by raw magnitude, so there is no second group of the
    SAME unit to share a scale with). Cells with no mapped value render as
    fully transparent, not forced to the coldest color."""
    present = [v for v in values if v is not None]
    vmin, vmax = min(present), max(present)
    vrange = (vmax - vmin) or 1.0
    img = pil_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for box, value in zip(probe_cells, values, strict=True):
        if value is None:
            continue
        t = max(0.0, min(1.0, (value - vmin) / vrange))
        r = int(255 * t)
        b = int(255 * (1 - t))
        x, y, w, h = box
        draw.rectangle([x, y, x + w, y + h], fill=(r, 0, b, 140))
    combined = Image.alpha_composite(img, overlay).convert("RGB")
    outline = ImageDraw.Draw(combined)
    for bx, by, bw, bh in real_bboxes:
        outline.rectangle([bx, by, bx + bw, by + bh], outline=(0, 255, 0), width=5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path)


def _overlap_fraction_comparison(
    probe_cells: Sequence[tuple[float, float, float, float]],
    values: Sequence[float | None],
    real_bboxes: Sequence[tuple[float, float, float, float]],
    threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """In-box vs. background mean of `values`, classifying each cell by its
    highest overlap fraction against any box in `real_bboxes` (>= threshold
    counts as in-box). Cells with no value (None) are excluded from both
    groups, not defaulted to 0."""
    in_box: list[float] = []
    background: list[float] = []
    for cell, value in zip(probe_cells, values, strict=True):
        if value is None:
            continue
        max_overlap = max((cell_overlap_fraction(cell, bbox) for bbox in real_bboxes), default=0.0)
        (in_box if max_overlap >= threshold else background).append(value)
    return {
        "in_box_mean": (sum(in_box) / len(in_box)) if in_box else None,
        "background_mean": (sum(background) / len(background)) if background else None,
        "n_in_box": len(in_box),
        "n_background": len(background),
    }


def resolve_results_dir(default: Path) -> Path:
    """Mirrors stage4a_damage_localization.resolve_results_dir (redefined
    here per this project's own convention of each stage staying
    self-contained): `default`, unless the `STAGE6A_RESULTS_DIR`
    environment variable is set, in which case that path wins."""
    override = os.environ.get("STAGE6A_RESULTS_DIR")
    return Path(override) if override else default


RESULTS_PATH = resolve_results_dir(Path(__file__).parent / "results") / (
    "stage6a-attention-map-comparison-summary.json"
)


def main() -> int:
    config = load_config(Path(__file__).parent / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running the stage 6a attention map comparison")
    cardd_root = Path(config.paths.cardd_root)

    split = load_cardd_split(config.paths.cardd_root, "validation")
    by_identity = {img.identity: img for img in split.images}
    device = resolve_device(config.model.device)
    dtype = _TORCH_DTYPES[config.model.dtype]
    processor = load_qwen_processor(PINNED_QWEN_3B)
    model = load_eager_attention_model(device, dtype)
    architecture = inspect_qwen_architecture(model)

    labels = ", ".join(f'"{label}"' for label in CLASS_PROXY_WORDS)
    prompt = FORCED_CHOICE_PROMPT_TEMPLATE.format(labels=labels)

    summary: dict[str, object] = {}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for identity, cls, real_bboxes, neuron_values in TARGETS:
        image_info = by_identity[identity]
        pil_image = Image.open(cardd_root / image_info.relative_path).convert("RGB")
        probe_cells = build_probe_grid(image_info.width, image_info.height)
        prepared = prepare_qwen_input(processor, model.config, prompt, image=pil_image)

        attn_per_token = extract_layer_attention_to_image_tokens(
            model, prepared, architecture, layer=LAYER, device=device
        )
        image_grid_thw = tuple(prepared.model_inputs["image_grid_thw"][0].tolist())
        token_to_cell = map_vision_tokens_to_pixel_grid(
            image_grid_thw=cast(tuple, image_grid_thw),
            spatial_merge_size=architecture.spatial_merge_size,
            patch_size=VISION_PATCH_SIZE,
            image_width=image_info.width,
            image_height=image_info.height,
            probe_cells=probe_cells,
        )

        cell_sums: dict[int, float] = {}
        cell_counts: dict[int, int] = {}
        for cell_index, attn_value in zip(token_to_cell, attn_per_token, strict=True):
            cell_sums[cell_index] = cell_sums.get(cell_index, 0.0) + attn_value
            cell_counts[cell_index] = cell_counts.get(cell_index, 0) + 1
        attention_values: list[float | None] = [
            (cell_sums[i] / cell_counts[i]) if i in cell_counts else None
            for i in range(len(probe_cells))
        ]

        out_path = OUTPUT_DIR / f"attention_map_{cls}_on_{identity.replace(':', '')}.png"
        render_attention_heatmap(pil_image, probe_cells, attention_values, real_bboxes, out_path)

        attention_comparison = _overlap_fraction_comparison(
            probe_cells, attention_values, real_bboxes
        )
        neuron_comparison = _overlap_fraction_comparison(probe_cells, neuron_values, real_bboxes)

        key = f"{identity}:{cls}"
        summary[key] = {
            "identity": identity,
            "class": cls,
            "attention_map": {"out_path": str(out_path), **attention_comparison},
            "neuron_heatmap": neuron_comparison,
        }
        print(
            f"{key}: attention in_box={attention_comparison['in_box_mean']} "
            f"background={attention_comparison['background_mean']}; "
            f"neuron in_box={neuron_comparison['in_box_mean']} "
            f"background={neuron_comparison['background_mean']}"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
