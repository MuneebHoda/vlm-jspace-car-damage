"""Stage 6a: does the model's own attention weight localize to real damage
the same way the neuron-activation heatmap does? Owns the shared 70-cell
probe grid geometry (promoted here from the private heatmap scripts, where
it had been duplicated), the overlap-fraction classification used to
compare localization quality, the vision-token-to-pixel-grid coordinate
mapping, and the attention-extraction + rendering + comparison
orchestration. Runs on Colab; nothing GPU-bound here runs locally.
"""

from __future__ import annotations

from collections.abc import Sequence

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
