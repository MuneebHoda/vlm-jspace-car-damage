"""Stage 6a: does the model's own attention weight localize to real damage
the same way the neuron-activation heatmap does? Owns the shared 70-cell
probe grid geometry (promoted here from the private heatmap scripts, where
it had been duplicated), the overlap-fraction classification used to
compare localization quality, the vision-token-to-pixel-grid coordinate
mapping, and the attention-extraction + rendering + comparison
orchestration. Runs on Colab; nothing GPU-bound here runs locally.
"""

from __future__ import annotations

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
