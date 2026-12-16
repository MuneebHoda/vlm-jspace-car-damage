"""Tests for the pure, GPU-free primitives in
stage6a_attention_map_comparison.py. GPU-touching primitives (attention
extraction) and main() orchestration are verified manually against a real
model/image instead, matching every prior stage's convention."""

import pytest

from members.alex_wu.experiments.stage6a_attention_map_comparison import (
    build_probe_grid,
    cell_overlap_fraction,
    map_vision_tokens_to_pixel_grid,
)


def test_build_probe_grid_has_70_cells_of_the_established_size():
    cells = build_probe_grid(1000, 667)
    assert len(cells) == 70
    assert all(w == 100 and h == 100 for _, _, w, h in cells)


def test_build_probe_grid_first_cell_sits_at_the_margin():
    cells = build_probe_grid(1000, 667)
    x, y, w, h = cells[0]
    assert (x, y) == (10.0, 10.0)


def test_cell_overlap_fraction_full_containment_is_one():
    result = cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0))
    assert result == pytest.approx(1.0)


def test_cell_overlap_fraction_no_overlap_is_zero():
    assert cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 10.0, 10.0)) == 0.0


def test_cell_overlap_fraction_partial_overlap_is_the_right_fraction():
    # cell is 10x10 at the origin; bbox covers exactly its right half
    result = cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 10.0, 10.0))
    assert result == pytest.approx(0.5)


def test_map_vision_tokens_to_pixel_grid_assigns_each_token_to_its_nearest_cell():
    # resized image: 4x4 pre-merge patches of size 10 -> 40x40px resized image.
    # merge_size=2 -> a 2x2 grid of merged tokens, each covering a 20x20
    # resized-pixel block. Original image is 80x80 -- a deliberate 2x
    # rescale in BOTH axes, so a bug that forgets to rescale would fail
    # this test (a 1:1 original/resized size would not catch it).
    probe_cells = [
        (0.0, 0.0, 40.0, 40.0),
        (40.0, 0.0, 40.0, 40.0),
        (0.0, 40.0, 40.0, 40.0),
        (40.0, 40.0, 40.0, 40.0),
    ]
    result = map_vision_tokens_to_pixel_grid(
        image_grid_thw=(1, 4, 4),
        spatial_merge_size=2,
        patch_size=10,
        image_width=80,
        image_height=80,
        probe_cells=probe_cells,
    )
    assert result == [0, 1, 2, 3]


def test_map_vision_tokens_to_pixel_grid_rejects_multi_frame_grids():
    with pytest.raises(ValueError):
        map_vision_tokens_to_pixel_grid(
            image_grid_thw=(2, 4, 4),
            spatial_merge_size=2,
            patch_size=10,
            image_width=80,
            image_height=80,
            probe_cells=[(0.0, 0.0, 10.0, 10.0)],
        )
