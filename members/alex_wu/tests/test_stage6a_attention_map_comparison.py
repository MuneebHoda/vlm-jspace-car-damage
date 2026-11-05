"""Tests for the pure, GPU-free primitives in
stage6a_attention_map_comparison.py. GPU-touching primitives (attention
extraction) and main() orchestration are verified manually against a real
model/image instead, matching every prior stage's convention."""

import pytest

from members.alex_wu.experiments.stage6a_attention_map_comparison import (
    build_probe_grid,
    cell_overlap_fraction,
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
    assert cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)


def test_cell_overlap_fraction_no_overlap_is_zero():
    assert cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 10.0, 10.0)) == 0.0


def test_cell_overlap_fraction_partial_overlap_is_the_right_fraction():
    # cell is 10x10 at the origin; bbox covers exactly its right half
    result = cell_overlap_fraction((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 10.0, 10.0))
    assert result == pytest.approx(0.5)
