"""Spatial origins, controls, exact boundary area and protected hook coordinates."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn

from vlm_jspace.models import PreparedQwenInput, QwenSequencePositions
from vlm_jspace.models.restoration import restoration_hooks
from vlm_jspace.models.spatial import (
    SpatialMappingError,
    map_regions,
    mask_fractions,
    matched_region_source,
    processor_contract,
    region_site,
    select_controls,
    verify_vision_order,
)


def prepared(grid=(1, 4, 6), pixels=None):
    count = grid[0] * grid[1] * grid[2] // 4
    ids = torch.tensor([[10, *([99] * count), 20, 21, 22]])
    masks = [torch.zeros_like(ids, dtype=torch.bool) for _ in range(6)]
    masks[0][:, 1 : count + 1] = True
    masks[1][:, count + 1 : count + 3] = True
    masks[2][:, count + 3] = True
    return PreparedQwenInput(
        {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "image_grid_thw": torch.tensor([grid]),
            "pixel_values": torch.zeros(grid[1] * grid[2], 1176) if pixels is None else pixels,
        },
        QwenSequencePositions(*masks),
    )


@pytest.mark.parametrize("size,rows,cols", [((7, 5), 3, 4), ((100, 200), 7, 3), ((1, 1), 2, 3)])
def test_inverse_resize_area_exactly_conserves_original_pixel_union(size, rows, cols):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((0, 0, size[0] // 2, size[1] // 2), fill=255)
    fractions = mask_fractions(mask, rows, cols)
    assert sum(fractions) * size[0] * size[1] / (rows * cols) == pytest.approx(
        mask.histogram()[255]
    )
    assert all(0 <= v <= 1 for v in fractions)


def test_one_percent_boundary_and_tiny_empty_and_full_masks():
    mask = Image.new("L", (100, 100), 0)
    ImageDraw.Draw(mask).rectangle((0, 0, 9, 9), fill=255)
    assert mask_fractions(mask, 1, 1) == [0.01]
    assert mask_fractions(Image.new("L", (9, 7), 255), 2, 3) == [1] * 6
    assert mask_fractions(Image.new("L", (9, 7), 0), 2, 3) == [0] * 6
    with pytest.raises(ValueError):
        mask_fractions(Image.new("L", (4, 4), 128), 1, 1)


def test_controls_are_seeded_shape_preserving_disjoint_and_annotation_ranked():
    target = [0] * 24
    target[1] = target[2] = target[8] = 1
    damage = target.copy()
    damage[15] = 1
    a = select_controls(range(10, 34), 4, 6, target, damage, identity="synthetic")
    assert a == select_controls(range(10, 34), 4, 6, target, damage, identity="synthetic")
    t = a["positions"]["lamp_region"]
    r = a["positions"]["random_outside"]
    c = a["positions"]["spatial_control"]
    assert len(t) == len(r) == len(c) == 3
    assert not set(t) & set(r) and not set(t) & set(c)
    assert a["control_annotation_negative"]
    dr, dc = a["control_translation_rc"]
    assert c == sorted(i + dr * 6 + dc for i in t)


def test_unavailable_controls_are_explicit_and_no_fallback_changes_size():
    a = select_controls([1, 2, 3, 4], 2, 2, [1, 1, 1, 1], [1, 1, 1, 1], identity="a")
    assert set(a["unavailable"]) == {"non_lamp", "random_outside", "spatial_control"}
    a = select_controls([1, 2, 3, 4], 2, 2, [0, 0, 0, 0], [0, 0, 0, 0], identity="a")
    assert a["positions"]["lamp_region"] == [] and "lamp_region" in a["unavailable"]


def test_best_available_spatial_control_reports_annotation_overlap():
    a = select_controls(range(1, 10), 3, 3, [1] + [0] * 8, [1] * 9, identity="a")
    assert len(a["positions"]["spatial_control"]) == 1
    assert not a["control_annotation_negative"]
    assert a["control_annotation_overlap_fraction_sum"] == 1


def test_image_selection_cannot_patch_text_padding_or_generated_positions():
    p = prepared()
    site = region_site(p, [2, 3])
    blocks = nn.ModuleList([nn.Identity()])
    original = torch.arange(12 * 8).reshape(1, 12, 8).to(torch.bfloat16)
    source = torch.full((10, 8), -3, dtype=torch.bfloat16)
    with restoration_hooks(blocks, [site], clean_states={0: source}) as trace:
        changed = blocks[0](original.clone())
    assert torch.equal(changed[:, [2, 3]], source[[2, 3]].unsqueeze(0))
    untouched = [i for i in range(12) if i not in [2, 3]]
    assert torch.equal(changed[:, untouched], original[:, untouched])
    assert trace.calls[0]["generated_positions_checked"] == 2
    for bad in ([0], [8], [10], [], [2, 2], [3, 2]):
        with pytest.raises(ValueError):
            region_site(p, bad)
    response = replace(p.positions, response=torch.ones_like(p.positions.image))
    with pytest.raises(ValueError):
        from vlm_jspace.models.restoration import prefix_token_groups

        prefix_token_groups(replace(p, positions=response))
    with pytest.raises(ValueError):
        region_site(replace(p, positions=response), [1])


def test_region_magnitude_diagnostic_uses_target_bf16_and_preserves_other_coordinates():
    c = torch.arange(40).reshape(10, 4).to(torch.bfloat16)
    m = torch.zeros_like(c)
    source, d = matched_region_source(c, m, [1], [4, 5])
    assert d["match_valid"] or d["relative_error"] > 0.001
    assert not d["source_is_native_copy"]
    assert torch.equal(source[[0, 1, 2, 3, 6, 7, 8, 9]], m[[0, 1, 2, 3, 6, 7, 8, 9]])
    assert d["actual_edit_norm"] == float(source[[4, 5]].double().norm())
    with pytest.raises(ValueError):
        matched_region_source(c.float(), m, [1], [4])
    _, zero = matched_region_source(m, m, [1], [4])
    assert not zero["match_valid"]


@pytest.mark.parametrize("size", [(56, 84), (137, 83), (31, 57), (4000, 80), (1400, 900)])
def test_official_processor_colored_regions_resize_and_patch_order(size):
    pytest.importorskip("transformers")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    ip = Qwen2VLImageProcessor(size={"shortest_edge": 3136, "longest_edge": 12845056})
    processor = SimpleNamespace(image_processor=ip)
    image = Image.new("RGB", size, (0, 0, 120))
    ImageDraw.Draw(image).rectangle((0, 0, size[0] // 3, size[1] // 2), fill=(255, 0, 0))
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((0, 0, size[0] // 3, size[1] // 2), fill=255)
    actual = ip(images=image, return_tensors="pt")
    grid = tuple(actual["image_grid_thw"][0].tolist())
    p = prepared(grid, actual["pixel_values"])
    a = map_regions(processor, p, image, mask, mask, identity="synthetic")
    assert a == json.loads(json.dumps(a))
    assert a["verified"] and a["positions"]["lamp_region"]
    rows, cols = a["merged_grid_rc"]
    expected = []
    for i, position in enumerate(a["image_positions"]):
        row, col = divmod(i, cols)
        overlap_x = max(0, min((col + 1) * size[0] / cols, size[0] // 3 + 1) - col * size[0] / cols)
        overlap_y = max(0, min((row + 1) * size[1] / rows, size[1] // 2 + 1) - row * size[1] / rows)
        if overlap_x * overlap_y / (size[0] * size[1] / (rows * cols)) >= 0.01:
            expected.append(position)
    assert a["positions"]["lamp_region"] == expected
    assert set(a["positions"]["lamp_region"]) <= set(a["image_positions"])
    assert a["original_size_wh"] == list(size)
    assert all(i in a["image_positions"] for v in a["positions"].values() for i in v)
    changed = replace(
        p, model_inputs={**p.model_inputs, "pixel_values": p.model_inputs["pixel_values"] + 1}
    )
    with pytest.raises(SpatialMappingError, match="reproduce"):
        map_regions(processor, changed, image, mask, mask, identity="synthetic")
    ip.do_resize = False
    with pytest.raises(SpatialMappingError):
        processor_contract(processor)


def test_official_window_inverse_restores_spatial_order():
    pytest.importorskip("transformers")
    assert verify_vision_order()["nontrivial_window_permutation"]
