"""Verified Qwen image-patch origins and frozen spatial restoration controls."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ..artifacts import stable_hash
from .qwen_vl import PreparedQwenInput
from .restoration import RestorationSite, prefix_token_groups

OVERLAP = 0.01
CONDITIONS = ("prefix", "image", "lamp_region", "non_lamp", "random_outside", "spatial_control")
MATCHED = ("image", "random_outside", "spatial_control")


class SpatialMappingError(ValueError):
    """The processor correspondence is unverified; localization must stop."""


def processor_contract(processor: Any) -> dict[str, Any]:
    """Require the actual pinned preprocessing implementation, not a lookalike grid."""
    import transformers
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vision
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.vision_utils import get_vision_window_index

    ip = processor.image_processor
    if (
        transformers.__version__ != "5.17.0"
        or type(ip) is not Qwen2VLImageProcessor
        or (ip.patch_size, ip.merge_size, ip.temporal_patch_size) != (14, 2, 2)
        or ip.size != {"shortest_edge": 3136, "longest_edge": 12845056}
        or not all((ip.do_resize, ip.do_convert_rgb, ip.do_rescale, ip.do_normalize))
        or int(ip.resample) != 3
        or ip.rescale_factor != 1 / 255
        or list(ip.image_mean) != [0.48145466, 0.4578275, 0.40821073]
        or list(ip.image_std) != [0.26862954, 0.26130258, 0.27577711]
    ):
        raise SpatialMappingError("unsupported processor; spatial correspondence requires re-audit")
    return {
        "transformers": transformers.__version__,
        "image_processor": json.loads(json.dumps(ip.to_dict())),
        "implementation_sha256": {
            Path(inspect.getfile(module)).name: hashlib.sha256(
                Path(inspect.getfile(module)).read_bytes()
            ).hexdigest()
            for module in (
                Qwen2VLImageProcessor,
                vision.Qwen2_5_VisionTransformerPretrainedModel,
                get_vision_window_index,
                type(ip).__mro__[1],
            )
        },
    }


def verify_patch_order(ip: Any, grid_h: int, grid_w: int) -> None:
    """Feed unique merged-cell markers through the official processor patchifier."""
    p, m = ip.patch_size, ip.merge_size
    rows, cols = grid_h // m, grid_w // m
    marker = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    pixels = marker.repeat_interleave(p * m, 0).repeat_interleave(p * m, 1)
    packed = ip(
        images=pixels.unsqueeze(0).expand(3, -1, -1),
        do_resize=False,
        do_rescale=False,
        do_normalize=False,
        return_tensors="pt",
    )
    expected = torch.arange(rows * cols).reshape(-1, 1).expand(-1, m * m * 3 * 2 * p * p)
    if packed["image_grid_thw"].tolist() != [[1, grid_h, grid_w]] or not torch.equal(
        packed["pixel_values"].reshape(rows * cols, -1), expected
    ):
        raise SpatialMappingError("official patch grouping/order differs from spatial map")


def mask_fractions(mask: Image.Image, rows: int, cols: int) -> list[float]:
    """Exact raster-pixel area in inverse-resized merged-cell rectangles.

    Pixel cells are piecewise constant. Bilinear interpolation of their cumulative
    integral handles fractional original-pixel boundaries without resizing a mask.
    """
    if mask.mode != "L" or any(mask.histogram()[1:255]) or min(rows, cols, *mask.size) <= 0:
        raise ValueError("positive grid and binary original-size L mask required")
    width, height = mask.size
    values = (
        torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8).reshape(height, width).long()
        // 255
    )
    integral = torch.nn.functional.pad(values.cumsum(0).cumsum(1), (1, 0, 1, 0))

    def area(x_numerator: int, y_numerator: int) -> int:
        x0, fx = divmod(x_numerator, cols)
        y0, fy = divmod(y_numerator, rows)
        x1, y1 = min(x0 + 1, width), min(y0 + 1, height)
        return int(
            (cols - fx) * (rows - fy) * integral[y0, x0]
            + fx * (rows - fy) * integral[y0, x1]
            + (cols - fx) * fy * integral[y1, x0]
            + fx * fy * integral[y1, x1]
        )

    result = []
    for row in range(rows):
        y0, y1 = row * height, (row + 1) * height
        for col in range(cols):
            x0, x1 = col * width, (col + 1) * width
            numerator = area(x1, y1) - area(x0, y1) - area(x1, y0) + area(x0, y0)
            result.append(numerator / (width * height))
    return result


def select_controls(
    image_positions: Sequence[int],
    rows: int,
    cols: int,
    target_fractions: Sequence[float],
    damage_fractions: Sequence[float],
    *,
    identity: str,
    seed: int = 17,
) -> dict[str, Any]:
    """Choose controls from geometry only, before any generated restoration outcome."""
    positions = list(image_positions)
    if (
        len(positions) != rows * cols
        or len(target_fractions) != len(positions)
        or len(damage_fractions) != len(positions)
    ):
        raise ValueError("spatial grid and masks disagree")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (*target_fractions, *damage_fractions)):
        raise ValueError("invalid spatial overlap fraction")
    target = [i for i, fraction in enumerate(target_fractions) if fraction >= OVERLAP]
    outside = sorted(set(range(len(positions))) - set(target))
    random_seed = int(stable_hash([seed, identity, "a5-random-outside"])[:16], 16)
    random_indices = (
        sorted(random.Random(random_seed).sample(outside, len(target)))
        if (target and len(outside) >= len(target))
        else []
    )
    control: list[int] = []
    translation = None
    if target:
        coords = [divmod(i, cols) for i in target]
        min_r, max_r = min(r for r, _ in coords), max(r for r, _ in coords)
        min_c, max_c = min(c for _, c in coords), max(c for _, c in coords)
        candidates = []
        for dr in range(-min_r, rows - max_r):
            for dc in range(-min_c, cols - max_c):
                translated = sorted((r + dr) * cols + c + dc for r, c in coords)
                if set(translated).isdisjoint(target):
                    overlap = sum(damage_fractions[i] for i in translated)
                    # Rank annotations first; stable hash breaks ties without outcomes.
                    candidates.append((overlap, stable_hash([seed, identity, dr, dc]), dr, dc))
        if candidates:
            overlap, _, dr, dc = min(candidates)
            control = sorted((r + dr) * cols + c + dc for r, c in coords)
            translation = [dr, dc]
    selections = {
        "image": positions,
        "lamp_region": [positions[i] for i in target],
        "non_lamp": [positions[i] for i in outside] if target else [],
        "random_outside": [positions[i] for i in random_indices],
        "spatial_control": [positions[i] for i in control],
    }
    reasons = {
        "lamp_region": "no_token_reaches_frozen_one_percent_overlap",
        "non_lamp": "no_target_or_empty_complement",
        "random_outside": "insufficient_outside_tokens_for_equal_count",
        "spatial_control": "no_disjoint_in_bounds_shape_translation",
    }
    return {
        "positions": selections,
        "unavailable": {k: reasons[k] for k, v in selections.items() if not v},
        "random_seed": random_seed,
        "control_translation_rc": translation,
        "control_annotation_overlap_fraction_sum": sum(damage_fractions[i] for i in control)
        if control
        else None,
        "control_annotation_negative": bool(control)
        and all(damage_fractions[i] <= 1e-12 for i in control),
        "control_policy": (
            "exact token-footprint translation; minimum annotation overlap; seeded tie"
        ),
    }


def map_regions(
    processor: Any,
    prepared: PreparedQwenInput,
    image: Image.Image,
    target: Image.Image,
    all_damage: Image.Image,
    *,
    identity: str,
    seed: int = 17,
) -> dict[str, Any]:
    """Verify actual preprocessing and return absolute original-prefix token indices."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    contract = processor_contract(processor)
    ip = processor.image_processor
    if image.mode != "RGB" or target.size != image.size or all_damage.size != image.size:
        raise SpatialMappingError("mapping requires the same decoded original RGB image and masks")
    groups = prefix_token_groups(prepared)
    grid = prepared.model_inputs["image_grid_thw"].cpu()
    if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
        raise SpatialMappingError("only one still image is verified")
    _, gh, gw = map(int, grid[0].tolist())
    if gh % 2 or gw % 2 or gh * gw // 4 != len(groups["image"]):
        raise SpatialMappingError("merged spatial grid disagrees with modality mask")
    actual = ip(images=image, return_tensors="pt")
    if not torch.equal(actual["image_grid_thw"], grid) or not torch.equal(
        actual["pixel_values"], prepared.model_inputs["pixel_values"].cpu()
    ):
        raise SpatialMappingError("original photograph does not reproduce actual processor tensors")
    processed_h, processed_w = smart_resize(
        image.height, image.width, factor=28, min_pixels=3136, max_pixels=12845056
    )
    if (processed_h, processed_w) != (gh * 14, gw * 14):
        raise SpatialMappingError("actual grid requires an unverified resize/crop/pad transform")
    verify_patch_order(ip, gh, gw)
    rows, cols = gh // 2, gw // 2
    target_fractions = mask_fractions(target, rows, cols)
    damage_fractions = mask_fractions(all_damage, rows, cols)
    return {
        "schema_version": 1,
        "verified": True,
        "original_size_wh": list(image.size),
        "processed_size_wh": [processed_w, processed_h],
        "grid_thw": grid.tolist(),
        "merged_grid_rc": [rows, cols],
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "overlap_threshold": OVERLAP,
        "original_to_processed_scale_xy": [processed_w / image.width, processed_h / image.height],
        "image_positions": list(groups["image"]),
        "target_overlap_fractions": target_fractions,
        "damage_overlap_fractions": damage_fractions,
        "mask_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
        "contract": contract,
        "spatial_interpretation": (
            "inverse-resized patch origins, not exclusive receptive fields; "
            "bicubic/attention mix information"
        ),
        **select_controls(
            groups["image"],
            rows,
            cols,
            target_fractions,
            damage_fractions,
            identity=identity,
            seed=seed,
        ),
    }


def region_site(
    prepared: PreparedQwenInput, positions: Sequence[int], *, layer: int = 0
) -> RestorationSite:
    """Reuse the native-copy hook's image-only coordinate guard."""
    prefix_token_groups(prepared)
    return RestorationSite.from_prepared(prepared, layer, "image", image_positions=positions)


def matched_region_source(
    clean: torch.Tensor,
    masked: torch.Tensor,
    target: Sequence[int],
    selected: Sequence[int],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """BF16-rounded diagnostic: selected edit norm matched to native lamp-region L2."""
    if clean.dtype != torch.bfloat16 or masked.dtype != clean.dtype or clean.shape != masked.shape:
        raise ValueError("magnitude diagnostic requires identical native BF16 shapes")
    if (
        clean.ndim != 2
        or not target
        or not selected
        or not bool(torch.isfinite(clean).all() & torch.isfinite(masked).all())
    ):
        raise ValueError("finite native states and nonempty target/selected indices required")
    for indices in (target, selected):
        if list(indices) != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(clean):
            raise ValueError("invalid original-prefix magnitude positions")
    c, m = clean.double().cpu(), masked.double().cpu()
    target_norm = float((c[list(target)] - m[list(target)]).norm())
    original = float((c[list(selected)] - m[list(selected)]).norm())
    scale = target_norm / original if original else 0.0
    source = masked.cpu().clone()
    source[list(selected)] = (
        m[list(selected)] + scale * (c[list(selected)] - m[list(selected)])
    ).to(torch.bfloat16)
    if not bool(torch.isfinite(source).all()):
        raise ValueError("BF16 diagnostic overflow")
    actual = float((source[list(selected)].double() - m[list(selected)]).norm())
    error = abs(actual - target_norm) / target_norm if target_norm else 0.0
    return source, {
        "target_region_norm": target_norm,
        "unscaled_norm": original,
        "scale": scale,
        "actual_edit_norm": actual,
        "relative_error": error,
        "match_valid": target_norm > 0 and original > 0 and error <= 0.001,
        "source_is_native_copy": False,
        "changed_from_native_clean_positions": int(
            source[list(selected)].ne(clean.cpu()[list(selected)]).any(-1).sum()
        ),
    }


def verify_vision_order() -> dict[str, Any]:
    """Exercise official vision forward's window/merger inverse using marker modules.

    This verifies ordering, not vision inference: no pretrained weights or GPU are loaded.
    """
    from torch import nn
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VisionTransformerPretrainedModel,
    )
    from transformers.vision_utils import get_vision_window_index

    class Markers(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (torch.arange(len(x)) // 4).float().unsqueeze(1).expand(-1, 8)

    class Merger(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.reshape(-1, 4, 8)[:, 0]

    with torch.random.fork_rng():
        config = Qwen2_5_VLVisionConfig(
            depth=0,
            hidden_size=8,
            intermediate_size=16,
            out_hidden_size=8,
            num_heads=2,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
            window_size=112,
        )
        model: Any = Qwen2_5_VisionTransformerPretrainedModel(config)
        model.patch_embed, model.merger = Markers(), Merger()
        nontrivial = False
        for gh, gw in ((4, 6), (10, 14), (16, 20)):
            grid = torch.tensor([[1, gh, gw]])
            order, _ = get_vision_window_index(grid, 2, 112, 14)
            nontrivial |= not torch.equal(order, torch.arange(gh * gw // 4))
            result = model(torch.zeros(gh * gw, 1176), grid).pooler_output
            if not torch.equal(result[:, 0], torch.arange(gh * gw // 4)):
                raise SpatialMappingError("vision encoder did not restore merged spatial ordering")
        if not nontrivial:
            raise SpatialMappingError("vision permutation probe did not exercise window reordering")
    return {
        "passed": True,
        "grids_tested": 3,
        "nontrivial_window_permutation": True,
        "pretrained_weights_loaded": False,
        "scope": "official patch/window/merger ordering only",
    }
