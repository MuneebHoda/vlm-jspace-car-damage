"""Frozen CarDD polygon occlusions and matched annotation-negative controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageStat

from .artifacts import atomic_write_json, stable_hash
from .data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, DamageClass, load_cardd_split
from .data.cohort import create_cohort
from .data.manifest import _inside_git_worktree

CONDITIONS = (
    "clean",
    "target_gray",
    "target_mean",
    "control_gray",
    "control_mean",
    "brightness",
    "blur",
)
BRIGHTNESS_FACTOR = 1.1
BLUR_RADIUS = 2.0
CONTROL_SEARCH_LIMIT = 4096


def focal_category(image: CardDImage, train_prevalence: Mapping[str, int]) -> DamageClass:
    """Choose the least prevalent annotated class using eligible train metadata only."""
    if image.split == "test" or not image.eligible or not image.labels:
        raise ValueError("region evaluation requires an eligible train/validation image")
    if any(label not in train_prevalence for label in image.labels):
        raise ValueError("training prevalence must include every annotated class")
    return min(
        image.labels,
        key=lambda label: (train_prevalence[label], EXPECTED_DAMAGE_CLASSES.index(label)),
    )


def _mask_sha256(mask: Image.Image) -> str:
    return hashlib.sha256(str(mask.size).encode() + mask.tobytes()).hexdigest()


def annotation_masks(
    annotation: CardDImage, focal: DamageClass
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Rasterize the union of original polygons, never a bounding-box substitute.

    Pillow's inclusive polygon rasterization is frozen here. Pixel mask area can
    differ from the COCO continuous polygon-area field; both are retained.
    """
    if annotation.split == "test" or not annotation.eligible or focal not in annotation.labels:
        raise ValueError("focal class must be annotated in an eligible train/validation image")
    target = Image.new("L", (annotation.width, annotation.height), 0)
    all_damage = Image.new("L", target.size, 0)
    target_draw, all_draw = ImageDraw.Draw(target), ImageDraw.Draw(all_damage)
    focal_regions = [region for region in annotation.regions if region.category == focal]
    for region in annotation.regions:
        for polygon in region.polygons:
            xy = list(zip(polygon[::2], polygon[1::2], strict=True))
            all_draw.polygon(xy, fill=255)
            if region.category == focal:
                target_draw.polygon(xy, fill=255)
    area = target.histogram()[255]
    metadata = {
        "base_image_id": annotation.identity,
        "focal_class": focal,
        "target_annotation_ids": [region.annotation_id for region in focal_regions],
        "rasterization": "Pillow ImageDraw polygon; inclusive boundary; union without padding",
        "original_size": list(target.size),
        "target_mask_area_pixels": area,
        "target_mask_fraction": area / (annotation.width * annotation.height),
        "target_coco_instance_area_sum": sum(region.area for region in focal_regions),
        "all_damage_mask_area_pixels": all_damage.histogram()[255],
        "target_mask_sha256": _mask_sha256(target),
        "all_damage_mask_sha256": _mask_sha256(all_damage),
        "target_bbox_xyxy": list(target.getbbox() or ()),
        "geometry_failure": "empty_focal_raster" if not area else None,
    }
    return target, all_damage, metadata


def _packed_rows(mask: Image.Image) -> list[int]:
    binary = mask.convert("1", dither=Image.Dither.NONE)
    width, height = binary.size
    stride = (width + 7) // 8
    padding = stride * 8 - width
    data = binary.tobytes()
    return [
        int.from_bytes(data[y * stride : (y + 1) * stride], "big") >> padding for y in range(height)
    ]


def matched_control_mask(
    target: Image.Image, all_damage: Image.Image, *, seed: int = 17
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Translate the exact focal bitmap without overlap with any annotated damage.

    A bounded, seeded search avoids selecting a control from model behavior.
    An unmatched result means this search found no placement, not proof that a
    placement cannot exist, and never licenses calling that region undamaged.
    """
    if target.mode != "L" or all_damage.mode != "L" or target.size != all_damage.size:
        raise ValueError("matching requires equal-size binary L masks")
    if any(target.histogram()[1:255]) or any(all_damage.histogram()[1:255]):
        raise ValueError("matching requires binary masks")
    bbox = target.getbbox()
    metadata: dict[str, Any] = {
        "control_policy": "seeded integer translation of exact focal union; no annotation overlap",
        "control_search_limit": CONTROL_SEARCH_LIMIT,
        "control_search_seed": seed,
        "control_attempts": 0,
        "control_matched": False,
        "control_geometry_failure": None,
        "control_annotation_overlap_pixels": None,
    }
    if bbox is None:
        metadata["control_geometry_failure"] = "empty_focal_raster"
        return None, metadata
    crop = target.crop(bbox)
    crop_width, crop_height = crop.size
    width, height = target.size
    x_count, y_count = width - crop_width + 1, height - crop_height + 1
    possible = x_count * y_count
    edges = [0, x_count - 1, (y_count - 1) * x_count, possible - 1]
    sampled = random.Random(seed).sample(range(possible), min(CONTROL_SEARCH_LIMIT, possible))
    candidates = list(dict.fromkeys([*edges, *sampled]))[:CONTROL_SEARCH_LIMIT]
    metadata["control_possible_translations"] = possible
    metadata["control_search_exhaustive"] = len(candidates) == possible
    target_rows, damage_rows = _packed_rows(crop), _packed_rows(all_damage)
    active_rows = [(y, row) for y, row in enumerate(target_rows) if row]
    # ponytail: at most 4096 bigint row scans; use convolution if larger masks need more search.
    for index, candidate in enumerate(candidates, start=1):
        x, y = candidate % x_count, candidate // x_count
        shift = width - crop_width - x
        metadata["control_attempts"] = index
        if any((row << shift) & damage_rows[y + dy] for dy, row in active_rows):
            continue
        control = Image.new("L", target.size, 0)
        control.paste(crop, (x, y))
        overlap = ImageChops.multiply(control, all_damage).histogram()[255]
        if overlap or control.histogram()[255] != target.histogram()[255]:
            raise AssertionError("control translation changed area or overlapped annotations")
        metadata.update(
            control_matched=True,
            control_translation_xy=[x - bbox[0], y - bbox[1]],
            control_bbox_xyxy=[x, y, x + crop_width, y + crop_height],
            control_mask_area_pixels=control.histogram()[255],
            control_mask_sha256=_mask_sha256(control),
            control_annotation_overlap_pixels=overlap,
        )
        return control, metadata
    metadata["control_geometry_failure"] = "no_zero_overlap_placement_in_frozen_search"
    return None, metadata


def make_region_conditions(
    image: Image.Image, annotation: CardDImage, focal: DamageClass, *, seed: int = 17
) -> tuple[dict[str, Image.Image | None], dict[str, Any]]:
    """Make seven variants; missing controls remain None and explicitly ineligible.

    Pixel dimensions are retained. The caller must additionally verify equal
    processor visual-token grids before running the paired VLM comparison.
    """
    if image.size != (annotation.width, annotation.height):
        raise ValueError("decoded dimensions disagree with the frozen annotation")
    target, damage, metadata = annotation_masks(annotation, focal)
    control_seed = int(stable_hash([seed, annotation.identity, focal])[:16], 16)
    control, matching = matched_control_mask(target, damage, seed=control_seed)
    metadata.update(matching)
    rgb = image.convert("RGB")
    mean = tuple(round(channel) for channel in ImageStat.Stat(rgb).mean)
    metadata.update(
        gray_fill_rgb=[128, 128, 128],
        image_mean_fill_rgb=list(mean),
        brightness_factor=BRIGHTNESS_FACTOR,
        blur_gaussian_radius=BLUR_RADIUS,
        processor_grid_parity="caller_must_verify",
    )
    conditions: dict[str, Image.Image | None] = {"clean": rgb.copy()}
    for name, mask in (("target", target), ("control", control)):
        for fill_name, fill in (("gray", (128, 128, 128)), ("mean", mean)):
            conditions[f"{name}_{fill_name}"] = (
                Image.composite(Image.new("RGB", rgb.size, fill), rgb, mask)
                if mask is not None and metadata["geometry_failure"] is None
                else None
            )
    conditions["brightness"] = ImageEnhance.Brightness(rgb).enhance(BRIGHTNESS_FACTOR)
    conditions["blur"] = rgb.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    return conditions, metadata


def freeze_region_protocol(
    manifest: Mapping[str, Any],
    dataset_root: Path,
    *,
    development_size: int = 60,
    validation_size: int = 240,
    restoration_size: int = 120,
    seed: int = 17,
) -> dict[str, Any]:
    """Freeze cohorts and settings from train/validation annotations, without VLM outputs."""
    train = load_cardd_split(dataset_root, "train")
    validation = load_cardd_split(dataset_root, "validation")
    by_id = {image.identity: image for image in (*train.images, *validation.images)}
    permitted = set(manifest["subsets"]["concept_discovery"])
    train_rows = [
        row
        for row in manifest["images"]
        if row["split"] == "train" and row["eligible"] and row["identity"] in permitted
    ]
    for row in manifest["images"]:
        if row["split"] not in {"train", "validation"}:
            continue
        annotation = by_id.get(row["identity"])
        expected_hash = (
            train.annotation_sha256 if row["split"] == "train" else (validation.annotation_sha256)
        )
        if (
            annotation is None
            or row["source_annotation_sha256"] != expected_hash
            or (
                list(annotation.labels) != row["labels"]
                or [annotation.width, annotation.height] != list(row["original_size"])
                or str(annotation.relative_path) != row["relative_path"]
            )
        ):
            raise ValueError("frozen manifest disagrees with original train/validation annotations")
    prevalence: dict[str, int] = {
        label: sum(label in row["labels"] for row in train_rows)
        for label in EXPECTED_DAMAGE_CLASSES
    }
    development = create_cohort(manifest, development_size, "train", seed)
    evaluation = create_cohort(manifest, validation_size, "validation", seed)
    lamp_manifest = dict(manifest)
    lamp_manifest["images"] = [
        row
        for row in manifest["images"]
        if row["split"] == "validation" and row["eligible"] and "lamp broken" in row["labels"]
    ]
    restoration = create_cohort(lamp_manifest, restoration_size, "validation", seed)
    development_diagnostics: list[dict[str, Any]] = []
    for identity in development["image_ids"]:
        annotation = by_id[identity]
        focal = focal_category(annotation, prevalence)
        target, damage, diagnostics = annotation_masks(annotation, focal)
        control_seed = int(stable_hash([seed, identity, focal])[:16], 16)
        _, matching = matched_control_mask(target, damage, seed=control_seed)
        development_diagnostics.append({**diagnostics, **matching})
    protocol: dict[str, Any] = {
        "schema_version": 1,
        "study": "h100-followup-2026-10-02",
        "selection_source": "annotation metadata only; no model outcomes",
        "validation_status": "exploratory; prior validation exposure retained",
        "test_policy": "374 test images excluded; no test annotations loaded or pixels decoded",
        "seed": seed,
        "conditions": list(CONDITIONS),
        "settings": {
            "gray_fill_rgb": [128, 128, 128],
            "mean_fill": "rounded per-channel arithmetic mean of complete original RGB image",
            "brightness_factor": BRIGHTNESS_FACTOR,
            "blur_gaussian_radius": BLUR_RADIUS,
            "control_search_limit": CONTROL_SEARCH_LIMIT,
            "control_policy": (
                "integer translation of exact focal union, zero all-annotation overlap"
            ),
            "unmatched_policy": (
                "retain requested logical cells as ineligible; never substitute masks"
            ),
            "processor_grid_parity": "required by inference pipeline",
            "occluded_evaluation": "evidence sensitivity; unchanged accuracy not a target",
        },
        "focal_policy": "least eligible-train image prevalence; CarDD class-order tie break",
        "eligible_train_count": len(train_rows),
        "train_class_prevalence": prevalence,
        "cohorts": {"development": development, "region": evaluation, "restoration": restoration},
        "region_focal_classes": {
            identity: focal_category(by_id[identity], prevalence)
            for identity in evaluation["image_ids"]
        },
        "development_mask_diagnostics": development_diagnostics,
        "development_summary": {
            "matched_controls": sum(row["control_matched"] for row in development_diagnostics),
            "unmatched_controls": sum(
                not row["control_matched"] for row in development_diagnostics
            ),
            "focal_counts": dict(Counter(row["focal_class"] for row in development_diagnostics)),
        },
    }
    protocol["protocol_sha256"] = stable_hash(protocol)
    return protocol


def freeze_restoration_donors(
    manifest: Mapping[str, Any], region_protocol: Mapping[str, Any]
) -> dict[str, Any]:
    """Pair frozen validation cases with distinct training lamp references by index."""
    seed = int(region_protocol["seed"])
    validation_ids = list(region_protocol["cohorts"]["restoration"]["image_ids"])
    by_id = {row["identity"]: row for row in manifest["images"]}
    if len(set(validation_ids)) != len(validation_ids) or any(
        identity not in by_id
        or by_id[identity]["split"] != "validation"
        or not by_id[identity]["eligible"]
        or "lamp broken" not in by_id[identity]["labels"]
        for identity in validation_ids
    ):
        raise ValueError(
            "restoration cases must be distinct eligible lamp-positive validation images"
        )
    permitted = set(manifest["subsets"]["concept_discovery"])
    groups = {
        row.get("original_group_id", row["identity"])
        for row in manifest["images"]
        if row["split"] == "train" and row["eligible"] and row["identity"] in permitted
    }
    train_cohort = create_cohort(manifest, len(groups), "train", seed)
    donors = [
        identity
        for identity in train_cohort["image_ids"]
        if "lamp broken" in by_id[identity]["labels"]
    ][: len(validation_ids)]
    if len(donors) != len(validation_ids):
        raise ValueError("not enough distinct eligible training lamp donors")
    result: dict[str, Any] = {
        "schema_version": 1,
        "seed": seed,
        "source_manifest_sha256": stable_hash(manifest),
        "region_protocol_sha256": region_protocol["protocol_sha256"],
        "eligible_train_ordering_sha256": train_cohort["ordering_sha256"],
        "selection_policy": (
            "first lamp-positive images in full frozen eligible-train stratified order; "
            "paired by index with frozen validation restoration cohort; no model outcomes"
        ),
        "donor_component": "J100 k25 clean-minus-gray-lamp-occluded state; layer22/pre_generation",
        "prompt_policy": "same closed-set prompt as recipient, independently for both prompts",
        "interpretation": (
            "privileged wrong-image reference control; uses donor clean-image information; "
            "not autonomous recovery or a ground-truth-free repair"
        ),
        "donor_by_validation_id": dict(zip(validation_ids, donors, strict=True)),
        "donor_count": len(donors),
    }
    result["donors_sha256"] = stable_hash(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.is_symlink() or _inside_git_worktree(args.output):
        parser.error("private region protocol must remain outside a Git worktree")
    manifest = cast(dict[str, Any], json.loads(args.manifest.read_text()))
    protocol = freeze_region_protocol(manifest, args.dataset_root)
    atomic_write_json(args.output, protocol)
    print(
        json.dumps(
            {
                "protocol_sha256": protocol["protocol_sha256"],
                "development_summary": protocol["development_summary"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
