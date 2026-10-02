"""A real-shape control must retain every focal pixel and avoid all annotations."""

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from vlm_jspace.data.cardd import CardDImage, Region
from vlm_jspace.followup_regions import (
    CONDITIONS,
    annotation_masks,
    focal_category,
    freeze_restoration_donors,
    make_region_conditions,
    matched_control_mask,
)


def test_polygon_union_control_and_missing_control_are_honest() -> None:
    regions = (
        Region(1, 1, "lamp broken", (2, 2, 4, 3), 12, ((2, 2, 6, 2, 2, 5),), False, {}),
        Region(2, 1, "lamp broken", (7, 4, 2, 2), 4, ((7, 4, 9, 4, 9, 6),), False, {}),
        Region(3, 2, "dent", (14, 2, 3, 3), 9, ((14, 2, 17, 2, 17, 5),), False, {}),
    )
    annotation = CardDImage(
        1, "validation", Path("val.jpg"), 30, 20, ("dent", "lamp broken"), regions, True, ()
    )
    assert focal_category(annotation, {"dent": 100, "lamp broken": 10}) == "lamp broken"
    target, all_damage, metadata = annotation_masks(annotation, "lamp broken")
    # The union keeps both lamp instances and leaves the bounding-box gap untouched.
    assert target.getpixel((3, 3)) == 255 and target.getpixel((9, 5)) == 255
    assert target.getpixel((6, 5)) == 0 and target.getpixel((15, 3)) == 0
    control, matching = matched_control_mask(target, all_damage, seed=17)
    assert control is not None and matching["control_matched"]
    assert control.histogram()[255] == metadata["target_mask_area_pixels"]
    assert ImageChops.multiply(control, all_damage).getbbox() is None
    x0, y0, x1, y1 = matching["control_bbox_xyxy"]
    assert control.crop((x0, y0, x1, y1)).tobytes() == target.crop(target.getbbox()).tobytes()
    repeat, repeat_metadata = matched_control_mask(target, all_damage, seed=17)
    assert repeat is not None and repeat.tobytes() == control.tobytes()
    assert repeat_metadata == matching
    unavailable, failure = matched_control_mask(target, Image.new("L", target.size, 255))
    assert unavailable is None and not failure["control_matched"]
    assert failure["control_annotation_overlap_pixels"] is None
    assert failure["control_geometry_failure"] == "no_zero_overlap_placement_in_frozen_search"
    image = Image.new("RGB", target.size, (10, 20, 30))
    variants, _ = make_region_conditions(image, annotation, "lamp broken")
    assert tuple(variants) == CONDITIONS
    assert all(variant is not None and variant.size == image.size for variant in variants.values())
    assert variants["target_gray"].getpixel((3, 3)) == (128, 128, 128)  # type: ignore[union-attr]
    assert variants["target_gray"].getpixel((6, 5)) == (10, 20, 30)  # type: ignore[union-attr]
    assert variants["target_mean"].tobytes() == image.tobytes()  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="eligible train/validation"):
        annotation_masks(replace(annotation, split="test"), "lamp broken")
    with pytest.raises(ValueError, match="decoded dimensions"):
        make_region_conditions(Image.new("RGB", (1, 1)), annotation, "lamp broken")


def test_donors_follow_the_complete_train_order_and_ignore_outputs() -> None:
    from vlm_jspace.artifacts import stable_hash
    from vlm_jspace.data.cohort import create_cohort

    rows = [
        {
            "identity": f"train:{index}",
            "split": "train",
            "eligible": True,
            "original_size": [30, 20],
            "labels": ["lamp broken"] if index % 2 else ["dent"],
        }
        for index in range(1, 9)
    ]
    rows.append(
        {
            "identity": "train:9",
            "split": "train",
            "eligible": True,
            "original_size": [30, 20],
            "labels": ["lamp broken"],
        }
    )
    rows.extend(
        {
            "identity": f"validation:{index}",
            "split": "validation",
            "eligible": True,
            "original_size": [30, 20],
            "labels": ["lamp broken"],
        }
        for index in (1, 2)
    )
    manifest = {
        "images": rows,
        "subsets": {"concept_discovery": [f"train:{i}" for i in range(1, 9)]},
    }
    protocol = {
        "seed": 17,
        "protocol_sha256": "frozen",
        "cohorts": {"restoration": {"image_ids": ["validation:2", "validation:1"]}},
    }
    donors = freeze_restoration_donors(manifest, protocol)
    order = create_cohort(manifest, 8, "train", 17)["image_ids"]
    positives = [identity for identity in order if int(identity.split(":")[1]) % 2][:2]
    assert donors["donor_by_validation_id"] == dict(
        zip(["validation:2", "validation:1"], positives, strict=True)
    )
    assert "train:9" not in donors["donor_by_validation_id"].values()
    assert donors["eligible_train_ordering_sha256"] == stable_hash(order)
