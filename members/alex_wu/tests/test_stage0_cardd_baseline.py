"""Unit tests for the Stage 0 CarDD sanity-check helpers (pure-logic pieces only)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from members.alex_wu.experiments.stage0_cardd_baseline import (
    LABEL_FREE_PROMPT,
    pick_labeled_image,
    pick_sample_image,
    resolve_device,
)
from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, CardDSplit


def _image(image_id: int, *, eligible: bool, labels: tuple[str, ...] = ("scratch",)) -> CardDImage:
    labels = labels if eligible else ()
    return CardDImage(
        image_id=image_id,
        split="validation",
        relative_path=Path(f"CarDD_COCO/val2017/{image_id:012d}.jpg"),
        width=640,
        height=480,
        labels=labels,
        regions=(),
        eligible=eligible,
        exclusion_reasons=() if eligible else ("no_damage_annotations",),
    )


def _split(images: tuple[CardDImage, ...]) -> CardDSplit:
    return CardDSplit(
        split="validation",
        annotation_sha256="0" * 64,
        categories=(),
        images=images,
    )


def test_pick_sample_image_returns_first_eligible_image() -> None:
    split = _split((_image(1, eligible=False), _image(2, eligible=True), _image(3, eligible=True)))
    picked = pick_sample_image(split)
    assert picked.image_id == 2


def test_pick_sample_image_respects_index() -> None:
    split = _split((_image(1, eligible=True), _image(2, eligible=True)))
    picked = pick_sample_image(split, index=1)
    assert picked.image_id == 2


def test_pick_sample_image_raises_when_no_eligible_images() -> None:
    split = _split((_image(1, eligible=False),))
    with pytest.raises(ValueError, match="no eligible images"):
        pick_sample_image(split)


def test_pick_sample_image_raises_when_index_out_of_range() -> None:
    split = _split((_image(1, eligible=True),))
    with pytest.raises(ValueError, match="out of range"):
        pick_sample_image(split, index=5)


def test_pick_labeled_image_returns_first_matching_image() -> None:
    split = _split(
        (
            _image(1, eligible=True, labels=("dent",)),
            _image(2, eligible=True, labels=("crack",)),
            _image(3, eligible=True, labels=("crack", "tire flat")),
        )
    )
    picked = pick_labeled_image(split, "crack")
    assert picked.image_id == 2


def test_pick_labeled_image_respects_index() -> None:
    split = _split(
        (
            _image(1, eligible=True, labels=("crack",)),
            _image(2, eligible=True, labels=("crack",)),
        )
    )
    picked = pick_labeled_image(split, "crack", index=1)
    assert picked.image_id == 2


def test_pick_labeled_image_skips_ineligible_and_non_matching() -> None:
    split = _split(
        (
            _image(1, eligible=False, labels=("crack",)),
            _image(2, eligible=True, labels=("dent",)),
            _image(3, eligible=True, labels=("crack",)),
        )
    )
    picked = pick_labeled_image(split, "crack")
    assert picked.image_id == 3


def test_pick_labeled_image_raises_when_no_match() -> None:
    split = _split((_image(1, eligible=True, labels=("dent",)),))
    with pytest.raises(ValueError, match="no eligible images with label"):
        pick_labeled_image(split, "crack")


def test_pick_labeled_image_raises_when_index_out_of_range() -> None:
    split = _split((_image(1, eligible=True, labels=("crack",)),))
    with pytest.raises(ValueError, match="out of range"):
        pick_labeled_image(split, "crack", index=5)


def test_resolve_device_passes_through_explicit_names() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_label_free_prompt_never_names_a_damage_class() -> None:
    lowered = LABEL_FREE_PROMPT.lower()
    for damage_class in EXPECTED_DAMAGE_CLASSES:
        assert damage_class not in lowered
