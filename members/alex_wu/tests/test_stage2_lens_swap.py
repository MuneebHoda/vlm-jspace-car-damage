"""Unit tests for the Stage 2 lens-swap pilot's pure-logic pieces."""

from __future__ import annotations

from pathlib import Path

import pytest

from members.alex_wu.experiments.stage2_lens_swap import (
    determine_target_class,
    pick_distinct_images,
    swap_succeeded,
)
from vlm_jspace.data.cardd import CardDImage, CardDSplit


def _image(image_id: int, *, labels: tuple[str, ...], eligible: bool = True) -> CardDImage:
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
    return CardDSplit(split="validation", annotation_sha256="0" * 64, categories=(), images=images)


def test_pick_distinct_images_returns_requested_count_in_split_order() -> None:
    split = _split(
        (_image(1, labels=("dent",)), _image(2, labels=("crack",)), _image(3, labels=("scratch",)))
    )
    picked = pick_distinct_images(split, count=2, exclude=frozenset())
    assert [image.image_id for image in picked] == [1, 2]


def test_pick_distinct_images_skips_excluded_and_ineligible() -> None:
    split = _split(
        (
            _image(1, labels=("dent",), eligible=False),
            _image(2, labels=("crack",)),
            _image(3, labels=("scratch",)),
        )
    )
    picked = pick_distinct_images(split, count=1, exclude=frozenset({"validation:2"}))
    assert [image.image_id for image in picked] == [3]


def test_pick_distinct_images_raises_when_not_enough_left() -> None:
    split = _split((_image(1, labels=("dent",)),))
    with pytest.raises(ValueError, match="only 1 eligible unused images"):
        pick_distinct_images(split, count=2, exclude=frozenset())


def test_determine_target_class_picks_the_next_class_in_order() -> None:
    # EXPECTED_DAMAGE_CLASSES order: dent, scratch, crack, glass shatter, lamp broken, tire flat
    assert determine_target_class("dent") == "scratch"
    assert determine_target_class("scratch") == "crack"


def test_determine_target_class_wraps_around() -> None:
    assert determine_target_class("tire flat") == "dent"


def test_determine_target_class_never_returns_the_source_class() -> None:
    from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES

    for source in EXPECTED_DAMAGE_CLASSES:
        assert determine_target_class(source) != source


def test_determine_target_class_rejects_unknown_class() -> None:
    with pytest.raises(ValueError, match="not a recognized"):
        determine_target_class("windshield chip")


def test_swap_succeeded_matches_case_and_whitespace_insensitively() -> None:
    assert swap_succeeded("  Scratch \n", "scratch") is True
    assert swap_succeeded("SCRATCH", "scratch") is True


def test_swap_succeeded_false_when_answer_differs() -> None:
    assert swap_succeeded("dent", "scratch") is False
