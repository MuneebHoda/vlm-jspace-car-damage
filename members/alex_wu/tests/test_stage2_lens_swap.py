"""Unit tests for the Stage 2 lens-swap pilot's pure-logic pieces."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from members.alex_wu.experiments.stage2_lens_swap import (
    apply_swap,
    determine_target_class,
    partial_success,
    pick_distinct_images,
    scoped_swap_hooks,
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


def test_apply_swap_matches_hand_computed_formula() -> None:
    # h = [1, 0, 0], src = [1, 0, 0] (unit), tgt = [0, 1, 0] (unit)
    # coeff = h.src = 1 -> h - 1*src + 1*tgt = [0, 1, 0]
    h = torch.tensor([[1.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_apply_swap_leaves_component_orthogonal_to_source_untouched() -> None:
    # h has no component along src -> coeff = 0 -> h unchanged
    h = torch.tensor([[0.0, 0.0, 5.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, h)


def test_apply_swap_broadcasts_across_multiple_positions() -> None:
    h = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    result = apply_swap(h, src, tgt)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]))


def test_scoped_swap_hooks_transforms_output_while_active() -> None:
    layer = nn.Identity()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        result = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))


def test_scoped_swap_hooks_removes_hook_after_exit() -> None:
    layer = nn.Identity()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        pass
    result = layer(h)
    assert torch.allclose(result, h)  # unchanged -- hook no longer active


def test_scoped_swap_hooks_handles_tuple_outputs() -> None:
    class _TupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return x, "extra"

    layer = _TupleLayer()
    src = torch.tensor([1.0, 0.0, 0.0])
    tgt = torch.tensor([0.0, 1.0, 0.0])
    h = torch.tensor([[1.0, 0.0, 0.0]])

    with scoped_swap_hooks({layer: (src, tgt)}):
        result, extra = layer(h)
    assert torch.allclose(result, torch.tensor([[0.0, 1.0, 0.0]]))
    assert extra == "extra"


def test_partial_success_true_when_proxy_word_is_a_substring() -> None:
    assert partial_success("lamp flat", " flat") is True
    assert partial_success("tire dent", " dent") is True


def test_partial_success_true_for_an_exact_match_too() -> None:
    assert partial_success("scratch", " scratch") is True


def test_partial_success_false_when_proxy_word_absent() -> None:
    assert partial_success("dent", " scratch") is False


def test_partial_success_case_insensitive() -> None:
    assert partial_success("LAMP FLAT", " flat") is True
