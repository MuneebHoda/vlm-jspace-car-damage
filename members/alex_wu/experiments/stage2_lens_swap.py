"""Stage 2: scaled-up, bug-fixed causal lens-coordinate swap on Qwen2.5-VL-3B for
CarDD, reusing Stage 1's tested primitives. Fixes two concrete issues found in
teammate Chenxin's exploratory notebook (qwen_vl_cardd_demo.ipynb, read-only
reference, not modified): a malformed multi-token swap target, and testing only
one fixed late layer instead of a depth sweep. Runs at bf16, never 4-bit
quantized, to avoid a quantization confound in the exact-gradient computation.
"""

from __future__ import annotations

from vlm_jspace.data.cardd import EXPECTED_DAMAGE_CLASSES, CardDImage, CardDSplit


def pick_distinct_images(
    split: CardDSplit, *, count: int, exclude: frozenset[str]
) -> list[CardDImage]:
    """Return the first `count` eligible images (any label), skipping any whose
    identity is in `exclude`. Unlike Stage 1's pick_distinct_labeled_images, not
    restricted to one class -- Stage 2's "source class" is whatever the model
    itself answers, not a class chosen in advance.
    """
    matching = [image for image in split.images if image.eligible and image.identity not in exclude]
    if len(matching) < count:
        raise ValueError(f"only {len(matching)} eligible unused images, need {count}")
    return matching[:count]


def determine_target_class(source_class: str) -> str:
    """The next class after `source_class` in EXPECTED_DAMAGE_CLASSES order,
    wrapping around -- deterministic, never the source class itself, so a run
    is exactly reproducible rather than depending on a random target pick.
    """
    ordered = list(EXPECTED_DAMAGE_CLASSES)
    if source_class not in ordered:
        raise ValueError(f"{source_class!r} is not a recognized CarDD class")
    index = ordered.index(source_class)
    return ordered[(index + 1) % len(ordered)]


def swap_succeeded(swapped_answer: str, target_class: str) -> bool:
    """Whether the swapped generation's forced-choice answer matches the target
    class label exactly, ignoring case and surrounding whitespace.
    """
    return swapped_answer.strip().lower() == target_class.strip().lower()
