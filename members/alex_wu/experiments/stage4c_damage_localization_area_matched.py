"""Stage 4c: damage-region localization, area-matched. Fixes one real
methodological gap a fresh review found in stage4b_damage_localization_
expanded.py: on an image with 2+ regions of the target damage class, the
"real" condition masked every region, but each control draw was only
ever sized to match the FIRST region alone -- so the real condition
covered more pixels than the control did on multi-region images,
confounding "the real location matters" with "we just covered more
area." This stage places one control box PER real region, each
individually sized to match that region, so the real and control
conditions always cover the same total area and the same number of
separate patches -- location is the only variable left to differ. Runs
on Colab or locally.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from members.alex_wu.experiments.stage4a_damage_localization import (
    select_random_control_region,
)


def select_area_matched_control_regions(
    *,
    image_width: int,
    image_height: int,
    real_bboxes: Sequence[tuple[float, float, float, float]],
    rng: random.Random,
    max_attempts: int = 100,
) -> list[tuple[float, float, float, float]]:
    """One control box per entry in `real_bboxes`, each individually
    sized to match that region's own (w, h) -- not a single box sized to
    the combined total area. Each successive placement excludes every
    real bbox plus every control box already placed earlier in this same
    call, so the result never overlaps itself or any real region.
    Propagates select_random_control_region's ValueError uncaught if any
    one region can't be placed."""
    placed: list[tuple[float, float, float, float]] = []
    for bbox in real_bboxes:
        placed.append(
            select_random_control_region(
                image_width=image_width,
                image_height=image_height,
                region_size=bbox[2:],
                exclude_bboxes=list(real_bboxes) + placed,
                rng=rng,
                max_attempts=max_attempts,
            )
        )
    return placed
