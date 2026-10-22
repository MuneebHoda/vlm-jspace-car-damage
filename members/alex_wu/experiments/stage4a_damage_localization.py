"""Stage 4a: damage-region localization. Tests whether the MLP neurons
stage3f already found causally important for each CarDD damage class are
spatially grounded -- do they respond to the real damage location in a
photo, or would masking any region move them just as much? For each
class's stage3f stable neurons at layer 34: read each neuron's activation
on the original image, on a copy with the real annotated damage region
masked out, and on a copy with a same-size random region masked out
instead, then compare how much each masking moves the neurons versus the
other. Runs on Colab or locally.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw


def mask_region(
    image: Image.Image,
    bbox_xywh: tuple[float, float, float, float],
    fill: tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Returns a NEW image with the rectangle `[x, y, x+w, y+h)` filled
    with `fill` -- does not mutate `image`."""
    x, y, w, h = bbox_xywh
    masked = image.copy()
    ImageDraw.Draw(masked).rectangle([round(x), round(y), round(x + w), round(y + h)], fill=fill)
    return masked


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def select_random_control_region(
    *,
    image_width: int,
    image_height: int,
    region_size: tuple[float, float],
    exclude_bbox: tuple[float, float, float, float],
    rng: random.Random,
    max_attempts: int = 100,
) -> tuple[float, float, float, float]:
    """A random `(x, y, w, h)` of exactly `region_size`, fully inside the
    image, that does not overlap `exclude_bbox` -- the control region a
    real damage-bbox mask is compared against. Raises ValueError if no
    such placement exists (region too big for the image) or none is
    found within `max_attempts` draws (exclude_bbox too large a share of
    the image)."""
    w, h = region_size
    if w > image_width or h > image_height:
        raise ValueError(
            f"region_size {region_size} does not fit in a {image_width}x{image_height} image"
        )
    for _ in range(max_attempts):
        x = rng.uniform(0, image_width - w)
        y = rng.uniform(0, image_height - h)
        candidate = (x, y, w, h)
        if not _overlaps(candidate, exclude_bbox):
            return candidate
    raise ValueError(
        f"no non-overlapping {region_size} placement found in "
        f"{max_attempts} attempts (exclude_bbox={exclude_bbox!r} may be too large)"
    )


def compute_region_deltas(
    baseline: dict[int, float],
    masked_real: dict[int, float],
    masked_control: dict[int, float],
) -> dict[int, dict[str, float]]:
    """For each neuron in `baseline`: how much masking the real damage
    region moved its activation vs. how much masking the random control
    region did. Absolute difference (never relative/percentage), so a
    neuron that happens to read exactly 0.0 at baseline never divides by
    zero."""
    return {
        neuron: {
            "real_region_delta": abs(masked_real[neuron] - baseline[neuron]),
            "control_region_delta": abs(masked_control[neuron] - baseline[neuron]),
        }
        for neuron in baseline
    }


def summarize_localization_comparison(
    real_deltas: list[float], control_deltas: list[float]
) -> dict[str, float]:
    """Mean real-region delta vs. mean control-region delta, and their
    gap -- a positive `real_minus_control` is the causal signal this
    stage exists to find (mirrors
    stage3a_neuron_attribution.summarize_ablation_comparison's shape)."""
    mean_real = sum(real_deltas) / len(real_deltas) if real_deltas else 0.0
    mean_control = sum(control_deltas) / len(control_deltas) if control_deltas else 0.0
    return {
        "mean_real_region_delta": mean_real,
        "mean_control_region_delta": mean_control,
        "real_minus_control": mean_real - mean_control,
    }
