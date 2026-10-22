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
