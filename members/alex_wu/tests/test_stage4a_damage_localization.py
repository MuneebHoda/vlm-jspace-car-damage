"""Tests for the pure, GPU-free primitives in stage4a_damage_localization.py.
GPU-touching primitives (read_neuron_activations) and main() orchestration
are verified manually against a real model/image instead, matching every
prior stage's convention (see test_stage3a_neuron_attribution.py etc.)."""

from PIL import Image

from members.alex_wu.experiments.stage4a_damage_localization import mask_region


def test_mask_region_fills_only_the_given_rectangle():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.0, 3.0, 4.0, 2.0), fill=(128, 128, 128))
    assert masked.getpixel((3, 4)) == (128, 128, 128)  # inside the box
    assert masked.getpixel((0, 0)) == (255, 0, 0)  # outside the box, unchanged


def test_mask_region_does_not_mutate_the_input_image():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    mask_region(image, (0.0, 0.0, 5.0, 5.0))
    assert image.getpixel((1, 1)) == (255, 0, 0)


def test_mask_region_rounds_float_bbox_coordinates():
    image = Image.new("RGB", (10, 10), (255, 0, 0))
    masked = mask_region(image, (2.4, 2.6, 3.4, 3.6), fill=(0, 0, 0))
    assert masked.getpixel((3, 4)) == (0, 0, 0)
