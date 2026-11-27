from io import BytesIO

import pytest
from PIL import Image

from src.image_utils import (
    apply_exif_transpose,
    crop_image_percent,
    fit_preview_image,
    rotate_clockwise,
)


def test_rotate_clockwise_swaps_dimensions():
    img = Image.new("RGB", (100, 50))
    assert rotate_clockwise(img).size == (50, 100)


def test_rotate_clockwise_four_times_restores_dimensions():
    img = Image.new("RGB", (100, 50))
    assert rotate_clockwise(img, 4).size == (100, 50)


def test_fit_preview_image_caps_landscape_and_preserves_ratio():
    img = Image.new("RGB", (3000, 315))
    preview = fit_preview_image(img)
    assert preview.size == (520, 260)
    assert img.size == (3000, 315)


def test_fit_preview_image_caps_portrait_and_does_not_upscale():
    img = Image.new("RGB", (315, 3000))
    preview = fit_preview_image(img)
    assert preview.size == (520, 260)

    small = Image.new("RGB", (100, 50))
    assert fit_preview_image(small).size == (520, 260)


def test_apply_exif_transpose_without_exif_keeps_size():
    img = Image.new("RGB", (200, 100))
    assert apply_exif_transpose(img).size == (200, 100)


def test_apply_exif_transpose_orientation_6():
    img = Image.new("RGB", (200, 100), color=(255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # orientasi: putar 90° searah jarum jam
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    loaded = Image.open(buf)
    assert apply_exif_transpose(loaded).size == (100, 200)


def test_rotate_clockwise_180_and_270():
    img = Image.new("RGB", (100, 50))
    assert rotate_clockwise(img, 2).size == (100, 50)
    assert rotate_clockwise(img, 3).size == (50, 100)


def test_crop_image_percent_crops_expected_region():
    img = Image.new("RGB", (200, 100), color=(0, 0, 0))
    for x in range(50, 150):
        for y in range(25, 75):
            img.putpixel((x, y), (255, 0, 0))

    cropped = crop_image_percent(img, left_pct=25, top_pct=25, right_pct=75, bottom_pct=75)
    assert cropped.size == (100, 50)
    assert cropped.getpixel((0, 0)) == (255, 0, 0)
    assert cropped.getpixel((99, 49)) == (255, 0, 0)


def test_crop_image_percent_full_bounds_returns_same_dimensions():
    img = Image.new("RGB", (120, 80))
    cropped = crop_image_percent(img, 0, 0, 100, 100)
    assert cropped.size == (120, 80)


def test_crop_image_percent_rejects_invalid_bounds():
    img = Image.new("RGB", (100, 100))
    with pytest.raises(ValueError, match="Rentang persentase crop"):
        crop_image_percent(img, left_pct=50, right_pct=50)
    with pytest.raises(ValueError, match="Rentang persentase crop"):
        crop_image_percent(img, top_pct=80, bottom_pct=20)
