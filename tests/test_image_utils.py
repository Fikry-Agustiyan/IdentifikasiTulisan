from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.config import MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH
from src.image_utils import (
    apply_exif_transpose,
    crop_image_percent,
    fit_preview_image,
    letterbox_resize,
    preprocess_for_model,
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


def test_letterbox_resize_preserves_aspect_and_uses_border_median():
    img = Image.new("RGB", (800, 100), color=(240, 235, 225))
    for x in range(100, 700):
        for y in range(20, 80):
            img.putpixel((x, y), (20, 20, 20))

    boxed = letterbox_resize(img)
    assert boxed.size == (MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT)
    # Strip 800x100 -> 384x48 di tengah vertikal; padding atas/bawah memakai median tepi.
    assert boxed.getpixel((0, 0)) == (240, 235, 225)
    assert boxed.getpixel((192, 127)) == (240, 235, 225)
    assert boxed.getpixel((192, 64))[0] < 40


def test_letterbox_resize_portrait_pads_horizontally():
    img = Image.new("RGB", (100, 200), color=(230, 230, 230))
    for x in range(20, 80):
        for y in range(40, 160):
            img.putpixel((x, y), (10, 10, 10))

    boxed = letterbox_resize(img)
    assert boxed.size == (MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT)
    assert boxed.getpixel((10, 64)) == (230, 230, 230)
    assert boxed.getpixel((192, 64))[0] < 30


def test_preprocess_for_model_shape_dtype_and_range():
    img = Image.new("RGB", (384, 128), color=(0, 0, 0))
    img.putpixel((192, 64), (255, 255, 255))

    x = preprocess_for_model(img)
    assert x.shape == (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)
    assert x.dtype == np.float32
    assert np.isclose(x.min(), -1.0)
    assert np.isclose(x.max(), 1.0)


def test_preprocess_for_model_applies_exif_before_letterbox():
    img = Image.new("RGB", (400, 100), color=(240, 240, 240))
    exif = Image.Exif()
    exif[274] = 6  # rotasi 90° -> menjadi portrait (100, 400)
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    x = preprocess_for_model(Image.open(buf))
    assert x.shape == (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)
    assert x.dtype == np.float32
    assert -1.0 <= x.min() <= x.max() <= 1.0
