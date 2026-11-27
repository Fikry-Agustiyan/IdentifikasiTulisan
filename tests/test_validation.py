from io import BytesIO

import pytest
from PIL import Image

from src.validation import validate_uploaded_image


def _png_bytes(size=(64, 64), mode="RGB"):
    buf = BytesIO()
    Image.new(mode, size).save(buf, format="PNG")
    return buf.getvalue()


def test_accepts_valid_png():
    img = validate_uploaded_image(_png_bytes(), "sample.png")
    assert img.mode == "RGB"
    assert img.size == (64, 64)


def test_rejects_unknown_extension():
    with pytest.raises(ValueError, match="Format file"):
        validate_uploaded_image(b"data", "sample.gif")


def test_rejects_invalid_filename_type():
    with pytest.raises(ValueError, match="Format file"):
        validate_uploaded_image(b"data", None)


def test_rejects_empty_file():
    with pytest.raises(ValueError, match="kosong"):
        validate_uploaded_image(b"", "sample.png")


def test_rejects_oversized_file():
    oversized = b"0" * (5 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="5 MB"):
        validate_uploaded_image(oversized, "sample.png")


def test_rejects_corrupt_image():
    with pytest.raises(ValueError, match="valid atau rusak"):
        validate_uploaded_image(b"not an image", "sample.png")


def test_rejects_too_small_image():
    with pytest.raises(ValueError, match="minimal"):
        validate_uploaded_image(_png_bytes(size=(10, 10)), "sample.png")


def test_rejects_too_many_pixels(monkeypatch):
    monkeypatch.setattr("src.validation.MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="terlalu besar"):
        validate_uploaded_image(_png_bytes(size=(40, 40)), "sample.png")


def test_applies_exif_orientation_before_rgb_conversion():
    buf = BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # orientasi: putar 90° searah jarum jam
    Image.new("RGB", (200, 100), color=(255, 0, 0)).save(buf, format="JPEG", exif=exif)

    img = validate_uploaded_image(buf.getvalue(), "photo.jpg")
    assert img.mode == "RGB"
    assert img.size == (100, 200)
