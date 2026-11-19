from io import BytesIO

from PIL import Image

from src.image_utils import apply_exif_transpose, fit_preview_image, rotate_clockwise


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
