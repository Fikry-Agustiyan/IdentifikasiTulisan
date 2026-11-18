from io import BytesIO

from PIL import Image

from src.image_utils import apply_exif_transpose, make_thumbnail, rotate_clockwise


def test_rotate_clockwise_swaps_dimensions():
    img = Image.new("RGB", (100, 50))
    assert rotate_clockwise(img).size == (50, 100)


def test_rotate_clockwise_four_times_restores_dimensions():
    img = Image.new("RGB", (100, 50))
    assert rotate_clockwise(img, 4).size == (100, 50)


def test_make_thumbnail_respects_max_side_and_returns_png():
    img = Image.new("RGB", (1000, 500))
    data = make_thumbnail(img, max_side=240)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert max(Image.open(BytesIO(data)).size) <= 240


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
