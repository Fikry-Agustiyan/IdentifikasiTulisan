from io import BytesIO

from PIL import Image, ImageOps


def apply_exif_transpose(img: Image.Image) -> Image.Image:
    """Terapkan orientasi EXIF (mis. foto HP) agar tidak terbalik/miring."""
    return ImageOps.exif_transpose(img)


def rotate_clockwise(img: Image.Image, times: int = 1) -> Image.Image:
    """Putar gambar 90° searah jarum jam sebanyak `times` (mod 4)."""
    return img.rotate(-90 * (times % 4), expand=True)


def make_thumbnail(img: Image.Image, max_side: int = 240) -> bytes:
    """Salin gambar, kecilkan agar sisi terpanjang <= max_side, return bytes PNG."""
    thumb = img.copy()
    thumb.thumbnail((max_side, max_side))
    buffer = BytesIO()
    thumb.save(buffer, format="PNG")
    return buffer.getvalue()
