from PIL import Image, ImageOps


def apply_exif_transpose(img: Image.Image) -> Image.Image:
    """Terapkan orientasi EXIF (mis. foto HP) agar tidak terbalik/miring."""
    return ImageOps.exif_transpose(img)


def rotate_clockwise(img: Image.Image, times: int = 1) -> Image.Image:
    """Putar gambar 90° searah jarum jam sebanyak `times` (mod 4)."""
    return img.rotate(-90 * (times % 4), expand=True)


def fit_preview_image(
    img: Image.Image, max_width: int = 520, max_height: int = 260
) -> Image.Image:
    """Buat preview berukuran kotak yang konsisten tanpa merusak rasio."""
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA")

    frame = Image.new("RGB", (max_width, max_height), (245, 246, 243))
    fitted = img.copy()
    fitted.thumbnail((max_width - 32, max_height - 32))
    left = (frame.width - fitted.width) // 2
    top = (frame.height - fitted.height) // 2

    if fitted.mode == "RGBA":
        frame.paste(fitted, (left, top), fitted)
    else:
        frame.paste(fitted, (left, top))
    return frame
