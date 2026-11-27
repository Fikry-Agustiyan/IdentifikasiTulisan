import numpy as np
from PIL import Image, ImageOps

from .config import MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH


def apply_exif_transpose(img: Image.Image) -> Image.Image:
    """Terapkan orientasi EXIF (mis. foto HP) agar tidak terbalik/miring."""
    return ImageOps.exif_transpose(img)


def _median_border_color(img: Image.Image) -> tuple[int, int, int]:
    """Hitung median warna RGB dari piksel tepi gambar untuk padding letterbox."""
    arr = np.asarray(img.convert("RGB"))
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]],
        axis=0,
    )
    median = np.median(border, axis=0)
    return tuple(int(round(channel)) for channel in median)


def letterbox_resize(
    img: Image.Image,
    target_width: int = MODEL_INPUT_WIDTH,
    target_height: int = MODEL_INPUT_HEIGHT,
) -> Image.Image:
    """Resize gambar menjaga rasio aspek lalu pad dengan median warna tepi."""
    if target_width < 1 or target_height < 1:
        raise ValueError("Ukuran target letterbox harus positif.")

    rgb = img.convert("RGB")
    width, height = rgb.size
    scale = min(target_width / width, target_height / height)
    new_width = min(target_width, max(1, int(round(width * scale))))
    new_height = min(target_height, max(1, int(round(height * scale))))

    resized = rgb.resize((new_width, new_height), Image.Resampling.BILINEAR)
    pad_color = _median_border_color(rgb)
    canvas = Image.new("RGB", (target_width, target_height), pad_color)
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def preprocess_for_model(img: Image.Image) -> np.ndarray:
    """Preprocessing bersama untuk training, konversi, dan inference: [-1.0, 1.0]."""
    transposed = apply_exif_transpose(img).convert("RGB")
    boxed = letterbox_resize(transposed, MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT)
    x = np.asarray(boxed, dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
    return np.expand_dims(x, axis=0)


def rotate_clockwise(img: Image.Image, times: int = 1) -> Image.Image:
    """Putar gambar 90° searah jarum jam sebanyak `times` (mod 4)."""
    return img.rotate(-90 * (times % 4), expand=True)


def crop_image_percent(
    img: Image.Image,
    left_pct: float = 0.0,
    top_pct: float = 0.0,
    right_pct: float = 100.0,
    bottom_pct: float = 100.0,
) -> Image.Image:
    """Potong gambar berdasarkan persentase tepi kiri, atas, kanan, dan bawah (0-100)."""
    if not (0 <= left_pct < right_pct <= 100 and 0 <= top_pct < bottom_pct <= 100):
        raise ValueError("Rentang persentase crop tidak valid.")
    if left_pct == 0 and top_pct == 0 and right_pct == 100 and bottom_pct == 100:
        return img.copy()

    width, height = img.size
    left = min(max(0, int(round(width * left_pct / 100.0))), width - 1)
    top = min(max(0, int(round(height * top_pct / 100.0))), height - 1)
    right = max(left + 1, min(width, int(round(width * right_pct / 100.0))))
    bottom = max(top + 1, min(height, int(round(height * bottom_pct / 100.0))))
    return img.crop((left, top, right, bottom))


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
