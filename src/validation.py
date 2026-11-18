from io import BytesIO
from pathlib import Path

from PIL import Image

from .config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_IMAGE_PIXELS,
    MIN_IMAGE_DIMENSION,
)

# Guard Pillow terhadap "decompression bomb": file kecil, piksel raksasa.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def validate_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image:
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Format file harus JPG, JPEG, atau PNG.")
    if not file_bytes:
        raise ValueError("File kosong.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Ukuran file melebihi 5 MB.")

    try:
        with Image.open(BytesIO(file_bytes)) as probe:
            probe.verify()
    except Image.DecompressionBombError:
        raise ValueError("Gambar terlalu besar untuk diproses.")
    except Exception:
        raise ValueError("File bukan gambar yang valid atau rusak.")

    img = Image.open(BytesIO(file_bytes))
    if img.width < MIN_IMAGE_DIMENSION or img.height < MIN_IMAGE_DIMENSION:
        raise ValueError(
            f"Ukuran gambar minimal {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} piksel."
        )
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError("Gambar terlalu besar untuk diproses.")
    return img.convert("RGB")
