from io import BytesIO
from pathlib import Path

from PIL import Image

from .config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_IMAGE_PIXELS,
    MIN_IMAGE_DIMENSION,
)
from .image_utils import apply_exif_transpose

# Guard Pillow terhadap "decompression bomb": file kecil, piksel raksasa.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def validate_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image:
    if not isinstance(filename, str) or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Format file harus JPG, JPEG, atau PNG.")
    if not file_bytes:
        raise ValueError("File kosong.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Ukuran file melebihi 5 MB.")

    try:
        with Image.open(BytesIO(file_bytes)) as image:
            image.verify()
        with Image.open(BytesIO(file_bytes)) as image:
            if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
                raise ValueError(
                    f"Ukuran gambar minimal {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} piksel."
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Gambar terlalu besar untuk diproses.")
            return apply_exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise ValueError("Gambar terlalu besar untuk diproses.")
    except (Image.UnidentifiedImageError, OSError):
        raise ValueError("File bukan gambar yang valid atau rusak.")
