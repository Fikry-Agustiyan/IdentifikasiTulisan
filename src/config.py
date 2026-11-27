import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "best_model.keras"      # sumber konversi, tidak dimuat runtime
TFLITE_PATH = BASE_DIR / "best_model.tflite"    # artifact inference utama
MODEL_URL = os.getenv("MODEL_URL", "")          # auto-download .tflite saat deploy
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

MODEL_INPUT_HEIGHT = 128
MODEL_INPUT_WIDTH = 384
IMG_SIZE = (MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH)
NUM_CLASSES = 45
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
MIN_IMAGE_DIMENSION = 32
MAX_IMAGE_PIXELS = 50_000_000
MIN_MODEL_SIZE_BYTES = 1 * 1024 * 1024
MAX_MODEL_SIZE_BYTES = 300 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LOW_CONFIDENCE_THRESHOLD = 0.50
TOP_K = 5
