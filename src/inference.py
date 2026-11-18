import json
import os
import shutil
import threading
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from .config import (
    CLASS_NAMES_PATH,
    IMG_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_URL,
    TOP_K,
    TFLITE_PATH,
)

_INFERENCE_LOCK = threading.Lock()


def ensure_model_available(
    model_url: str | None = None,
    min_size_bytes: int = 100 * 1024 * 1024,
) -> Path:
    if TFLITE_PATH.exists():
        return TFLITE_PATH
    url = model_url or MODEL_URL
    if not url:
        raise FileNotFoundError(
            "File model tidak ditemukan. Letakkan best_model.tflite di folder aplikasi "
            "atau set MODEL_URL."
        )

    TFLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = TFLITE_PATH.with_name(TFLITE_PATH.name + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp_path, "wb") as out:
            shutil.copyfileobj(response, out)
        size = tmp_path.stat().st_size
        if size < min_size_bytes:
            raise ValueError(
                f"Unduhan model terlalu kecil ({size} byte); minimal {min_size_bytes} byte."
            )
        os.replace(tmp_path, TFLITE_PATH)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return TFLITE_PATH


def load_class_names(path: Path = CLASS_NAMES_PATH) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    mapping = {int(k): v for k, v in raw.items()}
    if not mapping:
        raise ValueError("class_names.json kosong.")
    return mapping


def load_inference_model(model_url: str | None = None) -> tf.lite.Interpreter:
    # shortcut: tf.lite.Interpreter deprecated di TF 2.20+ tapi masih ada di 2.21
    # dan ikut tensorflow-cpu; pindah ke ai_edge_litert jika TF menghapusnya.
    path = ensure_model_available(model_url=model_url)
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    return interpreter


def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    x = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(x, axis=0)


def predict_writer(interpreter, img: Image.Image, class_names: dict[int, str], top_k: int = TOP_K) -> dict:
    x = preprocess_image(img)
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    # Interpreter TFLite tidak thread-safe; serialisasi karena di-cache lintas sesi.
    with _INFERENCE_LOCK:
        interpreter.set_tensor(input_index, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_index)[0]

    order = np.argsort(probs)[::-1][:top_k]
    top_k_list = [
        {"code_name": class_names[int(i)], "confidence": float(probs[i])} for i in order
    ]
    top_prediction = top_k_list[0]

    return {
        "top_prediction": top_prediction,
        "top_k": top_k_list,
        "is_low_confidence": top_prediction["confidence"] < LOW_CONFIDENCE_THRESHOLD,
    }
