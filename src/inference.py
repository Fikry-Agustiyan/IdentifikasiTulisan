import json
import os
import tempfile
import threading
import urllib.request
from urllib.parse import urlparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from .config import (
    CLASS_NAMES_PATH,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_MODEL_SIZE_BYTES,
    MIN_MODEL_SIZE_BYTES,
    MODEL_INPUT_HEIGHT,
    MODEL_INPUT_WIDTH,
    MODEL_URL,
    NUM_CLASSES,
    TOP_K,
    TFLITE_PATH,
)
from .image_utils import preprocess_for_model

_INFERENCE_LOCK = threading.Lock()
_MODEL_DOWNLOAD_LOCK = threading.Lock()


def _validate_model_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("MODEL_URL harus berupa URL HTTP(S) yang valid.")


def ensure_model_available(
    model_url: str | None = None,
    min_size_bytes: int = MIN_MODEL_SIZE_BYTES,
) -> Path:
    if TFLITE_PATH.exists() and TFLITE_PATH.stat().st_size >= min_size_bytes:
        return TFLITE_PATH
    url = model_url or MODEL_URL
    if not url:
        raise FileNotFoundError(
            "File model tidak ditemukan atau rusak. Letakkan best_model.tflite "
            "atau set MODEL_URL."
        )

    _validate_model_url(url)
    TFLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _MODEL_DOWNLOAD_LOCK:
        if TFLITE_PATH.exists() and TFLITE_PATH.stat().st_size >= min_size_bytes:
            return TFLITE_PATH
        tmp_path = None
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                headers = getattr(response, "headers", {})
                content_length = headers.get("Content-Length")
                if content_length and int(content_length) > MAX_MODEL_SIZE_BYTES:
                    raise ValueError("Unduhan model melebihi batas ukuran 300 MB.")

                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix=f"{TFLITE_PATH.name}.",
                    suffix=".tmp",
                    dir=TFLITE_PATH.parent,
                    delete=False,
                ) as out:
                    tmp_path = Path(out.name)
                    total = 0
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_MODEL_SIZE_BYTES:
                            raise ValueError("Unduhan model melebihi batas ukuran 300 MB.")
                        out.write(chunk)

            if total < min_size_bytes:
                raise ValueError(
                    f"Unduhan model terlalu kecil ({total} byte); minimal {min_size_bytes} byte."
                )
            os.replace(tmp_path, TFLITE_PATH)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return TFLITE_PATH


def _validate_class_mapping(mapping: dict[int, str]) -> None:
    if set(mapping) != set(range(NUM_CLASSES)):
        raise ValueError(
            f"class_names.json harus berisi tepat {NUM_CLASSES} kelas "
            f"(0-{NUM_CLASSES - 1})."
        )
    if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
        raise ValueError("class_names.json harus berisi nama kelas berupa string non-kosong.")
    if len(set(mapping.values())) != NUM_CLASSES:
        raise ValueError("class_names.json tidak boleh memiliki nama kelas duplikat.")


def load_class_names(path: Path = CLASS_NAMES_PATH) -> dict[int, str]:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise TypeError("mapping bukan object")
        mapping = {int(k): v for k, v in raw.items()}
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError("class_names.json tidak valid.") from error
    _validate_class_mapping(mapping)
    return mapping


def _validate_interpreter_contract(interpreter) -> None:
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Model harus memiliki tepat satu input dan satu output.")
    input_detail = inputs[0]
    output_detail = outputs[0]
    if (
        tuple(input_detail["shape"]) != (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)
        or input_detail["dtype"] != np.float32
    ):
        raise ValueError("Shape atau dtype input model tidak kompatibel dengan preprocessing.")
    if tuple(output_detail["shape"]) != (1, NUM_CLASSES):
        raise ValueError(f"Output model harus memiliki shape (1, {NUM_CLASSES}).")
    if output_detail["dtype"] != np.float32:
        raise ValueError("Output model harus bertipe float32.")


def load_inference_model(model_url: str | None = None) -> tf.lite.Interpreter:
    path = ensure_model_available(model_url=model_url)
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    _validate_interpreter_contract(interpreter)
    return interpreter


def preprocess_image(img: Image.Image) -> np.ndarray:
    return preprocess_for_model(img)


def predict_writer(
    interpreter, img: Image.Image, class_names: dict[int, str], top_k: int = TOP_K
) -> dict:
    if isinstance(top_k, bool) or not 1 <= top_k <= len(class_names):
        raise ValueError(f"top_k harus berada di antara 1 dan {len(class_names)}.")
    _validate_class_mapping(class_names)
    _validate_interpreter_contract(interpreter)
    x = preprocess_image(img)
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    # Interpreter TFLite tidak thread-safe; serialisasi karena di-cache lintas sesi.
    with _INFERENCE_LOCK:
        interpreter.set_tensor(input_index, x)
        interpreter.invoke()
        probs = np.asarray(interpreter.get_tensor(output_index)[0])

    if probs.shape != (NUM_CLASSES,) or not np.isfinite(probs).all():
        raise ValueError("Output model tidak valid.")
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Output model harus berupa probabilitas 0..1.")
    if not np.isclose(probs.sum(), 1.0, atol=1e-3):
        raise ValueError("Output model bukan distribusi probabilitas yang valid.")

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
