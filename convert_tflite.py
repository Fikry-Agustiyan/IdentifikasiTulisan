"""Konversi best_model.keras -> best_model.tflite (Float16) + uji paritas akurasi."""
import gc
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import (
    LOW_CONFIDENCE_THRESHOLD,
    MAX_MODEL_SIZE_BYTES,
    MODEL_PATH,
    TFLITE_PATH,
)
from src.inference import preprocess_image

MLD_DIR = Path(__file__).resolve().parent / "MLD"
SAMPLE_COUNT = 5
PARITY_TOLERANCE = 1e-2
def collect_samples(n: int = SAMPLE_COUNT) -> list[Path]:
    if n < 1:
        raise ValueError("Jumlah sampel parity harus positif.")
    classes = sorted(p for p in MLD_DIR.iterdir() if p.is_dir())
    step = max(1, len(classes) // n)
    samples = []
    for cls in classes[::step][:n]:
        first = sorted(
            p
            for p in cls.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )[:1]
        samples.extend(first)
    return samples


def main() -> None:
    samples = collect_samples()
    if not samples:
        raise SystemExit("Tidak ada sampel MLD untuk uji paritas.")

    keras_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    keras_preds = []
    for path in samples:
        img = Image.open(path).convert("RGB")
        keras_preds.append(keras_model.predict(preprocess_image(img), verbose=0)[0])

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()

    del keras_model
    gc.collect()

    # Tulis ke file sementara; artifact produksi hanya diganti setelah semua
    # pemeriksaan lulus agar konversi gagal tidak meninggalkan model tak teruji.
    tmp_path = TFLITE_PATH.with_name(TFLITE_PATH.name + ".tmp")
    try:
        tmp_path.write_bytes(tflite_model)
        size_bytes = tmp_path.stat().st_size
        print(f"best_model.tflite: {size_bytes / 1048576:.2f} MB")
        if size_bytes >= MAX_MODEL_SIZE_BYTES:
            raise ValueError(
                f"Ukuran {size_bytes / 1048576:.2f} MB melebihi batas 300 MB."
            )

        interpreter = tf.lite.Interpreter(model_path=str(tmp_path))
        interpreter.allocate_tensors()
        input_index = interpreter.get_input_details()[0]["index"]
        output_index = interpreter.get_output_details()[0]["index"]

        # Paritas fungsional: argmax wajib sama di semua sampel; toleransi numerik
        # hanya digate pada sampel ber-confidence >= ambang aplikasi (low-confidence
        # memang diberi warning dan noise Float16 teramplifikasi secara absolut).
        max_confident_diff = 0.0
        for path, keras_pred in zip(samples, keras_preds):
            img = Image.open(path).convert("RGB")
            interpreter.set_tensor(input_index, preprocess_image(img))
            interpreter.invoke()
            tflite_pred = interpreter.get_tensor(output_index)[0]

            keras_argmax = int(np.argmax(keras_pred))
            tflite_argmax = int(np.argmax(tflite_pred))
            confidence = float(keras_pred[keras_argmax])
            diff = float(np.max(np.abs(keras_pred - tflite_pred)))
            gated = confidence >= LOW_CONFIDENCE_THRESHOLD
            if gated:
                max_confident_diff = max(max_confident_diff, diff)

            print(
                f"  {path.parent.name}/{path.name}: conf={confidence:.3f} "
                f"argmax_match={keras_argmax == tflite_argmax} max|diff|={diff:.6f} "
                f"{'(di-gate)' if gated else '(low-confidence, argmax saja)'}"
            )
            if keras_argmax != tflite_argmax:
                raise ValueError(f"Argmax Keras vs TFLite berbeda pada {path}.")

        print(
            f"Paritas numerik sampel confident: {max_confident_diff:.6f} "
            f"(toleransi {PARITY_TOLERANCE})"
        )
        if max_confident_diff >= PARITY_TOLERANCE:
            raise ValueError(
                f"Paritas numerik gagal: {max_confident_diff:.6f} >= {PARITY_TOLERANCE}"
            )
        os.replace(tmp_path, TFLITE_PATH)
    finally:
        tmp_path.unlink(missing_ok=True)
    print("OK: konversi & paritas fungsional lulus.")


if __name__ == "__main__":
    main()
