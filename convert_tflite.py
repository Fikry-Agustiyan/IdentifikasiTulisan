"""Konversi best_model.keras -> best_model.tflite (Float32) + uji paritas penuh."""
import gc
import os

import numpy as np
import tensorflow as tf

from src.config import (
    MIN_MODEL_SIZE_BYTES,
    MODEL_PATH,
    TFLITE_PATH,
)
from src.inference import _validate_interpreter_contract
from train import load_preprocessed_arrays, prepare_splits

CONVERTED_MAX_SIZE_BYTES = 50 * 1024 * 1024
MIN_ARGMAX_MATCH_RATE = 0.99
MAX_ACCURACY_DIFF = 0.01


def evaluate_parity(
    keras_probs: np.ndarray,
    tflite_probs: np.ndarray,
    labels_one_hot: np.ndarray,
    min_match_rate: float = MIN_ARGMAX_MATCH_RATE,
    max_acc_diff: float = MAX_ACCURACY_DIFF,
) -> dict[str, float]:
    """Bandingkan prediksi Keras vs TFLite pada seluruh hold-out test set."""
    if keras_probs.shape != tflite_probs.shape or keras_probs.ndim != 2:
        raise ValueError("Shape probabilitas Keras dan TFLite tidak sesuai.")
    if len(keras_probs) == 0:
        raise ValueError("Tidak ada sampel evaluasi untuk uji paritas.")
    if labels_one_hot.shape != keras_probs.shape:
        raise ValueError("Shape label tidak cocok dengan probabilitas model.")

    true_labels = np.argmax(labels_one_hot, axis=1)
    keras_pred = np.argmax(keras_probs, axis=1)
    tflite_pred = np.argmax(tflite_probs, axis=1)

    keras_acc = float(np.mean(keras_pred == true_labels))
    tflite_acc = float(np.mean(tflite_pred == true_labels))
    acc_diff = abs(keras_acc - tflite_acc)
    match_rate = float(np.mean(keras_pred == tflite_pred))
    max_prob_diff = float(np.max(np.abs(keras_probs - tflite_probs)))

    if match_rate < min_match_rate:
        raise ValueError(
            f"Argmax match rate terlalu rendah: {match_rate:.4f} < {min_match_rate:.4f}"
        )
    if acc_diff > max_acc_diff:
        raise ValueError(
            f"Selisih akurasi Keras vs TFLite terlalu besar: {acc_diff:.4f} > {max_acc_diff:.4f}"
        )

    return {
        "samples": float(len(true_labels)),
        "keras_acc": keras_acc,
        "tflite_acc": tflite_acc,
        "acc_diff": acc_diff,
        "argmax_match_rate": match_rate,
        "max_prob_diff": max_prob_diff,
    }


def main() -> None:
    _, _, test_samples, _, _ = prepare_splits()
    if not test_samples:
        raise SystemExit("Tidak ada sampel hold-out test MLD untuk uji paritas.")

    x_test, y_test = load_preprocessed_arrays(test_samples)

    keras_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    keras_probs = np.asarray(keras_model.predict(x_test, batch_size=32, verbose=0), dtype=np.float32)

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_model = converter.convert()

    del keras_model
    gc.collect()

    tmp_path = TFLITE_PATH.with_name(TFLITE_PATH.name + ".tmp")
    try:
        tmp_path.write_bytes(tflite_model)
        size_bytes = tmp_path.stat().st_size
        size_mb = size_bytes / 1048576
        print(f"best_model.tflite: {size_mb:.2f} MB")
        if size_bytes < MIN_MODEL_SIZE_BYTES:
            raise ValueError(
                f"Ukuran {size_mb:.2f} MB terlalu kecil (< {MIN_MODEL_SIZE_BYTES / 1048576:.2f} MB)."
            )
        if size_bytes > CONVERTED_MAX_SIZE_BYTES:
            raise ValueError(f"Ukuran {size_mb:.2f} MB melebihi batas 50 MB.")

        interpreter = tf.lite.Interpreter(model_path=str(tmp_path))
        interpreter.allocate_tensors()
        _validate_interpreter_contract(interpreter)
        input_index = interpreter.get_input_details()[0]["index"]
        output_index = interpreter.get_output_details()[0]["index"]

        tflite_probs = np.empty_like(keras_probs)
        for idx in range(len(x_test)):
            interpreter.set_tensor(input_index, x_test[idx : idx + 1])
            interpreter.invoke()
            tflite_probs[idx] = interpreter.get_tensor(output_index)[0]

        metrics = evaluate_parity(keras_probs, tflite_probs, y_test)
        print(
            f"Uji paritas ({int(metrics['samples'])} sampel test): "
            f"keras_acc={metrics['keras_acc']:.4f}, "
            f"tflite_acc={metrics['tflite_acc']:.4f}, "
            f"match_rate={metrics['argmax_match_rate']:.4f}, "
            f"max|diff|={metrics['max_prob_diff']:.6f}"
        )
        os.replace(tmp_path, TFLITE_PATH)
    finally:
        tmp_path.unlink(missing_ok=True)
    print("OK: konversi & uji paritas penuh lulus.")


if __name__ == "__main__":
    main()
