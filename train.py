"""Pipeline training MobileNetV3Large anti-leakage untuk 45 kelas tulisan tangan."""
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import (
    ALLOWED_EXTENSIONS,
    BASE_DIR,
    CLASS_NAMES_PATH,
    MODEL_INPUT_HEIGHT,
    MODEL_INPUT_WIDTH,
    MODEL_PATH,
    NUM_CLASSES,
)
from src.image_utils import apply_exif_transpose, preprocess_for_model
from src.inference import load_class_names

MLD_DIR = BASE_DIR / "MLD"
TESTING_DIR = MLD_DIR / "Testing"
SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
BATCH_SIZE = 32
STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 25
UNFREEZE_LAYERS = 45


def _image_rgb_md5(path: Path) -> str:
    with Image.open(path) as img:
        rgb = apply_exif_transpose(img).convert("RGB")
        return hashlib.md5(rgb.tobytes()).hexdigest()


def collect_deduplicated_samples(
    mld_dir: Path, class_names: dict[int, str]
) -> tuple[list[tuple[Path, int]], int]:
    """Kumpulkan sampel dari folder kelas valid saja dan buang duplikat MD5 di memori."""
    name_to_idx = {name: idx for idx, name in class_names.items()}
    seen_hashes: set[str] = set()
    samples: list[tuple[Path, int]] = []
    duplicate_count = 0

    for cls_dir in sorted(p for p in mld_dir.iterdir() if p.is_dir() and p.name in name_to_idx):
        label = name_to_idx[cls_dir.name]
        files = sorted(
            (
                p
                for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
            ),
            key=lambda p: p.name,
        )
        for path in files:
            digest = _image_rgb_md5(path)
            if digest in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(digest)
            samples.append((path, label))

    return samples, duplicate_count


def stratified_split(
    samples: list[tuple[Path, int]],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = SPLIT_SEED,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Bagi sampel menjadi train / val / hold-out test secara stratified dengan stdlib."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Rasio split harus berada di (0, 1) dan total train+val < 1.")

    by_label: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for item in samples:
        by_label[item[1]].append(item)

    rng = random.Random(seed)
    train_split: list[tuple[Path, int]] = []
    val_split: list[tuple[Path, int]] = []
    test_split: list[tuple[Path, int]] = []

    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            raise ValueError(f"Kelas {label} hanya memiliki {n} sampel (< 3 untuk split 3-arah).")

        n_train = max(1, round(n * train_ratio))
        if n - n_train < 2:
            n_train = n - 2
        rem = n - n_train
        val_share = val_ratio / (1.0 - train_ratio)
        n_val = min(rem - 1, max(1, round(rem * val_share)))

        train_split.extend(items[:n_train])
        val_split.extend(items[n_train : n_train + n_val])
        test_split.extend(items[n_train + n_val :])

    rng.shuffle(train_split)
    return train_split, val_split, test_split


def prepare_splits(
    mld_dir: Path = MLD_DIR,
    class_names_path: Path = CLASS_NAMES_PATH,
    seed: int = SPLIT_SEED,
) -> tuple[
    list[tuple[Path, int]],
    list[tuple[Path, int]],
    list[tuple[Path, int]],
    dict[int, str],
    int,
]:
    class_names = load_class_names(class_names_path)
    samples, duplicate_count = collect_deduplicated_samples(mld_dir, class_names)
    train_split, val_split, test_split = stratified_split(samples, seed=seed)
    return train_split, val_split, test_split, class_names, duplicate_count


def load_preprocessed_arrays(
    samples: list[tuple[Path, int]], num_classes: int = NUM_CLASSES
) -> tuple[np.ndarray, np.ndarray]:
    images = np.empty(
        (len(samples), MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3), dtype=np.float32
    )
    labels = np.zeros((len(samples), num_classes), dtype=np.float32)
    for idx, (path, label) in enumerate(samples):
        with Image.open(path) as img:
            images[idx] = preprocess_for_model(img)[0]
        labels[idx, label] = 1.0
    return images, labels


def build_train_dataset(
    x: np.ndarray, y: np.ndarray, batch_size: int = BATCH_SIZE, seed: int = SPLIT_SEED
):
    import tensorflow as tf
    from tensorflow.keras import layers

    augmenter = tf.keras.Sequential(
        [
            layers.RandomRotation(3.0 / 360.0, fill_mode="nearest"),
            layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
            layers.RandomZoom(0.08, fill_mode="nearest"),
            layers.RandomBrightness(0.15, value_range=(-1.0, 1.0)),
            layers.RandomContrast(0.15, value_range=(-1.0, 1.0)),
        ],
        name="train_augmenter",
    )

    def augment_batch(images, labels):
        images = augmenter(images, training=True)
        images = tf.cond(
            tf.random.uniform([]) < 0.30,
            lambda: images + tf.random.normal(tf.shape(images), stddev=0.02, dtype=tf.float32),
            lambda: images,
        )
        images = tf.cond(
            tf.random.uniform([]) < 0.25,
            lambda: tf.nn.avg_pool2d(images, ksize=3, strides=1, padding="SAME"),
            lambda: images,
        )
        return tf.clip_by_value(images, -1.0, 1.0), labels

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_eval_dataset(x: np.ndarray, y: np.ndarray, batch_size: int = BATCH_SIZE):
    import tensorflow as tf

    return (
        tf.data.Dataset.from_tensor_slices((x, y))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def build_model(num_classes: int = NUM_CLASSES):
    from tensorflow.keras import Model, layers, regularizers
    from tensorflow.keras.applications import MobileNetV3Large

    backbone = MobileNetV3Large(
        input_shape=(MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=False,
    )
    backbone.trainable = False

    inputs = layers.Input(shape=(MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs), backbone


def evaluate_testing_folder(
    model,
    class_names: dict[int, str],
    testing_dir: Path = TESTING_DIR,
    top_k: int = 3,
) -> None:
    if not testing_dir.exists():
        print(f"\nFolder uji nyata tidak ditemukan: {testing_dir}")
        return

    files = sorted(
        p
        for p in testing_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )
    if not files:
        print(f"\nTidak ada gambar di {testing_dir}")
        return

    print(f"\n=== Prediksi Sampel Nyata ({testing_dir.name}) ===")
    for path in files:
        with Image.open(path) as img:
            x = preprocess_for_model(img)
        probs = model.predict(x, verbose=0)[0]
        top_indices = np.argsort(probs)[::-1][:top_k]
        summary = ", ".join(
            f"{class_names[int(i)]}: {probs[i] * 100:.2f}%" for i in top_indices
        )
        print(f"  {path.name} -> {summary}")


def main() -> None:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.losses import CategoricalCrossentropy
    from tensorflow.keras.optimizers import Adam

    random.seed(SPLIT_SEED)
    np.random.seed(SPLIT_SEED)
    tf.keras.utils.set_random_seed(SPLIT_SEED)

    train_split, val_split, test_split, class_names, dup_count = prepare_splits()
    print(
        f"Kelas valid: {len(class_names)} | Duplikat MD5 dibuang: {dup_count} | "
        f"Split: train={len(train_split)}, val={len(val_split)}, test={len(test_split)}"
    )

    x_train, y_train = load_preprocessed_arrays(train_split, len(class_names))
    x_val, y_val = load_preprocessed_arrays(val_split, len(class_names))
    x_test, y_test = load_preprocessed_arrays(test_split, len(class_names))

    train_ds = build_train_dataset(x_train, y_train)
    val_ds = build_eval_dataset(x_val, y_val)
    test_ds = build_eval_dataset(x_test, y_test)

    model, backbone = build_model(len(class_names))
    loss_fn = CategoricalCrossentropy(label_smoothing=0.05)

    print("\n--- Tahap 1: Training Head (Backbone Beku) ---")
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=[
            ModelCheckpoint(
                str(MODEL_PATH),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_accuracy",
                patience=6,
                restore_best_weights=True,
                mode="max",
            ),
        ],
    )
    stage1_best = max(h1.history["val_accuracy"])

    print("\n--- Tahap 2: Fine-Tuning Blok Atas (BN Tetap Beku) ---")
    backbone.trainable = True
    for layer in backbone.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False
    for layer in backbone.layers:
        if layer.__class__.__name__ == "BatchNormalization":
            layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=[
            ModelCheckpoint(
                str(MODEL_PATH),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                initial_value_threshold=stage1_best,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_accuracy",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                mode="max",
            ),
            EarlyStopping(
                monitor="val_accuracy",
                patience=8,
                restore_best_weights=True,
                mode="max",
            ),
        ],
    )

    best_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    best_model.compile(loss=loss_fn, metrics=["accuracy"])
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=0)
    print(f"\nHold-out Test -> loss: {test_loss:.4f} | accuracy: {test_acc:.4f}")

    evaluate_testing_folder(best_model, class_names)
    print(f"\nSelesai! Model terbaik disimpan di '{MODEL_PATH}'.")


if __name__ == "__main__":
    main()
