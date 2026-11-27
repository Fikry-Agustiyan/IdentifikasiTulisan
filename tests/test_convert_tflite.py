from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import convert_tflite
import train


def _save_solid_image(path: Path, color: tuple[int, int, int], size=(100, 40)) -> None:
    Image.new("RGB", size, color=color).save(path, format="PNG")


def test_collect_deduplicated_samples_ignores_extra_folder_and_dedups_md5(tmp_path):
    class_names = {0: "D230023", 1: "D230164"}
    cls0 = tmp_path / "D230023"
    cls1 = tmp_path / "D230164"
    extra = tmp_path / "Testing"
    for folder in (cls0, cls1, extra):
        folder.mkdir()

    _save_solid_image(cls0 / "a.png", (10, 10, 10))
    _save_solid_image(cls0 / "b_dup.png", (10, 10, 10))  # duplikat persis
    _save_solid_image(cls0 / "c.png", (20, 20, 20))
    _save_solid_image(cls1 / "d.png", (30, 30, 30))
    _save_solid_image(extra / "Testing1.png", (40, 40, 40))  # harus diabaikan

    samples, dup_count = train.collect_deduplicated_samples(tmp_path, class_names)

    assert dup_count == 1
    assert len(samples) == 3
    assert all(path.parent.name != "Testing" for path, _ in samples)
    assert {(path.name, label) for path, label in samples} == {
        ("a.png", 0),
        ("c.png", 0),
        ("d.png", 1),
    }


def test_stratified_split_70_15_15_has_no_overlap_and_is_deterministic(tmp_path):
    samples = []
    for label in range(3):
        for idx in range(20):
            samples.append((tmp_path / f"c{label}_{idx}.png", label))

    tr1, va1, te1 = train.stratified_split(samples, seed=42)
    tr2, va2, te2 = train.stratified_split(samples, seed=42)

    assert tr1 == tr2 and va1 == va2 and te1 == te2
    set_tr, set_va, set_te = set(tr1), set(va1), set(te1)
    assert len(set_tr) == len(tr1) == 42  # 14 x 3 kelas (70%)
    assert len(set_va) == len(va1) == 9   # 3 x 3 kelas (15%)
    assert len(set_te) == len(te1) == 9   # 3 x 3 kelas (15%)
    assert set_tr.isdisjoint(set_va)
    assert set_tr.isdisjoint(set_te)
    assert set_va.isdisjoint(set_te)


def test_evaluate_parity_accepts_matching_predictions():
    labels = np.eye(3, dtype=np.float32)
    keras_probs = np.array(
        [[0.90, 0.05, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
        dtype=np.float32,
    )
    tflite_probs = keras_probs + np.array(
        [[-0.001, 0.001, 0.0], [0.0, -0.001, 0.001], [0.001, 0.0, -0.001]],
        dtype=np.float32,
    )

    metrics = convert_tflite.evaluate_parity(keras_probs, tflite_probs, labels)
    assert metrics["samples"] == 3.0
    assert metrics["keras_acc"] == 1.0
    assert metrics["tflite_acc"] == 1.0
    assert metrics["argmax_match_rate"] == 1.0


def test_evaluate_parity_rejects_low_match_rate_or_accuracy_drop():
    labels = np.eye(3, dtype=np.float32)
    keras_probs = np.array(
        [[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]],
        dtype=np.float32,
    )
    bad_tflite = np.array(
        [[0.1, 0.8, 0.1], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="Argmax match rate"):
        convert_tflite.evaluate_parity(keras_probs, bad_tflite, labels)
