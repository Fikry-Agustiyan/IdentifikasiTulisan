from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import inference
from src.config import TFLITE_PATH

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = next((ROOT / "MLD").glob("*/*.jpg"), None)


@pytest.fixture(scope="session")
def interpreter():
    if not TFLITE_PATH.exists():
        pytest.skip("best_model.tflite belum dibuat")
    return inference.load_inference_model()


@pytest.fixture(scope="session")
def class_names():
    return inference.load_class_names()


def test_load_class_names(class_names):
    assert len(class_names) == 45
    assert class_names[0] == "D230023"
    assert all(isinstance(k, int) for k in class_names)


def test_preprocess_image_shape_and_range():
    x = inference.preprocess_image(Image.new("RGB", (300, 200), color=(128, 64, 32)))
    assert x.shape == (1, 224, 224, 3)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_ensure_model_available_returns_existing(tmp_path):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"x")
    assert inference.ensure_model_available(model) == model


def test_ensure_model_available_missing_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "MODEL_URL", "")
    with pytest.raises(FileNotFoundError):
        inference.ensure_model_available(tmp_path / "missing.tflite")


def test_ensure_model_available_downloads(monkeypatch, tmp_path):
    target = tmp_path / "downloaded.tflite"
    monkeypatch.setattr(inference, "MODEL_URL", "http://example.test/model.tflite")
    monkeypatch.setattr(
        inference.urllib.request,
        "urlretrieve",
        lambda url, path: Path(path).write_bytes(b"x"),
    )
    assert inference.ensure_model_available(target) == target
    assert target.read_bytes() == b"x"


def test_predict_writer_contract(interpreter, class_names):
    if SAMPLE_IMAGE is None:
        pytest.skip("tidak ada sampel MLD")
    result = inference.predict_writer(
        interpreter, Image.open(SAMPLE_IMAGE).convert("RGB"), class_names
    )
    assert set(result) == {"top_prediction", "top_k", "is_low_confidence"}
    assert len(result["top_k"]) == 3
    assert result["top_prediction"] == result["top_k"][0]
    assert 0.0 <= result["top_prediction"]["confidence"] <= 1.0
    assert isinstance(result["is_low_confidence"], bool)


def test_low_confidence_flag(interpreter, class_names, monkeypatch):
    if SAMPLE_IMAGE is None:
        pytest.skip("tidak ada sampel MLD")
    monkeypatch.setattr(inference, "LOW_CONFIDENCE_THRESHOLD", 1.01)
    result = inference.predict_writer(
        interpreter, Image.open(SAMPLE_IMAGE).convert("RGB"), class_names
    )
    assert result["is_low_confidence"] is True
