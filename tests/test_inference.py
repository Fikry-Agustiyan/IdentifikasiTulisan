import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import inference
from src.config import TFLITE_PATH
from src.validation import validate_uploaded_image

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


def test_ensure_model_available_returns_existing(monkeypatch, tmp_path):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"x")
    monkeypatch.setattr(inference, "TFLITE_PATH", model)
    assert inference.ensure_model_available() == model


def test_ensure_model_available_missing_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "TFLITE_PATH", tmp_path / "missing.tflite")
    monkeypatch.setattr(inference, "MODEL_URL", "")
    with pytest.raises(FileNotFoundError):
        inference.ensure_model_available()


def test_ensure_model_available_downloads(monkeypatch, tmp_path):
    target = tmp_path / "downloaded.tflite"
    monkeypatch.setattr(inference, "TFLITE_PATH", target)
    monkeypatch.setattr(inference, "MODEL_URL", "http://example.test/model.tflite")
    monkeypatch.setattr(
        inference.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(b"x"),
    )
    assert inference.ensure_model_available(min_size_bytes=1) == target
    assert target.read_bytes() == b"x"
    assert not target.with_name(target.name + ".tmp").exists()


def test_ensure_model_available_rejects_small_download(monkeypatch, tmp_path):
    target = tmp_path / "downloaded.tflite"
    monkeypatch.setattr(inference, "TFLITE_PATH", target)
    monkeypatch.setattr(inference, "MODEL_URL", "http://example.test/model.tflite")
    monkeypatch.setattr(
        inference.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(b"short"),
    )
    with pytest.raises(ValueError, match="terlalu kecil"):
        inference.ensure_model_available(min_size_bytes=100)
    assert not target.exists()
    assert not target.with_name(target.name + ".tmp").exists()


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


def test_end_to_end_validate_then_predict(interpreter, class_names):
    if SAMPLE_IMAGE is None:
        pytest.skip("tidak ada sampel MLD")
    image = validate_uploaded_image(SAMPLE_IMAGE.read_bytes(), SAMPLE_IMAGE.name)
    result = inference.predict_writer(interpreter, image, class_names)
    assert result["top_prediction"]["code_name"] in class_names.values()
    assert len(result["top_k"]) == 3
    assert 0.0 <= result["top_prediction"]["confidence"] <= 1.0
