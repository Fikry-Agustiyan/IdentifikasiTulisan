import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import inference
from src.config import (
    MIN_MODEL_SIZE_BYTES,
    MODEL_INPUT_HEIGHT,
    MODEL_INPUT_WIDTH,
    NUM_CLASSES,
    TFLITE_PATH,
    TOP_K,
)
from src.validation import validate_uploaded_image

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = next((ROOT / "MLD").glob("*/*.jpg"), None)


@pytest.fixture(scope="session")
def interpreter():
    if not TFLITE_PATH.exists():
        pytest.skip("best_model.tflite belum dibuat")
    try:
        return inference.load_inference_model()
    except ValueError as error:
        if "Shape atau dtype input model tidak kompatibel" in str(error):
            pytest.skip(
                "best_model.tflite lokal masih menggunakan shape input lama (bukan 128x384); "
                "akan diperbarui setelah training ulang di Fitur 4."
            )
        raise


@pytest.fixture(scope="session")
def class_names():
    return inference.load_class_names()


def test_load_class_names(class_names):
    assert len(class_names) == 45
    assert class_names[0] == "D230023"
    assert all(isinstance(k, int) for k in class_names)


def test_load_class_names_rejects_wrong_count(tmp_path):
    path = tmp_path / "class_names.json"
    path.write_text('{"0": "D230023"}', encoding="utf-8")
    with pytest.raises(ValueError, match="tepat 45"):
        inference.load_class_names(path)


def test_load_class_names_rejects_duplicate_values(tmp_path):
    mapping = {str(index): f"D{index:06d}" for index in range(45)}
    mapping["1"] = mapping["0"]
    path = tmp_path / "class_names.json"
    path.write_text(json.dumps(mapping), encoding="utf-8")
    with pytest.raises(ValueError, match="duplikat"):
        inference.load_class_names(path)


def test_preprocess_image_shape_and_range():
    img = Image.new("RGB", (384, 128), color=(0, 0, 0))
    img.putpixel((100, 64), (255, 255, 255))
    x = inference.preprocess_image(img)
    assert x.shape == (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)
    assert x.dtype == np.float32
    assert -1.0 <= x.min() and x.max() <= 1.0
    assert np.isclose(x.min(), -1.0)
    assert np.isclose(x.max(), 1.0)


def test_validate_interpreter_contract_enforces_128x384(class_names):
    class _ContractInterpreter:
        def __init__(self, input_shape):
            self._input_shape = input_shape

        def get_input_details(self):
            return [{"index": 0, "shape": np.array(self._input_shape), "dtype": np.float32}]

        def get_output_details(self):
            return [{"index": 1, "shape": np.array([1, NUM_CLASSES]), "dtype": np.float32}]

        def set_tensor(self, index, value):
            assert value.shape == (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)

        def invoke(self):
            pass

        def get_tensor(self, index):
            probs = np.zeros((1, NUM_CLASSES), dtype=np.float32)
            probs[0, 0] = 1.0
            return probs

    with pytest.raises(ValueError, match="Shape atau dtype input model"):
        inference.predict_writer(
            _ContractInterpreter((1, 224, 224, 3)),
            Image.new("RGB", (300, 100)),
            class_names,
        )

    result = inference.predict_writer(
        _ContractInterpreter((1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)),
        Image.new("RGB", (300, 100)),
        class_names,
    )
    assert len(result["top_k"]) == TOP_K


def test_ensure_model_available_returns_existing(monkeypatch, tmp_path):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"x")
    monkeypatch.setattr(inference, "TFLITE_PATH", model)
    assert inference.ensure_model_available(min_size_bytes=1) == model


def test_ensure_model_available_rejects_too_small_existing(monkeypatch, tmp_path):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"x")  # 1 byte, terlalu kecil untuk default MIN_MODEL_SIZE_BYTES (1 MB)
    assert MIN_MODEL_SIZE_BYTES == 1 * 1024 * 1024
    monkeypatch.setattr(inference, "TFLITE_PATH", model)
    monkeypatch.setattr(inference, "MODEL_URL", "")
    with pytest.raises(FileNotFoundError, match="rusak"):
        inference.ensure_model_available()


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


def test_ensure_model_available_rejects_non_http_url(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "TFLITE_PATH", tmp_path / "downloaded.tflite")
    with pytest.raises(ValueError, match="HTTP"):
        inference.ensure_model_available("file:///tmp/model.tflite", min_size_bytes=1)


def test_ensure_model_available_rejects_oversized_download(monkeypatch, tmp_path):
    target = tmp_path / "downloaded.tflite"
    monkeypatch.setattr(inference, "TFLITE_PATH", target)
    monkeypatch.setattr(inference, "MODEL_URL", "https://example.test/model.tflite")
    monkeypatch.setattr(inference, "MAX_MODEL_SIZE_BYTES", 4)
    monkeypatch.setattr(
        inference.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(b"12345"),
    )
    with pytest.raises(ValueError, match="melebihi"):
        inference.ensure_model_available(min_size_bytes=1)
    assert not target.exists()


def test_predict_writer_rejects_invalid_top_k(interpreter, class_names):
    with pytest.raises(ValueError, match="top_k"):
        inference.predict_writer(interpreter, Image.new("RGB", (64, 64)), class_names, top_k=0)


def test_predict_writer_contract(interpreter, class_names):
    if SAMPLE_IMAGE is None:
        pytest.skip("tidak ada sampel MLD")
    result = inference.predict_writer(
        interpreter, Image.open(SAMPLE_IMAGE).convert("RGB"), class_names
    )
    assert set(result) == {"top_prediction", "top_k", "is_low_confidence"}
    assert TOP_K == 5
    assert len(result["top_k"]) == TOP_K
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
    assert len(result["top_k"]) == TOP_K
    assert 0.0 <= result["top_prediction"]["confidence"] <= 1.0
