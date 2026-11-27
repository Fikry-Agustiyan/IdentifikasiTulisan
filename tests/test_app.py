from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import views.identify
from src.config import IMG_SIZE, NUM_CLASSES

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
FAKE_RESULT = {
    "top_prediction": {"code_name": "D230023", "confidence": 0.9},
    "top_k": [
        {"code_name": "D230023", "confidence": 0.9},
        {"code_name": "D230024", "confidence": 0.05},
        {"code_name": "D230025", "confidence": 0.05},
    ],
    "is_low_confidence": False,
}


def sample_png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_app_starts_with_persistent_section_headers():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert not at.exception
    assert [header.value for header in at.subheader] == [
        "Input Gambar",
        "Hasil Identifikasi",
    ]
    assert len(at.file_uploader) == 1
    assert any("Hasil prediksi akan muncul di sini." in info.value for info in at.info)
    assert any("closed-set" in caption.value.lower() for caption in at.caption)
    assert any("ringkasan keyakinan model" in markdown.value for markdown in at.markdown)
    assert all("83.95%." not in caption.value for caption in at.caption)


def test_result_card_renders_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    at.session_state["last_result"] = FAKE_RESULT
    at.run()

    assert not at.exception
    assert any(header.value == "D230023" for header in at.subheader)
    assert any(metric.label == "Confidence" for metric in at.metric)


def test_rotate_and_new_file_clear_old_result():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    at.session_state["last_result"] = FAKE_RESULT

    assert not any(button.label == "Atur ulang" for button in at.button)
    next(button for button in at.button if button.label.startswith("Putar")).click().run()
    assert "last_result" not in at.session_state
    assert at.session_state["rotation"] == 1

    at.session_state["last_result"] = FAKE_RESULT
    at.file_uploader[0].set_value(("second.png", sample_png(), "image/png")).run()
    assert "last_result" not in at.session_state
    assert at.session_state["rotation"] == 0
    assert not at.exception


class _FakeInterpreter:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs.astype(np.float32)

    def get_input_details(self):
        return [{"index": 0, "shape": np.array([1, *IMG_SIZE, 3]), "dtype": np.float32}]

    def get_output_details(self):
        return [{"index": 1, "shape": np.array([1, NUM_CLASSES]), "dtype": np.float32}]

    def set_tensor(self, index: int, value: np.ndarray) -> None:
        assert index == 0
        assert value.shape == (1, *IMG_SIZE, 3)

    def invoke(self) -> None:
        pass

    def get_tensor(self, index: int) -> np.ndarray:
        assert index == 1
        return self._probs.reshape(1, NUM_CLASSES)


def test_identify_button_runs_prediction_and_renders_result(monkeypatch):
    probs = np.full(NUM_CLASSES, 0.001, dtype=np.float32)
    probs[0] = 1.0 - float(probs[1:].sum())
    class_names = {i: f"D{i:06d}" for i in range(NUM_CLASSES)}
    class_names[0] = "D230023"

    monkeypatch.setattr(
        views.identify,
        "load_resources",
        lambda _url: (_FakeInterpreter(probs), class_names),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    next(
        button for button in at.button if button.label == "Identifikasi Penulis"
    ).click().run()

    assert not at.exception
    assert "last_result" in at.session_state
    assert at.session_state["last_result"]["top_prediction"]["code_name"] == "D230023"
    assert any(header.value == "D230023" for header in at.subheader)
    assert any(metric.label == "Confidence" for metric in at.metric)
