from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import views.identify
from src.config import MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, NUM_CLASSES, TOP_K

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
FAKE_RESULT = {
    "top_prediction": {"code_name": "D230023", "confidence": 0.9},
    "top_k": [
        {"code_name": "D230023", "confidence": 0.9},
        {"code_name": "D230024", "confidence": 0.04},
        {"code_name": "D230025", "confidence": 0.03},
        {"code_name": "D230026", "confidence": 0.02},
        {"code_name": "D230027", "confidence": 0.01},
    ],
    "is_low_confidence": False,
}


def sample_png(size=(120, 80)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


def sample_jpg(size=(120, 80)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_app_starts_with_neo_brutalist_layout_and_placeholder():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert not at.exception
    assert [header.value for header in at.subheader] == [
        "Input Gambar",
        "Hasil Identifikasi",
    ]
    assert len(at.file_uploader) == 1
    assert len(at.info) == 0
    assert len(at.metric) == 0
    assert any(
        "nb-window" in md.value
        and "Writer Identification" in md.value
        and "<span class='nb-win-btn'></span>" in md.value
        for md in at.markdown
    )
    assert any("nb-placeholder" in md.value for md in at.markdown)
    assert any("45 penulis terdaftar" in md.value.lower() for md in at.markdown)


def test_camera_input_mode_shows_camera_widget():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio[0].set_value("Ambil Foto").run()

    assert not at.exception
    assert len(at.file_uploader) == 0
    assert len(at.camera_input) == 1


def test_result_card_renders_soft_blue_when_confident():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    at.session_state["last_result"] = FAKE_RESULT
    at.run()

    assert not at.exception
    assert len(at.metric) == 0
    assert any(
        "class='nb-result-card'" in md.value
        and "D230023" in md.value
        and "90.00%" in md.value
        for md in at.markdown
    )
    assert any(caption.value == f"Top-{TOP_K} Kandidat" for caption in at.caption)


def test_low_confidence_or_thin_margin_shows_deep_blue_caution_card():
    low_result = {
        "top_prediction": {"code_name": "D230023", "confidence": 0.42},
        "top_k": [
            {"code_name": "D230023", "confidence": 0.42},
            {"code_name": "D230024", "confidence": 0.35},
            {"code_name": "D230025", "confidence": 0.10},
            {"code_name": "D230026", "confidence": 0.08},
            {"code_name": "D230027", "confidence": 0.05},
        ],
        "is_low_confidence": True,
    }
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    at.session_state["last_result"] = low_result
    at.run()

    assert not at.exception
    assert all("class='nb-result-card'" not in md.value for md in at.markdown)
    assert any(
        "nb-result-card--warn" in md.value
        and "KEYAKINAN RENDAH" in md.value
        and "<div class='nb-writer-id'>D230023</div>" in md.value
        and "Kandidat terdekat · 42.00%" in md.value
        and "Foto buram, terlalu jauh, atau di luar 45 kelas." in md.value
        for md in at.markdown
    )


def test_rotate_crop_reset_and_new_file_clear_old_result():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    at.session_state["last_result"] = FAKE_RESULT
    at.run()

    at.segmented_control(key="rotation_deg").set_value(90).run()
    assert "last_result" not in at.session_state
    assert at.session_state["rotation_deg"] == 90

    at.session_state["last_result"] = FAKE_RESULT
    at.run()
    at.slider(key="crop_x").set_value((10, 90)).run()
    assert "last_result" not in at.session_state
    assert at.session_state["crop_x"] == (10, 90)

    next(button for button in at.button if button.label == "Reset").click().run()
    assert at.session_state["rotation_deg"] == 0
    assert at.session_state["crop_x"] == (0, 100)
    assert at.session_state["crop_y"] == (0, 100)

    at.session_state["last_result"] = FAKE_RESULT
    at.file_uploader[0].set_value(("second.png", sample_png(), "image/png")).run()
    assert "last_result" not in at.session_state
    assert at.session_state["rotation_deg"] == 0
    assert not at.exception


class _FakeInterpreter:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs.astype(np.float32)

    def get_input_details(self):
        return [
            {
                "index": 0,
                "shape": np.array([1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3]),
                "dtype": np.float32,
            }
        ]

    def get_output_details(self):
        return [{"index": 1, "shape": np.array([1, NUM_CLASSES]), "dtype": np.float32}]

    def set_tensor(self, index: int, value: np.ndarray) -> None:
        assert index == 0
        assert value.shape == (1, MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH, 3)
        assert value.dtype == np.float32
        assert -1.0 <= value.min() <= value.max() <= 1.0

    def invoke(self) -> None:
        pass

    def get_tensor(self, index: int) -> np.ndarray:
        assert index == 1
        return self._probs.reshape(1, NUM_CLASSES)


def test_identify_button_runs_prediction_with_rotated_cropped_image(monkeypatch):
    probs = np.full(NUM_CLASSES, 0.001, dtype=np.float32)
    probs[0] = 1.0 - float(probs[1:].sum())
    class_names = {i: f"D{i:06d}" for i in range(NUM_CLASSES)}
    class_names[0] = "D230023"

    captured_sizes = []
    orig_predict = views.identify.predict_writer

    def spy_predict(interpreter, img, names, top_k=TOP_K):
        captured_sizes.append(img.size)
        return orig_predict(interpreter, img, names, top_k=top_k)

    monkeypatch.setattr(
        views.identify,
        "load_resources",
        lambda _url: (_FakeInterpreter(probs), class_names),
    )
    monkeypatch.setattr(views.identify, "predict_writer", spy_predict)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png((200, 100)), "image/png")).run()
    at.segmented_control(key="rotation_deg").set_value(90).run()
    at.slider(key="crop_x").set_value((25, 75)).run()
    at.slider(key="crop_y").set_value((25, 75)).run()

    next(
        button for button in at.button if button.label == "Identifikasi Penulis"
    ).click().run()

    assert not at.exception
    # (200, 100) rotated 90° -> (100, 200); cropped 50% x 50% -> (50, 100)
    assert captured_sizes == [(50, 100)]
    assert len(at.session_state["last_result"]["top_k"]) == TOP_K
    assert any("class='nb-result-card'" in md.value and "D230023" in md.value for md in at.markdown)


def test_camera_capture_shows_single_preview_and_retake_reopens_camera(monkeypatch):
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
    at.radio(key="source_mode").set_value("Ambil Foto").run()

    assert not at.exception
    assert len(at.camera_input) == 1
    assert at.camera_input[0].key == "camera_input_0"

    at.camera_input(key="camera_input_0").set_value(
        ("cam.jpg", sample_jpg((160, 80)), "image/jpeg")
    ).run()

    assert not at.exception
    assert "camera_photo" in at.session_state
    assert len(at.camera_input) == 0
    assert any(button.label == "Ambil Ulang Foto" for button in at.button)

    next(
        button for button in at.button if button.label == "Identifikasi Penulis"
    ).click().run()
    assert "last_result" in at.session_state

    next(
        button for button in at.button if button.label == "Ambil Ulang Foto"
    ).click().run()

    assert not at.exception
    assert "camera_photo" not in at.session_state
    assert "last_result" not in at.session_state
    assert at.session_state["camera_key"] == 1
    assert len(at.camera_input) == 1
    assert at.camera_input[0].key == "camera_input_1"


def test_switching_source_mode_clears_camera_photo_and_old_result():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="source_mode").set_value("Ambil Foto").run()
    at.camera_input(key="camera_input_0").set_value(
        ("cam.jpg", sample_jpg(), "image/jpeg")
    ).run()
    at.session_state["last_result"] = FAKE_RESULT

    at.radio(key="source_mode").set_value("Unggah Gambar").run()

    assert not at.exception
    assert "camera_photo" not in at.session_state
    assert "last_result" not in at.session_state


def test_incompatible_model_shape_shows_informative_error(monkeypatch):
    def _bad_loader(_url):
        raise ValueError("Shape atau dtype input model tidak kompatibel dengan preprocessing.")

    monkeypatch.setattr(views.identify, "load_resources", _bad_loader)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.file_uploader[0].set_value(("sample.png", sample_png(), "image/png")).run()
    next(
        button for button in at.button if button.label == "Identifikasi Penulis"
    ).click().run()

    assert not at.exception
    assert any(
        "128×384" in err.value and "MODEL_URL" in err.value for err in at.error
    )
