from io import BytesIO
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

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
