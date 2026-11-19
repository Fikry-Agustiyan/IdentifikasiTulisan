from pathlib import Path

import pytest

import convert_tflite


def test_collect_samples_accepts_supported_extensions_case_insensitively(tmp_path, monkeypatch):
    for class_name, extension in (
        ("class-a", ".JPG"),
        ("class-b", ".jpeg"),
        ("class-c", ".png"),
    ):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        (class_dir / f"sample{extension}").write_bytes(b"image")

    monkeypatch.setattr(convert_tflite, "MLD_DIR", Path(tmp_path))

    samples = convert_tflite.collect_samples(n=3)

    assert {sample.suffix.lower() for sample in samples} == {".jpg", ".jpeg", ".png"}


def test_collect_samples_rejects_non_positive_count():
    with pytest.raises(ValueError, match="positif"):
        convert_tflite.collect_samples(n=0)
