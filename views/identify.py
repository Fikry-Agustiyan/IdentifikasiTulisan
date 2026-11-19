import logging

import streamlit as st

from src.config import LOW_CONFIDENCE_THRESHOLD
from src.image_utils import apply_exif_transpose, fit_preview_image, rotate_clockwise
from src.inference import predict_writer
from src.validation import validate_uploaded_image
from views.common import (
    ARCHITECTURE,
    NUM_CLASSES,
    VAL_ACCURACY,
    format_pct,
    get_model_url,
    load_resources,
    topk_chart,
)
from views.theme import render_styles

logger = logging.getLogger(__name__)
LEVEL_COLOR = {"Tinggi": "green", "Sedang": "orange", "Rendah": "red"}
PREVIEW_MAX_WIDTH = 520
PREVIEW_MAX_HEIGHT = 260


def confidence_level(confidence: float) -> str:
    if confidence >= 0.75:
        return "Tinggi"
    if confidence >= LOW_CONFIDENCE_THRESHOLD:
        return "Sedang"
    return "Rendah"


def render_result(result: dict) -> None:
    top_k = result["top_k"]
    top = top_k[0]
    level = confidence_level(top["confidence"])

    st.subheader(top["code_name"])
    st.badge(f"Keyakinan {level}", color=LEVEL_COLOR[level])

    col_conf, col_margin = st.columns(2)
    col_conf.metric("Confidence", format_pct(top["confidence"]))
    if len(top_k) >= 2:
        margin_pp = (top_k[0]["confidence"] - top_k[1]["confidence"]) * 100
        col_margin.metric("Margin", f"{margin_pp:.2f} pp")
        if margin_pp < 15:
            st.caption(
                "Margin < 15 poin persentase: selisih Top-1 dan Top-2 kecil, "
                "keputusan kurang tegas."
            )
    else:
        col_margin.metric("Margin", "N/A")

    st.altair_chart(topk_chart(top_k), theme=None, width="stretch")

    if result["is_low_confidence"]:
        st.warning(
            f"Tingkat keyakinan rendah (<{LOW_CONFIDENCE_THRESHOLD:.0%}). "
            "Gambar mungkin buram, gaya tulisan "
            "berbeda dari data training, bukan tulisan tangan, atau penulis berada "
            f"di luar {NUM_CLASSES} kelas dataset."
        )


def render() -> None:
    render_styles()
    st.markdown(
        "<div class='hero'>"
        "<p class='app-eyebrow'>Analisis tulisan tangan</p>"
        "<h1 class='app-title'>Kenali penulis dari tulisan tangannya</h1>"
        "<p class='app-deck'>Unggah satu sampel tulisan tangan untuk melihat prediksi "
        "penulis dan ringkasan keyakinan model.</p>"
        "<div class='model-line'>"
        f"<span>{ARCHITECTURE}</span>"
        f"<span>{NUM_CLASSES} kelas</span>"
        "<span>Closed-set</span>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Input Gambar")
        uploaded_file = st.file_uploader(
            "Unggah gambar tulisan tangan",
            type=["jpg", "jpeg", "png"],
            max_upload_size=5,
            key="uploader",
            help="Format JPG/JPEG/PNG, maksimal 5 MB.",
        )

        # Reset rotasi & hasil saat file baru diunggah.
        fid = uploaded_file.file_id if uploaded_file is not None else None
        if st.session_state.get("uploaded_fid") != fid:
            st.session_state["uploaded_fid"] = fid
            st.session_state["rotation"] = 0
            st.session_state.pop("last_result", None)
        rotation = st.session_state.setdefault("rotation", 0)

        if uploaded_file is not None:
            try:
                image = validate_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
            except ValueError as error:
                st.error(str(error))
            else:
                image = apply_exif_transpose(image)
                image = rotate_clockwise(image, rotation)

                preview = fit_preview_image(image, PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT)
                st.image(
                    preview,
                    caption=(
                        f"{uploaded_file.name} · "
                        f"({image.width} x {image.height} piksel)"
                    ),
                    width=preview.width,
                )

                col_rotate, col_toggle = st.columns([1, 1.15])
                if col_rotate.button("Putar 90°", width="stretch"):
                    st.session_state["rotation"] = (rotation + 1) % 4
                    st.session_state.pop("last_result", None)
                    st.rerun()

                show_input = col_toggle.toggle("Lihat Input Model (224×224)", value=False)
                if show_input:
                    st.caption("Input yang diproses model (224×224 RGB):")
                    st.image(image.resize((224, 224)), width=224)

                if st.button("Identifikasi Penulis", type="primary", width="stretch"):
                    st.session_state.pop("last_result", None)
                    try:
                        with st.spinner("Menganalisis tulisan tangan..."):
                            interpreter, class_names = load_resources(get_model_url())
                            result = predict_writer(interpreter, image, class_names)
                    except FileNotFoundError as error:
                        st.error(f"Model tidak tersedia: {error}")
                    except (OSError, ValueError, RuntimeError, KeyError, IndexError):
                        logger.exception("Inference gagal")
                        st.error(
                            "Terjadi kesalahan saat memuat model atau memproses gambar. "
                            "Silakan coba lagi."
                        )
                    else:
                        st.session_state["last_result"] = result

    with right:
        st.subheader("Hasil Identifikasi")
        result = st.session_state.get("last_result")
        with st.container(border=result is not None):
            if result is None:
                st.info("Hasil prediksi akan muncul di sini.")
            else:
                render_result(result)

    st.divider()
    st.caption(
        f"Sistem bersifat closed-set: hanya mengenali "
        f"{NUM_CLASSES} kelas penulis dari dataset MLD, sehingga tulisan di "
        "luar dataset tetap dipetakan ke salah satu code name. Hasil bersifat "
        f"indikatif dengan akurasi validasi {format_pct(VAL_ACCURACY)}, bukan verifikasi forensik."
    )
