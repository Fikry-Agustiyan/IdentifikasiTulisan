import html
import logging

import streamlit as st

from src.config import NUM_CLASSES
from src.image_utils import crop_image_percent, rotate_clockwise
from src.inference import predict_writer
from src.validation import validate_uploaded_image
from views.common import format_pct, get_model_url, load_resources, topk_chart
from views.theme import render_styles

logger = logging.getLogger(__name__)
LOW_MARGIN_THRESHOLD = 0.15


def _clear_result() -> None:
    st.session_state.pop("last_result", None)


def _reset_transforms() -> None:
    st.session_state["rotation_deg"] = 0
    st.session_state["crop_x"] = (0, 100)
    st.session_state["crop_y"] = (0, 100)
    st.session_state.pop("last_result", None)


def _reset_image_controls(fid: str | None) -> None:
    if st.session_state.get("uploaded_fid") != fid:
        st.session_state["uploaded_fid"] = fid
        _reset_transforms()


def render_result(result: dict) -> None:
    top_k = result["top_k"]
    top = top_k[0]
    margin = (
        top_k[0]["confidence"] - top_k[1]["confidence"]
        if len(top_k) >= 2
        else 1.0
    )
    uncertain = result["is_low_confidence"] or margin < LOW_MARGIN_THRESHOLD
    writer_id = html.escape(top["code_name"])
    conf_text = format_pct(top["confidence"])

    if uncertain:
        st.markdown(
            f"<div class='nb-result-card--warn'>"
            f"<span class='nb-badge'>Keyakinan rendah</span>"
            f"<div class='nb-warn-title'>Keyakinan rendah — kemungkinan terdekat: {writer_id}</div>"
            f"<p class='nb-conf'>Keyakinan: {conf_text}</p>"
            f"<p class='nb-note'>Gambar mungkin buram, terlalu jauh, atau penulis di luar "
            f"{NUM_CLASSES} kelas dataset.</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='nb-result-card'>"
            f"<span class='nb-badge'>Prediksi utama</span>"
            f"<div class='nb-writer-id'>{writer_id}</div>"
            f"<p class='nb-conf'>Keyakinan: {conf_text}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with st.container(key="nb_chart_card"):
        st.caption(f"Kandidat teratas (Top-{len(top_k)})")
        st.altair_chart(
            topk_chart(top_k, is_uncertain=uncertain), theme=None, width="stretch"
        )


def render() -> None:
    render_styles()
    st.markdown(
        "<div class='nb-window'>"
        "<div class='nb-window-bar'>"
        f"<span class='nb-window-label'>Writer Identification</span>"
        "<span class='nb-window-controls' aria-hidden='true'>"
        "<span class='nb-win-btn'></span>"
        "<span class='nb-win-btn'></span>"
        "<span class='nb-win-btn'></span>"
        "</span>"
        "</div>"
        "<div class='nb-window-body'>"
        "<h1 class='nb-title'>"
        "<span class='nb-title-mark'>Identifikasi Penulis Tulisan Tangan</span>"
        "</h1>"
        "<p class='nb-subtitle'>Unggah atau foto sampel tulisan tangan untuk memprediksi "
        f"penulis di antara {NUM_CLASSES} kelas.</p>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Input Gambar")
        source_mode = st.radio(
            "Sumber gambar",
            options=["Unggah Gambar", "Ambil Foto"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if source_mode == "Unggah Gambar":
            source_file = st.file_uploader(
                "Unggah gambar tulisan tangan",
                type=["jpg", "jpeg", "png"],
                max_upload_size=5,
                key="uploader",
                help="Format JPG, JPEG, atau PNG (maksimal 5 MB).",
            )
        else:
            source_file = st.camera_input(
                "Ambil foto tulisan tangan",
                key="camera",
            )

        fid = f"{source_mode}:{source_file.file_id}" if source_file is not None else None
        _reset_image_controls(fid)

        if source_file is not None:
            try:
                image = validate_uploaded_image(
                    source_file.getvalue(), source_file.name
                )
            except ValueError as error:
                st.error(str(error))
            else:
                rotation_deg = st.session_state.get("rotation_deg", 0)
                x_range = st.session_state.get("crop_x", (0, 100))
                y_range = st.session_state.get("crop_y", (0, 100))

                valid_crop = x_range[0] < x_range[1] and y_range[0] < y_range[1]
                processed = rotate_clockwise(image, rotation_deg // 90)
                if valid_crop:
                    processed = crop_image_percent(
                        processed, x_range[0], y_range[0], x_range[1], y_range[1]
                    )

                st.image(
                    processed,
                    caption=f"{source_file.name} · {processed.width} × {processed.height} px",
                    width="stretch",
                )
                if not valid_crop:
                    st.warning("Lebar dan tinggi area potong harus lebih dari 0%.")

                col_rot, col_reset = st.columns([3, 1], vertical_alignment="bottom")
                with col_rot:
                    st.segmented_control(
                        "Putar Gambar",
                        options=[0, 90, 180, 270],
                        required=True,
                        format_func=lambda deg: f"{deg}°",
                        key="rotation_deg",
                        on_change=_clear_result,
                    )
                with col_reset:
                    st.button(
                        "Reset",
                        width="stretch",
                        on_click=_reset_transforms,
                    )

                with st.expander("Potong Area Tulisan (Crop)"):
                    st.caption(
                        "Tips: potong gambar agar berfokus pada 1–2 baris tulisan tangan "
                        "secara horizontal."
                    )
                    st.slider(
                        "Batas horizontal (%)",
                        min_value=0,
                        max_value=100,
                        step=5,
                        key="crop_x",
                        on_change=_clear_result,
                    )
                    st.slider(
                        "Batas vertikal (%)",
                        min_value=0,
                        max_value=100,
                        step=5,
                        key="crop_y",
                        on_change=_clear_result,
                    )

                if st.button(
                    "Identifikasi Penulis",
                    type="primary",
                    width="stretch",
                    disabled=not valid_crop,
                ):
                    st.session_state.pop("last_result", None)
                    try:
                        with st.spinner("Menganalisis tulisan tangan..."):
                            interpreter, class_names = load_resources(get_model_url())
                            result = predict_writer(interpreter, processed, class_names)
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
        if result is None:
            st.markdown(
                "<div class='nb-placeholder'>"
                "Unggah atau ambil foto tulisan tangan, lalu klik <b>Identifikasi Penulis</b>."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            render_result(result)

    st.markdown(
        f"<div class='nb-footer'>"
        f"Catatan: model bersifat closed-set untuk {NUM_CLASSES} penulis di dataset kelas; "
        "tulisan di luar daftar tetap dipetakan ke kandidat terdekat."
        "</div>",
        unsafe_allow_html=True,
    )
