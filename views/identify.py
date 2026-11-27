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


def _reset_image_controls(fid: str | None) -> None:
    if st.session_state.get("uploaded_fid") != fid:
        st.session_state["uploaded_fid"] = fid
        st.session_state["rotation_deg"] = 0
        st.session_state["crop_x"] = (0, 100)
        st.session_state["crop_y"] = (0, 100)
        st.session_state.pop("last_result", None)


def render_result(result: dict) -> None:
    top_k = result["top_k"]
    top = top_k[0]
    margin = (
        top_k[0]["confidence"] - top_k[1]["confidence"]
        if len(top_k) >= 2
        else 1.0
    )
    uncertain = result["is_low_confidence"] or margin < LOW_MARGIN_THRESHOLD

    if uncertain:
        st.warning(
            f"Keyakinan rendah — kemungkinan terdekat: **{top['code_name']}** "
            f"({format_pct(top['confidence'])})"
        )
        st.caption(
            "Gambar mungkin buram, tulisan terlalu kecil/jauh, gaya tulisan berbeda, "
            f"atau penulis berada di luar {NUM_CLASSES} kelas dataset."
        )
    else:
        st.subheader(top["code_name"])
        st.write(f"Keyakinan utama: **{format_pct(top['confidence'])}**")

    st.caption(f"Kandidat teratas (Top-{len(top_k)})")
    st.altair_chart(topk_chart(top_k), theme=None, width="stretch")


def render() -> None:
    render_styles()
    st.title("Identifikasi Penulis Tulisan Tangan")
    st.write(
        "Unggah atau ambil foto tulisan tangan untuk melihat kandidat penulis terdekat."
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

        st.caption(
            "Tips: arahkan atau potong gambar pada 1–2 baris tulisan tangan secara horizontal."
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
                with st.expander("Putar & Potong Area Tulisan"):
                    rotation_deg = st.radio(
                        "Putar gambar",
                        options=[0, 90, 180, 270],
                        format_func=lambda deg: f"{deg}°",
                        horizontal=True,
                        key="rotation_deg",
                        on_change=_clear_result,
                    )
                    x_range = st.slider(
                        "Batas horizontal (%)",
                        min_value=0,
                        max_value=100,
                        step=5,
                        key="crop_x",
                        on_change=_clear_result,
                    )
                    y_range = st.slider(
                        "Batas vertikal (%)",
                        min_value=0,
                        max_value=100,
                        step=5,
                        key="crop_y",
                        on_change=_clear_result,
                    )

                valid_crop = x_range[0] < x_range[1] and y_range[0] < y_range[1]
                processed = rotate_clockwise(image, rotation_deg // 90)
                if valid_crop:
                    processed = crop_image_percent(
                        processed, x_range[0], y_range[0], x_range[1], y_range[1]
                    )
                else:
                    st.warning("Lebar dan tinggi area potong harus lebih dari 0%.")

                st.image(
                    processed,
                    caption=f"{source_file.name} · {processed.width} × {processed.height} px",
                    width="stretch",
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
            st.caption(
                "Unggah atau ambil gambar tulisan tangan, lalu klik Identifikasi Penulis."
            )
        else:
            render_result(result)

    st.divider()
    st.caption(
        f"Catatan: model bersifat closed-set untuk {NUM_CLASSES} penulis di dataset kelas; "
        "tulisan di luar daftar tetap dipetakan ke kandidat terdekat."
    )
