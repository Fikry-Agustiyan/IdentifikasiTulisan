import streamlit as st

from src.image_utils import apply_exif_transpose, rotate_clockwise
from src.inference import predict_writer
from src.validation import validate_uploaded_image
from views.common import (
    ARCHITECTURE,
    NUM_CLASSES,
    get_model_url,
    load_resources,
    topk_chart,
)

LEVEL_COLOR = {"Tinggi": "green", "Sedang": "orange", "Rendah": "red"}


def confidence_level(confidence: float) -> str:
    if confidence >= 0.75:
        return "Tinggi"
    if confidence >= 0.50:
        return "Sedang"
    return "Rendah"


def render_result(result: dict) -> None:
    top_k = result["top_k"]
    top = top_k[0]
    level = confidence_level(top["confidence"])

    st.subheader(top["code_name"])
    st.badge(f"Keyakinan {level}", color=LEVEL_COLOR[level])

    col_conf, col_margin = st.columns(2)
    col_conf.metric("Confidence", f"{top['confidence'] * 100:.2f}%")
    margin_pp = (top_k[0]["confidence"] - top_k[1]["confidence"]) * 100
    col_margin.metric("Margin", f"{margin_pp:.2f} pp")
    if margin_pp < 15:
        st.caption(
            "Margin < 15 poin persentase: selisih Top-1 dan Top-2 kecil, "
            "keputusan kurang tegas."
        )

    st.altair_chart(
        topk_chart(top_k, dark=st.session_state.get("dark_mode", False)),
        theme=None,
        width="stretch",
    )

    if result["is_low_confidence"]:
        st.warning(
            "Tingkat keyakinan rendah (<50%). Gambar mungkin buram, gaya tulisan "
            "berbeda dari data training, bukan tulisan tangan, atau penulis berada "
            "di luar 45 kelas dataset."
        )
    st.caption(
        "Closed-set: hasil selalu salah satu dari 45 code name dataset, termasuk "
        "untuk tulisan di luar dataset."
    )


def render() -> None:
    st.markdown("## Identifikasi Penulis Tulisan Tangan")
    b1, b2, b3, _ = st.columns([2.2, 1, 1, 3.5])
    b1.badge(ARCHITECTURE, color="gray")
    b2.badge(f"{NUM_CLASSES} Kelas", color="gray")
    b3.badge("Closed-Set", color="gray")

    left, right = st.columns([1, 1], gap="large")

    with left:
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

        if uploaded_file is None:
            st.info("Unggah gambar untuk memulai.")
        else:
            try:
                image = validate_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
            except ValueError as error:
                st.error(str(error))
            else:
                image = apply_exif_transpose(image)
                image = rotate_clockwise(image, rotation)

                st.image(
                    image,
                    caption=f"{uploaded_file.name} ({image.width} x {image.height} piksel)",
                    width="stretch",
                )

                col_rotate, col_toggle = st.columns(2)
                if col_rotate.button("Putar 90°", width="stretch"):
                    st.session_state["rotation"] = (rotation + 1) % 4
                    st.session_state.pop("last_result", None)
                    st.rerun()

                show_input = col_toggle.toggle("Lihat Input Model (224×224)", value=False)
                if show_input:
                    st.caption("Input yang diproses model (224×224 RGB):")
                    st.image(image.resize((224, 224)), width=224)

                if st.button("Identifikasi Penulis", type="primary", width="stretch"):
                    try:
                        with st.spinner("Menganalisis tulisan tangan..."):
                            interpreter, class_names = load_resources(get_model_url())
                            result = predict_writer(interpreter, image, class_names)
                    except FileNotFoundError as error:
                        st.error(f"Model tidak tersedia: {error}")
                    except Exception:
                        st.error(
                            "Terjadi kesalahan saat memuat model atau memproses gambar. "
                            "Silakan coba lagi."
                        )
                    else:
                        st.session_state["last_result"] = result

    with right:
        result = st.session_state.get("last_result")
        if result is None:
            st.info(
                "Hasil prediksi akan muncul di sini setelah Anda menekan "
                "'Identifikasi Penulis'."
            )
        else:
            with st.container(border=True):
                render_result(result)
