import streamlit as st

from src.inference import predict_writer
from src.validation import validate_uploaded_image
from views.common import get_model_url, load_resources


def render_result(result: dict) -> None:
    top = result["top_prediction"]
    st.subheader("Prediksi Utama")
    col_name, col_confidence = st.columns(2)
    col_name.metric("Code Name Penulis", top["code_name"])
    col_confidence.metric("Confidence", f"{top['confidence'] * 100:.2f}%")

    if result["is_low_confidence"]:
        st.warning(
            "Tingkat keyakinan rendah (<50%). Gambar mungkin buram, gaya tulisan "
            "berbeda dari data training, bukan tulisan tangan, atau penulis berada "
            "di luar 45 kelas dataset."
        )

    st.subheader("Top-3 Kandidat")
    for candidate in result["top_k"]:
        st.write(f"{candidate['code_name']} — {candidate['confidence'] * 100:.2f}%")
        st.progress(candidate["confidence"])


def render() -> None:
    st.title("Studio Identifikasi")
    st.caption(
        "Closed-set: hasil selalu salah satu dari 45 code name dataset, termasuk "
        "untuk tulisan di luar dataset."
    )

    uploaded_file = st.file_uploader(
        "Unggah gambar tulisan tangan",
        type=["jpg", "jpeg", "png"],
        max_upload_size=5,
        help="Format JPG/JPEG/PNG, maksimal 5 MB.",
    )
    if uploaded_file is None:
        return

    try:
        image = validate_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
    except ValueError as error:
        st.error(str(error))
        return

    st.image(
        image,
        caption=f"{uploaded_file.name} ({image.width} x {image.height} piksel)",
        width="stretch",
    )
    if st.button("Identifikasi Penulis", type="primary"):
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
            render_result(result)

    with st.expander("Informasi Model & Dataset"):
        st.markdown(
            "- **Model:** InceptionV3 (potongan layer `mixed7`)\n"
            "- **Input:** 224 x 224 piksel, RGB\n"
            "- **Kelas:** 45 penulis anonim (code name)\n"
            "- **Format artifact:** TFLite Float16"
        )
