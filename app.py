import streamlit as st

from src.validation import validate_uploaded_image

st.set_page_config(
    page_title="Identifikasi Penulis Tulisan Tangan",
    page_icon="✍️",
    layout="centered",
)

st.title("Identifikasi Penulis Tulisan Tangan")
st.write(
    "Unggah gambar tulisan tangan, lalu sistem akan memperkirakan penulisnya "
    "dari 45 kelas penulis anonim (code name) pada dataset."
)
st.warning(
    "Sistem ini bersifat closed-set classification: hanya mengenali 45 penulis "
    "yang ada di dataset. Tulisan dari penulis di luar dataset tetap akan "
    "dipetakan ke salah satu dari 45 kelas tersebut, sehingga hasilnya bisa "
    "tidak akurat."
)

with st.sidebar:
    st.subheader("Informasi Model & Dataset")
    st.markdown(
        "- **Model:** InceptionV3 (potongan layer `mixed7`)\n"
        "- **Input:** 224 x 224 piksel, RGB\n"
        "- **Kelas:** 45 penulis anonim (code name)\n"
        "- **Format artifact:** TFLite Float16"
    )

uploaded_file = st.file_uploader(
    "Unggah gambar tulisan tangan",
    type=["jpg", "jpeg", "png"],
    max_upload_size=5,
    help="Format JPG/JPEG/PNG, maksimal 5 MB.",
)

if uploaded_file is not None:
    try:
        image = validate_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
    except ValueError as error:
        st.error(str(error))
    else:
        st.image(
            image,
            caption=f"{uploaded_file.name} ({image.width} x {image.height} piksel)",
            width="stretch",
        )
        if st.button("Identifikasi Penulis"):
            st.info("Integrasi model akan aktif pada Milestone 6.")
