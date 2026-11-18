import streamlit as st

from views import common


def render() -> None:
    st.title("Identifikasi Penulis Tulisan Tangan")
    st.write(
        "Sistem identifikasi penulis berbasis InceptionV3 yang mengenali 45 penulis "
        "anonim (code name) langsung dari gambar tulisan tangan."
    )
    st.caption(
        "Closed-set: hanya 45 penulis dari dataset yang dikenali; tulisan dari "
        "penulis di luar dataset tetap dipetakan ke salah satu kelas."
    )

    col_classes, col_accuracy, col_size = st.columns(3)
    col_classes.metric("Penulis Anonim", f"{common.MODEL_STATS['num_classes']} kelas")
    col_accuracy.metric(
        "Val. Accuracy", common.format_pct(common.MODEL_STATS["val_accuracy"])
    )
    col_size.metric("Ukuran Model", f"{common.MODEL_STATS['artifact_mb']:.2f} MB")

    st.subheader("Alur Kerja")
    steps = [
        ("1. Unggah", "Pilih gambar tulisan tangan JPG/JPEG/PNG (maks 5 MB)."),
        ("2. Analisis", "Model memproses gambar 224×224 dan menghitung probabilitas."),
        ("3. Hasil", "Lihat code name penulis, confidence, dan 3 kandidat teratas."),
    ]
    for column, (title, body) in zip(st.columns(3), steps):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(body)

    if st.button("Mulai Identifikasi", type="primary"):
        st.switch_page(common.STUDIO_PAGE)
