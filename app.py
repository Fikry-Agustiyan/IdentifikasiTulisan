import streamlit as st

from views import identify, methodology

st.set_page_config(
    page_title="Identifikasi Penulis Tulisan Tangan",
    page_icon="✍️",
    layout="wide",
)

pages = [
    st.Page(
        identify.render,
        title="Identifikasi",
        icon="✍️",
        url_path="identify",
        default=True,
    ),
    st.Page(
        methodology.render,
        title="Metodologi & Benchmark",
        icon="📊",
        url_path="methodology",
    ),
]
st.navigation(pages, position="top", expanded=True).run()
