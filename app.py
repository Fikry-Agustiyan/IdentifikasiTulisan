import streamlit as st

from views import identify

st.set_page_config(
    page_title="Identifikasi Penulis Tulisan Tangan",
    layout="wide",
)

identify.render()
