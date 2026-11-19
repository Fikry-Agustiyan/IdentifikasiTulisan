import streamlit as st

from views import identify

st.set_page_config(
    page_title="Identifikasi Penulis Tulisan Tangan",
    page_icon="",
    layout="wide",
)

identify.render()
