import streamlit as st

from views import common, home, studio

st.set_page_config(
    page_title="Identifikasi Penulis Tulisan Tangan",
    page_icon="✍️",
    layout="wide",
)

studio_page = st.Page(
    studio.render, title="Studio Identifikasi", icon="✍️", url_path="studio"
)
common.STUDIO_PAGE = studio_page

pages = [
    st.Page(home.render, title="Beranda", icon="🏠", url_path="home", default=True),
    studio_page,
]
st.navigation(pages, position="sidebar", expanded=True).run()
