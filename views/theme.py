import streamlit as st

ACCENT = "#1F4E3D"
INK = "#1A1D1F"
LINE = "#E2E6EA"


def render_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1100px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stImage"] img {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
