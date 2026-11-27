import altair as alt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.config import MODEL_URL
from src.inference import load_class_names, load_inference_model
from views.theme import BLUE_DEEP, BLUE_PALE, BLUE_SOFT, INK


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def get_model_url() -> str:
    try:
        return st.secrets.get("MODEL_URL") or MODEL_URL
    except StreamlitSecretNotFoundError:
        return MODEL_URL


@st.cache_resource
def load_resources(model_url: str):
    return load_inference_model(model_url=model_url), load_class_names()


def topk_chart(top_k: list[dict], is_uncertain: bool = False) -> alt.Chart:
    """Bar chart horizontal probabilitas Top-K bergaya Neo-Brutalism biru soft."""
    top_color = BLUE_DEEP if is_uncertain else BLUE_SOFT
    df = pd.DataFrame(
        {
            "code_name": [r["code_name"] for r in top_k],
            "confidence": [round(r["confidence"] * 100, 2) for r in top_k],
            "fill": [top_color if idx == 0 else BLUE_PALE for idx in range(len(top_k))],
        }
    )
    df["label"] = df["confidence"].map(lambda value: f"{value:.2f}%")
    base = alt.Chart(df).encode(
        y=alt.Y("code_name:N", title=None, sort="-x"),
        x=alt.X("confidence:Q", title=None, scale=alt.Scale(domain=[0, 100])),
        tooltip=[
            alt.Tooltip("code_name:N", title="Penulis"),
            alt.Tooltip("confidence:Q", title="Keyakinan (%)", format=".2f"),
        ],
    )
    bars = base.mark_bar(stroke=INK, strokeWidth=1.5).encode(
        color=alt.Color("fill:N", scale=None, legend=None)
    )
    labels = base.mark_text(
        align="left", dx=6, color=INK, fontWeight="bold", clip=False
    ).encode(text="label:N")
    chart_height = max(160, len(top_k) * 40)
    return (
        (bars + labels)
        .properties(height=chart_height)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=INK,
            titleColor=INK,
            domainColor=INK,
            tickColor=INK,
            grid=False,
        )
    )
