import altair as alt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.config import MODEL_URL, NUM_CLASSES
from src.inference import load_class_names, load_inference_model
from views.theme import FOREST, INK, LINE

VAL_ACCURACY = 0.8395
ARCHITECTURE = "InceptionV3 · mixed7"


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


def topk_chart(top_k: list[dict]) -> alt.Chart:
    """Bar chart horizontal probabilitas Top-K dengan label persentase."""
    fg = INK
    grid = LINE
    accent = FOREST
    df = pd.DataFrame(
        {
            "code_name": [r["code_name"] for r in top_k],
            "confidence": [round(r["confidence"] * 100, 2) for r in top_k],
        }
    )
    df["label"] = df["confidence"].map(lambda value: f"{value:.2f}%")
    base = alt.Chart(df).encode(
        y=alt.Y("code_name:N", title=None, sort="-x"),
        x=alt.X("confidence:Q", title=None, scale=alt.Scale(domain=[0, 100])),
        tooltip=[
            alt.Tooltip("code_name:N", title="Penulis"),
            alt.Tooltip("confidence:Q", title="Confidence (%)", format=".2f"),
        ],
    )
    bars = base.mark_bar(color=accent, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=4, color=fg).encode(text="label:N")
    return (
        (bars + labels)
        .properties(height=160)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=fg, titleColor=fg, gridColor=grid)
        .configure(background="transparent")
    )
