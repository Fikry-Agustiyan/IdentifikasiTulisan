import altair as alt
import pandas as pd
import streamlit as st

from src.config import MODEL_URL
from src.inference import load_class_names, load_inference_model

NUM_CLASSES = 45
VAL_ACCURACY = 0.8395
ARCHITECTURE = "InceptionV3 · mixed7"

BENCHMARKS = [
    {"model": "InceptionV3", "accuracy": 0.82},
    {"model": "Xception", "accuracy": 0.73},
    {"model": "ResNet50", "accuracy": 0.26},
]

ARTIFACT_SIZES_MB = [
    ("Keras + optimizer", 899.38),
    ("Keras tanpa optimizer", 467.19),
    ("TFLite Float16", 233.25),
]


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def get_model_url() -> str:
    try:
        return st.secrets.get("MODEL_URL") or MODEL_URL
    except Exception:
        return MODEL_URL


@st.cache_resource
def load_resources(model_url: str):
    return load_inference_model(model_url=model_url), load_class_names()


def topk_chart(top_k: list[dict], dark: bool = False) -> alt.Chart:
    """Bar chart probabilitas Top-K: latar transparan, warna adaptif tema."""
    fg = "#E6E6E6" if dark else "#1F2328"
    grid = "#3A3F47" if dark else "#E1E4E8"
    accent = "#4C9AFF" if dark else "#1F6FEB"
    df = pd.DataFrame(
        {
            "code_name": [r["code_name"] for r in top_k],
            "confidence": [round(r["confidence"] * 100, 2) for r in top_k],
        }
    )
    return (
        alt.Chart(df)
        .mark_bar(color=accent, cornerRadiusEnd=4)
        .encode(
            x=alt.X("code_name:N", title=None, sort="-y"),
            y=alt.Y("confidence:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            tooltip=[
                alt.Tooltip("code_name:N", title="Penulis"),
                alt.Tooltip("confidence:Q", title="Confidence (%)", format=".2f"),
            ],
        )
        .properties(height=180)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=fg, titleColor=fg, gridColor=grid)
        .configure(background="transparent")
    )
