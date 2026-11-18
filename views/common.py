import streamlit as st

from src.config import MODEL_URL
from src.inference import load_class_names, load_inference_model

MODEL_STATS = {
    "num_classes": 45,
    "val_accuracy": 0.8395,
    "input": "224×224 RGB",
    "artifact": "TFLite Float16",
    "artifact_mb": 233.25,
}

BENCHMARKS = [
    {"model": "InceptionV3", "accuracy": 0.82},
    {"model": "Xception", "accuracy": 0.73},
    {"model": "ResNet50", "accuracy": 0.26},
]

# Diisi app.py: st.switch_page untuk halaman callable wajib menerima objek st.Page.
STUDIO_PAGE = None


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
