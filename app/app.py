"""Streamlit app (STARTER by Hareem; Anas owns and extends it).   Run:  streamlit run app/app.py

Works today in DEMO MODE with the fake DummyPredictor; once Mudassar saves models/best.keras it uses the real model automatically.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app import logic  # noqa: E402
from src import config, kb as kbmod  # noqa: E402
from src.models.interface import DummyPredictor  # noqa: E402

MODEL_PATH = config.MODELS_DIR / "best.keras"

st.set_page_config(page_title="Crop Disease Assistant", page_icon="🌿", layout="wide")


@st.cache_resource
def get_predictor():
    if MODEL_PATH.exists():
        from src.models.predictor import KerasPredictor
        return KerasPredictor(MODEL_PATH), False
    return DummyPredictor(), True


@st.cache_data
def get_kb():
    return kbmod.load_kb()


predictor, demo = get_predictor()
kb = get_kb()

st.title("🌿 Crop Disease Detection and Farming Assistant")
st.caption(logic.DISCLAIMER)
if demo:
    st.warning("DEMO MODE: no trained model found (models/best.keras). Predictions below are FAKE and for layout testing only.")
if kbmod.is_template(kb):
    st.info("The knowledge base is still a template (kb/diseases.json not written), so advice text is placeholder.")

with st.sidebar:
    st.header("How to take a clear leaf photo")
    for tip in logic.PHOTO_TIPS:
        st.markdown(f"- {tip}")
    st.markdown("Supported crops: tomato, potato, corn, bell pepper.")

upload = st.file_uploader("Upload a crop leaf photo (up to 12 MB)", type=["jpg", "jpeg", "png"])
if upload is not None:
    img = logic.decode_upload(upload.getvalue())
    if img is None:
        st.error("This file could not be read as an image. Please upload a JPG or PNG photo.")
        st.stop()
    result = logic.analyze(img, predictor, kb)

    left, right = st.columns(2)
    with left:
        st.subheader("Your photo")
        st.image(img, use_container_width=True)
        if result.heatmap is not None:
            st.subheader("What the model looked at (Grad-CAM)")
            st.caption("Warmer colours highlight regions that contributed more to the predicted class.")
            st.image(logic.overlay_heatmap(img, result.heatmap), use_container_width=True)
    with right:
        st.subheader("Most likely diseases")
        for p in result.predictions:
            st.write(f"**{p.crop} - {p.condition}**")
            st.progress(min(max(p.confidence, 0.0), 1.0), text=f"{p.confidence * 100:.1f}%")
        for note in result.notes:
            st.warning(note)
        if result.advice and not demo:
            a = result.advice
            st.subheader(f"{a['crop']} - {a['disease']}")
            st.markdown("**Symptoms**\n" + "\n".join(f"- {x}" for x in a["symptoms"]))
            st.markdown(f"**Cause:** {a['cause']}")
            st.markdown("**Prevention**\n" + "\n".join(f"- {x}" for x in a["prevention"]))
            st.markdown("**Recommended farming practices**\n" + "\n".join(f"- {x}" for x in a["practices"]))
            with st.expander("Sources"):
                for s in a["sources"]:
                    st.markdown(f"- {s}")
        st.caption(logic.DISCLAIMER)
