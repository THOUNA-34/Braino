"""Minimal Streamlit demo for the NeuroView interactive 3D reference viewer.

Run from the folder containing brain_3d_viewer.py:
    streamlit run streamlit_3d_demo.py

Replace SAMPLE_REGIONS with real output from your Grad-CAM localization module.
"""
import streamlit as st
from brain_3d_viewer import render_brain_viewer

st.set_page_config(page_title="NeuroView | 3D Reference", page_icon="🧠", layout="wide")
st.title("NeuroView — 3D Brain Reference")
st.caption("Interactive anatomical reference model with approximate heatmap-overlap highlighting")

with st.sidebar:
    st.subheader("Demo controls")
    disease = st.selectbox("Predicted class (demo)", ["Glioma", "Meningioma", "Pituitary", "No Tumor"], index=0)
    subtype = st.text_input("Reference label", "Example Grad-CAM")
    st.info("Demo overlap values are illustrative. They are not model accuracy or clinical findings.")

SAMPLE_REGIONS = [
    {"region": "Left Hippocampus", "overlap_pct": 68.0},
    {"region": "Frontal Lobe", "overlap_pct": 22.0},
    {"region": "Right Temporal Lobe", "overlap_pct": 9.0},
]

render_brain_viewer(SAMPLE_REGIONS, disease=disease, subtype=subtype, height=680)
st.warning(
    "Educational reference only. The 3D anatomy is procedurally generated, and highlighted regions "
    "are approximate overlays of 2D heatmap/template overlap—not patient-specific 3D localization "
    "or proof of pathology."
)
