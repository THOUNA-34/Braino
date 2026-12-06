# PROJECT LOCATION: keep this app.py in the NeuroView project root, OUTSIDE Models/.
import os
from pathlib import Path
import json
import hashlib
from datetime import datetime
import streamlit as st
import numpy as np
import pandas as pd
import cv2

try:  # optional: lets you keep the key in a .env file instead of in this script
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from inference import load_bundles, preprocess_image, predict_single, overlay_heatmap
from chat_assistant_v2 import DiagnosisContext, ask_assistant, SUGGESTED_QUESTIONS
from localization import compute_region_overlap
from brain_3d_viewer import render_brain_html
import streamlit.components.v1 as components

# ==========================================================================
# EMBEDDED CONFIGURATION  (edit here - nothing below is shown in the UI)
# ==========================================================================
# >>> PASTE YOUR GEMINI API KEY BETWEEN THE QUOTES BELOW <<<
GEMINI_API_KEY = "AQ.Ab8RN6Lmjdk8ijKnXhkrCasU1tBjbP_e1ciOoCKzQm5UosGYxQ"
GEMINI_MODEL = "gemini-3.8-flash"

# Analysis thresholds - fixed at the maximum of the old slider ranges and applied automatically.
GATE_THRESHOLD = 0.95   # gate confidence needed to route to a specialist (old slider max)
MIN_CONF = 0.90         # specialist score below this is flagged as low confidence (old slider max)
MARGIN = 0.40           # top-two gap below this is flagged as ambiguous (old slider max)

# Preview sizes in pixels
THUMB_PX = 120
PREVIEW_PX = 240
VIEW_PX = 320
# ==========================================================================

# Key resolution order: value pasted above -> GEMINI_API_KEY env var / .env file
_GEMINI_KEY = (GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "")).strip()
USE_GEMINI = bool(_GEMINI_KEY)
THRESHOLDS = {"gate_threshold": GATE_THRESHOLD, "specialist_min_confidence": MIN_CONF, "ambiguity_margin": MARGIN}


def format_model_score(value):
    """Format a model output on its native 0..1 scale, without a percent sign."""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "N/A"


def score_label(model_key=None):
    """Describe the score without implying accuracy or validated calibration."""
    if model_key and "bundles" in globals():
        temperature = float(bundles.get(model_key, {}).get("T", 1.0))
        if abs(temperature - 1.0) >= 1e-6:
            return f"Temperature-adjusted model score (0–1; T={temperature:g}, calibration not verified)"
    return "Raw softmax score (0–1; uncalibrated)"

st.set_page_config(
    page_title="NeuroView | Brain MRI Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Visual styling only: inference, model routing, and interpretation rules remain unchanged.
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#eaf0ff; --muted:#a9b7d0; --line:rgba(164,184,221,.18); --panel:rgba(20,34,58,.78); --panel2:rgba(28,46,75,.62); --accent:#79d8cf; --accent2:#8faeff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 10% 0%, rgba(49,91,143,.26), transparent 36%), radial-gradient(ellipse at 92% 12%, rgba(47,139,144,.12), transparent 28%), #0b1220; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(11,18,32,.78); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101d31 0%,#0d1728 100%); border-right:1px solid var(--line); }
.block-container { max-width:1440px; padding-top:1.7rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:#f4f7ff; }
h1 { font-size:2.15rem !important; font-weight:800 !important; }
h2 { font-size:1.35rem !important; font-weight:750 !important; }
h3 { font-size:1.04rem !important; font-weight:700 !important; }
p, label, .stMarkdown { color:#d6e0f2; }
.compact-hero { padding:1rem 1.25rem; border-radius:18px; margin-bottom:.8rem; }
.compact-hero h1 { font-size:1.75rem !important; margin:.1rem 0 .35rem; }
.compact-hero .hero-sub { font-size:.9rem; }
.status-row { display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.65rem; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] { margin-bottom:.35rem; }
[data-testid="stSidebar"] [data-testid="stSegmentedControl"] { margin-top:.15rem; }
[data-testid="stSidebar"] .stSlider { padding-top:.1rem; padding-bottom:.1rem; }
.hero { padding:1.55rem 1.7rem; border:1px solid rgba(143,174,255,.24); border-radius:24px; background:linear-gradient(120deg,rgba(28,49,79,.96),rgba(16,36,54,.88)); box-shadow:0 18px 50px rgba(0,0,0,.18); margin-bottom:1.15rem; }
.eyebrow { color:var(--accent); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:800; margin-bottom:.45rem; }
.hero-sub { color:#b9c8df; font-size:.98rem; max-width:850px; margin-bottom:0; }
.panel { border:1px solid var(--line); border-radius:18px; background:var(--panel); padding:1.1rem 1.2rem; margin:.2rem 0 .85rem; }
.panel-title { font-family:'Manrope',sans-serif; color:#f2f6ff; font-size:1.03rem; font-weight:750; margin-bottom:.25rem; }
.muted { color:var(--muted); font-size:.88rem; }
.pill { display:inline-block; border-radius:999px; padding:.32rem .68rem; border:1px solid rgba(121,216,207,.3); background:rgba(121,216,207,.09); color:#9de9df; font-size:.76rem; font-weight:700; }
div[data-testid="stMetric"] { border:1px solid var(--line); border-radius:16px; padding:1rem 1rem .85rem; background:var(--panel); min-height:112px; }
div[data-testid="stMetricLabel"] { color:#a9b7d0; }
div[data-testid="stMetricValue"] { color:#f4f7ff; font-family:'Manrope',sans-serif; }
.stButton > button, .stDownloadButton > button { border-radius:11px; border:1px solid rgba(143,174,255,.3); font-weight:700; min-height:2.7rem; }
.stButton > button[kind="primary"] { background:linear-gradient(100deg,#63cfc5,#8faeff); color:#081321; border:0; }
.stProgress > div > div { background:linear-gradient(90deg,#63cfc5,#8faeff); }
[data-testid="stFileUploader"] { border:1px dashed rgba(143,174,255,.4); border-radius:16px; background:rgba(20,34,58,.55); padding:.5rem; }
hr { border-color:var(--line); }
.small-note { font-size:.82rem; color:#9fb0ca; }
[data-testid="stAlert"] { border-radius:13px; }
/* Boxy selection: radio dots hidden, options rendered as selectable boxes */
div[data-testid="stRadio"] div[role="radiogroup"] { gap:.45rem; }
div[data-testid="stRadio"] div[role="radiogroup"] > label { border:1px solid rgba(143,174,255,.28); border-radius:10px; padding:.5rem .85rem; margin:0; background:rgba(20,34,58,.6); cursor:pointer; transition:all .12s; }
div[data-testid="stRadio"] div[role="radiogroup"] > label:hover { border-color:#79d8cf; background:rgba(40,66,104,.7); }
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child { display:none !important; }
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) { background:linear-gradient(100deg,#63cfc5,#8faeff); border-color:transparent; }
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p { color:#081321 !important; font-weight:700; }
[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label { width:100%; }
.thumb-label { font-size:.78rem; color:#b9c8df; line-height:1.3; word-break:break-all; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


def _find_model_dir():
    """Find trained model artifacts without moving app/support scripts into Models/."""
    project_dir = Path(__file__).resolve().parent
    configured = os.environ.get("MODEL_DIR") or os.environ.get("NEUROVIEW_MODEL_DIR")
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = project_dir / candidate
        return str(candidate.resolve())

    for folder_name in ("Models", "models"):
        candidate = project_dir / folder_name
        if candidate.is_dir():
            return str(candidate.resolve())
    # Return the preferred location so the model-loading error tells the user
    # exactly where to place the .keras and *_class_names.json files.
    return str((project_dir / "Models").resolve())


MODEL_DIR = _find_model_dir()


@st.cache_resource
def get_bundles(model_dir):
    return load_bundles(model_dir)


try:
    bundles = get_bundles(MODEL_DIR)
except Exception as exc:
    st.markdown('<div class="hero"><div class="eyebrow">NEUROVIEW · MRI WORKSPACE</div><h1>Brain MRI Analysis</h1><p class="hero-sub">A clear workspace for model-assisted MRI review.</p></div>', unsafe_allow_html=True)
    st.error(f"Could not load the models from '{MODEL_DIR}': {exc}")
    st.info("Check that the model .keras files and matching class-name JSON files are in your Models/ folder.")
    st.stop()

st.sidebar.markdown("## 🧭 Workspace")
active_view = st.sidebar.radio(
    "Go to section",
    ["Overview Dashboard", "3D Reference", "Assistant", "Prediction logs"],
    key="workspace_navigation",
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption(
    f"Configured score rules (0–1 scale): Gate routes at ≥ {GATE_THRESHOLD:.2f} · "
    f"specialist review flag < {MIN_CONF:.2f} · ambiguity gap < {MARGIN:.2f}. "
    "These are engineering thresholds, not validated medical cutoffs."
)
if USE_GEMINI:
    st.sidebar.caption("Privacy: the assistant sends chat text and the summarized model output to Google's Gemini API. The MRI image itself is not sent.")
st.sidebar.caption("Research and educational use only. Not a clinical diagnosis.")


def _calibration_details(model_key):
    """Report inference-time temperature settings without implying validation."""
    bundle = bundles.get(model_key, {})
    temperature = float(bundle.get("T", 1.0))
    return {
        "model": model_key,
        "temperature": temperature,
        "temperature_adjustment_applied": abs(temperature - 1.0) >= 1e-6,
        "interpretation": (
            "Non-default temperature parameter applied; validation status not verified by the app."
            if abs(temperature - 1.0) >= 1e-6
            else "T=1.0: no temperature adjustment applied. This does not establish that scores are calibrated."
        ),
    }


def _build_prediction_log(filename, result, thresholds, mode_name="single"):
    specialist = result.get("specialist")
    specialist_key = specialist.get("key") if specialist else None
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode_name,
        "filename": filename,
        "decision_status": result.get("status"),
        "final_output": specialist.get("label") if specialist else result.get("gate_label"),
        "final_model_score_0_to_1": float(specialist.get("conf")) if specialist else float(result.get("gate_conf", 0.0)),
        "thresholds": dict(thresholds),
        "gate": {
            "model": "gate",
            "prediction": result.get("gate_label"),
            "top_score_0_to_1": float(result.get("gate_conf", 0.0)),
            "class_scores_after_inference_temperature": result.get("gate_probs", {}),
            "temperature_calibration": _calibration_details("gate"),
        },
        "specialist": ({
            "model": specialist_key,
            "prediction": specialist.get("label"),
            "top_score_0_to_1": float(specialist.get("conf", 0.0)),
            "runner_up": specialist.get("runner_up"),
            "runner_up_score": specialist.get("runner_conf"),
            "low_confidence_flag": bool(specialist.get("low_conf", False)),
            "ambiguous_flag": bool(specialist.get("ambiguous", False)),
            "class_scores_after_inference_temperature": specialist.get("probs", {}),
            "temperature_calibration": _calibration_details(specialist_key),
        } if specialist else {
            "model": None,
            "status": "not run; gate decision did not route to a disease-specific model",
            "class_scores_after_inference_temperature": {},
            "temperature_calibration": None,
        }),
        "heatmap_source": result.get("heatmap_source"),
    }
    return record


def _append_prediction_log(record):
    if "prediction_log" not in st.session_state:
        st.session_state["prediction_log"] = []
    st.session_state["prediction_log"].append(record)


def _render_prediction_log():
    st.markdown("### Prediction output log")
    st.caption("A separate record is created for every successful single-image prediction and every image processed in batch mode. Calibration entries report the temperature setting used at inference; they do not certify calibration quality.")
    logs = st.session_state.get("prediction_log", [])
    if not logs:
        st.info("No predictions have been logged in this session yet.")
        return
    summary_rows = []
    for index, record in enumerate(reversed(logs), start=1):
        gate = record.get("gate", {})
        specialist = record.get("specialist", {}) or {}
        summary_rows.append({
            "Log #": len(logs) - index + 1,
            "Timestamp": record.get("timestamp"),
            "Mode": record.get("mode"),
            "File": record.get("filename"),
            "Gate prediction": gate.get("prediction"),
            "Gate model score (0–1)": round(float(gate.get("top_score_0_to_1", gate.get("top_score", 0))), 4),
            "Disease-specific prediction": specialist.get("prediction", "Not run"),
            "Disease-specific model score (0–1)": round(float(specialist.get("top_score_0_to_1", specialist.get("top_score")) or 0), 4) if specialist.get("prediction") else None,
            "Calibration T (gate)": gate.get("temperature_calibration", {}).get("temperature"),
            "Calibration T (specialist)": (specialist.get("temperature_calibration") or {}).get("temperature"),
            "Status": record.get("decision_status"),
        })
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
    for index, record in enumerate(reversed(logs), start=1):
        label = f"{record.get('timestamp')} · {record.get('filename')} · {record.get('final_output')}"
        with st.expander(label):
            st.markdown("**Gate model output**")
            st.json(record.get("gate", {}))
            st.markdown("**Disease-specific model output**")
            st.json(record.get("specialist", {}))
            st.markdown("**Routing thresholds and metadata**")
            st.json({"decision_status": record.get("decision_status"), "final_output": record.get("final_output"), "thresholds": record.get("thresholds"), "heatmap_source": record.get("heatmap_source")})
    c1, c2 = st.columns(2)
    flat_csv = pd.DataFrame(summary_rows).to_csv(index=False).encode("utf-8")
    full_json = json.dumps(logs, indent=2, ensure_ascii=False).encode("utf-8")
    c1.download_button("Download log summary (CSV)", flat_csv, file_name="prediction_output_log.csv", mime="text/csv", width="stretch")
    c2.download_button("Download full prediction log (JSON)", full_json, file_name="prediction_output_log.json", mime="application/json", width="stretch")
    if st.button("Clear prediction log", key="clear_prediction_log"):
        st.session_state["prediction_log"] = []
        st.rerun()


def confidence_tier(value):
    if value >= 0.80:
        return "High model score"
    if value >= 0.60:
        return "Moderate model score"
    return "Low model score"


def context_from_result(result, atlas_regions=None):
    specialist = result.get("specialist")
    confidence = specialist["conf"] if specialist else result["gate_conf"]
    label = specialist["label"] if specialist else result["gate_label"]
    return DiagnosisContext(
        disease=result["gate_label"], subtype=label, severity_score=None,
        confidence_pct=float(confidence) * 100,
        confidence_tier=confidence_tier(float(confidence)),
        atlas_regions=atlas_regions or [],
        status=result["status"], gate_label=result["gate_label"],
        gate_confidence_pct=float(result["gate_conf"]) * 100,
        specialist_confidence_pct=float(specialist["conf"]) * 100 if specialist else None,
        runner_up=specialist.get("runner_up") if specialist else None,
        runner_confidence_pct=float(specialist["runner_conf"]) * 100 if specialist and specialist.get("runner_conf") is not None else None,
        low_confidence=bool(specialist["low_conf"]) if specialist else False,
        ambiguous=bool(specialist["ambiguous"]) if specialist else False,
    )


def render_probability_list(probs, bar_color="#3B82F6"):
    """Render class-score bars; the displayed values use the unitless 0..1 scale."""
    if not probs:
        st.caption("No class scores are available for this step.")
        return

    st.caption("Class score (0–1). These outputs are not accuracy percentages or validated diagnostic probabilities.")
    ordered = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    for label, value in ordered:
        try:
            score = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            score = 0.0
        left, right = st.columns([4, 1])
        left.markdown(f"**{label}**")
        right.markdown(
            f"<div style='text-align:right;color:#D6DEEA;font-variant-numeric:tabular-nums'>{score:.4f}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='height:8px;background:#273449;border-radius:99px;overflow:hidden;margin:0 0 14px 0;'>"
            f"<div style='height:100%;width:{score*100:.2f}%;background:{bar_color};border-radius:99px;'></div></div>",
            unsafe_allow_html=True,
        )


def render_chat(context, result_id=""):
    mode_label = f"Gemini API · {GEMINI_MODEL}" if USE_GEMINI else "Offline educational assistant"
    st.markdown(f'<div class="panel"><div class="panel-title">💬 Brain MRI assistant</div><div class="muted">Mode: {mode_label}. Ask about the current model output or general concepts. Not medical advice.</div></div>', unsafe_allow_html=True)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_result_key" not in st.session_state:
        st.session_state.chat_result_key = None
    result_key = f"{result_id}|{context.status}|{context.gate_label}|{context.subtype}|{context.confidence_pct:.4f}"
    if st.session_state.chat_result_key != result_key:
        st.session_state.chat_history = []
        st.session_state.chat_result_key = result_key
    suggestions = st.columns(3)
    selected_question = None
    for index, suggestion in enumerate(SUGGESTED_QUESTIONS):
        if suggestions[index % 3].button(suggestion, key=f"offline_suggestion_{index}", width="stretch"):
            selected_question = suggestion
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = selected_question or st.chat_input("Ask about this result or a brain disease...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        answer = ask_assistant(context, question, history=st.session_state.chat_history[:-1], model=GEMINI_MODEL, api_key=_GEMINI_KEY if USE_GEMINI else None)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()
    if st.button("Clear conversation", key="clear_offline_chat"):
        st.session_state.chat_history = []
        st.rerun()


st.markdown(f'<div class="hero compact-hero"><div class="eyebrow">NEUROVIEW · AI-ASSISTED REVIEW</div><h1>{active_view}</h1><p class="hero-sub">Focused MRI review workspace · select a section from the sidebar.</p><div class="status-row"><span class="pill">● Local inference</span><span class="pill">Grad-CAM</span><span class="pill">Prediction history</span></div></div>', unsafe_allow_html=True)

def _analyze_files(files):
    """Run (or reuse cached) analysis for every uploaded file. Returns ordered unique keys."""
    cache = st.session_state.setdefault("analyses", {})
    keys, pending = [], []
    for f in files:
        raw = f.getvalue()
        key = f"{f.name}|{hashlib.md5(raw).hexdigest()}"
        if key in keys:
            continue
        keys.append(key)
        if key not in cache:
            pending.append((key, f.name, raw))
    if pending:
        mode_name = "single" if len(files) == 1 else "batch"
        bar = st.progress(0.0, text="Preparing analysis…")
        for i, (key, name, raw) in enumerate(pending):
            bar.progress(i / len(pending), text=f"Analyzing {name} ({i + 1} of {len(pending)})…")
            try:
                x = preprocess_image(raw)
                result = predict_single(bundles, x, GATE_THRESHOLD, MIN_CONF, MARGIN, with_heatmap=True)
                shown = x.astype(np.uint8)
                cam = result.get("heatmap")
                atlas = compute_region_overlap(cv2.resize(cam, (shown.shape[1], shown.shape[0]))) if cam is not None else []
                cache[key] = {"name": name, "raw": raw, "shown": shown, "result": result, "atlas": atlas}
                _append_prediction_log(_build_prediction_log(name, result, THRESHOLDS, mode_name=mode_name))
            except Exception as exc:
                cache[key] = {"name": name, "raw": raw, "error": str(exc)}
        bar.progress(1.0, text="Analysis complete")
        bar.empty()
    return keys


def _summary_row(item):
    if "error" in item:
        return {"file": item["name"], "error": item["error"]}
    r = item["result"]
    sp = r.get("specialist")
    return {
        "file": item["name"],
        "gate_result": r["gate_label"],
        "gate_model_score_0_to_1": round(float(r["gate_conf"]), 4),
        "decision_status": r["status"],
        "specialist_result": sp["label"] if sp else "Not run",
        "specialist_model_score_0_to_1": round(float(sp["conf"]), 4) if sp else None,
    }


def _render_detail(key, item):
    if "error" in item:
        st.error(f"Could not analyze {item['name']}: {item['error']}")
        return
    result, shown, raw, atlas = item["result"], item["shown"], item["raw"], item["atlas"]
    specialist = result.get("specialist")
    final_label = specialist["label"] if specialist else result["gate_label"]
    final_score = specialist["conf"] if specialist else result["gate_conf"]

    st.markdown(f"### Result · {item['name']}")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Model output", final_label)
    metric_cols[1].metric("Model score (0–1)", format_model_score(final_score))
    metric_cols[2].metric("Gate score (0–1)", format_model_score(result['gate_conf']))
    metric_cols[3].metric("Decision status", result["status"].replace("_", " ").title())
    if result["status"] == "inconclusive":
        st.warning(f"Inconclusive routing: Gate score {format_model_score(result['gate_conf'])} is below the configured threshold {GATE_THRESHOLD:.2f}. The specialist model was not run.")
    elif result["status"] == "healthy":
        st.info(f"Gate model output: {result['gate_label']} (score {format_model_score(result['gate_conf'])}, 0–1 scale). This is not a clinical all-clear.")
    else:
        if specialist:
            st.success(f"Analysis completed. Gate output: {result['gate_label']} · Specialist output: {specialist['label']}.")
        if specialist and specialist["low_conf"]:
            st.warning("Low specialist model score: treat this output as uncertain and seek expert review.")
        elif specialist and specialist["ambiguous"]:
            st.warning(f"Ambiguous output: {specialist['runner_up']} also has a notable score ({format_model_score(specialist['runner_conf'])} on the 0–1 scale).")
    st.caption("Scores are model outputs on a 0–1 scale, not accuracy percentages or diagnostic certainty. Calibration is not established unless independently evaluated.")

    if active_view == "Overview Dashboard":
        img_col, path_col, read_col = st.columns([0.8, 1.3, 1.3])
        with img_col:
            st.image(raw, caption=f"{shown.shape[1]} × {shown.shape[0]} px", width=PREVIEW_PX)
        with path_col:
            st.markdown("#### Result pathway")
            st.markdown('<div class="panel"><div class="muted">STEP 1 · GATE MODEL</div><div class="panel-title">' + str(result["gate_label"]) + '</div><div class="muted">Model score (0–1): ' + format_model_score(result['gate_conf']) + '</div></div>', unsafe_allow_html=True)
            if specialist:
                st.markdown('<div class="panel"><div class="muted">STEP 2 · SPECIALIST MODEL</div><div class="panel-title">' + str(specialist["label"]) + '</div><div class="muted">Model score (0–1): ' + format_model_score(specialist['conf']) + '</div></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="panel"><div class="muted">STEP 2 · SPECIALIST MODEL</div><div class="panel-title">Not run</div><div class="muted">The gate decision did not route this image to a specialist.</div></div>', unsafe_allow_html=True)
        with read_col:
            st.markdown("#### How to read this result")
            st.write("Use the MRI image, model outputs, and heatmap together as research aids—not as independent proof of a condition.")
            st.write("Grad-CAM indicates image regions that influenced a model response; it does not confirm a lesion or anatomical diagnosis.")
            st.write("A qualified clinician should interpret the scan and relevant clinical information.")
    elif active_view == "MRI & Grad-CAM":
        image_col, heat_col, _spacer = st.columns([1, 1, 1])
        with image_col:
            st.markdown("#### Original MRI")
            st.image(raw, width=VIEW_PX)
        with heat_col:
            st.markdown("#### Grad-CAM overlay")
            heatmap = result.get("heatmap")
            if heatmap is not None:
                source = "gate model" if result.get("heatmap_source") == "gate" else f"{result.get('heatmap_source')} specialist"
                st.image(overlay_heatmap(shown, heatmap), caption=f"Model attention · {source}", width=VIEW_PX)
            else:
                st.warning("Heatmap is not available for this model output.")
        st.caption("Heatmap colors are an explanation visualization, not a segmentation mask or a clinical finding.")
    elif active_view == "Model scores":
        gate_col, specialist_col = st.columns(2)
        with gate_col:
            st.markdown("#### Gate model scores (0–1; uncalibrated unless validated)")
            render_probability_list(result.get("gate_probs", {}), bar_color="#3B82F6")
        with specialist_col:
            st.markdown("#### Specialist model scores (0–1; uncalibrated unless validated)")
            if specialist:
                render_probability_list(specialist.get("probs", {}), bar_color="#22C55E")
            else:
                st.info("No specialist scores were generated for this image.")
    elif active_view == "3D reference":
        st.markdown("#### Interactive anatomical reference")
        st.caption("Drag to rotate and scroll to zoom. This is reference anatomy; highlighted regions are approximate projections from a 2D Grad-CAM heatmap, not patient-specific 3D localization.")
        try:
            brain_html = render_brain_html(atlas, str(result.get("gate_label", "Brain MRI")), str(specialist["label"] if specialist else "Gate model result"))
            components.html(brain_html, height=640, scrolling=False)
        except Exception as exc:
            st.error(f"Could not render the 3D brain viewer: {exc}")
    elif active_view == "Assistant":
        render_chat(context_from_result(result, atlas), result_id=key)


# ======================================================================
# MAIN UI
# ======================================================================
if active_view == "Prediction logs":
    st.subheader("Prediction History")
    _render_prediction_log()

elif active_view == "3D Reference":
    st.subheader("3D Anatomical Reference")
    analyses = st.session_state.get("analyses", {})
    valid_items = [(key, item) for key, item in analyses.items() if "error" not in item]

    if not valid_items:
        st.info("Upload and analyze an MRI in the Overview Dashboard first.")
    else:
        selected_key = st.session_state.get("active_analysis_key")
        valid_keys = [key for key, _ in valid_items]
        if selected_key not in valid_keys:
            selected_key = valid_keys[-1]
        selected_key = st.selectbox(
            "Select analyzed MRI",
            valid_keys,
            index=valid_keys.index(selected_key),
            format_func=lambda key: analyses[key]["name"],
            key="reference_image_selection",
        )
        st.session_state["active_analysis_key"] = selected_key
        item = analyses[selected_key]
        result = item["result"]
        specialist = result.get("specialist")
        st.caption(
            "Rotate and zoom the reference brain. Highlighted regions are approximate projections from a 2D Grad-CAM map, not patient-specific 3D anatomy."
        )
        try:
            brain_html = render_brain_html(
                item.get("atlas", []),
                str(result.get("gate_label", "Brain MRI")),
                str(specialist["label"] if specialist else "Gate model result"),
            )
            components.html(brain_html, height=640, scrolling=False)
        except Exception as exc:
            st.error(f"Could not render the 3D brain viewer: {exc}")

elif active_view == "Assistant":
    st.subheader("MRI Review Assistant")
    analyses = st.session_state.get("analyses", {})
    valid_items = [(key, item) for key, item in analyses.items() if "error" not in item]
    if not valid_items:
        st.info("Analyze an MRI in the Overview Dashboard before starting a result-specific conversation.")
    else:
        valid_keys = [key for key, _ in valid_items]
        selected_key = st.session_state.get("active_analysis_key")
        if selected_key not in valid_keys:
            selected_key = valid_keys[-1]
        selected_key = st.selectbox(
            "Assistant context",
            valid_keys,
            index=valid_keys.index(selected_key),
            format_func=lambda key: analyses[key]["name"],
            key="assistant_image_selection",
        )
        st.session_state["active_analysis_key"] = selected_key
        item = analyses[selected_key]
        render_chat(context_from_result(item["result"], item.get("atlas", [])), result_id=selected_key)

else:
    left_panel, right_panel = st.columns([1, 2.6], gap="medium")

    with left_panel:
        with st.container(border=True):
            st.markdown("#### Upload MRI Images")
            files = st.file_uploader(
                "Upload MRI images",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                help="Select one or more JPG or PNG MRI images.",
                key="mri_uploader",
            )

        cache = st.session_state.setdefault("analyses", {})
        if files:
            # Save the analyzed batch in session state so navigating to another
            # section does not blank the dashboard when Streamlit hides the uploader.
            keys = _analyze_files(files)
            st.session_state["dashboard_analysis_keys"] = keys
        else:
            saved_keys = st.session_state.get("dashboard_analysis_keys", [])
            # Filter keys in case a cache entry was removed for any reason.
            keys = [key for key in saved_keys if key in cache]
            if not keys and cache:
                keys = list(cache.keys())
                st.session_state["dashboard_analysis_keys"] = keys

        if keys:
            # Select from the images uploaded in this batch.
            current_key = st.session_state.get("active_analysis_key")
            if current_key not in keys:
                current_key = keys[0]
            chosen_key = st.selectbox(
                "Select image",
                keys,
                index=keys.index(current_key),
                format_func=lambda key: cache[key]["name"],
                key="dashboard_image_selection",
            )
            st.session_state["active_analysis_key"] = chosen_key
            item = cache[chosen_key]

            with st.container(border=True):
                if "error" in item:
                    st.error(f"Could not analyze {item['name']}: {item['error']}")
                else:
                    st.image(item["raw"], use_container_width=True)
                    st.caption(item["name"])
                    result = item["result"]
                    st.markdown("#### Prediction Status")
                    st.metric("Decision", result["status"].replace("_", " ").title())
                    st.caption(f"Gate routing threshold (model score 0–1): {GATE_THRESHOLD:.2f}")
        else:
            chosen_key = None
            st.info("Upload one or more MRI images to start analysis.")

    with right_panel:
        if keys and chosen_key is not None:
            item = cache[chosen_key]
            if "error" not in item:
                result = item["result"]
                shown = item["shown"]
                raw = item["raw"]
                specialist = result.get("specialist")
                final_score = specialist["conf"] if specialist else result["gate_conf"]

                st.subheader("Overview Dashboard")
                st.caption("Review model scores on a 0–1 scale, routing decisions, and Grad-CAM explanations. Scores are not accuracy percentages.")

                col_metrics, col_gradcam, col_summary = st.columns([1.1, 2, 1.4], gap="medium")

                with col_metrics:
                    with st.container(border=True):
                        st.markdown("#### Model Metrics")
                        st.metric("Core model score (0–1)", format_model_score(final_score))
                        st.metric("Gate model score (0–1)", format_model_score(result['gate_conf']))
                        st.metric("Decision", result["status"].replace("_", " ").title())

                with col_gradcam:
                    with st.container(border=True):
                        st.markdown("#### Grad-CAM")
                        image_col, heatmap_col = st.columns(2, gap="small")
                        with image_col:
                            st.image(raw, caption="Original MRI", use_container_width=True)
                        with heatmap_col:
                            heatmap = result.get("heatmap")
                            if heatmap is not None:
                                st.image(
                                    overlay_heatmap(shown, heatmap),
                                    caption="Heatmap Overlay",
                                    use_container_width=True,
                                )
                            else:
                                st.info("Heatmap unavailable.")

                with col_summary:
                    with st.container(border=True):
                        st.markdown("#### Prediction Summary")
                        st.write(f"**Gate:** {result['gate_label']} · model score (0–1): `{format_model_score(result['gate_conf'])}`")
                        if specialist:
                            st.write(f"**Specialist:** {specialist['label']} · model score (0–1): `{format_model_score(specialist['conf'])}`")
                        else:
                            st.info("The gate model did not route this scan to a specialist.")
                        if result.get("status") == "inconclusive":
                            st.warning("Routing was inconclusive at the configured gate threshold.")
                        elif specialist and specialist.get("low_conf"):
                            st.warning("The specialist score is below the configured confidence threshold.")
                        elif specialist and specialist.get("ambiguous"):
                            st.warning("The top two specialist scores are close; treat the result as uncertain.")

                    with st.container(border=True):
                        st.markdown("#### Important")
                        st.caption(
                            "For research and educational use only. Model scores and Grad-CAM maps do not replace professional medical interpretation."
                        )

                with st.container(border=True):
                    st.markdown("#### Model Scores (0–1 scale)")
                    st.caption("Scores are model outputs, not accuracy percentages or diagnostic certainty.")
                    score_col1, score_col2 = st.columns(2, gap="medium")
                    with score_col1:
                        st.markdown("**Gate model score (0–1)**")
                        render_probability_list(result.get("gate_probs", {}), bar_color="#3B82F6")
                    with score_col2:
                        st.markdown("**Disease specialist score (0–1)**")
                        if specialist:
                            render_probability_list(specialist.get("probs", {}), bar_color="#22C55E")
                        else:
                            st.info("Specialist scores are unavailable for this prediction.")

                # Keep the batch summary and CSV export available for multi-image uploads.
                successful_or_failed = [cache[key] for key in keys]
                if len(keys) > 1:
                    with st.expander(f"Batch results · {len(keys)} images", expanded=False):
                        batch_frame = pd.DataFrame([_summary_row(entry) for entry in successful_or_failed])
                        st.dataframe(batch_frame, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download batch results (CSV)",
                            batch_frame.to_csv(index=False).encode("utf-8"),
                            file_name="mri_predictions.csv",
                            mime="text/csv",
                            key="download_batch_csv",
                        )

st.divider()
st.caption(
    "Research and educational decision-support interface. Model outputs, scores, Grad-CAM, and reference anatomy are not a substitute for professional medical interpretation."
)
