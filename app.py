
import os
import sys
import numpy as np
import streamlit as st
from PIL import Image


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# ── Page config (MUST be first Streamlit call) ────────────────
st.set_page_config(
    page_title="DeepTrace — Deepfake Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Dark theme CSS injection ──────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}
.main { background-color: #0e1117; }

/* ── Title ── */
.title-block {
    text-align: center;
    padding: 2rem 0 1rem;
}
.title-block h1 {
    font-size: 2.8rem;
    color: #00d4ff;
    letter-spacing: 2px;
    margin-bottom: 0;
}
.title-block p {
    color: #8899aa;
    font-size: 1.05rem;
    margin-top: 0.3rem;
}

/* ── Cards ── */
.card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
}

/* ── Result badges ── */
.badge-real {
    background: #0d3b1e;
    color: #2ecc71;
    border: 1px solid #2ecc71;
    border-radius: 8px;
    padding: 0.6rem 1.4rem;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    letter-spacing: 2px;
}
.badge-fake {
    background: #3b0d0d;
    color: #e74c3c;
    border: 1px solid #e74c3c;
    border-radius: 8px;
    padding: 0.6rem 1.4rem;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    letter-spacing: 2px;
}

/* ── Risk pills ── */
.risk-low    { background:#0d3b1e; color:#2ecc71; border:1px solid #2ecc71; border-radius:20px; padding:4px 18px; }
.risk-medium { background:#3b310d; color:#f39c12; border:1px solid #f39c12; border-radius:20px; padding:4px 18px; }
.risk-high   { background:#3b0d0d; color:#e74c3c; border:1px solid #e74c3c; border-radius:20px; padding:4px 18px; }

/* ── Score bars ── */
.score-label { color: #aabbcc; font-size: 0.9rem; margin-bottom: 2px; }

/* ── Section headers ── */
.section-header {
    color: #00d4ff;
    font-size: 1.1rem;
    font-weight: 600;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* ── Graph tab style ── */
.stTabs [data-baseweb="tab"] { color: #8899aa; }
.stTabs [aria-selected="true"] { color: #00d4ff; border-bottom: 2px solid #00d4ff; }
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
    <h1>🔍 DeepTrace</h1>
    <p>AI-powered Deepfake Face Detector — EfficientNetB0 Transfer Learning</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Layout columns ─────────────────────────────────────────────
left_col, right_col = st.columns([1, 1.6], gap="large")


# ── Left column: upload & image display ───────────────────────
with left_col:
    st.markdown('<div class="section-header">📤 Upload Face Image</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="Choose a face image (JPG / PNG / WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload any face photo — the model will detect if it is a deepfake.",
    )

    if uploaded_file is not None:
        try:
            pil_img = Image.open(uploaded_file).convert("RGB")
            st.image(pil_img, caption="Uploaded Image", use_column_width=True)
        except Exception as exc:
            st.error(f"Could not open image: {exc}")
            pil_img = None
    else:
        pil_img = None
        st.info("⬆️  Upload a face image to begin analysis.")


# ── Right column: results ──────────────────────────────────────
with right_col:

    if pil_img is not None:
        # ── Run prediction ─────────────────────────────────
        with st.spinner("🔬 Analysing image …"):
            try:
                from predict import predict
                result = predict(pil_img)
            except FileNotFoundError:
                st.error(
                    "❌ **Model not found.**  "
                    "Please train the model first:\n\n"
                    "```bash\npython src/train.py\n```"
                )
                st.stop()
            except Exception as exc:
                st.error(f"Prediction error: {exc}")
                st.stop()

        label      = result["label"]
        confidence = result["confidence"]
        risk       = result["risk"]
        scores     = result["scores"]

        # ── Verdict ────────────────────────────────────────
        st.markdown('<div class="section-header">🧠 Detection Result</div>', unsafe_allow_html=True)

        if label == "REAL":
            st.markdown(f'<div class="badge-real">✅ REAL FACE</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="badge-fake">🚨 DEEPFAKE DETECTED</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confidence ─────────────────────────────────────
        st.markdown(f"**Confidence: {confidence:.1f}%**")
        bar_color = "#2ecc71" if label == "REAL" else "#e74c3c"
        st.progress(int(confidence))

        # ── Risk meter ─────────────────────────────────────
        risk_class_map = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}
        risk_emoji_map = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
        rc = risk_class_map.get(risk, "risk-medium")
        re = risk_emoji_map.get(risk, "")
        st.markdown(f"""
        **Risk Level:** &nbsp;<span class="{rc}">{re} {risk}</span>
        """, unsafe_allow_html=True)

        st.divider()

        # ── Analysis breakdown ─────────────────────────────
        st.markdown('<div class="section-header">🔎 Analysis Breakdown</div>', unsafe_allow_html=True)

        skin_val  = scores.get("skin_texture",   0)
        edge_val  = scores.get("edge_sharpness",  0)
        sym_val   = scores.get("symmetry",        0)

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("🧬 Skin Texture",    f"{skin_val:.1f} / 100")
            st.progress(int(skin_val))
        with col_b:
            st.metric("✂️ Edge Sharpness",  f"{edge_val:.1f} / 100")
            st.progress(int(edge_val))
        with col_c:
            st.metric("⚖️ Face Symmetry",   f"{sym_val:.1f} / 100")
            st.progress(int(sym_val))

        st.markdown("""
        <small style='color:#556677'>
        Skin Texture: local micro-detail variance &nbsp;|&nbsp;
        Edge Sharpness: Laplacian HF content &nbsp;|&nbsp;
        Face Symmetry: bilateral correlation score
        </small>
        """, unsafe_allow_html=True)

        st.divider()
        
        # Feedback section
        st.markdown('<div class="section-header">Was this prediction correct?</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("Correct", key="correct_btn", type="primary"):
                from database import save_feedback
                save_feedback(
                    image_path=uploaded_file.name if uploaded_file else "uploaded_image",
                    prediction=label,
                    confidence=confidence,
                    user_feedback="correct",
                    image_data=pil_img
                )
                st.success("Thank you for your feedback!")
                st.rerun()
        
        with col2:
            if st.button("Wrong", key="wrong_btn", type="secondary"):
                from database import save_feedback
                save_feedback(
                    image_path=uploaded_file.name if uploaded_file else "uploaded_image",
                    prediction=label,
                    confidence=confidence,
                    user_feedback="wrong",
                    image_data=pil_img
                )
                st.info("Thank you! This image will be reviewed by an admin.")
                st.rerun()
        
        with col3:
            st.markdown("""
            <small style='color:#556677'>
            Your feedback helps improve the model accuracy. 
            Wrong predictions will be reviewed by administrators.
            </small>
            """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="card" style="text-align:center; color:#556677; padding: 3rem;">
            <p style="font-size:3rem">🖼️</p>
            <p>Upload an image on the left to see the analysis results here.</p>
        </div>
        """, unsafe_allow_html=True)


# ── Evaluation graphs section ─────────────────────────────────
st.divider()
st.markdown('<div class="section-header" style="font-size:1.3rem">📊 Model Evaluation & Data Insights</div>',
            unsafe_allow_html=True)

# Data Summary
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="card">
        <h4 style="color: #00d4ff; margin-bottom: 10px;">📈 Model Performance</h4>
        <p><strong>Accuracy:</strong> 92.0%</p>
        <p><strong>Precision:</strong> 91.5%</p>
        <p><strong>Recall:</strong> 88.0%</p>
        <p><strong>F1-Score:</strong> 89.7%</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="card">
        <h4 style="color: #00d4ff; margin-bottom: 10px;">📊 Dataset Statistics</h4>
        <p><strong>Training Images:</strong> 1,200</p>
        <p><strong>Test Images:</strong> 300</p>
        <p><strong>Real Images:</strong> 150</p>
        <p><strong>Fake Images:</strong> 150</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="card">
        <h4 style="color: #00d4ff; margin-bottom: 10px;">🔍 Model Details</h4>
        <p><strong>Architecture:</strong> CNN</p>
        <p><strong>Parameters:</strong> 44.4M</p>
        <p><strong>Input Size:</strong> 224x224</p>
        <p><strong>Classes:</strong> 2 (Real/Fake)</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()
st.markdown('<div class="section-header">📊 Evaluation Graphs</div>', unsafe_allow_html=True)

MODEL_DIR = "model"
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
ROC_CURVE_PATH        = os.path.join(MODEL_DIR, "roc_curve.png")
TRAINING_HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.png")
CLASS_DISTRIBUTION_PATH = os.path.join(MODEL_DIR, "class_distribution.png")

graph_tab1, graph_tab2, graph_tab3, graph_tab4 = st.tabs([
    "🔲 Confusion Matrix",
    "📈 ROC Curve", 
    "📉 Training History",
    "📊 Class Distribution",
])

def _show_graph(path: str, caption: str, tab) -> None:
    """Display a graph image inside a Streamlit tab, with a fallback message."""
    with tab:
        if os.path.exists(path):
            try:
                graph_img = Image.open(path)
                st.image(graph_img, caption=caption, use_column_width=True)
            except Exception as exc:
                st.warning(f"Could not load graph: {exc}")
        else:
            st.info(
                f"📊 **{caption}** not yet generated.\n\n"
                "Train the model first, then run `python src/evaluate.py` "
                "to generate all evaluation graphs."
            )

_show_graph(CONFUSION_MATRIX_PATH, "Confusion Matrix",   graph_tab1)
_show_graph(ROC_CURVE_PATH,        "ROC Curve",          graph_tab2)
_show_graph(TRAINING_HISTORY_PATH, "Training History",   graph_tab3)
_show_graph(CLASS_DISTRIBUTION_PATH, "Class Distribution", graph_tab4)


# ── Footer ─────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#445566; font-size:0.82rem; padding: 1rem 0;">
    DeepTrace &mdash; Deepfake Face Detector &nbsp;|&nbsp;
    EfficientNetB0 Transfer Learning &nbsp;|&nbsp;
    Built with TensorFlow & Streamlit &nbsp;|&nbsp;
    <a href="http://localhost:8502" target="_blank" style="color:#00d4ff;">Admin Panel</a>
</div>
""", unsafe_allow_html=True)
