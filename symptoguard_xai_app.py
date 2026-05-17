"""
SymptoGuard - XAI-Enhanced Disease Prediction System
Thesis Implementation: Symptom-Based Ensemble ML Framework with SHAP Explainability
Authors: Md. Abu Bakar Siddique, Ibnul Ishtiak Ishan, Saifullah Saif, Fysal Sheikh Sheiba
Institution: American International University-Bangladesh (AIUB)

HOW TO RUN:
    pip install streamlit pandas joblib scikit-learn shap matplotlib plotly
    streamlit run symptoguard_xai_app.py

FILE PATHS — update these to match your machine:
    MODEL_PATH  → your best_nb_model.pkl  (BernoulliNB, tuned alpha=0.1427)
    LE_PATH     → label_encoder.pkl
    DATA_PATH   → 100_Disease.csv

WHY BernoulliNB FOR SHAP (not the voting ensemble)?
    SHAP's LinearExplainer works directly on log-linear models like BernoulliNB.
    Running SHAP on a VotingClassifier (3 wrapped models) requires KernelExplainer
    which is extremely slow. Since BernoulliNB is your BEST single model (89.76%),
    using it for both prediction AND explanation is the correct thesis decision.
    You explain your best model — that is academically clean and honest.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG — UPDATE THESE PATHS
# ─────────────────────────────────────────────
# Paths — works on both local Windows and Streamlit Cloud
from pathlib import Path
BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_nb_model.pkl"
LE_PATH    = BASE_DIR / "label_encoder.pkl"
DATA_PATH  = BASE_DIR / "100_Disease.csv"

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SymptoGuard — XAI Disease Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  (clinical, clean, thesis-ready)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main { background-color: #f8fafc; }

    .hero-box {
        background: linear-gradient(135deg, #0f4c81 0%, #1a6fbf 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero-box h1 { font-size: 2rem; font-weight: 600; margin: 0; }
    .hero-box p  { opacity: 0.85; margin: 0.4rem 0 0; font-size: 0.95rem; }

    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .metric-card .val  { font-size: 1.8rem; font-weight: 600; color: #0f4c81; }
    .metric-card .lbl  { font-size: 0.8rem; color: #64748b; margin-top: 2px; }

    .result-box {
        background: white;
        border-left: 5px solid #0f4c81;
        border-radius: 12px;
        padding: 1.4rem 1.8rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }
    .result-box h3 { margin: 0 0 0.3rem; color: #0f4c81; font-size: 1.1rem; }
    .result-box .disease { font-size: 1.6rem; font-weight: 600; color: #1e293b; }
    .result-box .conf   { font-size: 0.9rem; color: #475569; margin-top: 4px; }

    .xai-section {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .xai-section h4 { color: #0f4c81; margin-bottom: 0.5rem; }

    .disclaimer {
        background: #fef9c3;
        border: 1px solid #fde047;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        font-size: 0.85rem;
        color: #713f12;
        margin-top: 1rem;
    }

    .tag {
        display: inline-block;
        background: #dbeafe;
        color: #1e40af;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.78rem;
        margin: 2px;
        font-family: 'DM Mono', monospace;
    }

    .stButton > button {
        background: #0f4c81;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 500;
        font-size: 1rem;
        width: 100%;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #1a6fbf; }

    div[data-testid="stSidebar"] { background: #f1f5f9; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD RESOURCES  (cached — loads only once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model and data…")
def load_resources():
    model    = joblib.load(MODEL_PATH)
    le       = joblib.load(LE_PATH)
    df_raw   = pd.read_csv(DATA_PATH)
    df_raw.columns = df_raw.columns.str.replace(r'[^A-Za-z0-9_]+', '_', regex=True)
    zero_var = [c for c in df_raw.columns if df_raw[c].nunique() == 1]
    df_raw.drop(columns=zero_var, inplace=True)
    symptoms = [c for c in df_raw.columns if c != "diseases"]
    # Background data for SHAP: use a small representative sample (200 rows)
    X_bg = df_raw[symptoms].sample(n=200, random_state=42).values
    return model, le, symptoms, X_bg

model, le, symptoms, X_background = load_resources()


# ─────────────────────────────────────────────
#  SHAP EXPLAINER  (cached separately — expensive to init)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Initialising SHAP explainer…")
def get_explainer(_model, _X_background):
    """
    BernoulliNB is not directly callable by shap.Explainer.
    We wrap predict_proba and use shap.KernelExplainer on a tiny
    background sample (50 rows) to keep it fast.
    PermutationExplainer is the cleanest fallback for sklearn models.
    """
    # PermutationExplainer works with any sklearn model via predict_proba
    explainer = shap.PermutationExplainer(
        _model.predict_proba,
        _X_background[:50],   # small background = fast startup
        max_evals=2 * _X_background.shape[1] + 1
    )
    return explainer

explainer = get_explainer(model, X_background)


# ─────────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <h1>🩺 SymptoGuard</h1>
    <p>Symptom-Based Disease Prediction with Explainable AI (SHAP) &nbsp;|&nbsp;
       100 Diseases &nbsp;|&nbsp; 89.76% Accuracy &nbsp;|&nbsp;
       AIUB CSE Thesis — 2025</p>
</div>
""", unsafe_allow_html=True)

# Stats row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="metric-card"><div class="val">89.76%</div><div class="lbl">Model Accuracy</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="metric-card"><div class="val">100</div><div class="lbl">Disease Classes</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-card"><div class="val">227</div><div class="lbl">Binary Symptoms</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="metric-card"><div class="val">101,903</div><div class="lbl">Training Records</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR — symptom selector
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔎 Symptom Selection")
    st.markdown("Search and select all symptoms the patient is experiencing.")

    # Readable display names (replace _ with space, title case)
    symptom_display = {s: s.replace("_", " ").title() for s in symptoms}
    display_to_raw  = {v: k for k, v in symptom_display.items()}
    display_names   = sorted(symptom_display.values())

    selected_display = st.multiselect(
        "Select symptoms",
        options=display_names,
        placeholder="Type to search symptoms…"
    )
    selected = [display_to_raw[d] for d in selected_display]

    st.markdown(f"**{len(selected)} symptom(s) selected**")

    if selected:
        tags_html = "".join([f'<span class="tag">{s.replace("_"," ")}</span>' for s in selected])
        st.markdown(tags_html, unsafe_allow_html=True)

    st.markdown("---")
    top_n = st.slider("Top N diseases to show", min_value=3, max_value=10, value=5)
    show_xai = st.checkbox("Show SHAP Explanation", value=True)
    st.markdown("---")
    predict_btn = st.button("🔍 Analyse & Predict", type="primary", use_container_width=True)
    st.markdown("---")
    st.caption("Model: Tuned Bernoulli Naïve Bayes (α=0.1427)\nFramework: SymptoStack\nThesis by Ishan et al., AIUB 2025")


# ─────────────────────────────────────────────
#  MAIN — PREDICTION + XAI
# ─────────────────────────────────────────────
col_main, col_xai = st.columns([1, 1], gap="large")

with col_main:
    st.markdown("#### 🏥 Prediction Results")

    if predict_btn:
        if not selected:
            st.error("Please select at least one symptom from the sidebar.")
        else:
            # ── Build input vector ──
            input_vec = np.zeros(len(symptoms))
            for s in selected:
                if s in symptoms:
                    input_vec[symptoms.index(s)] = 1
            input_array = input_vec.reshape(1, -1)

            # ── Predict ──
            proba    = model.predict_proba(input_array)[0]
            top_idx  = np.argsort(proba)[::-1][:top_n]
            top_diseases = [(le.classes_[i], proba[i]) for i in top_idx]

            # ── Top prediction ──
            best_disease, best_conf = top_diseases[0]
            st.markdown(f"""
            <div class="result-box">
                <h3>Primary Prediction</h3>
                <div class="disease">{best_disease.replace("_", " ").title()}</div>
                <div class="conf">Confidence: <strong>{best_conf*100:.1f}%</strong></div>
            </div>
            """, unsafe_allow_html=True)

            # ── Differential diagnosis bar chart ──
            st.markdown("**Differential Diagnosis (Top {})** ".format(top_n))
            fig, ax = plt.subplots(figsize=(6, top_n * 0.55 + 0.5))
            disease_names = [d.replace("_", " ").title() for d, _ in top_diseases]
            confs         = [c * 100 for _, c in top_diseases]
            colors        = ["#0f4c81" if i == 0 else "#93c5fd" for i in range(len(confs))]
            bars = ax.barh(disease_names[::-1], confs[::-1], color=colors[::-1], height=0.6)
            ax.set_xlabel("Probability (%)", fontsize=9)
            ax.set_xlim(0, max(confs) * 1.25)
            for bar, val in zip(bars, confs[::-1]):
                ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                        f"{val:.1f}%", va="center", ha="left", fontsize=8.5)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(axis="y", labelsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # ── Disclaimer ──
            st.markdown("""
            <div class="disclaimer">
                ⚠️ <strong>Medical Disclaimer:</strong> This tool is an AI-assisted research prototype
                developed as part of an academic thesis. It is <u>not a substitute</u> for professional
                medical diagnosis. Always consult a qualified physician in Bangladesh for proper
                diagnosis and treatment.
            </div>
            """, unsafe_allow_html=True)

            # ── Store for XAI column ──
            st.session_state["input_array"]   = input_array
            st.session_state["best_disease"]  = best_disease
            st.session_state["selected"]      = selected
            st.session_state["predicted"]     = True

    elif "predicted" not in st.session_state:
        st.info("👈 Select symptoms from the sidebar, then click **Analyse Symptoms & Predict**.")


# ─────────────────────────────────────────────
#  XAI COLUMN — SHAP EXPLANATION
# ─────────────────────────────────────────────
with col_xai:
    st.markdown("#### 🧠 Explainable AI — Why This Prediction?")

    if show_xai and st.session_state.get("predicted"):
        input_array  = st.session_state["input_array"]
        best_disease = st.session_state["best_disease"]
        sel_symptoms = st.session_state["selected"]

        with st.spinner("Computing SHAP values… (~10–20 seconds)"):
            try:
                # ── Compute SHAP values ──
                shap_vals = explainer(input_array)

                # Get class index for predicted disease
                class_idx = list(le.classes_).index(best_disease)

                # Handle shape: (1, n_features, n_classes) or (n_features, n_classes)
                raw = shap_vals.values
                if raw.ndim == 3:
                    sv = raw[0, :, class_idx]
                elif raw.ndim == 2:
                    sv = raw[:, class_idx]
                else:
                    sv = raw

                # ── Keep only ACTIVE symptoms (input=1) + top negatives ──
                active_mask    = input_array[0] == 1
                active_indices = np.where(active_mask)[0]

                # Among active symptoms, sort by |SHAP| descending
                active_shap = [(symptoms[i], sv[i]) for i in active_indices]
                active_shap.sort(key=lambda x: abs(x[1]), reverse=True)
                top_active = active_shap[:15]  # max 15 for readability

                if not top_active:
                    st.warning("No active symptoms found for SHAP explanation.")
                else:
                    names  = [x[0].replace("_", " ").title() for x in top_active]
                    values = [x[1] for x in top_active]

                    # ── Waterfall-style bar chart ──
                    fig2, ax2 = plt.subplots(figsize=(6, len(names) * 0.52 + 1.2))
                    bar_colors = ["#16a34a" if v > 0 else "#dc2626" for v in values]
                    y_pos = range(len(names))
                    ax2.barh(list(y_pos), values[::-1] if False else values,
                             color=bar_colors, height=0.6)

                    # Reorder for waterfall look (largest at top)
                    bars2 = ax2.barh(
                        [n for n in names[::-1]],
                        [v for v in values[::-1]],
                        color=[c for c in bar_colors[::-1]],
                        height=0.6
                    )
                    ax2.clear()
                    paired = sorted(zip(names, values, bar_colors), key=lambda x: x[1])
                    p_names, p_values, p_colors = zip(*paired)
                    ax2.barh(p_names, p_values, color=p_colors, height=0.6)
                    ax2.axvline(0, color="#334155", linewidth=0.8, linestyle="--")
                    ax2.set_xlabel("SHAP Value (impact on prediction)", fontsize=9)
                    ax2.set_title(
                        f"Symptom Contributions → {best_disease.replace('_',' ').title()}",
                        fontsize=9.5, fontweight="bold", pad=10
                    )
                    ax2.spines[["top","right"]].set_visible(False)
                    ax2.tick_params(axis="y", labelsize=8)

                    # Value labels
                    for bar, val in zip(ax2.patches, p_values):
                        xpos = bar.get_width()
                        ax2.text(
                            xpos + (0.001 if xpos >= 0 else -0.001),
                            bar.get_y() + bar.get_height()/2,
                            f"{val:+.3f}",
                            va="center",
                            ha="left" if xpos >= 0 else "right",
                            fontsize=7.5
                        )

                    fig2.tight_layout()

                    st.markdown('<div class="xai-section">', unsafe_allow_html=True)
                    st.pyplot(fig2)
                    plt.close(fig2)

                    # ── Legend explanation ──
                    st.markdown("""
                    <small>
                    🟢 <strong>Green bars</strong>: symptom pushed prediction <em>toward</em> this disease<br>
                    🔴 <strong>Red bars</strong>: symptom pushed prediction <em>away</em> from this disease<br>
                    Bar length = strength of influence
                    </small>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                    # ── Key symptom insight (thesis-ready text output) ──
                    top_driver = max(zip(names, values), key=lambda x: x[1])
                    st.markdown(f"""
                    **Key Insight:** The symptom most responsible for predicting
                    **{best_disease.replace('_',' ').title()}** is
                    **{top_driver[0]}** (SHAP = {top_driver[1]:+.3f}).
                    """)

            except Exception as e:
                st.error(f"SHAP computation error: {e}")
                st.info("""
                **Troubleshooting:**
                - Ensure `best_nb_model.pkl` is BernoulliNB (not VotingClassifier)
                - Run: `pip install shap --upgrade`
                - If memory error, reduce background sample size in `load_resources()`
                """)

    elif not show_xai:
        st.info("Enable **Show SHAP Explanation** in the sidebar to see XAI output.")
    else:
        st.info("Run a prediction first to see the SHAP explanation here.")


# ─────────────────────────────────────────────
#  GLOBAL XAI SECTION (below main columns)
# ─────────────────────────────────────────────
if st.session_state.get("predicted") and show_xai:
    st.markdown("---")
    with st.expander("📊 Global Feature Importance (Top 20 Most Influential Symptoms Across All Diseases)", expanded=False):
        st.markdown("""
        This chart shows which symptoms have the **highest average impact** across all disease predictions
        in the background dataset — giving a system-level view of the model's behaviour.
        *(Based on 200-record background sample for performance.)*
        """)
        with st.spinner("Computing global SHAP importance…"):
            try:
                shap_bg = explainer(X_background[:30])  # small = fast
                # Handle shape differences
                raw_bg = shap_bg.values
                if raw_bg.ndim == 3:
                    mean_abs_shap = np.abs(raw_bg).mean(axis=(0, 2))
                elif raw_bg.ndim == 2:
                    mean_abs_shap = np.abs(raw_bg).mean(axis=0)
                else:
                    mean_abs_shap = np.abs(raw_bg)
                top20_idx = np.argsort(mean_abs_shap)[::-1][:20]
                top20_names  = [symptoms[i].replace("_", " ").title() for i in top20_idx]
                top20_values = mean_abs_shap[top20_idx]

                fig3, ax3 = plt.subplots(figsize=(8, 5))
                ax3.barh(top20_names[::-1], top20_values[::-1], color="#0f4c81", height=0.6)
                ax3.set_xlabel("Mean |SHAP Value| (global importance)", fontsize=9)
                ax3.set_title("Global Symptom Importance — SymptoGuard Framework", fontsize=10, fontweight="bold")
                ax3.spines[["top","right","left"]].set_visible(False)
                ax3.tick_params(axis="y", labelsize=8)
                fig3.tight_layout()
                st.pyplot(fig3)
                plt.close(fig3)
                st.caption("These are the symptoms that most reliably distinguish between diseases in the model.")
            except Exception as e:
                st.error(f"Global SHAP error: {e}")


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:0.82rem; padding: 1rem 0;">
    SymptoGuard · Symptom-Based Ensemble ML Framework · AIUB CSE Thesis 2025<br>
    Md. Abu Bakar Siddique · Ibnul Ishtiak Ishan · Saifullah Saif · Fysal Sheikh Sheiba<br>
    <em>Model: Tuned Bernoulli Naïve Bayes (α=0.1427) · 89.76% Accuracy · 100 Diseases · 101,903 Records</em>
</div>
""", unsafe_allow_html=True)
