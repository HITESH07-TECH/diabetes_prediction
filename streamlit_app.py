"""
Diabetes Risk Predictor — Streamlit app
Research prototype. Not for clinical use.
"""

import contextlib
import io
import os
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
UTILS_PATH  = os.path.join(BASE, "utils")
MODEL_PATH  = os.path.join(BASE, "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE, "data",   "scaler.pkl")
TRAIN_PATH  = os.path.join(BASE, "data",   "train_data.csv")

sys.path.insert(0, UTILS_PATH)
from data_utils import engineer_features, preprocess_features  # noqa: E402

FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    "Glucose_BMI", "Age_Risk", "Insulin_Glucose_Ratio",
]

# ── Load artifacts (cached across reruns) ──────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    model     = joblib.load(MODEL_PATH)
    scaler    = joblib.load(SCALER_PATH)
    explainer = shap.TreeExplainer(model)
    train_bg  = pd.read_csv(TRAIN_PATH)[FEATURE_COLS].values
    return model, scaler, explainer, train_bg


def risk_tier(prob: float):
    """Return (label, bg_hex, border_hex, text_hex) for a probability."""
    if prob < 0.30:
        return "Low Risk",      "#d4edda", "#28a745", "#155724"
    elif prob < 0.60:
        return "Moderate Risk", "#fff3cd", "#ffc107", "#856404"
    else:
        return "High Risk",     "#f8d7da", "#dc3545", "#721c24"


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
)

st.markdown("""<style>
/* Section subheaders — steel blue, readable on both themes */
[data-testid="stSidebar"] h3 {
    margin-top: 1.2rem;
    margin-bottom: 0.25rem;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #4a90c4 !important;
}

/* Metric values */
[data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 700 !important; }
</style>""", unsafe_allow_html=True)

# ── App header ─────────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Risk Predictor")
st.markdown(
    "Enter patient measurements in the sidebar, then click **Run Prediction**. "
    "The model is a **Random Forest** classifier trained on the Pima Indians Diabetes "
    "Database (768 records, 87.9% validation accuracy)."
)
st.caption("⚠️ Research prototype — not intended for clinical diagnosis.")
st.divider()

# ── Sidebar inputs ─────────────────────────────────────────────────────────────
st.sidebar.header("Patient Measurements")

st.sidebar.subheader("Demographics")
pregnancies = st.sidebar.number_input(
    "Pregnancies",
    min_value=0, max_value=20, value=3, step=1,
    help="Number of times pregnant. Typical range: 0–10.",
)
age = st.sidebar.number_input(
    "Age (years)",
    min_value=1, max_value=120, value=33, step=1,
    help="Patient age. Dataset range: 21–81 years.",
)

st.sidebar.subheader("Blood Markers")
glucose = st.sidebar.number_input(
    "Glucose (mg/dL)",
    min_value=0, max_value=300, value=120, step=1,
    help="Plasma glucose (2-hr OGTT). Normal fasting: 70–99 mg/dL. Pre-diabetic: 100–125 mg/dL.",
)
bp = st.sidebar.number_input(
    "Blood Pressure (mm Hg)",
    min_value=0, max_value=200, value=70, step=1,
    help="Diastolic BP. Normal: 60–80 mm Hg. Elevated: 80–89 mm Hg.",
)
insulin = st.sidebar.number_input(
    "Insulin (µU/mL)",
    min_value=0, max_value=900, value=80, step=1,
    help="2-hour serum insulin. Normal fasting: 2–25 µU/mL. Post-load: up to 200 µU/mL.",
)

st.sidebar.subheader("Physical Measurements")
skin = st.sidebar.number_input(
    "Skin Thickness (mm)",
    min_value=0, max_value=100, value=23, step=1,
    help="Triceps skinfold thickness. Typical range: 10–50 mm.",
)
bmi = st.sidebar.number_input(
    "BMI (kg/m²)",
    min_value=0.0, max_value=70.0, value=32.0, step=0.1, format="%.1f",
    help="Body mass index. Underweight <18.5 | Normal 18.5–24.9 | Overweight 25–29.9 | Obese ≥30.",
)
dpf = st.sidebar.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0, max_value=2.5, value=0.47, step=0.01, format="%.2f",
    help="Genetic predisposition score. Range: 0.08–2.42. Higher = stronger family history risk.",
)

st.sidebar.divider()
run_prediction = st.sidebar.button("Run Prediction", type="primary", width="stretch")

# ── Landing content (shown before first prediction) ───────────────────────────
if not run_prediction:
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.subheader("How it works")
        st.markdown("""
1. **Enter measurements** in the sidebar (defaults are population medians).
2. Click **Run Prediction** to score the patient.
3. The app returns a risk tier, probability, and feature-level explanations via **SHAP** and **LIME**.

The model uses **3 engineered features** on top of the 8 raw inputs:
- `Glucose_BMI` — interaction term
- `Age_Risk` — age-weighted risk score
- `Insulin_Glucose_Ratio` — metabolic ratio
""")

    with col_right:
        st.subheader("Feature reference ranges")
        ref = pd.DataFrame([
            {"Feature": "Glucose",                    "Normal / Low Risk": "70 – 99 mg/dL (fasting)",  "High Risk / Abnormal": "≥ 126 mg/dL (fasting)"},
            {"Feature": "BMI",                        "Normal / Low Risk": "18.5 – 24.9",              "High Risk / Abnormal": "≥ 30 (obese)"},
            {"Feature": "Blood Pressure",             "Normal / Low Risk": "60 – 80 mm Hg",            "High Risk / Abnormal": "≥ 90 mm Hg"},
            {"Feature": "Insulin",                    "Normal / Low Risk": "2 – 25 µU/mL (fasting)",   "High Risk / Abnormal": "> 200 µU/mL"},
            {"Feature": "Age",                        "Normal / Low Risk": "< 35 years",               "High Risk / Abnormal": "≥ 45 years"},
            {"Feature": "Diabetes Pedigree Function", "Normal / Low Risk": "< 0.5",                    "High Risk / Abnormal": "≥ 1.0"},
        ])
        st.dataframe(ref, width="stretch", hide_index=True)

    st.divider()
    st.info(
        "**Tip:** Glucose and BMI are the strongest predictors in this model. "
        "Try values like Glucose = 150, BMI = 35 to see a high-risk prediction.",
        icon="💡",
    )

# ── Predict ────────────────────────────────────────────────────────────────────
if run_prediction:

    model, scaler, explainer, train_bg = load_artifacts()

    # Step 1 — build raw 8-feature DataFrame
    raw = pd.DataFrame([{
        "Pregnancies":              pregnancies,
        "Glucose":                  glucose,
        "BloodPressure":            bp,
        "SkinThickness":            skin,
        "Insulin":                  insulin,
        "BMI":                      bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age":                      age,
    }])

    # Step 2 — engineer features (→ 11 features)
    with contextlib.redirect_stdout(io.StringIO()):
        engineered = engineer_features(raw)
    X = engineered[FEATURE_COLS]

    # Step 3 — scale using saved scaler (no refit)
    with contextlib.redirect_stdout(io.StringIO()):
        X_scaled, _ = preprocess_features(X, scaler=scaler, fit_scaler=False)
    if not isinstance(X_scaled, pd.DataFrame):
        X_scaled = pd.DataFrame(X_scaled, columns=FEATURE_COLS)

    # Step 4 — predict
    pred       = model.predict(X_scaled)[0]
    prob_array = model.predict_proba(X_scaled)[0]
    prob_pos   = float(prob_array[1])

    # ── Result card ───────────────────────────────────────────────────────────
    st.subheader("Prediction")
    tier_label, bg_color, border_color, text_color = risk_tier(prob_pos)

    st.markdown(f"""
<div style="background-color:{bg_color};border-left:6px solid {border_color};
border-radius:8px;padding:20px 24px;margin-bottom:16px;">
  <h2 style="margin:0 0 6px 0;color:{text_color};">{tier_label}</h2>
  <p style="margin:0;font-size:15px;color:{text_color};">
    Model predicts a <strong>{prob_pos:.1%}</strong> probability of diabetes.
    Research prototype — consult a clinician for medical decisions.
  </p>
</div>""", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Diabetes Probability", f"{prob_pos:.1%}")
    with m2:
        st.metric("Risk Level", tier_label)
    with m3:
        confidence = abs(prob_pos - 0.5) * 2
        st.metric(
            "Model Confidence", f"{confidence:.0%}",
            help="Distance from 50/50 uncertainty. 100% = very certain; 0% = coin flip.",
        )

    st.divider()

    # ── Explanations (SHAP + LIME tabs) ───────────────────────────────────────
    st.subheader("Feature Explanations")
    tab_shap, tab_lime = st.tabs(["🔵 SHAP", "🟠 LIME"])

    # ── SHAP ──────────────────────────────────────────────────────────────────
    with tab_shap:
        st.caption(
            "Red bars push the prediction **toward** diabetes; "
            "blue bars push **away** from diabetes. "
            "The base value is the model's average prediction across the training set."
        )

        shap_values = explainer.shap_values(X_scaled)

        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        base_val = (
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else float(explainer.expected_value)
        )

        explanation = shap.Explanation(
            values        = sv,
            base_values   = base_val,
            data          = X_scaled.iloc[0].values,
            feature_names = FEATURE_COLS,
        )

        shap.plots.waterfall(explanation, show=False)
        fig_shap = plt.gcf()
        fig_shap.set_size_inches(9, 6)
        plt.tight_layout()
        st.pyplot(fig_shap, width="stretch")
        plt.close(fig_shap)

        shap_df = pd.DataFrame({
            "Feature":    FEATURE_COLS,
            "SHAP Value": sv,
        }).sort_values("SHAP Value", key=abs, ascending=False)
        shap_df["Direction"] = shap_df["SHAP Value"].apply(
            lambda w: "↑ increases risk" if w > 0 else "↓ decreases risk"
        )
        shap_df["SHAP Value"] = shap_df["SHAP Value"].map("{:+.4f}".format)
        st.dataframe(shap_df, width="stretch", hide_index=True)

    # ── LIME ──────────────────────────────────────────────────────────────────
    with tab_lime:
        if not LIME_AVAILABLE:
            st.warning("LIME not installed. Run: `pip install lime`")
        else:
            st.caption(
                "LIME fits a local linear model around this patient to explain the prediction. "
                "Positive weights (orange) increase diabetes risk; negative weights (blue) decrease it."
            )

            lime_explainer = LimeTabularExplainer(
                training_data=train_bg,
                feature_names=FEATURE_COLS,
                class_names=["Non-Diabetic", "Diabetic"],
                mode="classification",
                discretize_continuous=True,
                random_state=42,
            )

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                lime_exp = lime_explainer.explain_instance(
                    data_row=X_scaled.iloc[0].values,
                    predict_fn=model.predict_proba,
                    num_features=len(FEATURE_COLS),
                )

            fig_lime = lime_exp.as_pyplot_figure()
            fig_lime.set_size_inches(9, 6)
            fig_lime.suptitle("LIME — Local Feature Contributions", fontsize=13)
            plt.tight_layout()
            st.pyplot(fig_lime, width="stretch")
            plt.close(fig_lime)

            lime_df = pd.DataFrame(lime_exp.as_list(), columns=["Feature Rule", "Weight"])
            lime_df["Direction"] = lime_df["Weight"].apply(
                lambda w: "↑ increases risk" if w > 0 else "↓ decreases risk"
            )
            lime_df["Weight"] = lime_df["Weight"].map("{:+.4f}".format)
            st.dataframe(lime_df, width="stretch", hide_index=True)

    # ── Engineered feature peek ────────────────────────────────────────────────
    with st.expander("Engineered features (added before scaling)"):
        eng_cols = ["Glucose_BMI", "Age_Risk", "Insulin_Glucose_Ratio"]
        eng_display = engineered[eng_cols].T.rename(columns={0: "Value"})
        eng_display["Value"] = eng_display["Value"].apply(lambda v: f"{v:.4g}")
        st.table(eng_display)
