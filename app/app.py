import os

import streamlit as st
from predict import load_meta, predict

# 127.0.0.1 rather than "localhost": on macOS, localhost can resolve to IPv6,
# where AirPlay Receiver (also port 5000) answers instead of MLflow.
MLFLOW_UI_URL = os.environ.get("MLFLOW_UI_URL", "http://127.0.0.1:5000")
meta = load_meta()

# Open the experiment's runs in "Model training" mode; MLflow 3 otherwise
# starts in GenAI mode, which shows an empty tracing page instead of runs.
if "mlflow_experiment_id" in meta:
    MLFLOW_RUNS_URL = (f"{MLFLOW_UI_URL}/#/experiments/{meta['mlflow_experiment_id']}"
                       "/runs?workflowType=machine_learning")
else:
    MLFLOW_RUNS_URL = f"{MLFLOW_UI_URL}/#/experiments?workflowType=machine_learning"

# Page configuration
st.set_page_config(
    page_title="Iris Bloom Species Predictor test",
    page_icon="🌸",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(
            135deg,
            #fff8fc 0%,
            #ffffff 50%,
            #f6f0ff 100%
        );
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(
            115deg, #f8d5e9, #e6d9ff
        );
        padding: 40px;
        border-radius: 24px;
        margin-bottom: 28px;
    }

    .hero-label {
        color: #91467c;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .hero h1 {
        color: #482b57;
        font-size: 46px;
        font-weight: 800;
        margin: 14px 0 8px 0;
    }

    .hero p {
        color: #684c72;
        font-size: 17px;
        margin-bottom: 8px;
    }

    .model-badge {
        display: inline-block;
        background: rgba(255,255,255,0.55);
        color: #874578;
        border-radius: 100px;
        padding: 7px 14px;
        font-size: 12px;
        margin-top: 14px;
    }

    div[data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #f1dbe8;
        border-radius: 22px;
        padding: 26px;
        box-shadow: 0 8px 32px rgba(123, 64, 111, 0.06);
    }

    div[data-testid="stNumberInput"] input {
        border-radius: 10px;
    }

    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(
            90deg, #cd65a5, #9369ce
        );
        color: white;
        border: none;
        border-radius: 12px;
        height: 50px;
        font-weight: 700;
        font-size: 16px;
        margin-top: 15px;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #ab4d96;
        color: white;
        border: none;
    }

    .result-card {
        background: #fbe8f4;
        border: 1px solid #eec5dd;
        border-radius: 20px;
        padding: 28px;
        margin-top: 24px;
    }

    .result-label {
        color: #874578;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
    }

    .result-title {
        font-size: 32px;
        color: #482b57;
        font-weight: 800;
        margin: 12px 0;
    }

    .result-description {
        color: #735a75;
        font-size: 14px;
    }

    .footer {
        text-align: center;
        color: #9c899c;
        font-size: 12px;
        margin-top: 35px;
    }
</style>
""", unsafe_allow_html=True)


# Hero section
st.markdown(f"""
<div class="hero">
    <div class="hero-label">
        🌸 IRIS PREDICTOR
    </div>
    <h1>Iris Bloom</h1>
    <p>Discover the species behind every bloom.</p>
    <p>
        Enter four flower measurements and let
        machine learning identify the iris species.
    </p>
    <span class="model-badge">
        ✦ Powered by {meta["best_model"]}
    </span>
</div>
""", unsafe_allow_html=True)


# Input form
with st.form("iris_prediction_form"):

    st.subheader("🌷 Flower measurements")
    st.caption("All measurements should be in centimeters (cm).")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("##### Sepal measurements")

        sepal_length = st.number_input(
            "Sepal length (cm)",
            min_value=0.0,
            value=5.1,
            step=0.1,
            format="%.1f"
        )

        sepal_width = st.number_input(
            "Sepal width (cm)",
            min_value=0.0,
            value=3.5,
            step=0.1,
            format="%.1f"
        )

    with col2:
        st.markdown("##### Petal measurements")

        petal_length = st.number_input(
            "Petal length (cm)",
            min_value=0.0,
            value=1.4,
            step=0.1,
            format="%.1f"
        )

        petal_width = st.number_input(
            "Petal width (cm)",
            min_value=0.0,
            value=0.2,
            step=0.1,
            format="%.1f"
        )

    submitted = st.form_submit_button(
        "✦ Predict species",
        use_container_width=True
    )


# Prediction
if submitted:

    features = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    species = predict(features)

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">
            ✓ PREDICTION COMPLETE
        </div>
        <div class="result-title">
            Iris {species} 🌸
        </div>
        <div class="result-description">
            This species was predicted using your
            flower measurements and a trained
            {meta["best_model"]} classifier.
        </div>
    </div>
    """, unsafe_allow_html=True)


# Footer: summary of app/model_meta.json (no retraining here)
st.markdown(f"""
<div class="footer">
    Version: {meta["version"]}
    · Best model: {meta["best_model"]}
    · MLflow run: <code>{meta["mlflow_run_id"]}</code>
    · Accuracy: {meta["metrics"]["accuracy"]:.3f}
    <br>
    <a href="{MLFLOW_RUNS_URL}" target="_blank">Open MLflow UI</a>
    <br><br>
    IRIS BLOOM · Machine Learning Project
    <br>
    Built with Python, Scikit-learn, MLflow & Streamlit
</div>
""", unsafe_allow_html=True)
