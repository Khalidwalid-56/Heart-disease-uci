
# ============================================================
# HEART DISEASE PREDICTION - ADVANCED ML DASHBOARD
# UCI Cleveland Dataset | 12 ML Models | Interactive Analytics
# Developed by Khaled Waled Talat
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Heart Disease AI Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. ADVANCED CSS DESIGN
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    color: #d90429;
    text-align: center;
    font-weight: 800;
}

h2, h3 {
    color: #2b2d42;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e5e7eb;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.04);
}

.stButton>button {
    background: linear-gradient(90deg, #d90429, #ef233c);
    color: white;
    border-radius: 12px;
    height: 3em;
    font-weight: bold;
    width: 100%;
    border: none;
}

.stButton>button:hover {
    background: #a8001d;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #edf1f7;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. HEADER
# ============================================================

st.title("❤️ Heart Disease Prediction AI")

st.markdown(
    """
    <div style="text-align:center; color:#6b7280;">
    Advanced Machine Learning Classification & Medical Data Analytics
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# ============================================================
# 4. LOAD TRAINED MODELS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "all_models.pkl")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "final_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "reports", "model_comparison.csv")

models = {}

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as file:
            models = pickle.load(file)
    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.stop()

elif os.path.exists(BEST_MODEL_PATH):
    try:
        with open(BEST_MODEL_PATH, "rb") as file:
            models["Best Model"] = pickle.load(file)
    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.stop()

else:
    st.error(
        "No trained models found. Run train_model.py first "
        "and upload the generated model files."
    )
    st.stop()

# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("⚙️ AI Model Settings")

model_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

st.sidebar.info(
    "This dashboard compares trained classifiers "
    "for an educational heart disease dataset."
)

# ============================================================
# 6. PATIENT DATA INPUT
# ============================================================

st.header("🧑 Patient Information")

st.write(
    "Enter the patient's clinical features to generate a model prediction."
)

col1, col2, col3 = st.columns(3)

with col1:

    age = st.number_input(
        "Age (Years)",
        min_value=20,
        max_value=100,
        value=55
    )

    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-Anginal Pain",
            "Asymptomatic"
        ]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=80,
        max_value=250,
        value=130
    )

with col2:

    chol = st.number_input(
        "Serum Cholesterol",
        min_value=100,
        max_value=600,
        value=240
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120",
        ["No", "Yes"]
    )

    restecg = st.selectbox(
        "Resting ECG",
        [
            "Normal",
            "ST-T Abnormality",
            "Left Ventricular Hypertrophy"
        ]
    )

    thalach = st.number_input(
        "Maximum Heart Rate",
        min_value=60,
        max_value=220,
        value=150
    )

with col3:

    exang = st.selectbox(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )

    oldpeak = st.number_input(
        "ST Depression",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "ST Segment Slope",
        [
            "Upsloping",
            "Flat",
            "Downsloping"
        ]
    )

    ca = st.selectbox(
        "Major Vessels",
        [0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thalassemia Test",
        [
            "Normal",
            "Fixed Defect",
            "Reversible Defect"
        ]
    )

# ============================================================
# 7. FEATURE ENCODING
# ============================================================

sex_map = {
    "Male": 1,
    "Female": 0
}

cp_map = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-Anginal Pain": 3,
    "Asymptomatic": 4
}

fbs_map = {
    "Yes": 1,
    "No": 0
}

restecg_map = {
    "Normal": 0,
    "ST-T Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}

exang_map = {
    "Yes": 1,
    "No": 0
}

slope_map = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3
}

thal_map = {
    "Normal": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7
}

input_data = pd.DataFrame([{
    "age": age,
    "sex": sex_map[sex],
    "cp": cp_map[cp],
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs_map[fbs],
    "restecg": restecg_map[restecg],
    "thalach": thalach,
    "exang": exang_map[exang],
    "oldpeak": oldpeak,
    "slope": slope_map[slope],
    "ca": ca,
    "thal": thal_map[thal]
}])

# ============================================================
# 8. PREDICTION
# ============================================================

st.divider()

st.header("🔍 AI Prediction")

if st.button("Generate Heart Disease Prediction"):

    model = models[model_name]

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1] * 100

    st.session_state["prediction"] = prediction

    st.session_state["probability"] = probability

    st.session_state["model_used"] = model_name

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]

    probability = st.session_state["probability"]

    model_used = st.session_state["model_used"]

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Selected Model",
            model_used
        )

    with col2:

        st.metric(
            "Estimated Probability",
            f"{probability:.1f}%"
        )

    with col3:

        st.metric(
            "Predicted Class",
            "Disease" if prediction == 1 else "No Disease"
        )

    if prediction == 1:

        st.error(
            "⚠️ The model predicts the disease-positive class."
        )

    else:

        st.success(
            "✅ The model predicts the disease-negative class."
        )

    # Gauge Chart

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            title={
                "text": "Model Estimated Probability (%)"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "bar": {
                    "color": "#d90429"
                },
                "steps": [
                    {
                        "range": [0, 50],
                        "color": "#d8f3dc"
                    },
                    {
                        "range": [50, 100],
                        "color": "#ffccd5"
                    }
                ]
            }
        )
    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    st.warning(
        "Educational demonstration only. "
        "This is not a medical diagnosis."
    )

# ============================================================
# 9. MODEL COMPARISON DASHBOARD
# ============================================================

st.divider()

st.header("📊 Machine Learning Model Comparison")

if os.path.exists(RESULTS_PATH):

    results = pd.read_csv(RESULTS_PATH)

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    )

    fig = px.bar(
        results,
        x="Model",
        y=metric,
        color=metric,
        title=f"{metric} Comparison Across ML Models",
        text_auto=".3f",
        color_continuous_scale="Reds"
    )

    fig.update_layout(
        xaxis_tickangle=-35,
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Radar Chart

    radar_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    fig_radar = go.Figure()

    for _, row in results.iterrows():

        fig_radar.add_trace(
            go.Scatterpolar(
                r=[
                    row[m]
                    for m in radar_metrics
                ],
                theta=radar_metrics,
                fill="toself",
                name=row["Model"]
            )
        )

    fig_radar.update_layout(
        title="Machine Learning Performance Radar Chart",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        )
    )

    st.plotly_chart(
        fig_radar,
        use_container_width=True
    )

else:

    st.info(
        "Model comparison results not found. "
        "Run train_model.py to generate reports/model_comparison.csv."
    )

# ============================================================
# 10. DATASET FEATURE ANALYSIS
# ============================================================

st.divider()

st.header("🧬 Clinical Feature Analysis")

feature_values = input_data.iloc[0]

fig_features = px.bar(
    x=feature_values.index,
    y=feature_values.values,
    title="Patient Input Feature Values",
    labels={
        "x": "Feature",
        "y": "Input Value"
    },
    color=feature_values.values,
    color_continuous_scale="Blues"
)

fig_features.update_layout(
    xaxis_tickangle=-35
)

st.plotly_chart(
    fig_features,
    use_container_width=True
)

# ============================================================
# 11. MODEL INFORMATION
# ============================================================

st.divider()

st.header("🤖 AI Model Information")

st.write(
    "This application uses supervised Machine Learning "
    "classification models trained on the UCI Cleveland "
    "Heart Disease dataset."
)

st.write(
    "The system compares multiple classifiers using "
    "Accuracy, Precision, Recall, F1 Score, and ROC-AUC."
)

st.write(
    "Data preprocessing and feature scaling are handled "
    "inside the trained model pipeline."
)

# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#6b7280;">
    Heart Disease Prediction AI Dashboard<br>
    UCI Machine Learning Project<br>
    Developed by Khaled Waled Talat
    </div>
    """,
    unsafe_allow_html=True
)
