
# ============================================================
# HEART DISEASE PREDICTION AI - ADVANCED ML DASHBOARD
# UCI Cleveland Dataset | 12 Machine Learning Models
# Interactive Analytics | Model Comparison | ROC | Confusion Matrix
# Developed by Khaled Waled Talat
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

warnings.filterwarnings("ignore")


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
# 4. DATASET AND MODEL TRAINING
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REPORT_DIR = os.path.join(BASE_DIR, "reports")

RESULTS_PATH = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

DATA_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)


@st.cache_resource
def train_all_models():

    st.write("Loading UCI Cleveland Heart Disease Dataset...")

    columns = FEATURES + ["target"]

    data = pd.read_csv(
        DATA_URL,
        names=columns,
        na_values="?",
        skipinitialspace=True
    )

    data = data.dropna(subset=["target"])

    for column in columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["target"] = (
        data["target"].astype(int) > 0
    ).astype(int)

    X = data[FEATURES].copy()

    y = data["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    classifiers = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "KNN":
            KNeighborsClassifier(
                n_neighbors=5
            ),

        "SVM":
            SVC(
                probability=True,
                random_state=42
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=42
            ),

        "Gaussian Naive Bayes":
            GaussianNB(),

        "Extra Trees":
            ExtraTreesClassifier(
                n_estimators=200,
                random_state=42
            ),

        "AdaBoost":
            AdaBoostClassifier(
                random_state=42
            ),

        "Hist Gradient Boosting":
            HistGradientBoostingClassifier(
                random_state=42
            ),

        "Linear Discriminant Analysis":
            LinearDiscriminantAnalysis(),

        "Quadratic Discriminant Analysis":
            QuadraticDiscriminantAnalysis()
    }

    trained_models = {}

    results = []

    predictions = {}

    probabilities = {}

    progress = st.progress(0)

    status = st.empty()

    for index, (name, classifier) in enumerate(
        classifiers.items()
    ):

        status.write(
            f"Training Model {index + 1}/12: {name}"
        )

        pipeline = Pipeline([

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                classifier
            )

        ])

        # Model Training

        pipeline.fit(
            X_train,
            y_train
        )

        # Predictions

        pred = pipeline.predict(
            X_test
        )

        prob = pipeline.predict_proba(
            X_test
        )[:, 1]

        trained_models[name] = pipeline

        predictions[name] = pred

        probabilities[name] = prob

        # Evaluation Metrics

        results.append({

            "Model": name,

            "Accuracy": accuracy_score(
                y_test,
                pred
            ),

            "Precision": precision_score(
                y_test,
                pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_test,
                pred,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_test,
                pred,
                zero_division=0
            ),

            "ROC-AUC": roc_auc_score(
                y_test,
                prob
            )

        })

        progress.progress(
            (index + 1) / len(classifiers)
        )

    results_df = pd.DataFrame(
        results
    )

    results_df.sort_values(
        by="ROC-AUC",
        ascending=False,
        inplace=True
    )

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    status.success(
        "All 12 ML Models Trained Successfully!"
    )

    return (
        trained_models,
        results_df,
        predictions,
        probabilities,
        y_test
    )


# ============================================================
# 5. TRAINING STATUS
# ============================================================

st.header("🧠 Machine Learning Training Center")

st.write(
    "The system trains 12 classification models "
    "using the UCI Cleveland Heart Disease dataset."
)

try:

    models, results, predictions, probabilities, y_test = (
        train_all_models()
    )

except Exception as e:

    st.error(
        f"Dataset or Model Training Error: {e}"
    )

    st.info(
        "Check your internet connection and ensure "
        "the UCI dataset URL is accessible."
    )

    st.stop()


st.success(
    f"Successfully Trained {len(models)} Machine Learning Models"
)

# Training Summary

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Models Trained",
        len(models)
    )

with col2:

    st.metric(
        "Dataset Samples",
        303
    )

with col3:

    st.metric(
        "Input Features",
        13
    )


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.title(
    "⚙️ AI Model Settings"
)

model_name = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

st.sidebar.info(
    "This dashboard compares 12 trained classifiers "
    "for an educational medical dataset."
)

st.sidebar.markdown(
    """
    **Available Models**

    - Logistic Regression
    - Random Forest
    - Decision Tree
    - KNN
    - SVM
    - Gradient Boosting
    - Gaussian Naive Bayes
    - Extra Trees
    - AdaBoost
    - Hist Gradient Boosting
    - Linear Discriminant Analysis
    - Quadratic Discriminant Analysis
    """
)


# ============================================================
# 7. PATIENT DATA INPUT
# ============================================================

st.divider()

st.header(
    "🧑 Patient Information"
)

st.write(
    "Enter the patient's clinical features "
    "to generate a model prediction."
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
# 8. FEATURE ENCODING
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
# 9. PREDICTION
# ============================================================

st.divider()

st.header(
    "🔍 AI Prediction"
)

if st.button(
    "Generate Heart Disease Prediction"
):

    model = models[model_name]

    prediction = model.predict(
        input_data
    )[0]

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
# 10. MODEL COMPARISON DASHBOARD
# ============================================================

st.divider()

st.header(
    "📊 Machine Learning Model Comparison"
)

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
    title=f"{metric} Comparison Across 12 ML Models",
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


# ============================================================
# 11. RADAR CHART
# ============================================================

st.divider()

st.header(
    "🎯 Model Performance Radar Chart"
)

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
    title="Performance Comparison Across All Models",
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


# ============================================================
# 12. ROC CURVE
# ============================================================

st.divider()

st.header(
    "📈 ROC Curve Analysis"
)

selected_probabilities = probabilities[model_name]

fpr, tpr, thresholds = roc_curve(
    y_test,
    selected_probabilities
)

auc_value = roc_auc_score(
    y_test,
    selected_probabilities
)

fig_roc = go.Figure()

fig_roc.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"{model_name} AUC = {auc_value:.3f}",
        line=dict(
            color="#d90429",
            width=3
        )
    )
)

fig_roc.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(
            dash="dash",
            color="gray"
        )
    )
)

fig_roc.update_layout(
    title=f"ROC Curve - {model_name}",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
    xaxis=dict(range=[0, 1]),
    yaxis=dict(range=[0, 1])
)

st.plotly_chart(
    fig_roc,
    use_container_width=True
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

st.divider()

st.header(
    "🧩 Confusion Matrix Analysis"
)

selected_predictions = predictions[model_name]

cm = confusion_matrix(
    y_test,
    selected_predictions
)

fig_cm = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Reds",
    x=["No Disease", "Disease"],
    y=["No Disease", "Disease"],
    labels={
        "x": "Predicted Label",
        "y": "Actual Label",
        "color": "Count"
    },
    title=f"Confusion Matrix - {model_name}"
)

st.plotly_chart(
    fig_cm,
    use_container_width=True
)


# ============================================================
# 14. FEATURE ANALYSIS
# ============================================================

st.divider()

st.header(
    "🧬 Clinical Feature Analysis"
)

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
# 15. MODEL INFORMATION
# ============================================================

st.divider()

st.header(
    "🤖 AI Model Information"
)

st.write(
    "This application uses 12 supervised Machine Learning "
    "classification models trained on the UCI Cleveland "
    "Heart Disease dataset."
)

st.write(
    "The models are evaluated using Accuracy, Precision, "
    "Recall, F1 Score, and ROC-AUC."
)

st.write(
    "Missing values are handled using median imputation "
    "and feature scaling is performed using StandardScaler "
    "inside the trained model pipeline."
)

st.write(
    "The dataset is split into training and testing sets "
    "using stratified sampling to preserve class distribution."
)


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#6b7280;">
    ❤️ Heart Disease Prediction AI Dashboard<br>
    UCI Machine Learning Project<br>
    12 ML Classification Models<br>
    Developed by Khaled Waled Talat
    </div>
    """,
    unsafe_allow_html=True
)
