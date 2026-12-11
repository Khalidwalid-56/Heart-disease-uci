
# ============================================================
# HEART DISEASE PREDICTION - ADVANCED MACHINE LEARNING PROJECT
# UCI Cleveland Heart Disease Dataset
# 12 ML Models | Cross Validation | Evaluation | Visualization
# ============================================================

import os
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    learning_curve
)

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
    classification_report,
    RocCurveDisplay
)

from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_NAME = "Heart Disease Prediction"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 65)
print("       HEART DISEASE ADVANCED ML TRAINING SYSTEM")
print("=" * 65)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n[1] Loading Dataset...")

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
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
    "thal",
    "target"
]

data = pd.read_csv(DATA_URL, names=COLUMNS)

data.replace("?", np.nan, inplace=True)

for column in COLUMNS:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

data.dropna(subset=["target"], inplace=True)

# Binary Classification
data["target"] = (data["target"] > 0).astype(int)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)
print("Features:", len(COLUMNS) - 1)


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n[2] Exploratory Data Analysis...")

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nTarget Distribution:")
print(data["target"].value_counts())


# Target Distribution Chart

plt.figure(figsize=(8, 6))

data["target"].value_counts().sort_index().plot(
    kind="bar"
)

plt.title("Heart Disease Target Distribution")
plt.xlabel("Target Class (0 = No Disease, 1 = Disease)")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/target_distribution.png",
    dpi=300
)

plt.close()


# Feature Distribution Charts

data.drop("target", axis=1).hist(
    figsize=(16, 12),
    bins=20
)

plt.suptitle(
    "Heart Disease Dataset Feature Distributions",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/feature_distributions.png",
    dpi=300
)

plt.close()


# Correlation Heatmap

correlation = data.corr()

plt.figure(figsize=(12, 10))

plt.imshow(
    correlation,
    cmap="coolwarm",
    interpolation="nearest"
)

plt.colorbar()

plt.xticks(
    range(len(COLUMNS)),
    COLUMNS,
    rotation=90
)

plt.yticks(
    range(len(COLUMNS)),
    COLUMNS
)

plt.title("Heart Disease Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/correlation_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# 4. PREPARE DATA
# ============================================================

print("\n[3] Preparing Data...")

X = data.drop("target", axis=1)

y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# 5. DEFINE MACHINE LEARNING MODELS
# ============================================================

print("\n[4] Initializing 12 ML Models...")

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=RANDOM_STATE
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        ),

    "SVM":
        SVC(
            probability=True,
            random_state=RANDOM_STATE
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

    "Gaussian Naive Bayes":
        GaussianNB(),

    "Extra Trees":
        ExtraTreesClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE
        ),

    "AdaBoost":
        AdaBoostClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

    "Hist Gradient Boosting":
        HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

    "Linear Discriminant Analysis":
        LinearDiscriminantAnalysis(),

    "Quadratic Discriminant Analysis":
        QuadraticDiscriminantAnalysis()
}


# ============================================================
# 6. MODEL TRAINING AND CROSS VALIDATION
# ============================================================

print("\n[5] Training Models and Performing Cross Validation...")

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

results = []

trained_models = {}

predictions = {}

probabilities = {}

cv_results = {}

for name, estimator in models.items():

    print("\n" + "-" * 55)
    print("Training:", name)
    print("-" * 55)

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            estimator
        )
    ])

    # Cross Validation
    cv_score = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    cv_results[name] = cv_score

    # Final Model Training
    pipeline.fit(
        X_train,
        y_train
    )

    # Test Predictions
    pred = pipeline.predict(X_test)

    prob = pipeline.predict_proba(X_test)[:, 1]

    trained_models[name] = pipeline

    predictions[name] = pred

    probabilities[name] = prob

    # Evaluation Metrics
    accuracy = accuracy_score(
        y_test,
        pred
    )

    precision = precision_score(
        y_test,
        pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        prob
    )

    cv_accuracy = np.mean(
        cv_score["test_accuracy"]
    )

    cv_f1 = np.mean(
        cv_score["test_f1"]
    )

    cv_auc = np.mean(
        cv_score["test_roc_auc"]
    )

    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "ROC-AUC": auc,

        "CV Accuracy": cv_accuracy,

        "CV F1": cv_f1,

        "CV ROC-AUC": cv_auc

    })

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1 Score:", round(f1, 4))

    print("ROC-AUC:", round(auc, 4))

    print("Cross Validation Accuracy:", round(cv_accuracy, 4))


# ============================================================
# 7. MODEL COMPARISON TABLE
# ============================================================

print("\n[6] Creating Model Comparison Table...")

results_df = pd.DataFrame(results)

results_df.sort_values(
    by="ROC-AUC",
    ascending=False,
    inplace=True
)

print("\nFINAL MODEL COMPARISON")

print(results_df.to_string(index=False))

results_df.to_csv(
    f"{REPORT_DIR}/model_comparison.csv",
    index=False
)

results_df.to_excel(
    f"{REPORT_DIR}/model_comparison.xlsx",
    index=False
)


# ============================================================
# 8. ACCURACY COMPARISON CHART
# ============================================================

print("\n[7] Generating Accuracy Chart...")

plt.figure(figsize=(14, 7))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title(
    "Accuracy Comparison Between 12 ML Models",
    fontsize=16
)

plt.xlabel("Machine Learning Model")

plt.ylabel("Accuracy")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.ylim(0, 1)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/accuracy_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. MULTI METRIC COMPARISON CHART
# ============================================================

print("\n[8] Generating Multi Metric Chart...")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

results_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(16, 8)
)

plt.title(
    "Machine Learning Model Performance Comparison"
)

plt.ylabel("Score")

plt.ylim(0, 1)

plt.xticks(
    rotation=45,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/multi_metric_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. ROC CURVE COMPARISON
# ============================================================

print("\n[9] Generating ROC Curves...")

plt.figure(figsize=(10, 8))

for name in models.keys():

    RocCurveDisplay.from_predictions(
        y_test,
        probabilities[name],
        name=name,
        ax=plt.gca()
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title(
    "ROC Curves - All Machine Learning Models"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/roc_curves.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. CONFUSION MATRIX FOR EACH MODEL
# ============================================================

print("\n[10] Generating Confusion Matrices...")

for name in models.keys():

    cm = confusion_matrix(
        y_test,
        predictions[name]
    )

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        cmap="Blues"
    )

    plt.title(
        f"Confusion Matrix - {name}"
    )

    plt.colorbar()

    plt.xticks(
        [0, 1],
        ["No Disease", "Disease"]
    )

    plt.yticks(
        [0, 1],
        ["No Disease", "Disease"]
    )

    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="black",
                fontsize=14
            )

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.tight_layout()

    safe_name = name.replace(" ", "_")

    plt.savefig(
        f"{REPORT_DIR}/confusion_matrix_{safe_name}.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 12. CROSS VALIDATION VISUALIZATION
# ============================================================

print("\n[11] Generating Cross Validation Chart...")

cv_accuracy = []

for name in models.keys():

    scores = cv_results[name]["test_accuracy"]

    cv_accuracy.append({

        "Model": name,

        "Mean Accuracy": np.mean(scores),

        "Std Accuracy": np.std(scores)

    })

cv_df = pd.DataFrame(cv_accuracy)

cv_df.to_csv(
    f"{REPORT_DIR}/cross_validation_results.csv",
    index=False
)

plt.figure(figsize=(14, 7))

plt.bar(
    cv_df["Model"],
    cv_df["Mean Accuracy"],
    yerr=cv_df["Std Accuracy"],
    capsize=4
)

plt.title(
    "5-Fold Cross Validation Accuracy"
)

plt.ylabel("Mean Accuracy")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.ylim(0, 1)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/cross_validation_chart.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. LEARNING CURVE FOR BEST MODEL
# ============================================================

print("\n[12] Generating Learning Curve...")

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

train_sizes, train_scores, test_scores = learning_curve(

    best_model,

    X_train,

    y_train,

    cv=cv,

    scoring="accuracy",

    train_sizes=np.linspace(
        0.2,
        1.0,
        5
    ),

    n_jobs=-1

)

train_mean = np.mean(
    train_scores,
    axis=1
)

test_mean = np.mean(
    test_scores,
    axis=1
)

plt.figure(figsize=(10, 7))

plt.plot(
    train_sizes,
    train_mean,
    marker="o",
    label="Training Score"
)

plt.plot(
    train_sizes,
    test_mean,
    marker="o",
    label="Validation Score"
)

plt.title(
    f"Learning Curve - {best_name}"
)

plt.xlabel("Training Samples")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/learning_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

print("\n[13] Calculating Feature Importance...")

importance = permutation_importance(

    best_model,

    X_test,

    y_test,

    scoring="roc_auc",

    n_repeats=10,

    random_state=RANDOM_STATE,

    n_jobs=-1

)

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance": importance.importances_mean

})

importance_df.sort_values(
    by="Importance",
    ascending=False,
    inplace=True
)

importance_df.to_csv(
    f"{REPORT_DIR}/feature_importance.csv",
    index=False
)

plt.figure(figsize=(12, 7))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title(
    f"Feature Importance - {best_name}"
)

plt.xlabel("Permutation Importance")

plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/feature_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. SAVE ALL TRAINED MODELS
# ============================================================

print("\n[14] Saving All Trained Models...")

with open(
    "all_models.pkl",
    "wb"
) as file:

    pickle.dump(
        trained_models,
        file
    )


# ============================================================
# 16. SAVE BEST MODEL
# ============================================================

print("\n[15] Saving Best Model...")

with open(
    "final_model.pkl",
    "wb"
) as file:

    pickle.dump(
        best_model,
        file
    )


# ============================================================
# 17. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)

print("                 FINAL TRAINING REPORT")

print("=" * 65)

print("\nTotal Models Trained:", len(models))

print("\nBest Model:", best_name)

print(
    "Best ROC-AUC:",
    round(
        results_df.iloc[0]["ROC-AUC"],
        4
    )
)

print(
    "Best Accuracy:",
    round(
        results_df.iloc[0]["Accuracy"],
        4
    )
)

print("\nGenerated Reports:")

for file in os.listdir(REPORT_DIR):

    print("-", file)

print("\nSaved Models:")

print("- final_model.pkl")

print("- all_models.pkl")

print("\nTraining Completed Successfully!")

print("=" * 65)
