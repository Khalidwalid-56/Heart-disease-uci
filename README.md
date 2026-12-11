❤️ Heart Disease Prediction AI Dashboard

An advanced Machine Learning project for Heart Disease Classification and Risk Prediction using the UCI Cleveland Heart Disease Dataset.

Developed by Khaled Waled Talat.

This project features an interactive Streamlit dashboard, 12 Machine Learning classification models, automated model training, performance evaluation, and advanced data visualization.

🚀 Live Demo

"Launch Heart Disease Prediction AI Dashboard" (https://heart-disease-uci-t5nbnfaygeftita6jntcn2.streamlit.app/)

✨ Features

- Dataset: UCI Cleveland Heart Disease Dataset.
- 12 Machine Learning Models: Multiple classification algorithms trained and evaluated.
- Automated Training: Models are trained directly within the Streamlit application.
- Interactive Prediction: Enter patient clinical features and generate model predictions.
- Risk Probability: Display the estimated probability of the disease-positive class.
- Model Comparison Dashboard: Compare different classifiers using multiple evaluation metrics.
- Performance Metrics: Accuracy, Precision, Recall, F1 Score, and ROC-AUC.
- Data Preprocessing: Missing value imputation and feature scaling using Scikit-learn Pipelines.
- Advanced Visualization: Interactive Plotly charts and performance analytics.

🤖 Machine Learning Models

The project implements the following 12 classification algorithms:

1. Logistic Regression
2. Random Forest
3. Decision Tree
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Gradient Boosting
7. Gaussian Naive Bayes
8. Extra Trees Classifier
9. AdaBoost
10. Hist Gradient Boosting
11. Linear Discriminant Analysis (LDA)
12. Quadratic Discriminant Analysis (QDA)

📊 Dashboard & Analytics

- Interactive Heart Disease Prediction Interface
- Model Performance Comparison Bar Chart
- Multi-Metric Radar Chart
- ROC Curve Analysis
- Confusion Matrix Visualization
- Patient Feature Analysis
- Prediction Probability Gauge Chart
- Model Evaluation Results Table

🛠️ Technologies Used

- Python
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Plotly
- Matplotlib
- UCI Machine Learning Repository

📁 Project Structure

Heart-disease-uci/
│
├── Heart-Disease-uci.py
├── train_model.py
├── requirements.txt
├── README.md
│
└── reports/
    └── model_comparison.csv

⚙️ Installation & Setup

1. Clone the Repository

git clone https://github.com/Khalidwalid-56/Heart-disease-uci.git
cd Heart-disease-uci

2. Install Dependencies

pip install -r requirements.txt

3. Run the Streamlit Application

streamlit run Heart-Disease-uci.py

The application loads the UCI dataset, trains the classification models, and generates the model comparison dashboard.

📈 Model Evaluation

The classifiers are evaluated using:

Metric| Description
Accuracy| Overall classification correctness
Precision| Correct positive predictions
Recall| Positive cases correctly identified
F1 Score| Balance between Precision and Recall
ROC-AUC| Ability to distinguish between classes

🎓 Project Purpose

This project demonstrates the practical application of Machine Learning in healthcare data analytics, including binary classification, data preprocessing, model evaluation, and interactive visualization.

⚠️ Disclaimer

This application is an educational Machine Learning project and is not intended to provide medical diagnoses or replace professional medical advice.

👨‍💻 Developer

Khaled Waled Talat

Machine Learning | Artificial Intelligence | Medical Informatics

GitHub: "Khalidwalid-56" (https://github.com/Khalidwalid-56)