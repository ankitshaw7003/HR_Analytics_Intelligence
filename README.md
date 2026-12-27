HR Analytics & Workforce Intelligence

An end-to-end machine learning and workforce analytics project for analyzing employee attrition patterns, evaluating predictive models, optimizing decision thresholds, explaining model behavior, and delivering interactive analytics through a dashboard and REST API.

Project Overview

HR Analytics & Workforce Intelligence demonstrates a complete applied machine learning workflow:

* Data validation and quality reporting
* Exploratory data analysis (EDA)
* Statistical analysis
* Leakage-aware machine learning
* Logistic Regression and Random Forest model comparison
* Cross-validation and held-out evaluation
* Threshold optimization using training-only out-of-fold predictions
* Model score segmentation
* Additive Logistic Regression explainability
* Interactive Streamlit dashboard
* FastAPI inference service
* Docker deployment configuration
* Automated tests, linting, and reproducible verification

Dataset

IBM HR Analytics Employee Attrition Dataset

Source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

Dataset characteristics:

Attribute	Value
Employees	1,470
Original columns	35
Attrition cases	237
Non-attrition cases	1,233
Attrition prevalence	16.12%

The dataset is public and synthetic. It is not a live organizational HR database and does not provide longitudinal employee records.

Technology Stack

* Python 3.11
* pandas
* NumPy
* scikit-learn
* SciPy
* Matplotlib
* Seaborn
* Streamlit
* FastAPI
* Uvicorn
* Pydantic
* joblib
* pytest
* Ruff
* Docker
* Docker Compose

Architecture

IBM HR Attrition Dataset
          |
          v
Data Validation & Quality Reporting
          |
          v
Exploratory Data Analysis
          |
          v
Statistical Analysis
          |
          v
Leakage-Safe Model Training
          |
          v
Logistic Regression / Random Forest
          |
          v
Threshold Optimization & Risk Segmentation
          |
          v
Explainability
          |
          +------------------------+
          |                        |
          v                        v
Streamlit Dashboard          FastAPI Inference
          |                        |
          v                        v
Interactive Analytics        REST Prediction API

Machine Learning Methodology

The modeling workflow includes:

* Stratified train/test split
* Training-fold-only preprocessing
* Numeric median imputation
* Numeric standardization
* Categorical most-frequent imputation
* One-hot categorical encoding
* Logistic Regression with balanced class weights
* Random Forest with balanced subsampling
* Stratified cross-validation
* Average Precision as the primary model selection metric
* Held-out test evaluation

The selected Logistic Regression model is stored as a fitted preprocessing and classifier pipeline:

reports/modeling/best_model_pipeline.joblib

The fitted pipeline retains its input feature schema and preprocessing transformations for consistent inference.

Baseline Model Performance

Held-out test metrics at threshold 0.50:

Metric	Score
ROC-AUC	0.8032
Average Precision	0.5612
Precision	0.3488
Recall	0.6383
F1 Score	0.4511
Balanced Accuracy	0.7058

Cross-validation Average Precision:

Model	Mean AP	Standard Deviation
Logistic Regression	0.6058	0.0914
Random Forest	0.5683	0.0649

Logistic Regression was selected based on cross-validation Average Precision.

Threshold Optimization

The decision threshold was selected using training-only out-of-fold predictions.

Selected threshold:

0.71

Held-out test performance at threshold 0.71:

Metric	Score
Precision	0.5385
Recall	0.4468
F1 Score	0.4884
Balanced Accuracy	0.6870

The selected threshold improves precision and F1 relative to the default threshold while reducing recall.

Threshold selection represents a modeling trade-off and is not a universal operational recommendation.

Model Score Segmentation

Research score bands:

Risk Band	Model Score
Low	Below 0.25
Moderate	0.25 to below 0.50
High	0.50 or above

These bands describe model scores. They are not calibrated probabilities of an employee leaving.

Explainable Machine Learning

The explainability module calculates additive Logistic Regression feature contributions in transformed feature space.

Outputs include:

* Global feature impact ranking
* Mean absolute contribution
* Mean signed contribution
* Employee-level model explanations
* Top positive and negative feature contributions
* Global feature impact visualization
* Explainability methodology report

Artifacts are stored in:

reports/explainability/

Feature contributions explain model behavior. They do not establish causality or prove that a feature causes attrition.

Interactive Dashboard

Launch the dashboard locally:

streamlit run dashboard.py

Dashboard URL:

http://localhost:8501

Dashboard sections:

1. Overview
2. Workforce Analytics
3. Model Performance
4. Explainability
5. Employee Explorer

The dashboard provides descriptive workforce summaries, model evaluation metrics, global feature contributions, and individual synthetic-record explanations.

REST API

The inference service uses the existing fitted model pipeline.

Launch locally:

uvicorn hr_analytics.api:app --app-dir src --host 127.0.0.1 --port 8000

API URL:

http://localhost:8000

Interactive API documentation:

http://localhost:8000/docs

API Endpoints

Method	Endpoint	Purpose
GET	/health	Service and model readiness
GET	/model-info	Model metadata and input schema
POST	/predict	Single-record inference
POST	/predict/batch	Bounded batch inference

The API validates required features, rejects unexpected columns, checks numeric values, and enforces batch limits.

Prediction Example

The model requires all 30 input features. Retrieve the exact schema from:

GET /model-info

Example request structure:

{
  "features": {
    "Age": 41,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 1102
  }
}

The example above is intentionally incomplete. A real prediction request must include the complete feature schema returned by /model-info.

Local Environment Setup

Create a virtual environment:

python3.11 -m venv .venv

Activate it:

source .venv/bin/activate

Install dependencies:

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Testing and Code Quality

Run the full test suite:

python -m pytest -q

Run Ruff:

ruff check src tests dashboard.py

Compile the project:

python -m compileall -q src tests dashboard.py

The latest verified development checkpoint reported 97 passing tests, successful Ruff checks, and successful compilation.

Docker Deployment

Build and launch:

docker compose up --build

Dashboard:

http://localhost:8501

API:

http://localhost:8000

Swagger documentation:

http://localhost:8000/docs

Stop services:

docker compose down

Project Structure

HR_Analytics_Intelligence/
├── data/
│   └── raw/
├── docs/
├── reports/
│   ├── figures/
│   ├── modeling/
│   ├── workforce_intelligence/
│   └── explainability/
├── src/
│   └── hr_analytics/
│       ├── data_validation.py
│       ├── eda.py
│       ├── modeling.py
│       ├── statistical_analysis.py
│       ├── threshold_optimization.py
│       ├── explainability.py
│       └── api.py
├── tests/
├── dashboard.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md

Responsible Use and Limitations

This project is an educational and portfolio research demonstration.

* The dataset is synthetic and may not represent real organizational conditions.
* The model uses cross-sectional data without longitudinal employee attrition history.
* Predictive associations are not causal explanations.
* Model scores are not calibrated probabilities.
* Model performance may change under distribution shift.
* No production HR validation or comprehensive fairness audit is claimed.
* The model must not be used for automated hiring, promotion, termination, compensation, employee ranking, or other individual employment decisions.
* Real-world deployment would require organizational validation, privacy and security review, fairness analysis, governance, and human oversight.

Portfolio Summary

This project demonstrates an end-to-end applied machine learning workflow spanning data analysis, statistical evaluation, predictive modeling, threshold optimization, explainability, interactive visualization, API inference, software quality assurance, and container deployment.

Reproducibility and performance claims should be revalidated in a clean environment before independent production use.