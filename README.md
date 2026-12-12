# ChurnLens — Customer Churn Prediction

ChurnLens is a placement-ready machine-learning project that identifies telecom customers who may be at risk of leaving. It includes reproducible training, model comparison, evaluation, safe single-customer scoring, and an interactive Streamlit dashboard.

## What it demonstrates

- Data cleaning and schema validation for a real-world Telco CSV
- Stratified train/test splitting and cross-validated model selection
- Logistic Regression and Random Forest comparison using ROC-AUC
- Metrics for ROC-AUC, recall, precision, F1, and the confusion matrix
- An interactive dashboard for exploration, performance, and predictions
- Tests for cleaning, schema errors, unknown categories, probability bounds, and missing artifacts

## Project structure

```text
app.py                         Streamlit dashboard
scripts/train.py               Reproducible training command
src/churn_prediction/          Data, model, and inference modules
tests/                         Automated tests
data/                          Local CSV (not committed)
models/                        Generated model artifact (not committed)
reports/                       Generated metrics (not committed)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Download a Telco Customer Churn-compatible CSV and put it at:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The file needs the standard IBM Telco columns, including `Churn`, `tenure`, `Contract`, `MonthlyCharges`, and `TotalCharges`. The dataset is deliberately not included in this repository.

## Train and run

```bash
python scripts/train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python -m pytest -v
streamlit run app.py
```

Training creates `models/churn_model.joblib` and `reports/metrics.json`. Open the displayed local Streamlit URL in a browser.

## Reading the results

- **ROC-AUC** shows how well the model ranks churn-risk customers across thresholds.
- **Recall** measures how many actual churners the model catches.
- **Precision** measures how often a predicted churn risk is correct.
- **F1** balances precision and recall.

The dashboard uses a default probability threshold of 0.50. In a real business, this threshold should be chosen using retention-offer cost and customer lifetime value.

## Responsible use

This is an educational decision-support project. Its output is not a guarantee and must not make automatic retention, pricing, or eligibility decisions. Validate models for bias, data drift, privacy, and business impact before any real-world use.

## Interview talking points

1. I prevented data leakage by putting cleaning and encoding inside a scikit-learn pipeline fitted on training data only.
2. I compared a transparent baseline (Logistic Regression) against Random Forest and selected by cross-validated ROC-AUC.
3. I reported recall and precision alongside ROC-AUC because missed churners and unnecessary retention offers have different business costs.
4. I built a Streamlit delivery layer that handles missing artifacts gracefully and supports unseen categories at inference time.

## Screenshot

Run the dashboard locally and add a screenshot here before publishing a portfolio version.
