# ChurnLens — Customer Churn Prediction

ChurnLens is an end-to-end machine-learning project that predicts whether a telecom customer is likely to leave the company (**churn**). It is designed as a placement portfolio project: it combines data cleaning, model training, model evaluation, a browser-based dashboard, tests, documentation, and responsible-use notes.

## 1. The problem this project solves

Customer churn is costly: acquiring a new customer usually costs more than keeping an existing one. The goal is to identify customers with a high likelihood of leaving early, so a business team can offer relevant support, service improvements, or contract options.

**Input:** customer account, service, contract, and billing details.
**Output:** a churn probability, a risk band (`Low`, `Medium`, or `High`), and a non-automatic retention suggestion.

This is a decision-support system. It does not automatically change pricing, eligibility, or customer access.

## 2. How the project works

```text
Telco Customer Churn CSV
        |
        v
Validate required columns + clean values
        |
        v
Train/test split (stratified by churn)
        |
        v
Compare Logistic Regression and Random Forest
        |
        v
Select best model using cross-validated ROC-AUC
        |
        v
Save trained pipeline + metrics
        |
        v
Streamlit dashboard: explore data, view metrics, predict one customer
```

### Step-by-step data and model flow

1. The training script reads a Telco Customer Churn-compatible CSV file.
2. It checks that every required field is available and removes extra spaces from text values.
3. `TotalCharges` is converted from text to a number; invalid or blank values become missing values instead of crashing the program.
4. The data is split into training and test sets while preserving the churn/non-churn ratio.
5. Numeric values are median-imputed. Categorical values are mode-imputed and one-hot encoded.
6. The project compares Logistic Regression and Random Forest using stratified cross-validation and ROC-AUC.
7. The better candidate is trained on training data and evaluated once on the held-out test data.
8. The trained pipeline is saved as `models/churn_model.joblib`; metrics are saved as `reports/metrics.json`.
9. The Streamlit app loads these artifacts, accepts one customer's values, and displays that customer's churn probability and risk band.

## What it demonstrates

- Data cleaning and schema validation for a real-world Telco CSV
- Stratified train/test splitting and cross-validated model selection
- Logistic Regression and Random Forest comparison using ROC-AUC
- Metrics for ROC-AUC, recall, precision, F1, and the confusion matrix
- An interactive dashboard for exploration, performance, and predictions
- Tests for cleaning, schema errors, unknown categories, probability bounds, and missing artifacts

## 3. Dataset

Use the public **IBM Telco Customer Churn** dataset or another CSV with the same schema. The repository does not include the data file.

Place it here:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Important fields include:

| Group | Examples |
| --- | --- |
| Customer profile | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Services | `InternetService`, `OnlineSecurity`, `TechSupport`, `StreamingTV` |
| Charges | `MonthlyCharges`, `TotalCharges` |
| Target | `Churn` (`Yes` or `No`) |

`customerID` is an identifier, so it is deliberately not used as a model feature.

## 4. Project structure

```text
app.py                         Streamlit dashboard
scripts/train.py               Reproducible training command
src/churn_prediction/          Data, model, and inference modules
tests/                         Automated tests
data/                          Local CSV (not committed)
models/                        Generated model artifact (not committed)
reports/                       Generated metrics (not committed)
```

### Main files explained

| File | Purpose |
| --- | --- |
| `src/churn_prediction/data.py` | Defines the schema, validates input files, and cleans customer data. |
| `src/churn_prediction/model.py` | Builds the preprocessing pipeline, compares models, calculates metrics, and saves artifacts. |
| `src/churn_prediction/inference.py` | Validates a single customer and returns prediction probability, risk band, and suggestion. |
| `scripts/train.py` | Command-line entry point used to train the model. |
| `app.py` | Streamlit dashboard with Overview, Explore data, Model performance, and Predict churn pages. |
| `tests/` | Automated checks for core behavior and edge cases. |

## 5. Setup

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

## 6. Train, test, and run

```bash
python scripts/train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python -m pytest -v
streamlit run app.py
```

Training creates `models/churn_model.joblib` and `reports/metrics.json`. Open the displayed local Streamlit URL in a browser.

## 7. Using the dashboard

The sidebar has four pages:

| Page | What it does |
| --- | --- |
| Overview | Explains the project, responsible-use warning, and the training command. |
| Explore data | Shows a data preview, churn rate, contract-vs-churn chart, and tenure/charges chart. |
| Model performance | Displays selected model, ROC-AUC, recall, precision, F1, and confusion matrix. |
| Predict churn | Collects customer details and returns probability, risk band, and an appropriate retention conversation suggestion. |

If the dataset or trained artifacts are missing, the dashboard gives an instruction instead of showing a traceback.

## 8. Reading the results

- **ROC-AUC** shows how well the model ranks churn-risk customers across thresholds.
- **Recall** measures how many actual churners the model catches.
- **Precision** measures how often a predicted churn risk is correct.
- **F1** balances precision and recall.

The dashboard uses a default probability threshold of 0.50. In a real business, this threshold should be chosen using retention-offer cost and customer lifetime value.

### Risk bands

| Probability | Risk band | Suggested action |
| --- | --- | --- |
| Below 35% | Low | Continue consistent service and check in near renewal. |
| 35% to below 65% | Medium | Discuss service experience and whether the plan still fits. |
| 65% and above | High | Prioritize a retention conversation about support, pricing, and contract options. |

These suggestions are examples, not guarantees or automatic decisions.

## 9. Testing

Run all automated tests with:

```bash
python -m pytest -v
```

The tests cover:

- safe conversion of blank `TotalCharges` values;
- useful schema errors when columns are missing;
- required evaluation metrics after training;
- unseen categories during individual prediction;
- churn probability staying between 0 and 1; and
- dashboard behavior when model artifacts do not yet exist.

## 10. Responsible use and limitations

This is an educational decision-support project. Its output is not a guarantee and must not make automatic retention, pricing, or eligibility decisions. Validate models for bias, data drift, privacy, and business impact before any real-world use.

Other limitations:

- Model quality depends on the dataset quality and how representative it is.
- Churn behavior can change over time, so a real model needs monitoring and retraining.
- The 0.50 threshold is a demo default, not a business policy.
- Predictions should be reviewed by people who understand the customer and business context.

## 11. Interview talking points

1. I prevented data leakage by putting cleaning and encoding inside a scikit-learn pipeline fitted on training data only.
2. I compared a transparent baseline (Logistic Regression) against Random Forest and selected by cross-validated ROC-AUC.
3. I reported recall and precision alongside ROC-AUC because missed churners and unnecessary retention offers have different business costs.
4. I built a Streamlit delivery layer that handles missing artifacts gracefully and supports unseen categories at inference time.

### Short project explanation for an interviewer

> “I built an end-to-end telecom customer churn prediction system. I cleaned and validated Telco data, compared Logistic Regression and Random Forest using cross-validated ROC-AUC, and evaluated the selected model on an untouched test set. I then deployed the workflow as a Streamlit dashboard where users can explore churn patterns and assess an individual customer's churn risk. The system provides probability-based decision support rather than automatic decisions, and I added automated tests for common data and inference edge cases.”
