import pandas as pd

from churn_prediction.data import FEATURE_COLUMNS
from churn_prediction.model import train_and_evaluate


def make_telco_frame(rows: int = 80) -> pd.DataFrame:
    records = []
    for index in range(rows):
        churn = index % 2 == 0
        records.append(
            {
                "gender": "Female" if index % 3 else "Male",
                "SeniorCitizen": index % 2,
                "Partner": "Yes" if index % 3 else "No",
                "Dependents": "No" if index % 4 else "Yes",
                "tenure": 2 + (index % 60),
                "PhoneService": "Yes",
                "MultipleLines": "No" if index % 3 else "Yes",
                "InternetService": "Fiber optic" if churn else "DSL",
                "OnlineSecurity": "No" if churn else "Yes",
                "OnlineBackup": "Yes" if index % 2 else "No",
                "DeviceProtection": "No" if index % 3 else "Yes",
                "TechSupport": "No" if churn else "Yes",
                "StreamingTV": "Yes" if index % 2 else "No",
                "StreamingMovies": "No" if index % 3 else "Yes",
                "Contract": "Month-to-month" if churn else "Two year",
                "PaperlessBilling": "Yes" if churn else "No",
                "PaymentMethod": "Electronic check" if churn else "Mailed check",
                "MonthlyCharges": 80.0 if churn else 35.0,
                "TotalCharges": str(160.0 + index * 20),
                "Churn": "Yes" if churn else "No",
            }
        )
    return pd.DataFrame(records)[FEATURE_COLUMNS + ["Churn"]]


def test_train_and_evaluate_returns_required_metrics():
    _, metrics = train_and_evaluate(make_telco_frame(), random_state=7)

    assert {
        "selected_model",
        "roc_auc",
        "recall",
        "precision",
        "f1",
        "confusion_matrix",
    } <= metrics.keys()
    assert 0 <= metrics["roc_auc"] <= 1
