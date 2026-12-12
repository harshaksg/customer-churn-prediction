"""Interactive Streamlit dashboard for Telco customer churn prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from churn_prediction.data import FEATURE_COLUMNS, load_telco_data
from churn_prediction.inference import PredictionInputError, predict_churn


def load_artifacts(model_path: str | Path, metrics_path: str | Path):
    """Load model and metrics together, or return empty values if unavailable."""
    model_file, metrics_file = Path(model_path), Path(metrics_path)
    if not model_file.exists() or not metrics_file.exists():
        return None, None
    return joblib.load(model_file), json.loads(metrics_file.read_text(encoding="utf-8"))


def _load_optional_data() -> pd.DataFrame | None:
    data_path = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    return load_telco_data(data_path) if data_path.exists() else None


def _input_value(column: str):
    numeric_defaults = {"SeniorCitizen": 0, "tenure": 12, "MonthlyCharges": 70.0, "TotalCharges": 840.0}
    options = {
        "gender": ["Female", "Male"], "Partner": ["No", "Yes"], "Dependents": ["No", "Yes"],
        "PhoneService": ["No", "Yes"], "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "Yes", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    }
    if column == "SeniorCitizen":
        return st.selectbox(column, [0, 1])
    if column in {"tenure"}:
        return st.number_input(column, min_value=0, max_value=72, value=numeric_defaults[column], step=1)
    if column in {"MonthlyCharges", "TotalCharges"}:
        return st.number_input(column, min_value=0.0, value=numeric_defaults[column], step=1.0)
    return st.selectbox(column, options[column])


def main() -> None:
    st.set_page_config(page_title="ChurnLens", page_icon="📉", layout="wide")
    st.title("ChurnLens — Customer Churn Prediction")
    page = st.sidebar.radio("Navigate", ["Overview", "Explore data", "Model performance", "Predict churn"])
    data = _load_optional_data()
    model, metrics = load_artifacts("models/churn_model.joblib", "reports/metrics.json")

    if page == "Overview":
        st.write("A placement-ready ML dashboard that estimates telecom customer churn risk.")
        st.info("Predictions are decision support only; they must not be used as automated retention decisions.")
        st.code("python scripts/train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv", language="bash")
    elif page == "Explore data":
        if data is None:
            st.warning("Add the compatible CSV to data/ to explore it here.")
        else:
            st.dataframe(data.head())
            st.metric("Churn rate", f"{(data['Churn'].eq('Yes').mean() * 100):.1f}%")
            left, right = st.columns(2)
            left.plotly_chart(px.histogram(data, x="Contract", color="Churn", barmode="group"), use_container_width=True)
            right.plotly_chart(px.scatter(data, x="tenure", y="MonthlyCharges", color="Churn"), use_container_width=True)
    elif page == "Model performance":
        if metrics is None:
            st.warning("Train the model first to view metrics.")
        else:
            st.subheader(f"Selected model: {metrics['selected_model'].replace('_', ' ').title()}")
            columns = st.columns(4)
            for container, key in zip(columns, ["roc_auc", "recall", "precision", "f1"]):
                container.metric(key.replace("_", " ").upper(), f"{metrics[key]:.3f}")
            st.write("Confusion matrix (rows: actual, columns: predicted):", metrics["confusion_matrix"])
    else:
        if model is None:
            st.warning("Model artifacts are missing. Train the model with the command on the Overview page.")
            return
        st.caption("Enter customer details. The default decision threshold is 0.50.")
        customer = {}
        with st.form("prediction_form"):
            form_columns = st.columns(3)
            for index, feature in enumerate(FEATURE_COLUMNS):
                with form_columns[index % 3]:
                    customer[feature] = _input_value(feature)
            submitted = st.form_submit_button("Assess churn risk")
        if submitted:
            try:
                result = predict_churn(model, customer)
                st.metric("Predicted churn probability", f"{result['probability']:.1%}")
                st.subheader(f"{result['risk_band']} risk")
                st.write(result["suggestion"])
            except PredictionInputError as error:
                st.error(str(error))


if __name__ == "__main__":
    main()
