"""Data contract and cleaning utilities for Telco Customer Churn data."""

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


class SchemaError(ValueError):
    """Raised when a dataframe cannot support Telco churn training or scoring."""


def validate_telco_dataframe(frame: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that the required Telco columns exist in *frame*."""
    required_columns = list(FEATURE_COLUMNS)
    if require_target:
        required_columns.append(TARGET_COLUMN)

    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise SchemaError(
            "missing required columns: " + ", ".join(missing_columns)
        )


def clean_telco_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with string fields trimmed and TotalCharges made numeric."""
    cleaned = frame.copy()
    for column in cleaned.select_dtypes(include="object").columns:
        cleaned[column] = cleaned[column].str.strip()

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"], errors="coerce"
        )
    return cleaned


def load_telco_data(path: str | Path) -> pd.DataFrame:
    """Load, validate, and clean a compatible Telco churn CSV file."""
    frame = pd.read_csv(path)
    validate_telco_dataframe(frame)
    return clean_telco_data(frame)
