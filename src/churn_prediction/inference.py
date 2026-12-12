"""Validated one-customer churn predictions."""

from collections.abc import Mapping

import pandas as pd
from sklearn.pipeline import Pipeline

from churn_prediction.data import FEATURE_COLUMNS


class PredictionInputError(ValueError):
    """Raised when an individual prediction input is incomplete."""


def _risk_details(probability: float) -> tuple[str, str]:
    if probability < 0.35:
        return "Low", "Continue delivering consistent service and check in at renewal time."
    if probability < 0.65:
        return "Medium", "Invite the customer to discuss service experience and plan fit."
    return "High", "Prioritize a retention conversation about support, pricing, and contract options."


def predict_churn(
    model: Pipeline, customer: Mapping[str, object], threshold: float = 0.50
) -> dict[str, object]:
    """Score one customer and return decision-support information."""
    missing_columns = [column for column in FEATURE_COLUMNS if column not in customer]
    if missing_columns:
        raise PredictionInputError(
            "missing customer fields: " + ", ".join(missing_columns)
        )
    if not 0 <= threshold <= 1:
        raise PredictionInputError("threshold must be between 0 and 1")

    customer_frame = pd.DataFrame([{column: customer[column] for column in FEATURE_COLUMNS}])
    probability = float(model.predict_proba(customer_frame)[0, 1])
    risk_band, suggestion = _risk_details(probability)
    return {
        "probability": probability,
        "will_churn": bool(probability >= threshold),
        "risk_band": risk_band,
        "suggestion": suggestion,
    }
