"""Model training, evaluation, and persistence for churn prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from churn_prediction.data import FEATURE_COLUMNS, TARGET_COLUMN, clean_telco_data, validate_telco_dataframe


def _build_pipeline(classifier: object, numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def train_and_evaluate(
    frame: pd.DataFrame, random_state: int = 42
) -> tuple[Pipeline, dict[str, object]]:
    """Select a pipeline by cross-validated ROC-AUC and evaluate it once."""
    validate_telco_dataframe(frame)
    cleaned = clean_telco_data(frame)
    features = cleaned[FEATURE_COLUMNS]
    target = cleaned[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    if target.isna().any():
        raise ValueError("Churn values must be 'Yes' or 'No'")

    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in FEATURE_COLUMNS if column not in numeric_columns]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=random_state,
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores: dict[str, float] = {}
    pipelines: dict[str, Pipeline] = {}
    for name, classifier in candidates.items():
        pipeline = _build_pipeline(classifier, numeric_columns, categorical_columns)
        scores[name] = float(cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="roc_auc").mean())
        pipelines[name] = pipeline

    selected_model = max(scores, key=scores.get)
    model = pipelines[selected_model].fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    metrics: dict[str, object] = {
        "selected_model": selected_model,
        "cross_validation_roc_auc": scores[selected_model],
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    return model, metrics


def save_artifacts(
    model: Pipeline,
    metrics: dict[str, object],
    model_path: str | Path,
    metrics_path: str | Path,
) -> None:
    """Persist a fitted pipeline and JSON-safe evaluation metrics."""
    model_destination = Path(model_path)
    metrics_destination = Path(metrics_path)
    model_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_destination)
    metrics_destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
