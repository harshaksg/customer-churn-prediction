"""Train a churn model from a compatible Telco CSV."""

import argparse
import json

from churn_prediction.data import load_telco_data
from churn_prediction.model import save_artifacts, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Telco churn model.")
    parser.add_argument("--data", required=True, help="Path to Telco churn CSV")
    parser.add_argument("--model-output", default="models/churn_model.joblib")
    parser.add_argument("--metrics-output", default="reports/metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_telco_data(args.data)
    model, metrics = train_and_evaluate(frame)
    save_artifacts(model, metrics, args.model_output, args.metrics_output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
