# Customer Churn Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Telco customer-churn classifier and Streamlit app for exploration, evaluation, and individual risk predictions.

**Architecture:** A small package separates data cleaning, model selection, and inference. A CLI trains and stores a scikit-learn pipeline plus JSON metrics; Streamlit consumes those artifacts.

**Tech Stack:** Python 3.10+, pandas, scikit-learn, joblib, Streamlit, Plotly, pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-customer-churn-prediction-design.md`

## Global Constraints

- Use a Telco Customer Churn-compatible CSV; do not commit third-party source data.
- Trim strings, parse `TotalCharges` safely, and exclude `customerID` from features.
- Fit preprocessing only on stratified training data.
- Compare regularized Logistic Regression and Random Forest by cross-validated ROC-AUC; report held-out ROC-AUC, recall, precision, F1, and confusion matrix.
- Display 0.50 as the default threshold and describe outputs as decision support, not automated decision-making.
- Git-ignore generated data, models, reports, virtual environments, and caches.

## Review Focus

- Blank `TotalCharges` must become missing numeric data; test `test_clean_telco_data_converts_blank_total_charges_to_nan` in Task 1.
- Missing required schema columns must raise an actionable error; test `test_validate_dataframe_reports_missing_columns` in Task 1.
- Unknown categories must remain scoreable; test `test_predict_churn_accepts_unknown_category` in Task 3.
- Probability must be finite and within [0, 1]; test `test_predict_churn_returns_bounded_probability` in Task 3.
- Missing artifact files must show guidance, not a traceback; test `test_load_artifacts_returns_none_for_missing_files` in Task 4.

---

## File Structure

- `src/churn_prediction/data.py`: schema constants, loading, validation, cleaning.
- `src/churn_prediction/model.py`: preprocessing, candidate scoring, evaluation, persistence.
- `src/churn_prediction/inference.py`: validated single-customer scoring.
- `scripts/train.py`: training CLI.
- `app.py`: Streamlit UI and artifact loading.
- `tests/`: module-level behavior tests.

### Task 1: Scaffold and data contract

**Files:** Create `.gitignore`, `requirements.txt`, `src/churn_prediction/__init__.py`, `src/churn_prediction/data.py`, and `tests/test_data.py`.

**Interfaces:** Produce `FEATURE_COLUMNS: list[str]`, `TARGET_COLUMN: str`, `SchemaError(ValueError)`, `load_telco_data(path: str | Path) -> pd.DataFrame`, `validate_telco_dataframe(frame: pd.DataFrame, require_target: bool = True) -> None`, and `clean_telco_data(frame: pd.DataFrame) -> pd.DataFrame`.

- [ ] **Step 1: Write failing tests** — `test_clean_telco_data_converts_blank_total_charges_to_nan` asserts blank becomes `NaN` and `"29.85"` becomes `29.85`; `test_validate_dataframe_reports_missing_columns` expects `SchemaError("missing required columns")` for a target-only frame.
- [ ] **Step 2: Run `pytest tests/test_data.py -v`** — expect FAIL because the module is absent.
- [ ] **Step 3: Implement the data contract** — declare Telco predictors excluding `customerID`; trim object values, parse `TotalCharges` with `errors="coerce"`, and report every missing required column.
- [ ] **Step 4: Add dependencies and ignores** — include declared runtime/test packages and ignore `.venv/`, caches, `data/*.csv`, `models/`, and `reports/`.
- [ ] **Step 5: Run `pytest tests/test_data.py -v`** — expect PASS.
- [ ] **Step 6: Commit** — `git add .gitignore requirements.txt src/churn_prediction tests/test_data.py` then `git commit -m "add churn data contract"`.

### Task 2: Training and evaluation

**Files:** Create `src/churn_prediction/model.py`, `scripts/train.py`, and `tests/test_model.py`.

**Interfaces:** Consume Task 1 exports. Produce `train_and_evaluate(frame: pd.DataFrame, random_state: int = 42) -> tuple[Pipeline, dict]` and `save_artifacts(model: Pipeline, metrics: dict, model_path: str | Path, metrics_path: str | Path) -> None`.

- [ ] **Step 1: Write a failing test** — `test_train_and_evaluate_returns_required_metrics` trains a synthetic Telco frame and asserts keys `selected_model`, `roc_auc`, `recall`, `precision`, `f1`, `confusion_matrix`, with `0 <= roc_auc <= 1`.
- [ ] **Step 2: Run `pytest tests/test_model.py::test_train_and_evaluate_returns_required_metrics -v`** — expect FAIL because the function is absent.
- [ ] **Step 3: Implement training** — use a `ColumnTransformer` with median numeric and mode/one-hot (`handle_unknown="ignore"`) categorical processing; stratify split and CV; compare `LogisticRegression(max_iter=2000)` and `RandomForestClassifier(random_state=random_state)` on ROC-AUC; evaluate selected pipeline on test data.
- [ ] **Step 4: Implement persistence and CLI** — `scripts/train.py` accepts `--data`, `--model-output` defaulting to `models/churn_model.joblib`, and `--metrics-output` defaulting to `reports/metrics.json`; create parents and print metrics JSON.
- [ ] **Step 5: Run `pytest tests/test_model.py -v`** — expect PASS.
- [ ] **Step 6: Commit** — stage model, script, tests and commit `add churn model training pipeline`.

### Task 3: Single-customer inference

**Files:** Create `src/churn_prediction/inference.py` and `tests/test_inference.py`.

**Interfaces:** Consume a Task 2 pipeline and `FEATURE_COLUMNS`. Produce `PredictionInputError(ValueError)` and `predict_churn(model: Pipeline, customer: Mapping[str, object], threshold: float = 0.50) -> dict[str, object]` with `probability`, `will_churn`, `risk_band`, and `suggestion`.

- [ ] **Step 1: Write failing tests** — mutate `InternetService` to `Satellite` and expect a boolean prediction; assert all predictions lie in [0, 1].
- [ ] **Step 2: Run `pytest tests/test_inference.py -v`** — expect FAIL because the module is absent.
- [ ] **Step 3: Implement inference** — require each feature, preserve declared feature order in a one-row DataFrame, call `predict_proba`, use risk bands Low <0.35, Medium <0.65, High otherwise, and return non-guaranteed retention guidance.
- [ ] **Step 4: Run `pytest tests/test_inference.py -v`** — expect PASS.
- [ ] **Step 5: Commit** — stage the module/tests and commit `add churn risk inference`.

### Task 4: Streamlit dashboard

**Files:** Create `app.py` and `tests/test_app.py`.

**Interfaces:** Consume data loader, model/metrics artifacts, and `predict_churn`. Produce `load_artifacts(model_path: str | Path, metrics_path: str | Path) -> tuple[Pipeline | None, dict | None]`.

- [ ] **Step 1: Write a failing test** — `test_load_artifacts_returns_none_for_missing_files` asserts two absent paths return `(None, None)`.
- [ ] **Step 2: Run `pytest tests/test_app.py::test_load_artifacts_returns_none_for_missing_files -v`** — expect FAIL because `app.py` is absent.
- [ ] **Step 3: Implement dashboard** — sidebar pages: Overview, Explore data, Model performance, Predict churn. Show summary/churn rate/two Plotly charts when data exists; performance metrics/confusion matrix when metrics exist; typed controls for every feature and result probability/risk/suggestion. Missing artifacts display the exact train command.
- [ ] **Step 4: Run `pytest tests/test_app.py -v`** — expect PASS.
- [ ] **Step 5: Smoke test `streamlit run app.py`** — expect readable missing-data/artifact states with no traceback.
- [ ] **Step 6: Commit** — stage app/tests and commit `add churn prediction dashboard`.

### Task 5: Documentation, verification, and GitHub handoff

**Files:** Create `README.md`, `data/.gitkeep`, `models/.gitkeep`, `reports/.gitkeep`; modify `.gitignore`.

**Interfaces:** Consume all preceding paths and commands. Produce a complete setup/training/demo guide.

- [ ] **Step 1: Write README** — purpose, features, architecture, compatible CSV, setup, train/test/app commands, metric interpretation, responsible-use limitations, screenshot placeholder, and interview talking points.
- [ ] **Step 2: Retain ignored directories** — add `.gitkeep` files and exemptions so placeholders are tracked but generated contents remain ignored.
- [ ] **Step 3: Run `pytest -v`** — expect all tests PASS.
- [ ] **Step 4: Run `python -m compileall src scripts app.py`** — expect no syntax errors.
- [ ] **Step 5: Inspect and commit** — run `git status --short`, then stage documentation and commit `document churn prediction project`.
- [ ] **Step 6: Push to GitHub** — confirm the repository URL and authentication, set/add `origin`, then run `git push -u origin main`.

## Self-review

- Spec coverage: Tasks 1–3 implement data, model choice, metrics, persistence, and responsible inference; Task 4 delivers all required app views; Task 5 handles documentation, validation, and GitHub handoff.
- Type consistency: `FEATURE_COLUMNS` drives training and inference; Task 2 pipeline is accepted by Task 3; Task 2 artifacts are read by Task 4.
- Review Focus: all five expected failure classes map to named tests.
- Proportion: tasks specify interfaces, behavior, commands, and checks without dictating implementation bodies.
