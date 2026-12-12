# Customer Churn Prediction — Design

## Intent

Create a placement-ready machine-learning project that predicts whether a telecom customer is likely to churn. It should be easy to demonstrate in an interview: users can explore the data, enter a customer's details, receive a prediction with a probability, and understand practical retention suggestions.

## Goals

- Train, evaluate, and persist a reproducible binary-classification model on a Telco Customer Churn-compatible CSV dataset.
- Provide a Streamlit web app with an overview, data exploration, model performance, and an individual prediction form.
- Evaluate multiple model candidates and select one using cross-validated ROC-AUC, while reporting recall, precision, F1, and a confusion matrix on a held-out test set.
- Produce explainable, responsible outputs: probability, risk band, feature-level explanation where supported, and non-guaranteed retention suggestions.
- Include automated tests, a clear README, dependency definitions, and GitHub-friendly repository hygiene.

## Non-goals

- Production authentication, database storage, real-time retraining, API hosting, or automated decision-making.
- Using protected/sensitive personal data in predictions. The demo dataset is illustrative and predictions are decision support only.

## Constraints and assumptions

- The project starts in an empty repository.
- Python 3.10+ is the target runtime.
- The user will add a Telco Customer Churn-compatible CSV before training, or use the documented download route. The repository will not commit a third-party dataset.
- Training is run locally through a command; the app loads the generated model artifact.

## Approaches considered

1. Notebook-only analysis: fastest to build, but gives a weaker interview demo and no interactive prediction experience.
2. Streamlit app with reproducible ML pipeline: selected. It demonstrates analytics, modeling, user-facing delivery, testing, and documentation in one compact project.
3. Full API plus React frontend: more production-like, but unnecessary infrastructure for a mini-project and distracts from the ML story.

## Technical design

### Repository layout

```text
customer-churn-prediction/
  app.py                       # Streamlit interface
  src/churn_prediction/
    data.py                    # load/validate/clean data
    features.py                # feature schema and transformations
    model.py                   # training, selection, evaluation, persistence
    inference.py               # validated single-customer prediction
  scripts/train.py             # command-line training entry point
  tests/                       # unit tests for data and inference behavior
  data/                        # ignored local datasets
  models/                      # ignored generated artifacts
  reports/                     # ignored generated metrics/charts
  requirements.txt
  README.md
  .gitignore
```

### Data pipeline

- Accept the IBM/Kaggle Telco schema, normalize whitespace, convert `TotalCharges` safely to numeric, and remove the identifier column from model features.
- Validate that the target `Churn` and required model columns are present. Surface actionable errors rather than failing silently.
- Use a stratified train/test split; fit all preprocessing only on training data.
- Encode categorical fields with `OneHotEncoder(handle_unknown="ignore")`; impute numeric values with the median and categorical values with the mode.

### Modeling and evaluation

- Compare regularized Logistic Regression and Random Forest in a scikit-learn pipeline using stratified cross-validation.
- Select by mean ROC-AUC; retain an evaluation report on a fixed held-out test split.
- Generate a probability and classify at threshold 0.50 for the default demo. Report that thresholds should change with business retention cost.
- Persist the selected pipeline and a JSON metrics report using joblib/standard JSON.

### Streamlit experience

```text
Sidebar: Overview | Explore data | Model performance | Predict churn

Predict churn
  Contract [Month-to-month]  Tenure [12]  Monthly charges [79.50]
  ... remaining supported customer fields ...
  [Assess churn risk]

  Result: High risk — 72% predicted probability
  Suggested conversation: review month-to-month pricing or support concerns.
  Note: demo decision support; not an automated retention decision.
```

- The app reads an optional local data file for exploration and model artifacts for prediction.
- If artifacts are absent, it presents exact train instructions rather than a traceback.
- Exploration includes dataset summary, churn rate, and at least two simple relevant visualizations.
- Performance view reads persisted metrics and explains the metrics in plain language.
- Prediction form captures all feature fields used by the model via typed controls and validates inputs before inference.

### Quality and GitHub handoff

- Unit tests cover cleaning `TotalCharges`, rejecting missing schema columns, preserving unknown categories during inference, and probability output bounds.
- `README.md` explains setup, dataset placement, training, test, app launch, results interpretation, limitations, screenshots placeholder, and interview talking points.
- `.gitignore` excludes virtual environments, caches, local data, trained model artifacts, and generated reports.
- Before GitHub push: run tests, inspect git status/diff, initialize repository if needed, create an initial commit, configure or obtain the intended remote, and push only after remote/authorization is available. The actual remote account/repository is the user's choice.

## Implementation phases

1. Scaffold repository, dependency list, data schema/cleaning, and tests.
2. Implement reproducible training, model comparison, metrics, and artifact persistence.
3. Build the Streamlit exploration/performance/prediction app.
4. Add documentation, run all verification, and prepare a clean Git commit.
5. Connect the user-selected GitHub repository and push.

## Builder review

Reviewed as the implementer. No missing user decision blocks Phases 1–4. The only external prerequisite is a compatible CSV dataset for actual model training and a GitHub repository/authorization for the final push. The scaffold and application will gracefully explain both prerequisites.
