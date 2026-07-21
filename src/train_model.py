"""Train a baseline machine-learning model for predictive maintenance."""

from pathlib import Path

import joblib

import pandas as pd

from sklearn.dummy import DummyClassifier

from sklearn.inspection import permutation_importance

# Import the preprocessing tools required to handle mixed data types.
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Import the machine-learning model and pipeline utilities.
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

# Import evaluation metrics that will be used after model training.
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# Locate the project root directory from the current Python file.
# This script is inside "src", so parents[1] points to the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Construct a platform-independent path to the raw dataset.
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


# Select only the operational measurements available before a failure occurs.
# UID and Product ID are identifiers and are not useful predictive features.
# TWF, HDF, PWF, OSF, and RNF are excluded to prevent target leakage because
# they directly indicate specific failure modes.
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Define the binary prediction target:
# 0 represents normal operation and 1 represents machine failure.
TARGET_COLUMN = "Machine failure"


# Load the raw CSV file into a pandas DataFrame.
data = pd.read_csv(DATA_PATH)

# Separate the predictive features (X) from the target variable (y).
X = data[FEATURE_COLUMNS].copy()
y = data[TARGET_COLUMN].copy()


# Split the dataset into training and testing subsets.
# Twenty percent of the data is kept unseen for final model evaluation.
# Stratification preserves the 3.39% failure rate in both subsets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# Identify categorical and numerical features for separate preprocessing.
CATEGORICAL_FEATURES = ["Type"]
NUMERICAL_FEATURES = [
    column
    for column in FEATURE_COLUMNS
    if column not in CATEGORICAL_FEATURES
]


# Convert the categorical "Type" feature into numerical indicator columns.
# Numerical measurements are passed to the model without modification.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES,
        ),
        ("numerical", "passthrough", NUMERICAL_FEATURES),
    ]
)


# Create an end-to-end pipeline that first preprocesses the data and then
# trains a Random Forest classifier.
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                # Build 300 decision trees to improve prediction stability.
                n_estimators=300,

                # Give additional importance to the minority failure class.
                class_weight="balanced",

                # Make the training result reproducible.
                random_state=42,

                # Use all available CPU cores during model training.
                n_jobs=-1,
            ),
        ),
    ]
)


# Train the complete preprocessing and classification pipeline.
print("Training model...")

model.fit(X_train, y_train)

print("Training completed successfully.")

# Predict the final class for each test sample:
# 0 represents normal operation and 1 represents machine failure.
y_pred = model.predict(X_test)

# Estimate the probability of machine failure for each test sample.
# The second column contains the predicted probability of class 1.
y_probability = model.predict_proba(X_test)[:, 1]

# Display the confusion matrix to show correct and incorrect predictions.
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Report precision, recall, F1-score, and support for each class.
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        digits=3,
        zero_division=0,
    )
)

# Evaluate how well the model ranks failures above normal observations.
roc_auc = roc_auc_score(y_test, y_probability)

# Evaluate failure detection while accounting for the imbalanced target.
average_precision = average_precision_score(y_test, y_probability)

print(f"ROC-AUC: {roc_auc:.3f}")
print(f"Average precision: {average_precision:.3f}")

# Train a naive baseline that always predicts the majority class.
# This comparison shows why accuracy alone is misleading for imbalanced data.
baseline = DummyClassifier(
    strategy="most_frequent",
    random_state=42,
)

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)
baseline_probability = baseline.predict_proba(X_test)[:, 1]

baseline_accuracy = (baseline_pred == y_test).mean()
baseline_roc_auc = roc_auc_score(y_test, baseline_probability)
baseline_average_precision = average_precision_score(
    y_test,
    baseline_probability,
)

print("\nNaive baseline results:")
print(f"Baseline accuracy: {baseline_accuracy:.3f}")
print(f"Baseline ROC-AUC: {baseline_roc_auc:.3f}")
print(f"Baseline average precision: {baseline_average_precision:.3f}")

# Create five stratified folds so that each fold preserves the failure ratio.
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

# Define evaluation metrics suitable for an imbalanced classification problem.
cross_validation_scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

print("\nRunning 5-fold cross-validation...")

# Train and evaluate a fresh copy of the complete pipeline on each fold.
cross_validation_results = cross_validate(
    model,
    X,
    y,
    cv=cross_validation,
    scoring=cross_validation_scoring,
    n_jobs=1,
)

print("\n5-fold cross-validation results:")

# Report the mean score and variability across the five folds.
for metric_name in cross_validation_scoring:
    metric_scores = cross_validation_results[f"test_{metric_name}"]

    print(
        f"{metric_name}: "
        f"{metric_scores.mean():.3f} +/- {metric_scores.std():.3f}"
    )

# Measure how much each input feature contributes to failure prediction.
# Each feature is shuffled repeatedly and the resulting performance drop
# is measured on the unseen test set using average precision.
print("\nCalculating permutation feature importance...")

permutation_results = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=20,
    random_state=42,
    n_jobs=-1,
)

feature_importance = pd.Series(
    permutation_results.importances_mean,
    index=FEATURE_COLUMNS,
).sort_values(ascending=False)

print("\nPermutation feature importance:")
print(feature_importance)

# Retrain the final pipeline on all available data after evaluation.
# The reported test and cross-validation results remain based on unseen data.
print("\nRetraining the final model on the complete dataset...")

model.fit(X, y)

# Create the model directory automatically if it does not already exist.
MODEL_DIRECTORY = PROJECT_ROOT / "models"
MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)

# Save the complete preprocessing and prediction pipeline.
MODEL_PATH = MODEL_DIRECTORY / "predictive_maintenance_model.joblib"
joblib.dump(model, MODEL_PATH)

print(f"Final model saved to: {MODEL_PATH}")