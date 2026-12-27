"""Leakage-safe employee attrition modeling and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Attrition"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

EXCLUDED_COLUMNS = {
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
}


def validate_modeling_data(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> None:
    """Validate dataset structure and target values before modeling."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Input dataset is empty.")

    if dataframe.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' is missing.")

    if dataframe[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    observed_labels = set(dataframe[target_column].unique())
    expected_labels = {NEGATIVE_LABEL, POSITIVE_LABEL}

    if observed_labels != expected_labels:
        raise ValueError(
            f"Target must contain exactly {expected_labels}; "
            f"found {observed_labels}."
        )

    class_counts = dataframe[target_column].value_counts()

    if class_counts.min() < CV_SPLITS:
        raise ValueError(
            f"Each target class must contain at least {CV_SPLITS} "
            "samples for stratified cross-validation."
        )


def prepare_features(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Separate target, remove identifier/constants, and identify feature types."""
    validate_modeling_data(dataframe, target_column)

    excluded = EXCLUDED_COLUMNS.intersection(dataframe.columns)
    feature_frame = dataframe.drop(
        columns=[target_column, *sorted(excluded)],
    ).copy()

    if feature_frame.empty:
        raise ValueError("No usable feature columns remain.")

    constant_columns = [
        column
        for column in feature_frame.columns
        if feature_frame[column].nunique(dropna=False) <= 1
    ]

    feature_frame = feature_frame.drop(columns=constant_columns)

    if feature_frame.empty:
        raise ValueError("All feature columns are constant or unusable.")

    numeric_columns = feature_frame.select_dtypes(
        include=["number"],
    ).columns.tolist()

    categorical_columns = [
        column
        for column in feature_frame.columns
        if column not in numeric_columns
    ]

    target = dataframe[target_column].map(
        {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1},
    ).astype(int)

    return (
        feature_frame,
        target,
        numeric_columns,
        categorical_columns,
    )


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build preprocessing that is fitted only on each training fold."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ],
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ],
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_columns:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns),
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns),
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_models(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Pipeline]:
    """Create baseline and ensemble models with leakage-safe preprocessing."""
    models: dict[str, Pipeline] = {}

    logistic_preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns,
    )
    models["logistic_regression"] = Pipeline(
        steps=[
            ("preprocessor", logistic_preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ],
    )

    forest_preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns,
    )
    models["random_forest"] = Pipeline(
        steps=[
            ("preprocessor", forest_preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=400,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ],
    )

    return models


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_probability: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate binary predictions at a specified probability threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    actual = np.asarray(y_true, dtype=int)
    probability = np.asarray(y_probability, dtype=float)

    if actual.ndim != 1 or probability.ndim != 1:
        raise ValueError("Actual labels and probabilities must be 1D arrays.")

    if len(actual) == 0 or len(actual) != len(probability):
        raise ValueError("Actual labels and probabilities must have equal nonzero length.")

    if not np.isfinite(probability).all():
        raise ValueError("Probabilities contain non-finite values.")

    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Actual labels must be binary 0/1.")

    predicted = (probability >= threshold).astype(int)

    if y_pred is not None:
        supplied_predictions = np.asarray(y_pred, dtype=int)
        if supplied_predictions.shape != predicted.shape:
            raise ValueError("Predicted labels have an invalid shape.")
        if not np.array_equal(supplied_predictions, predicted):
            raise ValueError(
                "Predicted labels do not match the supplied threshold "
                "and probabilities."
            )

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(actual, probability)),
        "average_precision": float(average_precision_score(actual, probability)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "confusion_matrix": {
            "labels": ["No Attrition (0)", "Attrition (1)"],
            "matrix": matrix.tolist(),
        },
    }


def get_feature_importance(
    fitted_pipeline: Pipeline,
) -> pd.DataFrame:
    """Extract transformed-feature importance or absolute LR coefficients."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    classifier = fitted_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
        importance_type = "random_forest_importance"
    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_[0])
        importance_type = "absolute_logistic_coefficient"
    else:
        raise TypeError("Classifier does not expose supported importance values.")

    result = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
            "importance_type": importance_type,
        },
    )

    return result.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)


def run_modeling(
    data_path: str | Path,
    output_dir: str | Path = "reports/modeling",
) -> dict[str, Any]:
    """Train, cross-validate, compare, evaluate, and persist model artifacts."""
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(data_path)
    validate_modeling_data(dataframe)

    features, target, numeric_columns, categorical_columns = prepare_features(
        dataframe,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = build_models(numeric_columns, categorical_columns)
    cv_results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "balanced_accuracy": "balanced_accuracy",
    }

    for model_name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        cv_results[model_name] = {
            metric: {
                "mean": float(np.mean(scores[f"test_{metric}"])),
                "std": float(np.std(scores[f"test_{metric}"], ddof=1)),
            }
            for metric in scoring
        }

        pipeline.fit(x_train, y_train)
        fitted_models[model_name] = pipeline

    best_model_name = max(
        cv_results,
        key=lambda name: cv_results[name]["average_precision"]["mean"],
    )
    best_pipeline = fitted_models[best_model_name]

    test_probability = best_pipeline.predict_proba(x_test)[:, 1]
    test_prediction = (test_probability >= 0.5).astype(int)

    test_metrics = evaluate_predictions(
        y_test,
        test_prediction,
        test_probability,
        threshold=0.5,
    )

    employee_ids = (
        dataframe.loc[x_test.index, "EmployeeNumber"].to_numpy()
        if "EmployeeNumber" in dataframe.columns
        else x_test.index.to_numpy()
    )

    predictions = pd.DataFrame(
        {
            "employee_id": employee_ids,
            "actual_attrition": y_test.to_numpy(),
            "predicted_attrition": test_prediction,
            "attrition_probability": test_probability,
        },
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    importance = get_feature_importance(best_pipeline)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    joblib.dump(
        best_pipeline,
        output_dir / "best_model_pipeline.joblib",
    )

    report: dict[str, Any] = {
        "dataset": str(data_path),
        "dataset_rows": len(dataframe),
        "feature_count": int(features.shape[1]),
        "target": TARGET_COLUMN,
        "positive_class": POSITIVE_LABEL,
        "positive_class_prevalence": float(target.mean()),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cross_validation_folds": CV_SPLITS,
        "selection_metric": "average_precision",
        "selected_model": best_model_name,
        "cross_validation": cv_results,
        "held_out_test_metrics": test_metrics,
        "limitations": [
            "Dataset is synthetic and static, not actual employee records.",
            "Results describe associations and predictive performance, not causality.",
            "A single held-out split provides limited uncertainty information.",
            "Class-weighted models may produce poorly calibrated probabilities.",
            "Threshold 0.5 is a baseline and is not an optimized business threshold.",
            "Feature importance does not establish causal influence.",
        ],
    }

    with (output_dir / "modeling_report.json").open(
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(report, report_file, indent=2)

    return report


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise model comparison and held-out evaluation summary."""
    print("\nHR ATTRITION MODELING SUMMARY")
    print("=" * 34)
    print(f"Dataset rows: {report['dataset_rows']}")
    print(f"Features: {report['feature_count']}")
    print(f"Selected model: {report['selected_model']}")
    print("\nCross-validation Average Precision:")

    for model_name, metrics in report["cross_validation"].items():
        mean = metrics["average_precision"]["mean"]
        std = metrics["average_precision"]["std"]
        print(f"  {model_name}: {mean:.4f} ± {std:.4f}")

    print("\nHeld-out test metrics:")
    for metric, value in report["held_out_test_metrics"].items():
        if metric != "confusion_matrix":
            print(f"  {metric}: {value:.4f}")

    print("\nArtifacts saved to reports/modeling/")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate HR attrition models.",
    )
    parser.add_argument(
        "--data",
        default="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        help="Path to the HR attrition CSV dataset.",
    )
    parser.add_argument(
        "--output",
        default="reports/modeling",
        help="Directory for model and report artifacts.",
    )
    args = parser.parse_args()

    report = run_modeling(args.data, args.output)
    print_summary(report)


if __name__ == "__main__":
    main()
