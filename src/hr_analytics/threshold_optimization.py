"""Leakage-safe threshold optimization and employee attrition risk segmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from hr_analytics.modeling import (
    CV_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    build_models,
    evaluate_predictions,
    prepare_features,
    validate_modeling_data,
)

DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

RISK_BANDS = {
    "low": {"minimum": 0.0, "maximum_exclusive": 0.25},
    "moderate": {"minimum": 0.25, "maximum_exclusive": 0.50},
    "high": {"minimum": 0.50, "maximum_exclusive": 1.01},
}


def validate_thresholds(thresholds: list[float] | np.ndarray) -> np.ndarray:
    """Validate and normalize candidate probability thresholds."""
    values = np.asarray(thresholds, dtype=float)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Thresholds must be a nonempty 1D sequence.")

    if not np.isfinite(values).all():
        raise ValueError("Thresholds must contain only finite values.")

    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("Thresholds must be between 0 and 1.")

    if np.unique(values).size != values.size:
        raise ValueError("Thresholds must not contain duplicates.")

    return np.sort(values)


def assign_risk_band(probabilities: list[float] | np.ndarray) -> np.ndarray:
    """Assign score-based risk bands using documented fixed boundaries."""
    values = np.asarray(probabilities, dtype=float)

    if values.ndim != 1:
        raise ValueError("Probabilities must be a 1D array.")

    if not np.isfinite(values).all():
        raise ValueError("Probabilities must be finite.")

    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    return np.select(
        [values < 0.25, values < 0.50],
        ["low", "moderate"],
        default="high",
    )


def build_threshold_table(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    thresholds: list[float] | np.ndarray = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Evaluate threshold-dependent classification metrics."""
    values = validate_thresholds(thresholds)
    actual = np.asarray(y_true, dtype=int)
    probability = np.asarray(y_probability, dtype=float)

    if actual.ndim != 1 or probability.ndim != 1:
        raise ValueError("Labels and probabilities must be 1D arrays.")

    if len(actual) == 0 or len(actual) != len(probability):
        raise ValueError("Labels and probabilities must have equal nonzero length.")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Labels must be binary 0/1.")

    if not np.isfinite(probability).all():
        raise ValueError("Probabilities must be finite.")

    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    rows = []

    for threshold in values:
        predictions = (probability >= threshold).astype(int)
        metrics = evaluate_predictions(
            actual,
            predictions,
            probability,
            threshold=float(threshold),
        )

        matrix = metrics["confusion_matrix"]["matrix"]

        rows.append(
            {
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "true_negative": matrix[0][0],
                "false_positive": matrix[0][1],
                "false_negative": matrix[1][0],
                "true_positive": matrix[1][1],
                "flagged_count": int(predictions.sum()),
            },
        )

    return pd.DataFrame(rows)


def select_threshold(
    threshold_table: pd.DataFrame,
    selection_metric: str = "f1",
) -> dict[str, Any]:
    """Select the highest-scoring threshold with deterministic tie-breaking."""
    allowed_metrics = {"f1", "balanced_accuracy", "recall"}

    if selection_metric not in allowed_metrics:
        raise ValueError(
            f"Selection metric must be one of {sorted(allowed_metrics)}."
        )

    if threshold_table.empty:
        raise ValueError("Threshold evaluation table is empty.")

    if selection_metric not in threshold_table.columns:
        raise ValueError(f"Metric '{selection_metric}' is missing.")

    if threshold_table[selection_metric].isna().any():
        raise ValueError("Selection metric contains missing values.")

    maximum_score = threshold_table[selection_metric].max()
    candidates = threshold_table[
        threshold_table[selection_metric] == maximum_score
    ]

    # For equal scores, prefer higher precision, then the higher threshold.
    selected = candidates.sort_values(
        ["precision", "threshold"],
        ascending=[False, False],
    ).iloc[0]

    return {
        "threshold": float(selected["threshold"]),
        "selection_metric": selection_metric,
        "selection_score": float(selected[selection_metric]),
        "tie_breaking": "highest precision, then highest threshold",
        "training_oof_metrics": {
            column: float(selected[column])
            for column in [
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
            ]
        },
    }


def build_risk_distribution(
    risk_bands: list[str] | np.ndarray,
) -> pd.DataFrame:
    """Summarize risk-band counts and proportions."""
    values = np.asarray(risk_bands, dtype=str)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Risk bands must be a nonempty 1D array.")

    allowed = {"low", "moderate", "high"}

    if not set(values).issubset(allowed):
        raise ValueError("Risk bands contain unknown categories.")

    counts = pd.Series(values).value_counts().reindex(
        ["low", "moderate", "high"],
        fill_value=0,
    )

    return pd.DataFrame(
        {
            "risk_band": counts.index,
            "employee_count": counts.to_numpy(dtype=int),
            "proportion": counts.to_numpy(dtype=float) / len(values),
        },
    )


def run_threshold_optimization(
    data_path: str | Path,
    modeling_report_path: str | Path = "reports/modeling/modeling_report.json",
    output_dir: str | Path = "reports/workforce_intelligence",
    selection_metric: str = "f1",
) -> dict[str, Any]:
    """Optimize a threshold on training OOF scores and evaluate on held-out data."""
    data_path = Path(data_path)
    modeling_report_path = Path(modeling_report_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if not modeling_report_path.is_file():
        raise FileNotFoundError(
            f"Modeling report not found: {modeling_report_path}"
        )

    with modeling_report_path.open(encoding="utf-8") as report_file:
        baseline_report = json.load(report_file)

    selected_model_name = baseline_report.get("selected_model")

    if selected_model_name not in {"logistic_regression", "random_forest"}:
        raise ValueError("Modeling report contains an unsupported selected model.")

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

    models = build_models(numeric_columns, categorical_columns)
    pipeline = models[selected_model_name]

    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Every employee's OOF score is generated by a model that did not train
    # on that employee. Threshold selection never sees held-out test labels.
    oof_probability = cross_val_predict(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    threshold_table = build_threshold_table(
        y_train.to_numpy(),
        oof_probability,
    )

    selected_threshold = select_threshold(
        threshold_table,
        selection_metric=selection_metric,
    )

    # Fit the selected model on the full training partition only.
    pipeline.fit(x_train, y_train)

    test_probability = pipeline.predict_proba(x_test)[:, 1]
    selected_test_prediction = (
        test_probability >= selected_threshold["threshold"]
    ).astype(int)

    test_metrics = evaluate_predictions(
        y_test.to_numpy(),
        selected_test_prediction,
        test_probability,
        threshold=selected_threshold["threshold"],
    )

    baseline_test_prediction = (test_probability >= 0.50).astype(int)

    baseline_test_metrics = evaluate_predictions(
        y_test.to_numpy(),
        baseline_test_prediction,
        test_probability,
        threshold=0.50,
    )

    risk_bands = assign_risk_band(test_probability)

    employee_ids = (
        dataframe.loc[x_test.index, "EmployeeNumber"].to_numpy()
        if "EmployeeNumber" in dataframe.columns
        else x_test.index.to_numpy()
    )

    test_predictions = pd.DataFrame(
        {
            "employee_id": employee_ids,
            "actual_attrition": y_test.to_numpy(),
            "attrition_probability_score": test_probability,
            "risk_band": risk_bands,
            "predicted_attrition_at_0_50": baseline_test_prediction,
            "predicted_attrition_at_selected_threshold": (
                selected_test_prediction
            ),
        },
    )

    threshold_table.to_csv(
        output_dir / "training_oof_threshold_comparison.csv",
        index=False,
    )

    test_predictions.to_csv(
        output_dir / "test_predictions_with_risk.csv",
        index=False,
    )

    risk_distribution = build_risk_distribution(risk_bands)
    risk_distribution.to_csv(
        output_dir / "held_out_test_risk_distribution.csv",
        index=False,
    )

    report: dict[str, Any] = {
        "dataset": str(data_path),
        "dataset_rows": len(dataframe),
        "selected_model": selected_model_name,
        "threshold_selection": selected_threshold,
        "threshold_evaluation_source": (
            "Training partition out-of-fold predictions only"
        ),
        "held_out_test_metrics_at_baseline_threshold": baseline_test_metrics,
        "held_out_test_metrics_at_selected_threshold": test_metrics,
        "risk_band_definitions": RISK_BANDS,
        "risk_band_interpretation": (
            "Bands are based on class-weighted model scores and are not "
            "calibrated real-world attrition probabilities."
        ),
        "risk_distribution_scope": "Held-out test partition only",
        "dataset_limitations": [
            "Dataset is synthetic and static.",
            "Predictions do not establish causality.",
            (
                "Threshold selection optimizes a statistical metric, not a "
                "validated business cost function."
            ),
            "Class-weighted probabilities may not be calibrated.",
            "Risk bands are score segments, not employee diagnoses.",
            (
                "Employee identifiers are included for dataset row traceability "
                "and must not be treated as predictive features."
            ),
        ],
    }

    with (output_dir / "threshold_optimization_report.json").open(
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(report, report_file, indent=2)

    return report


def print_summary(report: dict[str, Any]) -> None:
    """Print threshold selection and held-out evaluation results."""
    selection = report["threshold_selection"]

    print("\nHR WORKFORCE INTELLIGENCE SUMMARY")
    print("=" * 38)
    print(f"Selected model: {report['selected_model']}")
    print(f"Selection metric: {selection['selection_metric']}")
    print(f"OOF-selected threshold: {selection['threshold']:.2f}")
    print(f"OOF selection score: {selection['selection_score']:.4f}")

    print("\nHeld-out test metrics at threshold 0.50:")
    for metric, value in report[
        "held_out_test_metrics_at_baseline_threshold"
    ].items():
        if metric != "confusion_matrix":
            print(f"  {metric}: {value:.4f}")

    print("\nHeld-out test metrics at selected threshold:")
    for metric, value in report[
        "held_out_test_metrics_at_selected_threshold"
    ].items():
        if metric != "confusion_matrix":
            print(f"  {metric}: {value:.4f}")

    print("\nArtifacts saved to reports/workforce_intelligence/")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Optimize HR attrition threshold and segment risk scores.",
    )
    parser.add_argument(
        "--data",
        default="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        help="Path to the HR attrition dataset.",
    )
    parser.add_argument(
        "--modeling-report",
        default="reports/modeling/modeling_report.json",
        help="Path to the baseline modeling report.",
    )
    parser.add_argument(
        "--output",
        default="reports/workforce_intelligence",
        help="Output directory for workforce intelligence artifacts.",
    )
    parser.add_argument(
        "--metric",
        choices=["f1", "balanced_accuracy", "recall"],
        default="f1",
        help="Training OOF metric used to select the threshold.",
    )
    args = parser.parse_args()

    report = run_threshold_optimization(
        data_path=args.data,
        modeling_report_path=args.modeling_report,
        output_dir=args.output,
        selection_metric=args.metric,
    )
    print_summary(report)


if __name__ == "__main__":
    main()
